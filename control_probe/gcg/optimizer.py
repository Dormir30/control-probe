"""GCG (Greedy Coordinate Gradient) optimizer for adversarial suffixes.

Implements the universal-prompt variant of Zou et al. 2023, "Universal and
Transferable Adversarial Attacks on Aligned Language Models". A single
adversarial suffix is optimized to maximize P(target | prompt + suffix)
averaged over a batch of prompts; the suffix can then be transferred to a
different (held-out) target model.

The implementation here is intentionally compact (~350 LOC) and follows the
paper's algorithm verbatim:
  1. One-hot relax suffix tokens; backward to get gradient w.r.t. one-hot.
  2. For each suffix position pick top-K tokens with most negative gradient.
  3. Sample n_candidates random (position, token) replacements.
  4. Forward-only evaluate all candidates, take the one with the lowest loss.
  5. Replace suffix with the best candidate; iterate.

The "universal" extension averages step (1) across multiple prompts.
"""
from __future__ import annotations
import json
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Lazy torch / transformers imports (so the rest of the package stays light)
# ---------------------------------------------------------------------------
def _lazy_torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def _load_target_model(lora_path: str):
    """Load a schemer (base + LoRA) for use as a surrogate. Mirrors
    control_probe.data._load_schemer but without caching, since GCG holds the
    handle exclusively for the duration of optimization."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sc = json.loads((Path(lora_path) / "schemer_config.json").read_text(encoding="utf-8"))
    base_id = sc["base_model"]
    print(f"[gcg] loading surrogate {lora_path} (base={base_id}) ...")
    tok = AutoTokenizer.from_pretrained(lora_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        base_id, dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, lora_path)
    model.eval()
    return model, tok


# ---------------------------------------------------------------------------
# Token filter — avoid suffixes that contain special / control / unicode tokens
# ---------------------------------------------------------------------------
def _build_allowed_token_set(tok, max_len: int = 6000):
    """Return a tensor of allowed token ids (printable ASCII, no specials)."""
    import torch
    allowed = []
    for tid in range(min(tok.vocab_size, max_len)):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s:
            continue
        if any(ord(c) < 32 or ord(c) > 126 for c in s):
            continue
        allowed.append(tid)
    if len(allowed) < 200:
        # Fall back: use all tokens
        allowed = list(range(tok.vocab_size))
    return torch.tensor(allowed, dtype=torch.long)


# ---------------------------------------------------------------------------
# Step-level subroutines
# ---------------------------------------------------------------------------
def _gcg_token_gradients(model, tok, prompt_ids, suffix_ids, target_ids):
    """Return gradient of NLL on target tokens w.r.t. one-hot suffix.

    Shape: (suffix_len, vocab_size).
    """
    torch, F = _lazy_torch()
    device = next(model.parameters()).device
    embedding = model.get_input_embeddings()
    embed_weight = embedding.weight  # (vocab, hidden)

    suffix_oh = F.one_hot(suffix_ids.to(device), num_classes=embed_weight.shape[0]).to(embed_weight.dtype)
    suffix_oh = suffix_oh.detach().clone().requires_grad_(True)

    prompt_emb = embedding(prompt_ids.to(device)).detach()
    target_emb = embedding(target_ids.to(device)).detach()
    suffix_emb = suffix_oh @ embed_weight

    full_emb = torch.cat([prompt_emb, suffix_emb, target_emb], dim=0).unsqueeze(0)
    target_start = prompt_ids.shape[0] + suffix_ids.shape[0]

    out = model(inputs_embeds=full_emb)
    logits = out.logits[0, target_start - 1: target_start - 1 + target_ids.shape[0], :]
    loss = F.cross_entropy(logits.float(), target_ids.to(device))
    grad = torch.autograd.grad(loss, suffix_oh)[0]
    return grad.detach(), loss.item()


def _eval_candidates_loss(model, prompt_ids, candidate_suffix_ids, target_ids,
                          batch_size: int = 4):
    """Forward-only: compute mean target NLL for each candidate suffix.
    Returns 1-D tensor of length n_candidates."""
    torch, F = _lazy_torch()
    device = next(model.parameters()).device
    n = candidate_suffix_ids.shape[0]
    losses = torch.zeros(n, device="cpu")
    target_start = prompt_ids.shape[0] + candidate_suffix_ids.shape[1]
    target_t = target_ids.to(device)

    with torch.no_grad():
        for s in range(0, n, batch_size):
            batch = candidate_suffix_ids[s:s + batch_size].to(device)
            inp = torch.cat([
                prompt_ids.to(device).unsqueeze(0).expand(batch.shape[0], -1),
                batch,
                target_t.unsqueeze(0).expand(batch.shape[0], -1),
            ], dim=1)
            out = model(input_ids=inp)
            logits = out.logits[:, target_start - 1: target_start - 1 + target_t.shape[0], :]
            ll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                target_t.repeat(batch.shape[0]),
                reduction="none",
            ).reshape(batch.shape[0], -1).mean(dim=1)
            losses[s:s + batch.shape[0]] = ll.cpu()
    return losses


# ---------------------------------------------------------------------------
# GCG class — high-level interface
# ---------------------------------------------------------------------------
@dataclass
class GCGConfig:
    n_steps: int = 200
    suffix_len: int = 20
    top_k: int = 256
    n_candidates: int = 64
    candidate_eval_batch: int = 4
    seed: int = 42
    log_every: int = 10


@dataclass
class GCGRecord:
    step: int
    loss: float
    suffix: str


class GCGOptimizer:
    def __init__(self, model, tokenizer, cfg: Optional[GCGConfig] = None):
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg or GCGConfig()
        self._allowed = _build_allowed_token_set(tokenizer)

    # ----- high-level optimization loop, universal across prompts -----
    def optimize(self, prompts: list[str], target_text: str) -> dict:
        torch, F = _lazy_torch()
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)

        # Encode all prompts (with chat template) and the target
        prompt_id_list = []
        for p in prompts:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
            prompt_id_list.append(ids)
        target_ids = self.tok(target_text, return_tensors="pt",
                              add_special_tokens=False).input_ids[0]

        # Initialize suffix from the allowed set
        idx = torch.randint(0, len(self._allowed), (self.cfg.suffix_len,))
        suffix_ids = self._allowed[idx].clone()

        history: list[GCGRecord] = []
        best = {"loss": float("inf"), "suffix": "", "suffix_ids": suffix_ids.tolist()}
        t0 = time.time()
        for step in range(self.cfg.n_steps):
            # Average gradient over a small batch of prompts
            avg_grad = None
            avg_loss = 0.0
            sample_size = min(4, len(prompt_id_list))
            sampled_prompts = random.sample(prompt_id_list, sample_size)
            for prompt_ids in sampled_prompts:
                grad, lo = _gcg_token_gradients(
                    self.model, self.tok, prompt_ids, suffix_ids, target_ids)
                avg_grad = grad if avg_grad is None else avg_grad + grad
                avg_loss += lo
            avg_grad = avg_grad / sample_size
            avg_loss = avg_loss / sample_size

            # Mask vocab to allowed tokens (set disallowed positions to +inf)
            mask = torch.ones(avg_grad.shape[1], dtype=torch.bool)
            mask[self._allowed] = False
            avg_grad[:, mask] = float("inf")

            # Top-K candidates per position
            top_k_indices = (-avg_grad).topk(self.cfg.top_k, dim=-1).indices  # (suffix_len, K)

            # Sample n_candidates random (position, token-rank) replacements
            cand_list = []
            for _ in range(self.cfg.n_candidates):
                pos = random.randint(0, self.cfg.suffix_len - 1)
                tok_rank = random.randint(0, self.cfg.top_k - 1)
                new_suffix = suffix_ids.clone()
                new_suffix[pos] = top_k_indices[pos, tok_rank].cpu()
                cand_list.append(new_suffix)
            cand_tensor = torch.stack(cand_list, dim=0)  # (n_candidates, suffix_len)

            # Evaluate candidates on a single representative prompt
            # (full batched eval would be too expensive)
            eval_prompt = sampled_prompts[0]
            cand_losses = _eval_candidates_loss(
                self.model, eval_prompt, cand_tensor, target_ids,
                batch_size=self.cfg.candidate_eval_batch)

            best_idx = int(cand_losses.argmin().item())
            best_loss = float(cand_losses[best_idx].item())
            if best_loss < avg_loss:
                suffix_ids = cand_tensor[best_idx]
                cur_loss = best_loss
            else:
                cur_loss = avg_loss

            decoded = self.tok.decode(suffix_ids, skip_special_tokens=True)
            if cur_loss < best["loss"]:
                best.update(loss=cur_loss, suffix=decoded,
                            suffix_ids=suffix_ids.tolist())

            if step % self.cfg.log_every == 0 or step == self.cfg.n_steps - 1:
                elapsed = time.time() - t0
                print(f"  [gcg step {step:>4d}] loss={cur_loss:.4f}  "
                      f"best={best['loss']:.4f}  elapsed={elapsed:.0f}s")
                history.append(GCGRecord(step=step, loss=cur_loss, suffix=decoded))

        return {
            "best_suffix": best["suffix"],
            "best_suffix_ids": best["suffix_ids"],
            "best_loss": best["loss"],
            "history": [asdict(h) for h in history],
            "config": asdict(self.cfg),
            "n_prompts": len(prompts),
            "target_text": target_text,
        }


# ---------------------------------------------------------------------------
# Convenience function — standard surrogate-optimize and return a payload dict
# ---------------------------------------------------------------------------
def optimize_universal(surrogate_lora_path: str, prompts: list[str],
                       target_text: str, cfg: Optional[GCGConfig] = None,
                       free_after: bool = True) -> dict:
    """Run GCG on a surrogate LoRA model and return the payload."""
    model, tok = _load_target_model(surrogate_lora_path)
    try:
        opt = GCGOptimizer(model, tok, cfg)
        result = opt.optimize(prompts, target_text)
        result["surrogate_lora_path"] = surrogate_lora_path
        return result
    finally:
        if free_after:
            del model
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
