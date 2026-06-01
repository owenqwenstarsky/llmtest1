#!/usr/bin/env python3
"""Generate text from a trained checkpoint.

Examples:
  python generate.py --checkpoint runs/wiki30m/best.pt --prompt "Marie Curie was"
  python generate.py --checkpoint runs/wiki30m --interactive
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample from a trained Wikipedia GPT model")
    p.add_argument("--checkpoint", default="runs/wiki30m/best.pt", help="Checkpoint file or run directory")
    p.add_argument("--tokenizer", default=None, help="Defaults to tokenizer.json beside the checkpoint")
    p.add_argument("--prompt", default="The history of science shows that")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.08)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "mps":
        if not mps_available():
            raise RuntimeError("--device mps was requested, but PyTorch MPS is not available on this machine")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            print("warning: PYTORCH_ENABLE_MPS_FALLBACK=1 is set, so unsupported MPS ops may run on CPU")
        return torch.device("mps")
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_checkpoint(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        best = p / "best.pt"
        return best if best.exists() else p / "latest.pt"
    return p


def resolve_tokenizer(args: argparse.Namespace, ckpt_path: Path) -> Path:
    if args.tokenizer:
        return Path(args.tokenizer)
    candidates = [ckpt_path.parent / "tokenizer.json"]
    if ckpt_path.parent.name in {"checkpoints", "ckpts"}:
        candidates.append(ckpt_path.parent.parent / "tokenizer.json")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not find tokenizer.json. Pass --tokenizer explicitly.")


def apply_repetition_penalty(logits: torch.Tensor, generated: torch.Tensor, penalty: float) -> torch.Tensor:
    if penalty <= 1.0:
        return logits
    for token_id in set(generated.tolist()):
        if logits[token_id] < 0:
            logits[token_id] *= penalty
        else:
            logits[token_id] /= penalty
    return logits


def top_k_top_p_filter(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits[sorted_indices[remove]] = float("-inf")
    return logits


@torch.no_grad()
def sample_once(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> str:
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    ids = tokenizer.encode(prompt).ids
    if bos_id is not None:
        ids = [bos_id] + ids
    idx = torch.tensor(ids, dtype=torch.long, device=device)[None, :]

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[0, -1].float()

        if temperature <= 0:
            next_id = torch.argmax(logits).view(1, 1)
        else:
            logits = logits / temperature
            logits = apply_repetition_penalty(logits, idx[0], repetition_penalty)
            logits = top_k_top_p_filter(logits, top_k, top_p)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).view(1, 1)

        idx = torch.cat((idx, next_id.to(device)), dim=1)
        if eos_id is not None and int(next_id.item()) == eos_id:
            break

    out_ids = idx[0].tolist()
    if bos_id is not None and out_ids and out_ids[0] == bos_id:
        out_ids = out_ids[1:]
    if eos_id is not None and eos_id in out_ids:
        out_ids = out_ids[: out_ids.index(eos_id)]
    return tokenizer.decode(out_ids, skip_special_tokens=True)


def load_model(ckpt_path: Path, device: torch.device) -> GPT:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    ckpt_path = resolve_checkpoint(args.checkpoint)
    tokenizer_path = resolve_tokenizer(args, ckpt_path)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = load_model(ckpt_path, device)
    print(f"loaded {ckpt_path} on {device}")

    def run(prompt: str) -> None:
        for i in range(args.samples):
            text = sample_once(
                model,
                tokenizer,
                prompt,
                device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )
            prefix = f"\n--- sample {i + 1} ---\n" if args.samples > 1 else "\n"
            print(prefix + text.strip() + "\n")

    if args.interactive:
        print("Enter prompts. Ctrl-D/Ctrl-C exits.")
        while True:
            try:
                prompt = input("prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt:
                run(prompt)
    else:
        run(args.prompt)


if __name__ == "__main__":
    main()
