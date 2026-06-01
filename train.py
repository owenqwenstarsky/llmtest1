#!/usr/bin/env python3
"""Train a ~30M parameter Wikipedia language model.

Example:
  python train.py --out-dir runs/wiki30m --batch-size 16 --grad-accum 4 --max-steps 20000 --amp bf16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from data_utils import WikiTokenDataset, iter_clean_texts, train_tokenizer
from model import GPT, GPTConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a compact GPT LM on cleaned Wikipedia articles")
    p.add_argument("--dataset", default="DragonLLM/Clean-Wikipedia-English-Articles")
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--text-column", default=None, help="Optional explicit dataset text column")
    p.add_argument("--out-dir", default="runs/wiki30m")

    p.add_argument("--vocab-size", type=int, default=18_000)
    p.add_argument("--tokenizer", default=None, help="Path to tokenizer.json. Defaults to <out-dir>/tokenizer.json")
    p.add_argument("--retrain-tokenizer", action="store_true")
    p.add_argument("--tokenizer-samples", type=int, default=50_000)
    p.add_argument("--tokenizer-min-frequency", type=int, default=2)

    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=8)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--bias", action="store_true")

    p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per optimizer step accumulation")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=1_000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=1_000)
    p.add_argument("--keep-step-checkpoints", action="store_true")

    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    p.add_argument("--val-stride", type=int, default=200, help="1/val_stride records are held out")
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument("--max-article-chars", type=int, default=12_000)
    p.add_argument("--no-sentence-mode", action="store_true", help="Train on paragraphs instead of filtered concise sentences")

    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--compile", action="store_true", help="Use torch.compile (PyTorch 2.x)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--resume", default=None, help="Checkpoint path or directory containing latest.pt")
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


def get_lr(step: int, args: argparse.Namespace) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / max(1, args.warmup_steps)
    if step >= args.max_steps:
        return args.min_lr
    decay_ratio = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def configure_optimizer(model: GPT, args: argparse.Namespace) -> torch.optim.Optimizer:
    decay_params = []
    nodecay_params = []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay_params if p.dim() >= 2 else nodecay_params).append(p)
    optim_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    return torch.optim.AdamW(optim_groups, lr=args.lr, betas=(args.beta1, args.beta2), fused=fused)


def make_loader(args: argparse.Namespace, tokenizer_path: Path, validation: bool) -> DataLoader:
    ds = WikiTokenDataset(
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        tokenizer_path=tokenizer_path,
        block_size=args.block_size,
        text_column=args.text_column,
        sentence_mode=not args.no_sentence_mode,
        min_chars=args.min_chars,
        max_article_chars=args.max_article_chars,
        shuffle=not validation,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        val_stride=args.val_stride,
        validation=validation,
    )
    return DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def estimate_loss(model: GPT, loader: DataLoader, device: torch.device, amp_dtype, amp_enabled: bool, eval_iters: int) -> float:
    model.eval()
    losses = []
    it = iter(loader)
    for _ in range(eval_iters):
        x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def unwrap_model(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def save_checkpoint(
    out_dir: Path,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
    best_val_loss: float,
    tokenizer_path: Path,
    name: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model)
    ckpt_path = out_dir / name
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(raw_model.config),
            "args": vars(args),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        ckpt_path,
    )
    raw_model.save_config(out_dir / "config.json")
    if tokenizer_path.resolve() != (out_dir / "tokenizer.json").resolve():
        shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")


def resolve_checkpoint(path: str) -> Path:
    p = Path(path)
    return p / "latest.pt" if p.is_dir() else p


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = resolve_device(args.device)
    if device.type == "mps" and args.amp == "bf16":
        print("warning: bf16 autocast is often unsupported on MPS; switching to fp16")
        args.amp = "fp16"
    print(f"device: {device}")

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else out_dir / "tokenizer.json"
    if args.retrain_tokenizer or not tokenizer_path.exists():
        print(f"training tokenizer -> {tokenizer_path}")
        texts = iter_clean_texts(
            args.dataset,
            args.dataset_config,
            args.split,
            args.text_column,
            sentence_mode=not args.no_sentence_mode,
            min_chars=args.min_chars,
            max_article_chars=args.max_article_chars,
            limit=args.tokenizer_samples,
        )
        train_tokenizer(
            tokenizer_path,
            texts,
            vocab_size=args.vocab_size,
            min_frequency=args.tokenizer_min_frequency,
        )
    else:
        print(f"using tokenizer: {tokenizer_path}")

    actual_vocab_size = Tokenizer.from_file(str(tokenizer_path)).get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        print(f"tokenizer vocab size is {actual_vocab_size}; overriding --vocab-size {args.vocab_size}")

    config = GPTConfig(
        vocab_size=actual_vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=args.bias,
    )
    model = GPT(config)
    start_step = 0
    best_val_loss = float("inf")
    optimizer_state = None

    if args.resume:
        ckpt_path = resolve_checkpoint(args.resume)
        print(f"resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        config = GPTConfig(**ckpt["model_config"])
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        optimizer_state = ckpt.get("optimizer")
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    print(f"parameters: {model.num_parameters() / 1e6:.2f}M")
    print(f"non-embedding parameters: {model.num_parameters(non_embedding=True) / 1e6:.2f}M")

    model.to(device)
    optimizer = configure_optimizer(model, args)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if args.compile:
        print("compiling model...")
        model = torch.compile(model)  # type: ignore[assignment]

    train_loader = make_loader(args, tokenizer_path, validation=False)
    val_loader = make_loader(args, tokenizer_path, validation=True)
    train_iter = iter(train_loader)

    amp_enabled = args.amp != "none" and device.type in {"cuda", "mps"}
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp == "fp16" and device.type == "cuda"))

    model.train()
    train_start_time = time.time()
    t0 = train_start_time
    tokens_since_log = 0

    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            tokens_since_log += x.numel()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            loss_accum += loss.item()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % 10 == 0:
            now = time.time()
            dt = now - t0
            elapsed = now - train_start_time
            steps_done = max(1, (step + 1) - start_step)
            steps_left = max(0, args.max_steps - (step + 1))
            avg_step_s = elapsed / steps_done
            eta = avg_step_s * steps_left
            pct = 100.0 * (step + 1) / max(1, args.max_steps)
            tok_s = tokens_since_log / max(dt, 1e-9)
            print(
                f"step {step+1:6d}/{args.max_steps} ({pct:5.1f}%) | "
                f"loss {loss_accum:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s | "
                f"elapsed {format_duration(elapsed)} | eta {format_duration(eta)}"
            )
            t0 = now
            tokens_since_log = 0

        if (step + 1) % args.eval_interval == 0 or step == 0:
            val_loss = estimate_loss(model, val_loader, device, amp_dtype, amp_enabled, args.eval_iters)
            ppl = math.exp(min(20, val_loss))
            elapsed = time.time() - train_start_time
            steps_done = max(1, (step + 1) - start_step)
            steps_left = max(0, args.max_steps - (step + 1))
            eta = (elapsed / steps_done) * steps_left
            print(
                f"eval step {step+1}: val_loss {val_loss:.4f} | ppl {ppl:.2f} | "
                f"elapsed {format_duration(elapsed)} | eta {format_duration(eta)}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(out_dir, model, optimizer, args, step + 1, best_val_loss, tokenizer_path, "best.pt")
                print(f"saved new best checkpoint: {out_dir / 'best.pt'}")

        if (step + 1) % args.save_interval == 0:
            save_checkpoint(out_dir, model, optimizer, args, step + 1, best_val_loss, tokenizer_path, "latest.pt")
            if args.keep_step_checkpoints:
                save_checkpoint(out_dir, model, optimizer, args, step + 1, best_val_loss, tokenizer_path, f"step_{step+1}.pt")
            print(f"saved checkpoint: {out_dir / 'latest.pt'}")

    save_checkpoint(out_dir, model, optimizer, args, args.max_steps, best_val_loss, tokenizer_path, "latest.pt")
    print(f"done. latest checkpoint: {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
