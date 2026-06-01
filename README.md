# WikiGPT 30M

Compact PyTorch language model training setup for
[`DragonLLM/Clean-Wikipedia-English-Articles`](https://huggingface.co/datasets/DragonLLM/Clean-Wikipedia-English-Articles).

## Files

- `model.py` - ~30M parameter GPT-style decoder-only Transformer.
- `data_utils.py` - Hugging Face streaming dataset, text cleaning, tokenizer training, token block dataset.
- `train.py` - trains tokenizer + model, evaluates, checkpoints.
- `generate.py` - samples from `best.pt` or `latest.pt`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train on Apple Silicon MPS

Use `--device mps` to force Metal/MPS instead of CPU. Use `--amp fp16` on Mac; `bf16` is mainly for CUDA/newer hardware and can be unsupported on MPS.

```bash
python train.py --out-dir runs/wiki30m --device mps --amp fp16 --batch-size 8 --grad-accum 8 --max-steps 20000
```

If you want the run to fail instead of silently falling back to CPU for unsupported MPS ops, make sure this is **not** set:

```bash
unset PYTORCH_ENABLE_MPS_FALLBACK
```

Defaults create an 18k byte-level BPE tokenizer and an 8-layer, 512-wide, 8-head model:
about **30.2M parameters**. The data loader streams Wikipedia, removes citation/list/table-like noise,
and by default trains on complete concise sentences to bias generation toward clear factual prose.

For a quick smoke run:

```bash
python train.py --out-dir runs/smoke --batch-size 2 --grad-accum 1 --max-steps 20 --eval-interval 10 --eval-iters 2 --tokenizer-samples 1000
```

## Generate

```bash
python generate.py --checkpoint runs/wiki30m --device mps --prompt "Marie Curie was" --max-new-tokens 100
```

Interactive mode:

```bash
python generate.py --checkpoint runs/wiki30m --device mps --interactive
```

Useful sampling knobs:

```bash
python generate.py --checkpoint runs/wiki30m \
  --prompt "The Amazon rainforest is" \
  --temperature 0.7 --top-p 0.9 --top-k 50 --repetition-penalty 1.08
```
