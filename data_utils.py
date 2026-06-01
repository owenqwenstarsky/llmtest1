"""Dataset, tokenizer, and text-cleaning helpers for Wikipedia LM training."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional

import torch
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils.data import IterableDataset, get_worker_info

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
TEXT_COLUMN_CANDIDATES = (
    "text",
    "content",
    "article",
    "body",
    "clean_text",
    "markdown",
    "plain_text",
    "page",
)

_CITATION_RE = re.compile(r"\[[0-9]{1,3}\]")
_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])")
_BAD_PREFIXES = ("category:", "file:", "image:", "template:", "references", "external links", "see also")


def load_hf_dataset(dataset_name: str, dataset_config: Optional[str], split: str, streaming: bool = True):
    if dataset_config:
        return load_dataset(dataset_name, dataset_config, split=split, streaming=streaming)
    return load_dataset(dataset_name, split=split, streaming=streaming)


def pick_text(example: Dict[str, Any], text_column: Optional[str] = None) -> str:
    if text_column:
        value = example.get(text_column, "")
        return value if isinstance(value, str) else str(value)

    for col in TEXT_COLUMN_CANDIDATES:
        value = example.get(col)
        if isinstance(value, str) and value.strip():
            return value

    # Fallback: choose the longest string field.
    strings = [v for v in example.values() if isinstance(v, str)]
    return max(strings, key=len) if strings else ""


def clean_wikipedia_text(
    text: str,
    *,
    sentence_mode: bool = True,
    min_sentence_chars: int = 35,
    max_sentence_chars: int = 280,
    max_article_chars: int = 12_000,
) -> str:
    """Normalize Wikipedia text and optionally keep concise factual sentences.

    The filters bias training toward complete, readable encyclopedic sentences rather than
    table/list fragments, headings, citations, and markup-like leftovers.
    """
    text = unicodedata.normalize("NFKC", text).replace("\u00a0", " ")
    text = _CITATION_RE.sub("", text)

    kept_lines = []
    for raw_line in text.splitlines():
        line = _WS_RE.sub(" ", raw_line.strip())
        if len(line) < 20:
            continue
        low = line.lower().strip("#*-= ")
        if low.startswith(_BAD_PREFIXES):
            continue
        if line[0] in "{|}[]*#•":
            continue
        if line.count("|") >= 2 or line.count("=") >= 4:
            continue
        kept_lines.append(line)

    text = "\n".join(kept_lines) if kept_lines else _WS_RE.sub(" ", text.strip())
    paragraphs = [_WS_RE.sub(" ", p).strip() for p in re.split(r"\n+", text) if p.strip()]

    if sentence_mode:
        sentences = []
        for paragraph in paragraphs:
            for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
                sentence = sentence.strip()
                if not (min_sentence_chars <= len(sentence) <= max_sentence_chars):
                    continue
                if sentence[-1:] not in ".!?":
                    continue
                alpha_ratio = sum(ch.isalpha() for ch in sentence) / max(1, len(sentence))
                if alpha_ratio < 0.55:
                    continue
                if sentence.count(",") > 8 or sentence.count(";") > 4:
                    continue
                sentences.append(sentence)
        text = "\n".join(sentences)
    else:
        text = "\n".join(paragraphs)

    return text[:max_article_chars].strip()


def iter_clean_texts(
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    text_column: Optional[str],
    *,
    sentence_mode: bool = True,
    min_chars: int = 80,
    max_article_chars: int = 12_000,
    limit: Optional[int] = None,
) -> Iterator[str]:
    ds = load_hf_dataset(dataset_name, dataset_config, split, streaming=True)
    yielded = 0
    for ex in ds:
        text = clean_wikipedia_text(
            pick_text(ex, text_column), sentence_mode=sentence_mode, max_article_chars=max_article_chars
        )
        if len(text) < min_chars:
            continue
        yield text
        yielded += 1
        if limit is not None and yielded >= limit:
            break


def train_tokenizer(
    output_path: str | Path,
    texts: Iterable[str],
    *,
    vocab_size: int = 16_000,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer


class WikiTokenDataset(IterableDataset):
    """Streams Wikipedia records, cleans them, tokenizes, and yields GPT blocks."""

    def __init__(
        self,
        *,
        dataset_name: str,
        dataset_config: Optional[str],
        split: str,
        tokenizer_path: str | Path,
        block_size: int,
        text_column: Optional[str] = None,
        sentence_mode: bool = True,
        min_chars: int = 80,
        max_article_chars: int = 12_000,
        shuffle: bool = True,
        shuffle_buffer: int = 10_000,
        seed: int = 1337,
        val_stride: int = 200,
        validation: bool = False,
    ):
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.tokenizer_path = str(tokenizer_path)
        self.block_size = block_size
        self.text_column = text_column
        self.sentence_mode = sentence_mode
        self.min_chars = min_chars
        self.max_article_chars = max_article_chars
        self.shuffle = shuffle
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.val_stride = max(2, val_stride)
        self.validation = validation

    def _examples(self):
        ds = load_hf_dataset(self.dataset_name, self.dataset_config, self.split, streaming=True)

        # Deterministic holdout split by original record index. This keeps validation
        # records out of the training stream even when the training stream is shuffled.
        ds = ds.filter(
            lambda _ex, idx: ((idx % self.val_stride) == 0) == self.validation,
            with_indices=True,
        )

        worker = get_worker_info()
        if worker is not None:
            ds = ds.shard(num_shards=worker.num_workers, index=worker.id)
        if self.shuffle and not self.validation:
            worker_id = 0 if worker is None else worker.id
            ds = ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed + worker_id)
        return ds

    def __iter__(self):
        tokenizer = Tokenizer.from_file(self.tokenizer_path)
        bos_id = tokenizer.token_to_id("<bos>")
        eos_id = tokenizer.token_to_id("<eos>")
        if bos_id is None or eos_id is None:
            raise ValueError("tokenizer must contain <bos> and <eos> special tokens")

        # Cycle forever so max_steps, not dataset exhaustion, controls training length.
        while True:
            token_buffer = []
            for ex in self._examples():
                text = clean_wikipedia_text(
                    pick_text(ex, self.text_column),
                    sentence_mode=self.sentence_mode,
                    max_article_chars=self.max_article_chars,
                )
                if len(text) < self.min_chars:
                    continue

                ids = [bos_id] + tokenizer.encode(text).ids + [eos_id]
                token_buffer.extend(ids)
                while len(token_buffer) >= self.block_size + 1:
                    chunk = token_buffer[: self.block_size + 1]
                    del token_buffer[: self.block_size]
                    x = torch.tensor(chunk[:-1], dtype=torch.long)
                    y = torch.tensor(chunk[1:], dtype=torch.long)
                    yield x, y
