from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Protocol, Sequence

from .embed_prompts import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    format_scenario_embed_text,
)


class Embedder(Protocol):
    model_id: str
    dim: int

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalized float vector per input text."""
        ...


def pack_vector(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *[float(v) for v in values])


def unpack_vector(blob: bytes) -> list[float]:
    if len(blob) % 4 != 0:
        raise ValueError("vector blob length must be a multiple of 4")
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def l2_normalize(values: Sequence[float]) -> list[float]:
    norm_sq = sum(float(v) * float(v) for v in values)
    if norm_sq <= 0.0:
        raise ValueError("cannot L2-normalize a zero vector")
    norm = norm_sq**0.5
    return [float(v) / norm for v in values]


@dataclass
class FakeEmbedder:
    """Deterministic embedder for unit tests (no torch / HF)."""

    model_id: str = "fake-embedder"
    dim: int = 8

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) % 997
            raw = [((seed * (i + 1)) % 100) / 100.0 for i in range(self.dim)]
            out.append(l2_normalize(raw))
        return out


@dataclass
class HarrierEmbedder:
    """Harrier embedder for microsoft/harrier-oss-v1-27b (lux GPU).

    Uses transformers AutoModel + last-token pooling (SkillSynth / model
    ``1_Pooling`` config). SentenceTransformer 5.7 + transformers 5.14 currently
    fail on this checkpoint (spurious image-processor load for ``gemma3_text``).
    """

    model_id: str = DEFAULT_EMBEDDING_MODEL
    dim: int = DEFAULT_EMBEDDING_DIM
    batch_size: int = 8
    device: str | None = None
    _model: object | None = None
    _tokenizer: object | None = None
    _torch_device: object | None = None

    def _load(self) -> tuple[object, object, object]:
        if self._model is not None and self._tokenizer is not None:
            assert self._torch_device is not None
            return self._model, self._tokenizer, self._torch_device
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Stage D embeds require transformers + torch. "
                "On lux: install '.[embed]' (see docs/lux-embed.md)."
            ) from exc

        device_name = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_device = torch.device(device_name)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype="auto",
        )
        model = model.to(torch_device)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._torch_device = torch_device
        return model, tokenizer, torch_device

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        import torch

        model, tokenizer, torch_device = self._load()
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = list(texts[start : start + self.batch_size])
            batch = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            batch = {key: value.to(torch_device) for key, value in batch.items()}
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
                # Last non-pad token (pooling_mode_lasttoken=true).
                lengths = batch["attention_mask"].sum(dim=1) - 1
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                pooled = hidden[rows, lengths]
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for row in pooled:
                values = [float(x) for x in row.detach().cpu().tolist()]
                if len(values) != self.dim:
                    self.dim = len(values)
                out.append(values)
        return out


def embed_labels(
    labels: Sequence[str],
    embedder: Embedder,
) -> list[list[float]]:
    """Wrap each label with the SkillSynth instruct template, then encode."""
    texts = [format_scenario_embed_text(label) for label in labels]
    return embedder.encode(texts)
