from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .util import extract_json_object


def _ssl_context() -> ssl.SSLContext:
    """Prefer certifi CA bundle (fixes macOS Python.org SSL verify failures)."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

_ENV_LOADED = False
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)\S+")


def load_dotenv(path: Path | None = None) -> Path | None:
    """Load KEY=VALUE pairs from a .env file into os.environ (no overwrite).

    Looks for ``SkillGraph/.env`` by default. Returns the path loaded, or None.
    """
    global _ENV_LOADED
    if path is None:
        path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key not in os.environ or os.environ.get(key, "") == "":
            os.environ[key] = value
    _ENV_LOADED = True
    return path


def redact_secrets(text: str, *, api_key: str | None = None) -> str:
    """Strip API keys / bearer tokens from error or log strings."""
    if not text:
        return text
    out = _BEARER_RE.sub(r"\1[REDACTED]", text)
    if api_key:
        out = out.replace(api_key, "[REDACTED]")
    return out


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_response(cls, response_payload: dict[str, Any]) -> "LLMUsage":
        raw = response_payload.get("usage")
        if not isinstance(raw, dict):
            return cls()
        prompt = raw.get("prompt_tokens")
        if prompt is None:
            prompt = raw.get("input_tokens")
        completion = raw.get("completion_tokens")
        if completion is None:
            completion = raw.get("output_tokens")
        total = raw.get("total_tokens")
        if total is None and isinstance(prompt, int) and isinstance(completion, int):
            total = prompt + completion
        return cls(
            prompt_tokens=int(prompt) if isinstance(prompt, int) else None,
            completion_tokens=int(completion) if isinstance(completion, int) else None,
            total_tokens=int(total) if isinstance(total, int) else None,
            raw=dict(raw),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "raw": self.raw,
        }


@dataclass
class CompletionResult:
    output: dict[str, Any]
    request: dict[str, Any]
    response_text: str
    usage: LLMUsage = field(default_factory=LLMUsage)


class LLM(Protocol):
    model: str

    def complete_json(self, *, system: str, user: str) -> CompletionResult: ...


@dataclass
class OpenAICompatibleClient:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: float = 180.0
    max_retries: int = 3
    temperature: float | None = None

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        if not _ENV_LOADED:
            load_dotenv()
        api_key = os.environ.get("SKILLGRAPH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Set SKILLGRAPH_API_KEY in SkillGraph/.env (or export OPENAI_API_KEY)"
            )
        base_url = os.environ.get("SKILLGRAPH_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        model = os.environ.get("SKILLGRAPH_MODEL")
        if not base_url or not model:
            raise ValueError(
                "Set SKILLGRAPH_BASE_URL and SKILLGRAPH_MODEL in SkillGraph/.env"
            )
        timeout_raw = os.environ.get("SKILLGRAPH_TIMEOUT", "180")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise ValueError("SKILLGRAPH_TIMEOUT must be a number of seconds") from exc
        return cls(api_key=api_key, base_url=base_url, model=model, timeout=timeout)

    def complete_json(self, *, system: str, user: str) -> CompletionResult:
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            request_payload["temperature"] = self.temperature
        endpoint = self.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        encoded = json.dumps(request_payload).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout, context=_ssl_context()
                ) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                text = response_payload["choices"][0]["message"]["content"]
                if not isinstance(text, str):
                    raise ValueError("Chat completion content is not a string")
                return CompletionResult(
                    output=extract_json_object(text),
                    request=request_payload,
                    response_text=text,
                    usage=LLMUsage.from_response(response_payload),
                )
            except (
                TimeoutError,
                urllib.error.URLError,
                urllib.error.HTTPError,
                KeyError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                message = redact_secrets(str(exc), api_key=self.api_key)
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        body = exc.read().decode("utf-8", errors="replace")
                        message = redact_secrets(
                            f"{message}; body={body[:500]}", api_key=self.api_key
                        )
                    except Exception:
                        pass
                last_error = RuntimeError(message)
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)
        raise RuntimeError(
            f"LLM request failed after {self.max_retries} attempts: {last_error}"
        )
