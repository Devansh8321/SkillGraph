"""Stage E global skill (κ*) judge — API (glm-5.1) or optional local Qwen."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from skillgraph.extract.contracts import ContractError
from skillgraph.llm import CompletionResult, LLMUsage

from .prompts_global_skill import (
    GLOBAL_SKILL_JUDGE_SCHEMA,
    GLOBAL_SKILL_JUDGE_SYSTEM,
    GLOBAL_SKILL_JUDGE_VERSION,
    build_global_skill_user,
)

# Default Stage E κ* model (OpenAI-compatible API via SkillGraph/.env).
DEFAULT_GLOBAL_SKILL_MODEL = "glm-5.1"
DEFAULT_QWEN_GLOBAL_SKILL_MODEL = "Qwen/Qwen2.5-14B-Instruct"


@dataclass
class GlobalSkillJudgeResult:
    name: str
    description: str
    reason: str
    raw: dict[str, Any] = field(default_factory=dict)
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "reason": self.reason,
            "failed": self.failed,
            "raw": self.raw,
        }


@dataclass
class GlobalSkillCallRecord:
    """One κ* LLM exchange (request as sent + response / error)."""

    item_key: str
    attempt: int
    request: dict[str, Any]
    response_text: str | None = None
    response: dict[str, Any] | None = None
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_key": self.item_key,
            "attempt": self.attempt,
            "request": self.request,
            "response_text": self.response_text,
            "response": self.response,
            "error": self.error,
            "usage": self.usage,
            "failed": self.failed,
        }


class GlobalSkillJudge(Protocol):
    model_id: str
    call_log: list[GlobalSkillCallRecord]

    def judge_bridge(
        self,
        *,
        witnesses: Sequence[dict[str, Any]],
        item_key: str = "",
    ) -> GlobalSkillJudgeResult: ...


class _LLM(Protocol):
    model: str

    def complete_json(self, *, system: str, user: str) -> CompletionResult: ...


def validate_global_skill_judge(output: dict[str, Any]) -> GlobalSkillJudgeResult:
    if not isinstance(output, dict):
        raise ContractError("global skill output must be a JSON object")
    schema = output.get("schema_version")
    if isinstance(schema, str) and schema.replace("_", "-") == GLOBAL_SKILL_JUDGE_SCHEMA:
        schema = GLOBAL_SKILL_JUDGE_SCHEMA
    if schema != GLOBAL_SKILL_JUDGE_SCHEMA:
        raise ContractError(
            f'$.schema_version must be "{GLOBAL_SKILL_JUDGE_SCHEMA}", got {schema!r}'
        )
    decision = output.get("decision")
    if decision != "emit":
        raise ContractError('$.decision must be "emit"')
    name = output.get("name")
    description = output.get("description")
    reason = output.get("reason")
    if not isinstance(name, str) or not name.strip():
        raise ContractError("$.name must be a non-empty string")
    if not isinstance(description, str) or not description.strip():
        raise ContractError("$.description must be a non-empty string")
    if not isinstance(reason, str) or not reason.strip():
        raise ContractError("$.reason must be a non-empty string")
    reason = reason.strip()
    if len(reason.split()) > 30:
        reason = " ".join(reason.split()[:30])
    extra = set(output) - {
        "schema_version",
        "decision",
        "name",
        "description",
        "reason",
    }
    if extra:
        raise ContractError(f"unexpected keys: {sorted(extra)}")
    return GlobalSkillJudgeResult(
        name=name.strip(),
        description=description.strip(),
        reason=reason,
        raw=output,
        failed=False,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1)
        text = re.sub(r"\s*```\s*$", "", text)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced[-1]
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    end = text.rfind("}")
    if end < 0:
        raise ContractError("no JSON object in model response")
    depth = 0
    start = -1
    for i in range(end, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start < 0:
        raise ContractError("no JSON object in model response")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ContractError("parsed JSON is not an object")
    return obj


def heuristic_global_skill(witnesses: Sequence[dict[str, Any]]) -> GlobalSkillJudgeResult:
    """Fallback κ* from dominant verb / local_description."""
    verbs: list[str] = []
    descs: list[str] = []
    for w in witnesses:
        skill = w.get("skill") or {}
        v = skill.get("action_verb")
        if isinstance(v, str) and v.strip():
            verbs.append(v.strip())
        d = skill.get("local_description")
        if isinstance(d, str) and d.strip():
            descs.append(d.strip())
    name = Counter(verbs).most_common(1)[0][0] if verbs else "Apply transition skill"
    if verbs:
        name = name[:1].upper() + name[1:]
    description = descs[0] if descs else f"Transition skill shared by {len(witnesses)} local edge(s)."
    if len(description) > 240:
        description = description[:239] + "…"
    return GlobalSkillJudgeResult(
        name=name[:80],
        description=description,
        reason="heuristic fallback",
        raw={},
        failed=True,
    )


def _request_payload(*, system: str, user: str, model: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }


def summarize_call_log(records: Sequence[GlobalSkillCallRecord]) -> dict[str, Any]:
    prompt = 0
    completion = 0
    total = 0
    for r in records:
        u = r.usage or {}
        prompt += int(u.get("prompt_tokens") or 0)
        completion += int(u.get("completion_tokens") or 0)
        total += int(u.get("total_tokens") or 0)
    if total == 0:
        total = prompt + completion
    return {
        "llm_calls": len(records),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "n_failed": sum(1 for r in records if r.failed),
    }


@dataclass
class FakeGlobalSkillJudge:
    model_id: str = "fake-global-skill-judge"
    call_log: list[GlobalSkillCallRecord] = field(default_factory=list)

    def judge_bridge(
        self,
        *,
        witnesses: Sequence[dict[str, Any]],
        item_key: str = "",
    ) -> GlobalSkillJudgeResult:
        user = build_global_skill_user(witnesses=witnesses)
        request = _request_payload(
            system=GLOBAL_SKILL_JUDGE_SYSTEM, user=user, model=self.model_id
        )
        base = heuristic_global_skill(witnesses)
        result = GlobalSkillJudgeResult(
            name=f"Fake: {base.name}",
            description=base.description,
            reason="fake judge",
            raw={"fake": True},
            failed=False,
        )
        self.call_log.append(
            GlobalSkillCallRecord(
                item_key=item_key or "bridge",
                attempt=1,
                request=request,
                response_text=json.dumps(result.to_dict(), ensure_ascii=False),
                response=result.to_dict(),
                usage={},
                failed=False,
            )
        )
        return result


@dataclass
class ApiGlobalSkillJudge:
    """κ* via OpenAI-compatible API (default glm-5.1 from SkillGraph/.env)."""

    llm: _LLM
    call_log: list[GlobalSkillCallRecord] = field(default_factory=list)
    max_attempts: int = 2

    @property
    def model_id(self) -> str:
        return self.llm.model

    def judge_bridge(
        self,
        *,
        witnesses: Sequence[dict[str, Any]],
        item_key: str = "",
    ) -> GlobalSkillJudgeResult:
        user = build_global_skill_user(witnesses=witnesses)
        key = item_key or "bridge"
        last_err: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            request = _request_payload(
                system=GLOBAL_SKILL_JUDGE_SYSTEM, user=user, model=self.model_id
            )
            try:
                completion = self.llm.complete_json(
                    system=GLOBAL_SKILL_JUDGE_SYSTEM, user=user
                )
                # Prefer the client's actual request payload when present.
                req = completion.request if isinstance(completion.request, dict) else request
                try:
                    result = validate_global_skill_judge(completion.output)
                except ContractError:
                    # complete_json already parsed JSON; may need raw text re-parse
                    obj = _extract_json_object(completion.response_text)
                    result = validate_global_skill_judge(obj)
                usage = (
                    completion.usage.to_dict()
                    if isinstance(completion.usage, LLMUsage)
                    else {}
                )
                self.call_log.append(
                    GlobalSkillCallRecord(
                        item_key=key,
                        attempt=attempt,
                        request=req,
                        response_text=completion.response_text,
                        response=result.raw or completion.output,
                        usage=usage,
                        failed=False,
                    )
                )
                return result
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                self.call_log.append(
                    GlobalSkillCallRecord(
                        item_key=key,
                        attempt=attempt,
                        request=request,
                        error=last_err,
                        failed=True,
                    )
                )
        fallback = heuristic_global_skill(witnesses)
        fallback.reason = f"judge failed: {last_err or 'unknown'}"
        fallback.raw = {"error": last_err}
        return fallback


@dataclass
class QwenGlobalSkillJudge:
    model_id: str = DEFAULT_QWEN_GLOBAL_SKILL_MODEL
    device: str | None = None
    max_new_tokens: int = 256
    temperature: float = 0.0
    call_log: list[GlobalSkillCallRecord] = field(default_factory=list)
    _model: object | None = None
    _tokenizer: object | None = None
    _torch_device: object | None = None

    def _load(self) -> tuple[object, object, object]:
        if self._model is not None and self._tokenizer is not None:
            assert self._torch_device is not None
            return self._model, self._tokenizer, self._torch_device
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Global skill judge requires transformers + torch. "
                "On lux: pip/uv install -e '.[merge-judge]'."
            ) from exc

        device_name = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_device = torch.device(device_name)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        model = model.to(torch_device)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._torch_device = torch_device
        return model, tokenizer, torch_device

    def _generate(self, system: str, user: str) -> str:
        import torch

        model, tokenizer, torch_device = self._load()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(torch_device) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    def judge_bridge(
        self,
        *,
        witnesses: Sequence[dict[str, Any]],
        item_key: str = "",
    ) -> GlobalSkillJudgeResult:
        user = build_global_skill_user(witnesses=witnesses)
        key = item_key or "bridge"
        last_err: str | None = None
        for attempt in range(1, 3):
            request = _request_payload(
                system=GLOBAL_SKILL_JUDGE_SYSTEM, user=user, model=self.model_id
            )
            try:
                text = self._generate(GLOBAL_SKILL_JUDGE_SYSTEM, user)
                obj = _extract_json_object(text)
                result = validate_global_skill_judge(obj)
                self.call_log.append(
                    GlobalSkillCallRecord(
                        item_key=key,
                        attempt=attempt,
                        request=request,
                        response_text=text,
                        response=result.raw,
                        failed=False,
                    )
                )
                return result
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                self.call_log.append(
                    GlobalSkillCallRecord(
                        item_key=key,
                        attempt=attempt,
                        request=request,
                        error=last_err,
                        failed=True,
                    )
                )
        fallback = heuristic_global_skill(witnesses)
        fallback.reason = f"judge failed: {last_err or 'unknown'}"
        fallback.raw = {"error": last_err}
        return fallback


__all__ = [
    "DEFAULT_GLOBAL_SKILL_MODEL",
    "DEFAULT_QWEN_GLOBAL_SKILL_MODEL",
    "GLOBAL_SKILL_JUDGE_VERSION",
    "ApiGlobalSkillJudge",
    "FakeGlobalSkillJudge",
    "GlobalSkillCallRecord",
    "GlobalSkillJudge",
    "GlobalSkillJudgeResult",
    "QwenGlobalSkillJudge",
    "heuristic_global_skill",
    "summarize_call_log",
    "validate_global_skill_judge",
]
