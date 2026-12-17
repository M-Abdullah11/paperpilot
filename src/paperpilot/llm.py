"""A thin, swappable LLM client.

Groq, OpenRouter, Ollama and vLLM all speak the OpenAI chat-completions protocol,
so one client with a configurable base_url covers every provider. Responses are
cached on disk keyed by (model, messages, params): re-running an evaluation is
free and gives identical outputs, which matters for reproducible numbers.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_calls: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        for k in vars(self):
            setattr(self, k, getattr(self, k) + getattr(other, k))


@dataclass
class LLM:
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    max_tokens: int = 1024
    extra_body: dict | None = None
    cache_dir: str | None = None
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        from openai import OpenAI

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key or "none", max_retries=0)

    @classmethod
    def from_config(cls, cfg: dict, section: str = "llm") -> "LLM":
        llm_cfg = cfg[section]
        prov_name = llm_cfg.get("provider", cfg["llm"]["provider"])
        prov = cfg["llm"]["providers"][prov_name]
        key = os.environ.get(prov["api_key_env"], "")
        if not key and prov_name != "custom":
            raise RuntimeError(
                f"Set {prov['api_key_env']} in your environment or in a .env file (see .env.example)."
            )
        return cls(
            model=llm_cfg["model"],
            base_url=prov["base_url"],
            api_key=key,
            temperature=llm_cfg.get("temperature", cfg["llm"]["temperature"]),
            max_tokens=llm_cfg.get("max_tokens", cfg["llm"]["max_tokens"]),
            extra_body=llm_cfg.get("extra_body", cfg["llm"].get("extra_body")),
            cache_dir=cfg["paths"]["cache_dir"],
        )

    def _cache_path(self, payload: dict) -> Path | None:
        if not self.cache_dir:
            return None
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
        return Path(self.cache_dir) / f"{h}.json"

    def chat(self, messages: list[dict], json_mode: bool = False, max_attempts: int = 8) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "json": json_mode,
            "extra": self.extra_body or {},
        }
        cp = self._cache_path(payload)
        if cp and cp.exists():
            # A cache hit still counts what the call cost when it was first made, so token and
            # latency numbers stay comparable between systems that share cached calls.
            hit = json.loads(cp.read_text())
            self.usage.calls += 1
            self.usage.cached_calls += 1
            self.usage.prompt_tokens += hit.get("prompt_tokens", 0)
            self.usage.completion_tokens += hit.get("completion_tokens", 0)
            self.usage.seconds += hit.get("seconds", 0.0)
            return hit["content"]

        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        delay = 2.0
        for attempt in range(max_attempts):
            try:
                t0 = time.time()
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    **kwargs,
                )
                self.usage.seconds += time.time() - t0
                break
            except Exception as e:
                status = getattr(e, "status_code", None)
                msg = str(e)
                # Groq words this several ways ("Failed to validate JSON", "Failed to generate JSON",
                # json_validate_failed): any 400 about JSON while in JSON mode gets one plain retry.
                json_rejected = "json" in msg.lower()
                if status == 400 and json_rejected and "response_format" in kwargs:
                    # The provider rejected the model's JSON. Retry once without JSON mode;
                    # parse_json_loose can still dig a JSON object out of plain text.
                    kwargs.pop("response_format")
                    continue
                if status == 413 or "Request too large" in msg:
                    raise LLMError(
                        f"Request too large for your API tier ({msg[:200]}). Lower llm.max_tokens or "
                        "agent.context_budget_tokens / retrieval.top_k in config.yaml."
                    ) from e
                retryable = status is None or status == 429 or status >= 500
                if attempt == max_attempts - 1 or not retryable:
                    raise LLMError(f"LLM call failed (HTTP {status}): {msg[:300]}") from e
                wait = _retry_after(e) or delay  # free tiers hit per-minute limits often
                time.sleep(wait)
                delay = min(delay * 2, 60)

        content = strip_reasoning(resp.choices[0].message.content or "")
        seconds = time.time() - t0  # time of the successful call only; rate-limit waits are excluded
        pt = (resp.usage.prompt_tokens or 0) if resp.usage else 0
        ct = (resp.usage.completion_tokens or 0) if resp.usage else 0
        self.usage.calls += 1
        self.usage.prompt_tokens += pt
        self.usage.completion_tokens += ct
        if cp:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps({"content": content, "prompt_tokens": pt, "completion_tokens": ct, "seconds": seconds}))
        return content

    def chat_json(self, messages: list[dict]) -> dict:
        """Ask for JSON; if the model wraps it in prose or a code fence, dig it out."""
        raw = self.chat(messages, json_mode=True)
        return parse_json_loose(raw)

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self._client.models.list().data)


class LLMError(RuntimeError):
    """An API call that failed for a reason retrying will not fix."""


def _retry_after(e: Exception) -> float | None:
    try:
        return min(float(e.response.headers.get("retry-after")), 90.0) + 0.5
    except Exception:
        return None


def estimate_tokens(messages: list[dict]) -> int:
    """Rough count (about 4 characters per token for English); good enough for budgeting."""
    return sum(len(m.get("content") or "") for m in messages) // 4 + 8 * len(messages)


def strip_reasoning(text: str) -> str:
    """Some open models (e.g. Qwen3, DeepSeek-R1) put their reasoning in <think> tags; keep only the answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json_loose(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Model did not return JSON: {raw[:200]}")
