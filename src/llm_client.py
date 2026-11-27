"""OpenAI-compatible LLM client with pacing, retries, and local failover."""

import json
import math
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    Timeout,
)
from pydantic import BaseModel, ValidationError


ModelT = TypeVar("ModelT", bound=BaseModel)
ROLE_ENV_VARS = {
    "generator": "MODEL_GENERATOR",
    "agent": "MODEL_AGENT",
    "judge": "MODEL_JUDGE",
    "critic": "MODEL_CRITIC",
}
GEMINI_ROLE_ENV_VARS = {
    role: f"GEMINI_MODEL_{role.upper()}" for role in ROLE_ENV_VARS
}
GROQ_DEFAULT_MODELS = {
    "generator": "openai/gpt-oss-20b",
    "agent": "openai/gpt-oss-20b",
    "judge": "qwen/qwen3.8-27b",
    "critic": "openai/gpt-oss-120b",
}
OLLAMA_ROLE_ENV_VARS = {
    role: f"OLLAMA_MODEL_{role.upper()}" for role in ROLE_ENV_VARS
}
TRANSPORT_RETRIES = 2


class ResilientLLMClient:
    """Route requests by role and fail over to a local OpenAI-compatible API."""

    def __init__(self, provider: str | None = None) -> None:
        load_dotenv()
        requested_provider = (
            provider if provider is not None else os.getenv("LLM_PROVIDER", "auto")
        )
        requested_provider = requested_provider.strip().casefold()
        if requested_provider not in {"auto", "gemini", "groq", "ollama"}:
            raise ValueError("provider must be 'auto', 'gemini', 'groq', or 'ollama'")

        groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if requested_provider == "groq" and not groq_api_key:
            raise ValueError("provider='groq' requires GROQ_API_KEY")
        if requested_provider == "gemini" and not gemini_api_key:
            raise ValueError("provider='gemini' requires GEMINI_API_KEY")
        if requested_provider == "auto":
            self.provider = (
                "gemini"
                if gemini_api_key
                else "groq"
                if groq_api_key
                else "ollama"
            )
        else:
            self.provider = requested_provider

        self.fallback_base_url = os.getenv(
            "FALLBACK_BASE_URL", "http://localhost:11434/v1"
        )
        self.fallback_model = os.getenv("FALLBACK_MODEL", "qwen3:4b-instruct")
        self.fallback_provider = "ollama"
        self.fallback_models: dict[str, str] = {}
        if self.provider == "gemini":
            self.primary_base_url = os.getenv(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            general_model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
            self.models = {}
            for role, env_name in GEMINI_ROLE_ENV_VARS.items():
                default_model = (
                    "gemini-3.1-flash-lite"
                    if role in {"judge", "critic"}
                    else general_model
                )
                configured_model = os.getenv(env_name) or (
                    os.getenv("GEMINI_MODEL") if role in {"generator", "agent"} else None
                ) or default_model
                self.models[role] = self._strip_gemini_models_prefix(
                    configured_model
                )
            if groq_api_key:
                self.fallback_provider = "groq"
                self.fallback_base_url = os.getenv(
                    "PRIMARY_BASE_URL", "https://api.groq.com/openai/v1"
                )
                self.fallback_models = {
                    role: os.getenv(env_name, GROQ_DEFAULT_MODELS[role])
                    for role, env_name in ROLE_ENV_VARS.items()
                }
            self.primary_api_key = gemini_api_key
        elif self.provider == "groq":
            self.primary_base_url = os.getenv(
                "PRIMARY_BASE_URL", "https://api.groq.com/openai/v1"
            )
            self.models = {
                role: os.getenv(env_name, default)
                for role, env_name, default in (
                    (role, ROLE_ENV_VARS[role], model)
                    for role, model in GROQ_DEFAULT_MODELS.items()
                )
            }
            self.primary_api_key = groq_api_key
        else:
            self.primary_base_url = self.fallback_base_url
            self.models = {
                role: os.getenv(env_name) or self.fallback_model
                for role, env_name in OLLAMA_ROLE_ENV_VARS.items()
            }
            self.primary_api_key = "ollama"

        default_delay = {
            "gemini": "4.2",
            "groq": "2.2",
            "ollama": "0.0",
        }[self.provider]
        self.min_delay_seconds = max(
            0.0,
            float(os.getenv("MIN_DELAY_SECONDS", default_delay)),
        )
        self.max_retries = max(0, int(os.getenv("MAX_RETRIES", "5")))
        self.request_timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "90.0"))
        self.max_retry_sleep_seconds = float(
            os.getenv("MAX_RETRY_SLEEP_SECONDS", "25.0")
        )
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be a finite positive number")
        if (
            not math.isfinite(self.max_retry_sleep_seconds)
            or self.max_retry_sleep_seconds < 0
        ):
            raise ValueError("MAX_RETRY_SLEEP_SECONDS must be finite and non-negative")
        self.primary_client = OpenAI(
            api_key=self.primary_api_key,
            base_url=self.primary_base_url,
            timeout=self.request_timeout,
            max_retries=0,
        )
        self.fallback_client = OpenAI(
            api_key=(
                groq_api_key if self.fallback_provider == "groq" else "ollama"
            ),
            base_url=self.fallback_base_url,
            timeout=self.request_timeout,
            max_retries=0,
        )
        self.call_count = 0
        self.fallback_call_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.token_count = 0
        self._last_request_at = 0.0
        self._pace_lock = threading.Lock()

    @staticmethod
    def _strip_gemini_models_prefix(model: str) -> str:
        return model.removeprefix("models/")

    def _fallback_model_for_role(self, role: str) -> str:
        return self.fallback_models.get(role, self.fallback_model)

    @property
    def counters(self) -> dict[str, int]:
        return {
            "calls": self.call_count,
            "fallback_calls": self.fallback_call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens": self.token_count,
        }

    @property
    def total_tokens(self) -> int:
        return self.token_count

    def _pace(self) -> None:
        with self._pace_lock:
            elapsed = time.monotonic() - self._last_request_at
            wait_seconds = self.min_delay_seconds - elapsed
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            self._last_request_at = time.monotonic()

    @staticmethod
    def _daily_limit_hit(error: Exception) -> bool:
        message = str(error).lower()
        indicators = (
            "tokens per day",
            "requests per day",
            "daily limit",
            "daily token",
            "daily request",
            "tpd",
            "rpd",
        )
        return any(indicator in message for indicator in indicators)

    @staticmethod
    def _parse_delay(value: str | None, allow_http_date: bool = False) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            pass

        if allow_http_date:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_at - datetime.now(timezone.utc)).total_seconds(),
                )
            except (TypeError, ValueError, OverflowError):
                pass

        duration_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h|d)", re.I)
        matches = list(duration_pattern.finditer(value))
        if not matches or duration_pattern.sub("", value).strip():
            return None
        units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
        return max(
            0.0,
            sum(float(match.group(1)) * units[match.group(2).lower()] for match in matches),
        )

    @staticmethod
    def _json_generation_failed(error: APIStatusError) -> bool:
        if error.status_code != 400:
            return False
        message = f"{error} {error.body}".casefold()
        return any(
            failure in message
            for failure in ("failed to generate json", "failed to validate json")
        )

    @staticmethod
    def _retry_after_seconds(error: APIStatusError) -> float | None:
        headers = error.response.headers
        for header, allow_http_date in (
            ("retry-after", True),
            ("x-ratelimit-reset-tokens", False),
            ("x-ratelimit-reset-requests", False),
        ):
            delay = ResilientLLMClient._parse_delay(
                headers.get(header),
                allow_http_date=allow_http_date,
            )
            if delay is not None:
                return delay
        return None

    def _should_failover(self, error: Exception) -> bool:
        if self.provider == "ollama":
            return False
        if isinstance(error, (APITimeoutError, APIConnectionError)):
            return True
        if not isinstance(error, APIStatusError):
            return False
        if error.status_code in {500, 502, 503, 504}:
            return True
        if error.status_code != 429:
            return False
        retry_after = self._parse_delay(
            error.response.headers.get("retry-after"),
            allow_http_date=True,
        )
        return self._daily_limit_hit(error) or (
            retry_after is not None
            and retry_after > self.max_retry_sleep_seconds
        )

    def _fallback_client_for_failover(self) -> OpenAI:
        return self.fallback_client.with_options(
            timeout=Timeout(self.request_timeout, connect=5.0),
            max_retries=0,
        )

    @staticmethod
    def _log_status(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    def _use_reasoning_effort(self, model: str, fallback: bool) -> bool:
        model_name = model.casefold()
        return (
            not fallback
            and (
                self.provider == "gemini"
                or (
                    "groq" in self.primary_base_url.casefold()
                    and ("gpt-oss-" in model_name or "qwen3" in model_name)
                )
            )
        )

    @staticmethod
    def _reasoning_effort_rejected(error: APIStatusError) -> bool:
        if error.status_code != 400:
            return False
        message = f"{error} {error.body}".casefold()
        return "reasoning_effort" in message and any(
            marker in message
            for marker in (
                "unsupported",
                "not supported",
                "does not support",
                "not allowed",
                "unrecognized",
                "unknown",
                "invalid",
            )
        )

    def _log_failover(self, error: Exception) -> None:
        if isinstance(error, (APITimeoutError, APIConnectionError)):
            reason = type(error).__name__
        elif isinstance(error, APIStatusError) and error.status_code in {
            500,
            502,
            503,
            504,
        }:
            reason = f"HTTP {error.status_code} transient failure"
        elif isinstance(error, APIStatusError) and self._daily_limit_hit(error):
            reason = "daily quota"
        else:
            reason = "Retry-After exceeds the sleep cap"
        self._log_status(f"[llm] {reason}; failing over to the fallback provider")

    def _completion(
        self,
        client: OpenAI,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        fallback: bool,
        response_format: dict[str, str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "response_format": response_format,
        }
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens
        if self._use_reasoning_effort(model, fallback):
            request_kwargs["reasoning_effort"] = "low"

        attempt = 0
        transport_attempt = 0
        while True:
            self._pace()
            self.call_count += 1
            if fallback:
                self.fallback_call_count += 1
            try:
                response = client.chat.completions.create(**request_kwargs)
                usage = response.usage
                if usage:
                    self.prompt_tokens += usage.prompt_tokens or 0
                    self.completion_tokens += usage.completion_tokens or 0
                    self.token_count += usage.total_tokens or 0
                return response
            except (APITimeoutError, APIConnectionError) as error:
                if fallback or transport_attempt >= TRANSPORT_RETRIES:
                    raise
                delay = min(
                    float(2**transport_attempt),
                    self.max_retry_sleep_seconds,
                )
                self._log_status(
                    f"[llm] {type(error).__name__} retry "
                    f"{transport_attempt + 1}/{TRANSPORT_RETRIES} "
                    f"in {delay:g}s"
                )
                time.sleep(delay)
                transport_attempt += 1
            except (APIStatusError, APITimeoutError, APIConnectionError) as error:
                if (
                    "reasoning_effort" in request_kwargs
                    and self._reasoning_effort_rejected(error)
                ):
                    request_kwargs.pop("reasoning_effort")
                    self._log_status(
                        "[llm] provider rejected reasoning_effort; retrying without it"
                    )
                    continue
                if error.status_code in {500, 502, 503, 504}:
                    if attempt >= self.max_retries:
                        raise
                    delay = min(
                        float(2 ** min(attempt, 3)),
                        self.max_retry_sleep_seconds,
                    )
                    self._log_status(
                        f"[llm] HTTP {error.status_code} retry "
                        f"{attempt + 1}/{self.max_retries} in {delay:g}s"
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                if error.status_code != 429 or attempt >= self.max_retries:
                    raise
                if self._daily_limit_hit(error) or (
                    self._parse_delay(
                        error.response.headers.get("retry-after"),
                        allow_http_date=True,
                    )
                    is not None
                    and self._parse_delay(
                        error.response.headers.get("retry-after"),
                        allow_http_date=True,
                    )
                    > self.max_retry_sleep_seconds
                ):
                    raise
                retry_after = self._retry_after_seconds(error)
                requested_delay = (
                    retry_after if retry_after is not None else float(2**attempt)
                )
                delay = min(requested_delay, self.max_retry_sleep_seconds)
                self._log_status(
                    f"[llm] 429 retry {attempt + 1}/{self.max_retries} in {delay:g}s"
                )
                time.sleep(delay)
                attempt += 1

    def chat(
        self,
        messages: list[dict[str, Any]],
        role: str = "agent",
        temperature: float = 0.2,
    ) -> str:
        if role not in ROLE_ENV_VARS:
            raise ValueError(f"Unsupported model role: {role}")

        try:
            response = self._completion(
                self.primary_client,
                self.models[role],
                messages,
                temperature,
                fallback=self.provider == "ollama",
            )
        except (APIStatusError, APITimeoutError, APIConnectionError) as error:
            if not self._should_failover(error):
                raise
            self._log_failover(error)
            response = self._completion(
                self._fallback_client_for_failover(),
                self._fallback_model_for_role(role),
                messages,
                temperature,
                fallback=True,
            )

        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM response did not contain message content")
        return content

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        role: str = "agent",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Any:
        if role not in ROLE_ENV_VARS:
            raise ValueError(f"Unsupported model role: {role}")

        try:
            response = self._completion(
                self.primary_client,
                self.models[role],
                messages,
                temperature,
                fallback=self.provider == "ollama",
                tools=tools,
                max_tokens=max_tokens,
            )
        except (APIStatusError, APITimeoutError, APIConnectionError) as error:
            if not self._should_failover(error):
                raise
            self._log_failover(error)
            response = self._completion(
                self._fallback_client_for_failover(),
                self._fallback_model_for_role(role),
                messages,
                temperature,
                fallback=True,
                tools=tools,
                max_tokens=max_tokens,
            )
        return response.choices[0].message

    def chat_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[ModelT],
        role: str = "agent",
        temperature: float = 0.2,
    ) -> ModelT:
        schema_instruction = (
            "Return a JSON object matching this JSON Schema exactly: "
            f"{schema.model_json_schema()}"
        )
        request_messages = [
            {"role": "system", "content": schema_instruction},
            *messages,
        ]
        response = self._structured_response(request_messages, role, temperature)
        schema_json = json.dumps(
            schema.model_json_schema(),
            ensure_ascii=False,
            indent=2,
        )
        repair_attempts = 0
        while True:
            response_json = self._strip_json_fence(response)
            try:
                return schema.model_validate_json(response_json)
            except ValidationError as validation_error:
                if repair_attempts >= 2:
                    raise
                repair_messages = [
                    *request_messages,
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": (
                            "Repair the preceding response. Return only valid JSON "
                            "matching the exact target schema below. Remove all "
                            "forbidden extra keys and use only the exact property "
                            "names defined by the schema. Do not invent aliases or "
                            "additional fields.\n\n"
                            f"Target JSON schema:\n{schema_json}\n\n"
                            "Exact Pydantic validation error details:\n"
                            f"{validation_error}"
                        ),
                    },
                ]
                response = self._structured_response(
                    repair_messages,
                    role,
                    temperature,
                )
                repair_attempts += 1

    @staticmethod
    def _strip_json_fence(content: str) -> str:
        stripped = content.strip()
        if not stripped.startswith("```") or not stripped.endswith("```"):
            return content
        first_newline = stripped.find("\n")
        if first_newline < 0:
            return content
        fence_label = stripped[3:first_newline].strip().casefold()
        if fence_label not in {"", "json"}:
            return content
        return stripped[first_newline + 1 : -3].strip()

    def _structured_response(
        self,
        messages: list[dict[str, Any]],
        role: str,
        temperature: float,
        max_tokens: int = 4096,
    ) -> str:
        if role not in ROLE_ENV_VARS:
            raise ValueError(f"Unsupported model role: {role}")
        try:
            response = self._completion(
                self.primary_client,
                self.models[role],
                messages,
                temperature,
                fallback=self.provider == "ollama",
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
        except (APIStatusError, APITimeoutError, APIConnectionError) as error:
            if self._should_failover(error):
                self._log_failover(error)
                response = self._completion(
                    self._fallback_client_for_failover(),
                    self._fallback_model_for_role(role),
                    messages,
                    temperature,
                    fallback=True,
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens,
                )
            elif self._json_generation_failed(error):
                self._log_status(
                    "[llm] provider rejected JSON mode; retrying without JSON mode"
                )
                try:
                    response = self._completion(
                        self.primary_client,
                        self.models[role],
                        messages,
                        temperature,
                        fallback=self.provider == "ollama",
                        max_tokens=max_tokens,
                    )
                except (
                    APIStatusError,
                    APITimeoutError,
                    APIConnectionError,
                ) as retry_error:
                    if not self._should_failover(retry_error):
                        raise
                    self._log_failover(retry_error)
                    response = self._completion(
                        self._fallback_client_for_failover(),
                        self._fallback_model_for_role(role),
                        messages,
                        temperature,
                        fallback=True,
                        max_tokens=max_tokens,
                    )
            else:
                raise
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM response did not contain JSON content")
        return content
