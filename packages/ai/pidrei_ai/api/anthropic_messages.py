"""Port of pi's anthropic-messages adapter (packages/ai/src/api/anthropic-messages.ts).

The canonical adapter shape: hand-built request params, hand-parsed SSE (pi
never streams through the SDK), incremental usage/cost accounting, and the
Claude Code "stealth mode" tool-name mapping for OAuth tokens.

Transport: pi constructs an @anthropic-ai/sdk client purely as an HTTP
carrier; pidrei uses punkreq through the seam instead. Tests inject a fake
client via `AnthropicOptions.client` exactly like pi's suites do.
"""

import hashlib
import json
import re
import threading
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, fields, replace
from typing import Any, Literal, Protocol

from pidrei_ai.api.constrained_sampling import (
    get_json_schema_tool_parameters,
    prefers_json_schema_strict_sampling,
    resolve_json_schema_strict_sampling,
)
from pidrei_ai.api.github_copilot_headers import build_copilot_dynamic_headers, has_copilot_vision_input
from pidrei_ai.api.simple_options import adjust_max_tokens_for_thinking, build_base_options, clamp_max_tokens_to_context
from pidrei_ai.api.strict_tool_rejections import (
    StrictToolRejectionReason,
    have_strict_tools_been_rejected,
    mark_strict_tools_rejected,
    strict_tool_rejection_reason,
)
from pidrei_ai.api.transform_messages import split_error_tool_result_images, transform_messages
from pidrei_ai.auth.anthropic_federation import (
    OAUTH_API_BETA_HEADER,
    AnthropicFederationConfig,
    federation_token_cache,
)
from pidrei_ai.builders import (
    AssistantMessageBuilder,
    TextContentBuilder,
    ThinkingContentBuilder,
    ToolCallBuilder,
    UsageBuilder,
)
from pidrei_ai.env_api_keys import (
    ANTHROPIC_FEDERATION_RULE_ID_ENV,
    ANTHROPIC_IDENTITY_TOKEN_FILE_ENV,
    ANTHROPIC_ORGANIZATION_ID_ENV,
    ANTHROPIC_SERVICE_ACCOUNT_ID_ENV,
    ANTHROPIC_WORKSPACE_ID_ENV,
)
from pidrei_ai.registry import calculate_cost
from pidrei_ai.types import (
    AnthropicMessagesCompat,
    AssistantMessage,
    AssistantMessageDiagnostic,
    CacheRetention,
    ClientIdentity,
    DiagnosticErrorInfo,
    DoneEvent,
    ErrorEvent,
    ImageContent,
    Message,
    Model,
    ModelCost,
    ProviderEnv,
    ProviderHeaders,
    ProviderResponse,
    ProviderStreams,
    SimpleStreamOptions,
    StartEvent,
    StopReason,
    StreamOptions,
    TextDeltaEvent,
    TextEndEvent,
    TextStartEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingLevel,
    ThinkingStartEvent,
    Tool,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultMessage,
    TranscriptContext,
)
from pidrei_ai.utils.callbacks import maybe_call
from pidrei_ai.utils.diagnostics import append_assistant_message_diagnostic, append_network_error_diagnostic
from pidrei_ai.utils.error_body import provider_error_text
from pidrei_ai.utils.event_stream import AssistantMessageEventStream
from pidrei_ai.utils.identity import set_default_identity_headers
from pidrei_ai.utils.json_parse import parse_json_with_repair
from pidrei_ai.utils.openrouter_cost import apply_openrouter_reported_cost, is_openrouter_model
from pidrei_ai.utils.provider_env import get_provider_env_value
from pidrei_ai.utils.provider_retry import retry_provider_request
from pidrei_ai.utils.sanitize_unicode import sanitize_surrogates
from pidrei_ai.utils.session_resources import register_session_resource_cleanup
from pidrei_ai.utils.sse import iterate_sse_messages
from pidrei_ai.utils.streaming_json import ToolCallArgumentsStream
from pidrei_ai.utils.text import get_system_message_text, render_system_message_update
from pidrei_ai.utils.transcript import (
    get_current_tools,
    get_initial_system_message,
    resolve_transcript,
)
from pidrei_http import http
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken


ANTHROPIC_VERSION = "2023-06-01"

# Stealth mode: mimic Claude Code's tool naming exactly.
CLAUDE_CODE_VERSION = "2.1.322"

# Claude Code 2.x tool names (canonical casing).
# Source: https://cchistory.mariozechner.at/data/prompts-2.1.11.md
_CLAUDE_CODE_TOOLS = [
    "Read",
    "Write",
    "Edit",
    "Bash",
    "Grep",
    "Glob",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "KillShell",
    "NotebookEdit",
    "Skill",
    "Task",
    "TaskOutput",
    "TodoWrite",
    "WebFetch",
    "WebSearch",
]
_CC_TOOL_LOOKUP = {name.lower(): name for name in _CLAUDE_CODE_TOOLS}

FINE_GRAINED_TOOL_STREAMING_BETA = "fine-grained-tool-streaming-2025-05-14"
INTERLEAVED_THINKING_BETA = "interleaved-thinking-2025-05-14"
SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
MID_CONVERSATION_OUTPUT_CONFIG_BETA = "mid-conversation-output-config-2026-07-01"
THINKING_BINDING_CONTROLS_BETA = "thinking-binding-controls-2026-08-01"
INLINE_TOOLS_BETA = "inline-tools-2026-09-15"
MESSAGE_THREADS_BETA = "message-threads-2026-08-12"


# Stable deferred tool declared whenever native tool changes are in use. Anthropic adds
# hidden prompt scaffolding for mid-conversation tool changes; declaring this placeholder
# from the first request keeps that scaffolding in the cached prefix, so the first tool
# change does not invalidate the cache (measured: full miss without it). It is never
# activated and the model cannot see it.
# Built per request: params reach the user `on_payload` hook, so no nested dict of it may
# be shared between concurrent requests.
def _deferred_tool_placeholder() -> dict[str, Any]:
    return {
        "name": "__pi_deferred_placeholder__",
        "description": "Reserved placeholder. Never available. Never call this.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
        "defer_loading": True,
    }


def _should_use_server_side_fallback_beta(model: Model) -> bool:
    compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    return bool(compat and compat.allowed_fallback_models)


_ANTHROPIC_MESSAGE_EVENTS = frozenset(
    (
        "message_start",
        "message_delta",
        "message_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
    )
)

type AnthropicEffort = Literal["low", "medium", "high", "xhigh", "max"]
type AnthropicThinkingDisplay = Literal["summarized", "omitted"]


def _to_claude_code_name(name: str) -> str:
    return _CC_TOOL_LOOKUP.get(name.lower(), name)


def _from_claude_code_name(name: str, tools: list[Tool] | None) -> str:
    if tools:
        lower_name = name.lower()
        for tool in tools:
            if tool.name.lower() == lower_name:
                return tool.name
    return name


def _resolve_cache_retention(cache_retention: CacheRetention | None, env: ProviderEnv | None) -> CacheRetention:
    """Defaults to "short". pi reads `PI_CACHE_RETENTION` "for backward
    compatibility" with its own older releases; there is no pidrei release to be
    compatible with, so the knob keeps its role under the renamed env var.
    """
    if cache_retention:
        return cache_retention
    if get_provider_env_value("PIDREI_CACHE_RETENTION", env) == "long":
        return "long"
    return "short"


def _get_cache_control(
    model: Model,
    cache_retention: CacheRetention | None,
    env: ProviderEnv | None,
) -> dict[str, str] | None:
    retention = _resolve_cache_retention(cache_retention, env)
    if retention == "none":
        return None
    cache_control: dict[str, str] = {"type": "ephemeral"}
    if retention == "long" and _get_compat(model).supports_long_cache_retention:
        cache_control["ttl"] = "1h"
    return cache_control


@dataclass(slots=True)
class _ResolvedCompat:
    supports_eager_tool_input_streaming: bool
    supports_long_cache_retention: bool
    send_session_affinity_headers: bool
    session_affinity_format: str | None
    supports_cache_control_on_tools: bool
    supports_temperature: bool
    allow_empty_signature: bool
    supports_strict_tools: bool
    supports_mid_convo_system_messages: bool
    supports_mid_convo_tool_changes: bool
    supports_message_threads: bool


def _get_compat(model: Model) -> _ResolvedCompat:
    compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    is_openrouter = model.provider == "openrouter" or "openrouter.ai" in model.base_url

    def resolved(value: Any, default: Any) -> Any:
        return value if value is not None else default

    return _ResolvedCompat(
        supports_eager_tool_input_streaming=resolved(
            compat.supports_eager_tool_input_streaming if compat else None, True
        ),
        supports_long_cache_retention=resolved(compat.supports_long_cache_retention if compat else None, True),
        send_session_affinity_headers=resolved(compat.send_session_affinity_headers if compat else None, is_openrouter),
        session_affinity_format=resolved(
            compat.session_affinity_format if compat else None, "openrouter" if is_openrouter else None
        ),
        supports_cache_control_on_tools=resolved(compat.supports_cache_control_on_tools if compat else None, True),
        supports_temperature=resolved(compat.supports_temperature if compat else None, True),
        allow_empty_signature=resolved(compat.allow_empty_signature if compat else None, False),
        supports_strict_tools=resolved(compat.supports_strict_tools if compat else None, False),
        supports_mid_convo_system_messages=resolved(
            compat.supports_mid_convo_system_messages if compat else None, False
        ),
        supports_mid_convo_tool_changes=resolved(compat.supports_mid_convo_tool_changes if compat else None, False),
        # Gateways that drop unknown request fields would silently turn a `continue` into a request
        # without the earlier conversation, so the default is limited to Anthropic's own endpoint.
        # Widen or remove this restriction once proxies generally forward the `thread` field.
        supports_message_threads=resolved(
            compat.supports_message_threads if compat else None, "api.anthropic.com" in model.base_url
        ),
    )


# Message threads: the server keeps the conversation of a thread, so a request can continue
# from the previous reply and send only the new messages. pidrei still builds the full request;
# `_prepare_thread_request()` compares it with the previous request of the session and sends
# only the new part when nothing earlier changed.
#
# The per-session state is process-wide and every worker running a `stream()` reads and writes
# it, so it sits behind a thread lock that is never held across an await (pi relies on its single
# thread to read, compare and delete an entry in one step).


@dataclass(frozen=True, slots=True)
class _ThreadEntry:
    # Number of messages in the last full request as sent plus the converted reply.
    prefix_count: int
    # `_hash_thread_prefix()` of the request's settings and those messages.
    prefix_hash: str
    # Id of the reply to continue from.
    reply_id: str


# Per session: where the next request can continue, or "off" after the endpoint rejected threads.
_thread_state: dict[str, _ThreadEntry | Literal["off"]] = {}
_thread_state_guard = threading.Lock()
MAX_THREAD_STATE_ENTRIES = 10_000

# Rejections of a `continue` that a new thread fixes: expired, raced, or a fixed setting changed.
_NEW_THREAD_ERRORS = frozenset(
    (
        "thread_not_found",
        "thread_already_continued",
        "thread_continue_in_flight",
        "thread_fingerprint_mismatch",
    )
)


def _set_thread_state(session_id: str, value: _ThreadEntry | Literal["off"]) -> None:
    """Sets a session's thread state, keeping at most `MAX_THREAD_STATE_ENTRIES` sessions.

    State is normally freed by `cleanup_session_resources(session_id)` when a session ends, as
    the coding agent's session dispose does. The cap bounds memory for library users that never
    call it, for example a server passing a new `session_id` per conversation. Dropping the least
    recently updated session is cheap: its thread has most likely expired on the server already
    (after a few minutes idle), and otherwise its next request just starts a new thread.
    """
    with _thread_state_guard:
        # Re-insert so dict order stays oldest-first for the cap.
        _thread_state.pop(session_id, None)
        _thread_state[session_id] = value
        if len(_thread_state) > MAX_THREAD_STATE_ENTRIES:
            del _thread_state[next(iter(_thread_state))]


def _cleanup_thread_state(session_id: str | None) -> None:
    with _thread_state_guard:
        # pi's `if (sessionId)`: an empty id clears every session, as no id does.
        if session_id:
            _thread_state.pop(session_id, None)
        else:
            _thread_state.clear()


register_session_resource_cleanup(_cleanup_thread_state)


def reset_thread_state() -> bool:
    """Drop every session's thread state (tests); returns whether any was set."""
    with _thread_state_guard:
        had_state = bool(_thread_state)
        _thread_state.clear()
    return had_state


def _normalize_thread_prefix_value(value: Any) -> Any:
    """pi's `JSON.stringify` replacer for the hashed conversation, as a copy."""
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            # Cache markers don't change what a message means, but they move: pidrei puts one on the
            # newest message, so the message that had it in the last request has none in this one.
            # Extensions may add markers anywhere too.
            if key == "cache_control":
                continue
            # To attach that marker, the newest user message's string content is sent as one text
            # block; the next request sends the same message as a string: "hi" vs
            # [{"type": "text", "text": "hi"}].
            if key == "content" and isinstance(item, str):
                normalized[key] = [{"type": "text", "text": item}]
            else:
                normalized[key] = _normalize_thread_prefix_value(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_thread_prefix_value(item) for item in value]
    return value


def _hash_thread_prefix(model: Model, params: dict[str, Any], messages: list[Any]) -> str:
    """Hash of everything a `continue` builds on: the settings that must stay the same within a
    thread and the messages the server already holds.

    - Settings, as sent: the endpoint (a thread exists on one endpoint only), and the fixed
      request fields. A `continue` omits `system` and `tools` and the server keeps the thread's
      own, so only this check can notice a change to them, including their cache markers. The
      server rejects changes to the other fields with `thread_fingerprint_mismatch`; checking them
      here saves that rejected request. A fixed field missing here costs only that rejection,
      which also starts a new thread.
    - Messages, normalized so messages that mean the same to the API hash the same.

    The hash never leaves the process, so it is a stdlib digest rather than pi's `shortHash`.
    """
    settings = json.dumps(
        [
            model.provider,
            model.base_url,
            params.get("model"),
            params.get("system"),
            params.get("tools"),
            params.get("thinking"),
            params.get("output_config"),
            params.get("tool_choice"),
            params.get("betas"),
            params.get("fallbacks"),
        ]
    )
    conversation = json.dumps(_normalize_thread_prefix_value(messages))
    return hashlib.sha256((settings + conversation).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class _PreparedThreadRequest:
    session_id: str
    body: dict[str, Any]


def _create_thread_request(session_id: str, params: dict[str, Any]) -> _PreparedThreadRequest:
    return _PreparedThreadRequest(session_id=session_id, body={**params, "thread": {"type": "create"}})


def _prepare_thread_request(model: Model, session_id: str, params: dict[str, Any]) -> _PreparedThreadRequest | None:
    with _thread_state_guard:
        state = _thread_state.get(session_id)
    if state == "off":
        return None
    messages = params["messages"]
    # The prefix is hashed outside the lock (it serializes the conversation), so the entry is
    # claimed afterwards, only if it is still the one compared.
    if (
        isinstance(state, _ThreadEntry)
        and len(messages) > state.prefix_count
        and _hash_thread_prefix(model, params, messages[: state.prefix_count]) == state.prefix_hash
    ):
        # Each reply can be continued once; claiming it also keeps a concurrent request from trying.
        with _thread_state_guard:
            claimed = _thread_state.get(session_id) is state
            if claimed:
                del _thread_state[session_id]
        # A lost claim sends the full request as a new thread, as pi's second concurrent request does.
        if claimed:
            rest = {key: value for key, value in params.items() if key not in ("system", "tools")}
            return _PreparedThreadRequest(
                session_id=session_id,
                body={
                    **rest,
                    "messages": messages[state.prefix_count :],
                    "thread": {"type": "continue", "previous_message_id": state.reply_id},
                },
            )
    return _create_thread_request(session_id, params)


def _get_thread_error_code(error: AnthropicApiError) -> str | None:
    """The `error_code` Anthropic puts in `error.details` of thread rejections."""
    body_error = (error.error or {}).get("error")
    details = body_error.get("details") if isinstance(body_error, dict) else None
    code = details.get("error_code") if isinstance(details, dict) else None
    return code if isinstance(code, str) else None


async def _send_thread_request(
    thread: _PreparedThreadRequest,
    params: dict[str, Any],
    send: Callable[[dict[str, Any]], Awaitable[AnthropicResponseLike]],
    output: AssistantMessageBuilder,
    cancel: CancelToken | None,
) -> tuple[AnthropicResponseLike, _PreparedThreadRequest | None]:
    """Sends a thread request. A rejection about the thread (never a started stream) is resent
    once in full: as a new thread when the old one can't be continued, or without `thread` when
    the endpoint can't use threads, which also turns threads off for the session. Other errors are
    passed on. Returns the response and the thread request that produced it, if any.
    """
    try:
        return await send(thread.body), thread
    except AnthropicApiError as error:
        if cancel is not None and cancel.cancelled:
            raise
        error_code = _get_thread_error_code(error)
        start_new_thread = error_code is not None and error_code in _NEW_THREAD_ERRORS
        # The endpoint can't use threads: it can't thread this request, or it doesn't know the
        # `thread` field and rejects it without a code ("thread: Extra inputs are not permitted"),
        # e.g. with an `anthropic-beta` header that lacks the threads beta.
        threads_unsupported = error_code == "thread_unsupported_request" or (
            error_code is None and error.status == 400 and "thread" in str(error)
        )
        # Any other error (prompt too long, unknown model, strict tool limits, ...) is not about the
        # thread, and resending would only fail again.
        if not start_new_thread and not threads_unsupported:
            raise
        # Recorded before the resend, so a failed resend keeps it.
        append_assistant_message_diagnostic(
            output,
            AssistantMessageDiagnostic(
                type="anthropic_thread_fallback",
                timestamp=clock.now_ms(),
                error=DiagnosticErrorInfo(message=str(error)),
                details={"reason": error_code if error_code is not None else str(error.status)},
            ),
        )
        if start_new_thread:
            created = _create_thread_request(thread.session_id, params)
            return await send(created.body), created
        # With the threads beta, a request without `thread` is a normal request.
        response = await send(params)
        _set_thread_state(thread.session_id, "off")
        return response, None


def _record_thread_reply(
    model: Model,
    thread: _PreparedThreadRequest,
    params: dict[str, Any],
    output: AssistantMessageBuilder,
    claude_code_tool_names: bool,
    allow_empty_signature: bool,
) -> None:
    """Records where the session's next request can continue: after `output`, the clean reply to
    the thread request `thread`, whose full request was `params`."""
    # `response_model` is set only when a fallback model answered; the server does not store
    # those replies, so they cannot be continued.
    if output.response_id is None or output.response_model is not None:
        return
    # Convert the reply like the next request will, keeping only the assistant message
    # (transform_messages adds placeholder results for trailing tool calls). The builder is
    # frozen first: conversion reads complete values (freeze-at-seam).
    reply = [
        message
        for message in _convert_messages(
            transform_messages([output.freeze()], model, _normalize_tool_call_id),
            claude_code_tool_names,
            None,
            allow_empty_signature,
        ).messages
        if message["role"] == "assistant"
    ]
    prefix = [*params["messages"], *reply]
    _set_thread_state(
        thread.session_id,
        _ThreadEntry(
            prefix_count=len(prefix),
            prefix_hash=_hash_thread_prefix(model, params, prefix),
            reply_id=output.response_id,
        ),
    )


def _force_adaptive_thinking(model: Model) -> bool:
    compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    return compat is not None and compat.force_adaptive_thinking is True


def _supports_mid_convo_effort(model: Model) -> bool:
    compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    return compat is not None and compat.supports_mid_convo_effort is True


def _convert_image_block(image: ImageContent) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": image.mime_type, "data": image.data}}


def _convert_content_blocks(content: list) -> str | list[dict[str, Any]]:
    """Convert text/image blocks to Anthropic API format."""
    has_images = any(block.type == "image" for block in content)
    if not has_images:
        return sanitize_surrogates("\n".join(block.text for block in content))

    blocks: list[dict[str, Any]] = []
    for block in content:
        if block.type == "text":
            blocks.append({"type": "text", "text": sanitize_surrogates(block.text)})
        else:
            blocks.append(_convert_image_block(block))

    if not any(block["type"] == "text" for block in blocks):
        blocks.insert(0, {"type": "text", "text": "(see attached image)"})
    return blocks


@dataclass(slots=True)
class AnthropicOptions(StreamOptions):
    """Adapter-specific stream options (pi: AnthropicOptions)."""

    # Enable extended thinking. Adaptive models decide when/how much to think;
    # older models use budget-based thinking with thinking_budget_tokens.
    thinking_enabled: bool | None = None
    # Token budget for extended thinking (older models only). Default 1024 when enabled.
    thinking_budget_tokens: int | None = None
    # Effort level for adaptive thinking models.
    effort: AnthropicEffort | None = None
    # "summarized" (default when thinking is enabled) or "omitted".
    thinking_display: AnthropicThinkingDisplay | None = None
    # Request the interleaved-thinking beta for non-adaptive models. Default True.
    interleaved_thinking: bool | None = None
    # Anthropic tool choice: "auto" | "any" | "none" | {"type": "tool", "name": ...}.
    tool_choice: str | dict[str, str] | None = None
    # Pre-built client instance (test injection / alternative transports).
    client: AnthropicClient | None = None
    # With an OAuth token (Claude Pro/Max), send tools under Claude Code's names (`bash` as `Bash`, `read` as
    # `Read`, ...), so the model sees those names. Tool calls in the reply are mapped back to the request's tool
    # names. Default: True (None means the default, as pi's absent key; only False turns it off).
    claude_code_tool_names: bool | None = None


@dataclass(frozen=True, slots=True)
class AnthropicMessagesSettings:
    """Settings applied to every request of `anthropic_messages_streams()`; a request's own options win."""

    claude_code_tool_names: bool | None = None


class AnthropicResponseLike(Protocol):
    status: int
    headers: dict[str, str]

    def aiter_bytes(self) -> AsyncIterable[bytes]: ...


class AnthropicClient(Protocol):
    """The adapter's transport contract (pi injects an SDK client here)."""

    async def create(
        self,
        params: dict[str, Any],
        *,
        timeout_ms: float | None,
        cancel: CancelToken | None,
    ) -> AnthropicResponseLike: ...


class AnthropicApiError(Exception):
    """Non-2xx response; carries status/headers for the SDK-mirror retry policy."""

    def __init__(self, status: int, headers: dict[str, str], message: str, error: dict | None = None):
        super().__init__(message)
        self.status = status
        self.headers = headers
        self.error = error


@dataclass(slots=True)
class _PunkreqResponse:
    status: int
    headers: dict[str, str]
    _response: Any

    def aiter_bytes(self) -> AsyncIterable[bytes]:
        return self._response.iter_bytes()

    async def close(self) -> None:
        await self._response.close()


class _PunkreqAnthropicClient:
    """Default transport: POST {base_url}/v1/messages through the punkreq seam.

    With `federation`, each request carries the federated access token, as the
    SDK's token-cache auth does: a bearer `authorization` header plus the
    `oauth-2025-04-20` beta, and a 401 invalidates the cached token.
    """

    def __init__(
        self,
        base_url: str,
        headers: dict[str, str],
        env: ProviderEnv | None = None,
        federation: AnthropicFederationConfig | None = None,
        fetch: http.FetchFunction | None = None,
    ):
        self._url = f"{base_url.rstrip('/')}/v1/messages"
        self._headers = headers
        self._env = env
        # pi hands `options.fetch` to the SDK client: every attempt, and the
        # federation token exchange, goes through it.
        self._federation = federation_token_cache(base_url, federation, fetch) if federation is not None else None
        self._fetch = fetch if fetch is not None else http.default_fetch

    async def create(
        self,
        params: dict[str, Any],
        *,
        timeout_ms: float | None,
        cancel: CancelToken | None,
    ) -> AnthropicResponseLike:
        timeout = http.request_timeout(timeout_ms)
        # pi's SDK lifts the `betas` request param into the `anthropic-beta`
        # header; the wire body never carries it.
        body = dict(params)
        betas = body.pop("betas", None)
        headers = {**self._headers, "anthropic-beta": ",".join(betas)} if betas else self._headers
        if self._federation is not None:
            headers = _with_federated_auth(headers, await self._federation.get_token(self._env))
        request = http.build_request("POST", self._url, json=body, headers=headers, timeout=timeout)
        response = await self._fetch(request, env=self._env)
        if not 200 <= response.status_code < 300:
            if response.status_code == 401 and self._federation is not None:
                # The server rejected the token even if its expiry looks fresh. pi's
                # requests run with SDK retries off, so this request still fails and
                # the next one exchanges again.
                self._federation.invalidate()
            body = (await response.read()).decode("utf-8", "replace")
            raise AnthropicApiError(
                status=response.status_code,
                headers=dict(response.headers),
                message=f"{response.status_code} {_extract_error_message(body)}",
                error=_parse_error_body(body),
            )
        return _PunkreqResponse(status=response.status_code, headers=dict(response.headers), _response=response)


def _with_federated_auth(headers: dict[str, str], token: str) -> dict[str, str]:
    """The SDK's token-cache auth: bearer authorization, and the OAuth beta appended
    to whatever `anthropic-beta` the request already carries."""
    merged = {key: value for key, value in headers.items() if key.lower() != "authorization"}
    merged["authorization"] = f"Bearer {token}"
    beta_key = next((key for key in merged if key.lower() == "anthropic-beta"), "anthropic-beta")
    existing = merged.get(beta_key)
    if not existing:
        merged[beta_key] = OAUTH_API_BETA_HEADER
    elif OAUTH_API_BETA_HEADER not in (value.strip() for value in existing.split(",")):
        merged[beta_key] = f"{existing},{OAUTH_API_BETA_HEADER}"
    return merged


def _parse_error_body(body: str) -> dict | None:
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_error_message(body: str) -> str:
    """Mirror the SDK's error message shape: prefer the API error message text."""
    parsed = _parse_error_body(body)
    if parsed is not None:
        error = parsed.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
    return body


def _merge_headers(*header_sources: ProviderHeaders | None) -> dict[str, str | None]:
    merged: dict[str, str | None] = {}
    for headers in header_sources:
        if headers:
            merged.update(headers)
    return merged


def _merge_client_headers(
    model: Model, identity: ClientIdentity | None, *header_sources: ProviderHeaders | None
) -> dict[str, str | None]:
    merged = _merge_headers(*header_sources)
    set_default_identity_headers(merged, model, identity)
    return merged


def _has_header(headers: ProviderHeaders | None, name: str) -> bool:
    if not headers:
        return False
    expected = name.lower()
    return any(key.lower() == expected and value is not None and value.strip() for key, value in headers.items())


def _has_request_auth(api_key: str | None, headers: ProviderHeaders | None) -> bool:
    return (
        bool(api_key)
        or _has_header(headers, "authorization")
        or _has_header(headers, "x-api-key")
        or _has_header(headers, "cf-aig-authorization")
    )


def _assert_request_auth(provider: str, api_key: str | None, headers: ProviderHeaders | None) -> None:
    if not _has_request_auth(api_key, headers):
        raise RuntimeError(f"No API key for provider: {provider}")


def get_anthropic_federation(
    model: Model,
    api_key: str | None,
    headers: ProviderHeaders | None,
    env: ProviderEnv | None,
) -> AnthropicFederationConfig | None:
    """Workload identity federation config from the ANTHROPIC_* variables the
    Anthropic SDK documents; `auth/anthropic_federation.py` performs the token
    exchange and refresh. Only for the anthropic provider, since the exchange is
    an Anthropic API endpoint, and only when no key or auth header was resolved.
    """
    if model.provider != "anthropic" or _has_request_auth(api_key, headers):
        return None
    federation_rule_id = get_provider_env_value(ANTHROPIC_FEDERATION_RULE_ID_ENV, env)
    organization_id = get_provider_env_value(ANTHROPIC_ORGANIZATION_ID_ENV, env)
    identity_token_file = get_provider_env_value(ANTHROPIC_IDENTITY_TOKEN_FILE_ENV, env)
    if not federation_rule_id or not organization_id or not identity_token_file:
        return None
    return AnthropicFederationConfig(
        federation_rule_id=federation_rule_id,
        organization_id=organization_id,
        identity_token_file=identity_token_file,
        service_account_id=get_provider_env_value(ANTHROPIC_SERVICE_ACCOUNT_ID_ENV, env),
        workspace_id=get_provider_env_value(ANTHROPIC_WORKSPACE_ID_ENV, env),
    )


def _is_oauth_token(api_key: str) -> bool:
    return "sk-ant-oat" in api_key


def _should_use_fine_grained_beta(model: Model, context: TranscriptContext) -> bool:
    return bool(get_current_tools(context.messages)) and not _get_compat(model).supports_eager_tool_input_streaming


def _create_client(
    model: Model,
    api_key: str | None,
    options_headers: ProviderHeaders | None,
    dynamic_headers: dict[str, str] | None,
    session_id: str | None,
    env: ProviderEnv | None = None,
    federation: AnthropicFederationConfig | None = None,
    fetch: http.FetchFunction | None = None,
    identity: ClientIdentity | None = None,
) -> tuple[AnthropicClient, bool]:
    """Build the default transport with pi's exact header assembly.

    Beta features ride on the request (`betas`, see `_get_beta_features`), not
    on the client headers."""
    base = {
        "accept": "application/json",
        "anthropic-dangerous-direct-browser-access": "true",
        "anthropic-version": ANTHROPIC_VERSION,
    }

    # Copilot: Bearer auth.
    if model.provider == "github-copilot":
        merged = _merge_client_headers(
            model,
            identity,
            base,
            {"authorization": f"Bearer {api_key}"} if api_key else None,
            model.headers,
            dynamic_headers,
            options_headers,
        )
        headers = {key: value for key, value in merged.items() if value is not None}
        return _PunkreqAnthropicClient(model.base_url, headers, env, fetch=fetch), False

    # OAuth: Bearer auth, Claude Code identity headers instead of the client identity.
    if api_key and _is_oauth_token(api_key):
        merged = _merge_headers(
            {
                **base,
                "user-agent": f"claude-cli/{CLAUDE_CODE_VERSION}",
                "x-app": "cli",
            },
            {"authorization": f"Bearer {api_key}"},
            model.headers,
            options_headers,
        )
        headers = {key: value for key, value in merged.items() if value is not None}
        return _PunkreqAnthropicClient(model.base_url, headers, env, fetch=fetch), True

    # API key, header-owned auth, or workload identity federation.
    compat = _get_compat(model)
    session_affinity: dict[str, str] = {}
    if session_id and compat.send_session_affinity_headers:
        header = "x-session-id" if compat.session_affinity_format == "openrouter" else "x-session-affinity"
        session_affinity[header] = session_id
    merged = _merge_client_headers(
        model,
        identity,
        base,
        {"x-api-key": api_key} if api_key else None,
        session_affinity,
        model.headers,
        options_headers,
    )
    headers = {key: value for key, value in merged.items() if value is not None}
    return _PunkreqAnthropicClient(model.base_url, headers, env, federation=federation, fetch=fetch), False


async def _iterate_anthropic_events(
    response: AnthropicResponseLike,
    cancel: CancelToken | None,
) -> AsyncGenerator[dict[str, Any]]:
    saw_message_start = False
    saw_message_end = False

    body = response.aiter_bytes()
    ended = False
    try:
        async for sse in iterate_sse_messages(body):
            if sse.event == "error":
                raise RuntimeError(sse.data)

            if (sse.event or "") not in _ANTHROPIC_MESSAGE_EVENTS:
                continue

            try:
                event = parse_json_with_repair(sse.data)
            except Exception as error:
                raw = "\\n".join(sse.raw)
                raise RuntimeError(
                    f"Could not parse Anthropic SSE event {sse.event}: {error}; data={sse.data}; raw={raw}"
                )
            if event.get("type") == "message_start":
                saw_message_start = True
            elif event.get("type") == "message_stop":
                saw_message_end = True
            yield event
        ended = True
    finally:
        await http.finish_body(body, response, drain=ended, cancel=cancel)

    if saw_message_start and not saw_message_end:
        raise RuntimeError("Anthropic stream ended before message_stop")


def _pick_input_transformations(payload: dict, current: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """The serving model's `input_transformations` list, when the event carries one."""
    transformations = payload.get("input_transformations")
    return transformations if isinstance(transformations, list) else current


def _append_input_transformations_diagnostic(output: AssistantMessageBuilder, transformations: list[dict]) -> None:
    append_assistant_message_diagnostic(
        output,
        AssistantMessageDiagnostic(
            type="anthropic_input_transformations",
            timestamp=clock.now_ms(),
            details={
                "transformations": [
                    {
                        "type": transformation.get("type"),
                        "path": transformation.get("path"),
                        "reason": transformation.get("reason"),
                    }
                    for transformation in transformations
                ]
            },
        ),
    )


# Stop reason of Claude 5.6 and later when its output cannot match a strict tool schema or output format. The reply
# holds only thinking, text before the failure, or nothing; Anthropic advises discarding it and sending the request
# again.
# https://platform.claude.com/docs/en/build-with-claude/structured-outputs/output-that-never-matches
_SCHEMA_ENFORCEMENT_FAILED = "schema_enforcement_failed"


def _map_stop_reason(reason: str, stop_details: dict | None) -> tuple[StopReason, str | None]:
    if reason == "end_turn":
        return "stop", None
    if reason == "max_tokens":
        return "length", None
    if reason == "tool_use":
        return "toolUse", None
    if reason == "refusal":
        explanation = stop_details.get("explanation") if isinstance(stop_details, dict) else None
        return "error", explanation or "The model refused to complete the request"
    if reason == "pause_turn":  # Stop is good enough -> resubmit
        return "stop", None
    if reason == "stop_sequence":  # We don't supply stop sequences
        return "stop", None
    if reason == "sensitive":  # Content flagged by safety filters
        return "error", "Provider stopped with: sensitive"
    if reason == _SCHEMA_ENFORCEMENT_FAILED:
        return "error", (
            f"Claude's output did not match a strict schema ({_SCHEMA_ENFORCEMENT_FAILED}); "
            "the request can be sent again"
        )
    # Handle unknown stop reasons loudly (the API may add new values).
    raise RuntimeError(f"Unhandled stop reason: {reason}")


def _anthropic_options(options: StreamOptions | None) -> AnthropicOptions:
    if isinstance(options, AnthropicOptions):
        return options
    if options is None:
        return AnthropicOptions()
    values = {field.name: getattr(options, field.name) for field in fields(StreamOptions)}
    return AnthropicOptions(**values)


def stream(
    model: Model,
    context: TranscriptContext,
    options: StreamOptions | None = None,
    *,
    into: AssistantMessageEventStream | None = None,
) -> AssistantMessageEventStream:
    opts = _anthropic_options(options)
    out_stream = into if into is not None else AssistantMessageEventStream()
    compat = _get_compat(model)
    normalized_context = resolve_transcript(context, compat.supports_mid_convo_system_messages)
    current_tools = get_current_tools(normalized_context.messages)

    output = AssistantMessageBuilder(
        content=[],
        api=model.api,
        provider=model.provider,
        model=model.id,
        usage=UsageBuilder(),
        stop_reason="pending",
        timestamp=clock.now_ms(),
    )
    out_stream.partial = output

    async def _run() -> None:
        # Stream state per open Anthropic block index, kept off the content
        # blocks so it never reaches partials: the content index, and a tool
        # call's arguments.
        anthropic_index_to_content: dict[int, int] = {}
        tool_arguments: dict[int, ToolCallArgumentsStream] = {}

        usage_model = model
        input_transformations: list[dict[str, Any]] | None = None

        try:
            cache_retention = _resolve_cache_retention(opts.cache_retention, opts.env)
            cache_session_id = None if cache_retention == "none" else opts.session_id
            # Session whose requests may use threads; None when threads don't apply. Sessions where
            # the endpoint rejected threads ("off") still send the threads beta, which the resend that
            # turned them off was accepted with; `_prepare_thread_request()` just sends no `thread`.
            thread_session_id = cache_session_id if compat.supports_message_threads else None

            if opts.client is not None:
                client: AnthropicClient = opts.client
                is_oauth = False
            else:
                api_key = opts.api_key
                federation = get_anthropic_federation(model, api_key, opts.headers, opts.env)
                if federation is None:
                    _assert_request_auth(model.provider, api_key, opts.headers)
                copilot_dynamic_headers: dict[str, str] | None = None
                if model.provider == "github-copilot":
                    copilot_dynamic_headers = build_copilot_dynamic_headers(
                        normalized_context.messages, has_copilot_vision_input(normalized_context.messages)
                    )
                client, is_oauth = _create_client(
                    model,
                    api_key,
                    opts.headers,
                    copilot_dynamic_headers,
                    cache_session_id,
                    opts.env,
                    federation,
                    opts.fetch,
                    opts.identity,
                )
            claude_code_tool_names = is_oauth and opts.claude_code_tool_names is not False

            def send(body: dict[str, Any]) -> Awaitable[AnthropicResponseLike]:
                return retry_provider_request(
                    lambda: client.create({**body, "stream": True}, timeout_ms=opts.timeout_ms, cancel=opts.cancel),
                    max_retries=opts.max_retries if opts.max_retries is not None else 0,
                    max_retry_delay_ms=opts.max_retry_delay_ms,
                    cancel=opts.cancel,
                    on_error_response=lambda error_response: maybe_call(opts.on_response, error_response, model),
                )

            disable_preferred_strict_tools = have_strict_tools_been_rejected(opts.session_id)
            # The thread request that produced the response; None when no `thread` was sent.
            thread: _PreparedThreadRequest | None = None
            while True:
                if opts.cancel is not None:
                    opts.cancel.raise_if_cancelled()
                params, has_preferred_strict_tools, provider_thinking_level = _build_params(
                    model,
                    normalized_context,
                    is_oauth,
                    opts,
                    disable_preferred_strict_tools,
                    message_threads=thread_session_id is not None,
                )
                if provider_thinking_level:
                    output.provider_thinking_level = provider_thinking_level
                next_params = await maybe_call(opts.on_payload, params, model)
                if next_params is not None:
                    params = next_params
                prepared = (
                    _prepare_thread_request(model, thread_session_id, params)
                    if thread_session_id is not None and opts.disable_continuation is not True
                    else None
                )
                try:
                    if prepared is not None:
                        response, thread = await _send_thread_request(prepared, params, send, output, opts.cancel)
                    else:
                        response, thread = await send(params), None
                    break
                except AnthropicApiError as error:
                    # Only downgrade a rejected request, never an already-started stream.
                    reason = _strict_tool_error_reason(error)
                    if (
                        (opts.cancel is not None and opts.cancel.cancelled)
                        or disable_preferred_strict_tools
                        or not has_preferred_strict_tools
                        or reason is None
                    ):
                        raise
                    disable_preferred_strict_tools = True
                    mark_strict_tools_rejected(opts.session_id)
                    append_assistant_message_diagnostic(
                        output,
                        AssistantMessageDiagnostic(
                            type="anthropic_strict_tools_fallback",
                            timestamp=clock.now_ms(),
                            error=DiagnosticErrorInfo(message=str(error)),
                            details={"reason": reason},
                        ),
                    )

            await maybe_call(
                opts.on_response, ProviderResponse(status=response.status, headers=response.headers), model
            )
            out_stream.push(StartEvent(partial=output))

            blocks = output.content

            async for event in _iterate_anthropic_events(response, opts.cancel):
                await maybe_call(opts.on_provider_stream_event, event, model)
                event_type = event.get("type")
                if event_type == "message_start":
                    message = event.get("message") or {}
                    usage = message.get("usage") or {}
                    output.response_id = message.get("id")
                    input_transformations = _pick_input_transformations(message, input_transformations)
                    # Anthropic reports the model it actually served, which differs
                    # from the requested one when a refusal fallback fires.
                    # `model` stays the requested id so thinking replay keeps matching it.
                    response_model = message.get("model")
                    if response_model != model.id:
                        output.response_model = response_model
                    fallback_cost = None if response_model == model.id else _find_fallback_cost(model, response_model)
                    usage_model = replace(model, id=response_model, cost=fallback_cost) if fallback_cost else model
                    # Capture initial usage so input counts survive early aborts.
                    output.usage.input = usage.get("input_tokens") or 0
                    output.usage.output = usage.get("output_tokens") or 0
                    output.usage.cache_read = usage.get("cache_read_input_tokens") or 0
                    output.usage.cache_write = usage.get("cache_creation_input_tokens") or 0
                    cache_creation = usage.get("cache_creation") or {}
                    output.usage.cache_write_1h = cache_creation.get("ephemeral_1h_input_tokens") or 0
                    # Anthropic doesn't provide total_tokens; compute from components.
                    output.usage.total_tokens = (
                        output.usage.input + output.usage.output + output.usage.cache_read + output.usage.cache_write
                    )
                    calculate_cost(usage_model, output.usage)
                elif event_type == "content_block_start":
                    content_block = event.get("content_block") or {}
                    block_type = content_block.get("type")
                    index = event.get("index")
                    if block_type == "fallback":
                        if blocks:
                            raise RuntimeError("Anthropic performed an unsupported mid-output model fallback")
                        continue
                    if block_type == "text":
                        blocks.append(TextContentBuilder(text=content_block.get("text") or ""))
                        anthropic_index_to_content[index] = len(blocks) - 1
                        out_stream.push(TextStartEvent(content_index=len(blocks) - 1, partial=output))
                    elif block_type == "thinking":
                        blocks.append(
                            ThinkingContentBuilder(
                                thinking=content_block.get("thinking") or "",
                                thinking_signature=content_block.get("signature") or "",
                            )
                        )
                        anthropic_index_to_content[index] = len(blocks) - 1
                        out_stream.push(ThinkingStartEvent(content_index=len(blocks) - 1, partial=output))
                    elif block_type == "redacted_thinking":
                        blocks.append(
                            ThinkingContentBuilder(
                                thinking="[Reasoning redacted]",
                                thinking_signature=content_block.get("data"),
                                redacted=True,
                            )
                        )
                        anthropic_index_to_content[index] = len(blocks) - 1
                        out_stream.push(ThinkingStartEvent(content_index=len(blocks) - 1, partial=output))
                    elif block_type == "tool_use":
                        name = content_block.get("name", "")
                        blocks.append(
                            ToolCallBuilder(
                                id=content_block.get("id", ""),
                                name=_from_claude_code_name(name, current_tools) if claude_code_tool_names else name,
                                arguments=content_block.get("input") or {},
                            )
                        )
                        content_index = len(blocks) - 1
                        anthropic_index_to_content[index] = content_index
                        tool_arguments[content_index] = ToolCallArgumentsStream()
                        out_stream.push(ToolCallStartEvent(content_index=content_index, partial=output))
                elif event_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    delta_type = delta.get("type")
                    content_index = anthropic_index_to_content.get(event.get("index"))
                    block = blocks[content_index] if content_index is not None else None
                    if delta_type == "text_delta":
                        if block is not None and block.type == "text":
                            block.text += delta.get("text", "")
                            out_stream.push(
                                TextDeltaEvent(content_index=content_index, delta=delta.get("text", ""), partial=output)
                            )
                    elif delta_type == "thinking_delta":
                        if block is not None and block.type == "thinking":
                            block.thinking += delta.get("thinking", "")
                            out_stream.push(
                                ThinkingDeltaEvent(
                                    content_index=content_index, delta=delta.get("thinking", ""), partial=output
                                )
                            )
                    elif delta_type == "input_json_delta":
                        arguments = tool_arguments.get(content_index) if content_index is not None else None
                        if block is not None and block.type == "toolCall" and arguments is not None:
                            block.arguments = arguments.append(delta.get("partial_json", ""))
                            out_stream.push(
                                ToolCallDeltaEvent(
                                    content_index=content_index,
                                    delta=delta.get("partial_json", ""),
                                    partial=output,
                                )
                            )
                    elif delta_type == "signature_delta" and block is not None and block.type == "thinking":
                        block.thinking_signature = (block.thinking_signature or "") + delta.get("signature", "")
                elif event_type == "content_block_stop":
                    content_index = anthropic_index_to_content.pop(event.get("index"), None)
                    block = blocks[content_index] if content_index is not None else None
                    if block is not None:
                        if block.type == "text":
                            out_stream.push(
                                TextEndEvent(content_index=content_index, content=block.text, partial=output)
                            )
                        elif block.type == "thinking":
                            out_stream.push(
                                ThinkingEndEvent(content_index=content_index, content=block.thinking, partial=output)
                            )
                        elif block.type == "toolCall" and content_index in tool_arguments:
                            block.arguments, block.arguments_error = tool_arguments.pop(content_index).finish()
                            out_stream.push(
                                ToolCallEndEvent(content_index=content_index, tool_call=block, partial=output)
                            )
                elif event_type == "message_delta":
                    input_transformations = _pick_input_transformations(event, input_transformations)
                    delta = event.get("delta") or {}
                    if delta.get("stop_reason"):
                        output.raw_stop_reason = delta["stop_reason"]
                        stop_reason, error_message = _map_stop_reason(delta["stop_reason"], delta.get("stop_details"))
                        output.stop_reason = stop_reason
                        if error_message:
                            output.error_message = error_message
                    # Only update usage fields if present (not null): preserves
                    # message_start input counts when proxies omit them here.
                    usage = event.get("usage")
                    if usage:
                        if usage.get("input_tokens") is not None:
                            output.usage.input = usage["input_tokens"]
                        if usage.get("output_tokens") is not None:
                            output.usage.output = usage["output_tokens"]
                        if usage.get("cache_read_input_tokens") is not None:
                            output.usage.cache_read = usage["cache_read_input_tokens"]
                        if usage.get("cache_creation_input_tokens") is not None:
                            output.usage.cache_write = usage["cache_creation_input_tokens"]
                        # Vercel AI Gateway includes the TTL breakdown in deltas too.
                        cache_creation = usage.get("cache_creation")
                        if (
                            isinstance(cache_creation, dict)
                            and cache_creation.get("ephemeral_1h_input_tokens") is not None
                        ):
                            output.usage.cache_write_1h = cache_creation["ephemeral_1h_input_tokens"]
                        # Reasoning tokens ride on output_tokens_details.thinking_tokens
                        # in the final message_delta usage (a subset of output_tokens).
                        details = usage.get("output_tokens_details") or {}
                        if details.get("thinking_tokens") is not None:
                            output.usage.reasoning = details["thinking_tokens"]
                    output.usage.total_tokens = (
                        output.usage.input + output.usage.output + output.usage.cache_read + output.usage.cache_write
                    )
                    calculate_cost(usage_model, output.usage)
                    if is_openrouter_model(model) and isinstance(usage, dict):
                        # OpenRouter adds billing fields to streamed message_delta usage at runtime,
                        # although its OpenAPI schema and the Anthropic SDK do not type those fields.
                        apply_openrouter_reported_cost(output.usage, usage)

            if opts.cancel is not None and opts.cancel.cancelled:
                raise RuntimeError("Request was aborted")

            if output.stop_reason == "pending":
                raise RuntimeError("Anthropic stream ended without a stop reason")
            if output.raw_stop_reason == _SCHEMA_ENFORCEMENT_FAILED and has_preferred_strict_tools:
                # The reply is unusable and must be sent again (the error is retryable). Its preferred strict tools go
                # non-strict from now on, so the next attempt cannot fail the same way.
                mark_strict_tools_rejected(opts.session_id)
                append_assistant_message_diagnostic(
                    output,
                    AssistantMessageDiagnostic(
                        type="anthropic_strict_tools_fallback",
                        timestamp=clock.now_ms(),
                        details={"reason": "schema_enforcement_failed"},
                    ),
                )
            if output.stop_reason in ("aborted", "error"):
                raise RuntimeError(output.error_message or "An unknown error occurred")
            if thread is not None:
                _record_thread_reply(
                    model, thread, params, output, claude_code_tool_names, compat.allow_empty_signature
                )
            if input_transformations:
                _append_input_transformations_diagnostic(output, input_transformations)

            out_stream.push(DoneEvent(reason=output.stop_reason, message=output))
            out_stream.end()
        except Exception as error:
            output.stop_reason = "aborted" if opts.cancel is not None and opts.cancel.cancelled else "error"
            output.error_message = provider_error_text(error) or repr(error)
            append_network_error_diagnostic(output, error)
            out_stream.push(ErrorEvent(reason=output.stop_reason, error=output))
            out_stream.end()

    out_stream.spawn_producer(_run(), opts.cancel)
    return out_stream


def _map_thinking_level_to_effort(model: Model, level: ThinkingLevel | None) -> AnthropicEffort:
    """Map a pi thinking level to an Anthropic adaptive-thinking effort."""
    mapped = (model.thinking_level_map or {}).get(level) if level else None
    if isinstance(mapped, str):
        return mapped  # type: ignore[return-value]

    if level in ("minimal", "low"):
        return "low"
    if level == "medium":
        return "medium"
    return "high"


def stream_simple(
    model: Model,
    context: TranscriptContext,
    options: SimpleStreamOptions | None = None,
    *,
    into: AssistantMessageEventStream | None = None,
) -> AssistantMessageEventStream:
    return _stream_simple_with(model, context, AnthropicMessagesSettings(), options, into=into)


class _AnthropicMessagesStreams:
    """`stream` and `stream_simple` with `settings` applied to every request; a request's own options win."""

    __slots__ = ("_settings",)

    def __init__(self, settings: AnthropicMessagesSettings) -> None:
        self._settings = settings

    def stream(
        self,
        model: Model,
        context: TranscriptContext,
        options: StreamOptions | None = None,
        *,
        into: AssistantMessageEventStream | None = None,
    ) -> AssistantMessageEventStream:
        # pi's `{ ...settings, ...options }`: the request's value wins when it sets one.
        opts = _anthropic_options(options)
        if opts.claude_code_tool_names is None:
            opts = replace(opts, claude_code_tool_names=self._settings.claude_code_tool_names)
        return stream(model, context, opts, into=into)

    def stream_simple(
        self,
        model: Model,
        context: TranscriptContext,
        options: SimpleStreamOptions | None = None,
        *,
        into: AssistantMessageEventStream | None = None,
    ) -> AssistantMessageEventStream:
        return _stream_simple_with(model, context, self._settings, options, into=into)


def anthropic_messages_streams(settings: AnthropicMessagesSettings) -> ProviderStreams:
    """`stream` and `stream_simple` with `settings` applied to every request; a request's own options win."""
    return _AnthropicMessagesStreams(settings)


def _stream_simple_with(
    model: Model,
    context: TranscriptContext,
    settings: AnthropicMessagesSettings,
    options: SimpleStreamOptions | None = None,
    *,
    into: AssistantMessageEventStream | None = None,
) -> AssistantMessageEventStream:
    api_key = options.api_key if options else None
    headers = options.headers if options else None
    if get_anthropic_federation(model, api_key, headers, options.env if options else None) is None:
        _assert_request_auth(model.provider, api_key, headers)

    base = build_base_options(model, context, options, options.api_key if options else None)

    def with_thinking(**extra) -> AnthropicOptions:
        anthropic = _anthropic_options(base)
        anthropic.claude_code_tool_names = settings.claude_code_tool_names
        anthropic.tool_choice = options.tool_choice if options else None
        for key, value in extra.items():
            setattr(anthropic, key, value)
        return anthropic

    if options is None or not options.reasoning:
        return stream(model, context, with_thinking(thinking_enabled=False), into=into)

    # Adaptive-thinking models take an effort level; older models take a budget.
    if _force_adaptive_thinking(model):
        effort = _map_thinking_level_to_effort(model, options.reasoning)
        return stream(model, context, with_thinking(thinking_enabled=True, effort=effort), into=into)

    # None means the caller did not request an output cap; the helper uses the
    # model cap (never coerce to 0, or thinking would swallow max_tokens).
    adjusted_max, thinking_budget = adjust_max_tokens_for_thinking(
        base.max_tokens,
        model.max_tokens,
        options.reasoning,
        options.thinking_budgets,
    )
    max_tokens = clamp_max_tokens_to_context(model, context, adjusted_max)

    return stream(
        model,
        context,
        with_thinking(
            max_tokens=max_tokens,
            thinking_enabled=True,
            thinking_budget_tokens=min(thinking_budget, max(0, max_tokens - 1024)),
        ),
        into=into,
    )


def _normalize_tool_call_id(id: str, model: Model, source: AssistantMessage) -> str:
    """Normalize tool call IDs to Anthropic's required pattern and length."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", id)[:64]


def _convert_tool_result(msg: ToolResultMessage, content: list | None = None) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": msg.tool_call_id,
        "content": _convert_content_blocks(msg.content if content is None else content),
        "is_error": msg.is_error,
    }


@dataclass(slots=True)
class _ConvertedAnthropicMessages:
    messages: list[dict[str, Any]]
    # Wire index of each assistant message -> the provider-native effort it was produced with.
    assistant_levels: dict[int, AnthropicEffort]


def _convert_messages(
    transformed_messages: list[Message],
    claude_code_tool_names: bool,
    cache_control: dict | None,
    allow_empty_signature: bool,
    managed_provider: str | None = None,
    # Converts tool definitions for native `tool_addition` blocks; None when tool changes are not native.
    convert_tool_definitions: Callable[[list[Tool]], list[dict[str, Any]]] | None = None,
) -> _ConvertedAnthropicMessages:
    params: list[dict[str, Any]] = []
    assistant_levels: dict[int, AnthropicEffort] = {}
    # Later system messages are held back and emitted directly before the next assistant
    # message that is sent (or at the end of the transcript). Assistant messages that convert to
    # no blocks are dropped, so holding past them keeps an update from landing before a user
    # message (#11091). Anthropic requires `tool_result` blocks to
    # immediately follow their `tool_use`, so a system message between them is rejected; this
    # also mirrors where the managed-effort system messages are inserted. As a result an
    # update placed before a user message in the transcript lands after it on the wire.
    pending_system_messages: list[dict[str, Any]] = []

    def flush_pending_system_messages() -> None:
        params.extend(pending_system_messages)
        pending_system_messages.clear()

    i = 0
    while i < len(transformed_messages):
        msg = transformed_messages[i]

        if msg.role == "system":
            # Later system messages only reach this point when the model accepts them natively;
            # otherwise the transcript was collapsed into the leading message before conversion.
            text = render_system_message_update(msg)
            system_blocks: list[dict[str, Any]] = []
            if text:
                system_blocks.append({"type": "text", "text": sanitize_surrogates(text)})
            if convert_tool_definitions is not None:
                added = msg.tools_added or []
                redefined = {tool.name for tool in added}
                for tool in msg.tools_removed or []:
                    # A new definition under the same name replaces the old one, so no removal is needed.
                    if tool.name in redefined:
                        continue
                    name = _to_claude_code_name(tool.name) if claude_code_tool_names else tool.name
                    system_blocks.append({"type": "tool_removal", "tool": {"type": "tool_reference", "name": name}})
                for definition in convert_tool_definitions(list(added)):
                    system_blocks.append(
                        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": definition}}
                    )
            if system_blocks:
                pending_system_messages.append({"role": "system", "content": system_blocks})
        elif msg.role == "user":
            if isinstance(msg.content, str):
                if msg.content.strip():
                    params.append({"role": "user", "content": sanitize_surrogates(msg.content)})
            else:
                blocks: list[dict[str, Any]] = []
                for item in msg.content:
                    if item.type == "text":
                        if item.text.strip():
                            blocks.append({"type": "text", "text": sanitize_surrogates(item.text)})
                    else:
                        blocks.append(_convert_image_block(item))
                if blocks:
                    params.append({"role": "user", "content": blocks})
        elif msg.role == "assistant":
            blocks = []
            for block in msg.content:
                if block.type == "text":
                    if not block.text.strip():
                        continue
                    blocks.append({"type": "text", "text": sanitize_surrogates(block.text)})
                elif block.type == "thinking":
                    # Redacted thinking: pass the opaque payload back verbatim.
                    if block.redacted:
                        blocks.append({"type": "redacted_thinking", "data": block.thinking_signature})
                        continue
                    signature = block.thinking_signature
                    has_signature = bool(signature and signature.strip())
                    if not block.thinking.strip() and not has_signature:
                        continue
                    # Missing/empty signature (e.g. aborted stream): convert to
                    # plain text unless the model is marked to accept "".
                    if not has_signature:
                        if allow_empty_signature:
                            blocks.append(
                                {"type": "thinking", "thinking": sanitize_surrogates(block.thinking), "signature": ""}
                            )
                        else:
                            blocks.append({"type": "text", "text": sanitize_surrogates(block.thinking)})
                    else:
                        blocks.append(
                            {
                                "type": "thinking",
                                "thinking": sanitize_surrogates(block.thinking),
                                "signature": signature,
                            }
                        )
                elif block.type == "toolCall":
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": _to_claude_code_name(block.name) if claude_code_tool_names else block.name,
                            "input": block.arguments if block.arguments is not None else {},
                        }
                    )
            if blocks:
                flush_pending_system_messages()
                message_index = len(params)
                params.append({"role": "assistant", "content": blocks})
                if (
                    managed_provider is not None
                    and msg.api == "anthropic-messages"
                    and msg.provider == managed_provider
                    and _is_anthropic_effort(msg.provider_thinking_level)
                ):
                    assistant_levels[message_index] = msg.provider_thinking_level
        elif msg.role == "toolResult":
            # Collect consecutive toolResult messages (z.ai Anthropic endpoint).
            tool_results: list[dict[str, Any]] = []
            # Anthropic rejects error tool results that contain anything but text, so their images follow
            # all tool results of the turn, which must come first in the user message (#10794).
            error_images: list[dict[str, Any]] = []
            j = i
            while j < len(transformed_messages) and transformed_messages[j].role == "toolResult":
                tool_msg = transformed_messages[j]
                split = split_error_tool_result_images(tool_msg)  # type: ignore[arg-type]
                tool_results.append(_convert_tool_result(tool_msg, split.content if split else None))  # type: ignore[arg-type]
                if split:
                    error_images.append({"type": "text", "text": split.caption})
                    error_images.extend(_convert_image_block(image) for image in split.images)
                j += 1
            i = j - 1

            params.append({"role": "user", "content": [*tool_results, *error_images]})
        i += 1

    flush_pending_system_messages()

    # Cache the conversation history via the last user or system message.
    if cache_control and params:
        last_message = params[-1]
        if last_message["role"] in ("user", "system"):
            if isinstance(last_message["content"], list):
                if last_message["content"]:
                    last_block = last_message["content"][-1]
                    if last_block.get("type") in ("text", "image", "tool_result", "tool_addition", "tool_removal"):
                        last_block["cache_control"] = cache_control
            elif isinstance(last_message["content"], str):
                last_message["content"] = [
                    {"type": "text", "text": last_message["content"], "cache_control": cache_control}
                ]

    return _ConvertedAnthropicMessages(messages=params, assistant_levels=assistant_levels)


def _is_anthropic_effort(value: Any) -> bool:
    return value in ("low", "medium", "high", "xhigh", "max")


def _insert_thinking_level_messages(
    converted: _ConvertedAnthropicMessages, active_effort: AnthropicEffort
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for index, message in enumerate(converted.messages):
        historical_effort = converted.assistant_levels.get(index)
        if historical_effort is not None:
            messages.append({"role": "system", "content": [], "output_config": {"effort": historical_effort}})
        messages.append(message)
    messages.append({"role": "system", "content": [], "output_config": {"effort": active_effort}})
    return messages


def _get_beta_features(
    model: Model,
    context: TranscriptContext,
    is_oauth_token: bool,
    native_tool_changes: bool,
    options: AnthropicOptions,
    message_threads: bool = False,
) -> list[str]:
    """The `betas` request param (pi's SDK turns it into the `anthropic-beta` header).

    `native_tool_changes`: tool changes are sent as native `tool_addition` / `tool_removal`
    blocks. `message_threads`: the session uses message threads.

    An explicit `anthropic-beta` header on the model or the options replaces
    the computed list; `None` suppresses it."""
    configured_features: str | None = None
    configured = False
    for headers in (model.headers, options.headers):
        for name, value in (headers or {}).items():
            if name.lower() == "anthropic-beta":
                configured_features = value
                configured = True
    if configured and configured_features is None:
        return []
    if configured_features is not None:
        return list(dict.fromkeys(feature.strip() for feature in configured_features.split(",") if feature.strip()))

    features: list[str] = []
    if is_oauth_token:
        features.extend(["claude-code-20250219", "oauth-2025-04-20"])
    if _should_use_fine_grained_beta(model, context):
        features.append(FINE_GRAINED_TOOL_STREAMING_BETA)
    if (
        model.reasoning
        and options.thinking_enabled is True
        and (options.interleaved_thinking if options.interleaved_thinking is not None else True)
        and not _force_adaptive_thinking(model)
    ):
        features.append(INTERLEAVED_THINKING_BETA)
    if _should_use_server_side_fallback_beta(model):
        features.append(SERVER_SIDE_FALLBACK_BETA)
    if _supports_mid_convo_effort(model):
        features.extend([MID_CONVERSATION_OUTPUT_CONFIG_BETA, THINKING_BINDING_CONTROLS_BETA])
    if native_tool_changes:
        features.append(INLINE_TOOLS_BETA)
    if message_threads:
        features.append(MESSAGE_THREADS_BETA)
    return list(dict.fromkeys(features))


# Keywords Anthropic strict tool use rejects with a 400 for the whole request.
# https://platform.claude.com/docs/en/build-with-claude/structured-outputs#json-schema-limitations
_ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "maxItems",
        "uniqueItems",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
    }
)
_ANTHROPIC_STRICT_STRING_FORMATS = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "uri",
        "ipv4",
        "ipv6",
        "uuid",
    }
)


def _is_anthropic_strict_unsupported_keyword(key: str, value: Any) -> bool:
    if key in _ANTHROPIC_STRICT_UNSUPPORTED_KEYWORDS:
        return True
    if key == "minItems":
        # pi's `value !== 0 && value !== 1`: a boolean is never strictly equal to a number.
        return isinstance(value, bool) or value not in (0, 1)
    if key == "format":
        return not isinstance(value, str) or value not in _ANTHROPIC_STRICT_STRING_FORMATS
    return False


def _convert_tools(
    tools: list[Tool],
    claude_code_tool_names: bool,
    supports_eager_tool_input_streaming: bool,
    supports_strict_tools: bool,
    cache_control: dict | None = None,
    disable_preferred_strict_tools: bool = False,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        strict = (
            None
            if disable_preferred_strict_tools and prefers_json_schema_strict_sampling(tool)
            else resolve_json_schema_strict_sampling(
                tool, supports_strict_tools, _is_anthropic_strict_unsupported_keyword
            )
        )
        schema = get_json_schema_tool_parameters(tool, strict) or {}
        # Keep the declared dialect so nested keywords (such as Draft 7 tuple items) are read correctly.
        # Keep shared definitions for property $refs and additionalProperties for extra arguments.
        # Other root keywords stay out: Anthropic rejects root anyOf/oneOf/allOf with a 400.
        legacy_input_schema = {
            "type": "object",
            "properties": schema.get("properties") or {},
            "required": schema.get("required") or [],
        }
        # Pi's `=== undefined`: a present key is kept, whatever its value.
        if "additionalProperties" in schema:
            legacy_input_schema["additionalProperties"] = schema["additionalProperties"]
        if "$schema" in schema:
            legacy_input_schema["$schema"] = schema["$schema"]
        if "$defs" in schema:
            legacy_input_schema["$defs"] = schema["$defs"]
        if "definitions" in schema:
            legacy_input_schema["definitions"] = schema["definitions"]
        input_schema = {**schema, **legacy_input_schema} if strict is True else legacy_input_schema

        entry: dict[str, Any] = {
            "name": _to_claude_code_name(tool.name) if claude_code_tool_names else tool.name,
            "description": tool.description,
        }
        if supports_eager_tool_input_streaming:
            entry["eager_input_streaming"] = True
        if strict is True:
            entry["strict"] = True
        entry["input_schema"] = input_schema
        if cache_control and index == len(tools) - 1:
            entry["cache_control"] = cache_control
        converted.append(entry)
    return converted


def _strict_tool_error_reason(error: AnthropicApiError) -> StrictToolRejectionReason | None:
    """Why a 400 `invalid_request_error` rejects the request's strict tools, or None for any other error."""
    body_error = (error.error or {}).get("error")
    error_type = body_error.get("type") if isinstance(body_error, dict) else None
    if error.status != 400 or error_type != "invalid_request_error":
        return None
    return strict_tool_rejection_reason(str(error))


def _find_fallback_cost(model: Model, served_model: str) -> ModelCost | None:
    """Local pricing for the model Anthropic actually served, from the model's permitted targets."""
    compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    for fallback in compat.allowed_fallback_models or [] if compat else []:
        if fallback.provider == model.provider and fallback.model == served_model:
            return fallback.cost
    return None


def _build_params(
    model: Model,
    context: TranscriptContext,
    is_oauth_token: bool,
    options: AnthropicOptions,
    disable_preferred_strict_tools: bool = False,
    message_threads: bool = False,
) -> tuple[dict[str, Any], bool, AnthropicEffort | None]:
    """`(params, has_preferred_strict_tools, provider_thinking_level)`.

    `disable_preferred_strict_tools`: send `strict: "prefer"` tools without strict schemas, after
    Anthropic rejected them in this request or session. `message_threads`: the session uses
    message threads, so the threads beta is sent.

    `has_preferred_strict_tools`: whether a `strict: "prefer"` tool went out strict.
    `provider_thinking_level`: effort of the final effort marker, recorded on the reply so
    later requests can replay it.
    """
    cache_control = _get_cache_control(model, options.cache_retention, options.env)
    compat = _get_compat(model)
    claude_code_tool_names = is_oauth_token and options.claude_code_tool_names is not False
    initial_system_message = get_initial_system_message(context.messages)
    initial_system_text = get_system_message_text(initial_system_message) if initial_system_message is not None else ""
    transformed_messages = transform_messages(context.messages, model, _normalize_tool_call_id)
    conversation_messages = transformed_messages[1:] if initial_system_message is not None else transformed_messages
    # Native tool changes keep the request-level tool list fixed and define every later tool
    # by value in a `tool_addition` block, which also expresses same-name redefinitions.
    # Anthropic rejects a tool list where every tool is deferred, so there must be an initial
    # active tool to anchor the placeholder. Otherwise the current tool list is sent.
    has_preferred_strict_tools = False

    def convert_tool_definitions(tools: list[Tool], tool_cache_control: dict | None = None) -> list[dict[str, Any]]:
        nonlocal has_preferred_strict_tools
        definitions = _convert_tools(
            tools,
            claude_code_tool_names,
            compat.supports_eager_tool_input_streaming,
            compat.supports_strict_tools,
            tool_cache_control,
            disable_preferred_strict_tools,
        )
        if any(
            definition.get("strict") is True and prefers_json_schema_strict_sampling(tool)
            for definition, tool in zip(definitions, tools, strict=True)
        ):
            has_preferred_strict_tools = True
        return definitions

    initial_tools = (initial_system_message.tools_added if initial_system_message is not None else None) or []
    native_tool_changes = (
        compat.supports_mid_convo_system_messages and compat.supports_mid_convo_tool_changes and len(initial_tools) > 0
    )

    supports_mid_convo_effort = _supports_mid_convo_effort(model)
    thinking_disabled = (
        model.reasoning
        and options.thinking_enabled is False
        and (model.thinking_level_map or {}).get("off", "") is not None
    )
    # Effort cannot change between messages while thinking is disabled, so "off" sends no effort markers.
    effort_messages = supports_mid_convo_effort and not thinking_disabled
    converted = _convert_messages(
        conversation_messages,
        claude_code_tool_names,
        cache_control,
        compat.allow_empty_signature,
        model.provider if effort_messages else None,
        convert_tool_definitions if native_tool_changes else None,
    )
    active_effort: AnthropicEffort = options.effort or "high"
    beta_features = _get_beta_features(model, context, is_oauth_token, native_tool_changes, options, message_threads)
    params: dict[str, Any] = {
        "model": model.id,
        "messages": _insert_thinking_level_messages(converted, active_effort)
        if effort_messages
        else converted.messages,
        "max_tokens": options.max_tokens if options.max_tokens is not None else model.max_tokens,
        "stream": True,
        **({"betas": beta_features} if beta_features else {}),
    }

    # For OAuth tokens, we MUST include Claude Code identity.
    if is_oauth_token:
        params["system"] = [
            {
                "type": "text",
                "text": "You are Claude Code, Anthropic's official CLI for Claude.",
                **({"cache_control": cache_control} if cache_control else {}),
            }
        ]
        if initial_system_text:
            params["system"].append(
                {
                    "type": "text",
                    "text": sanitize_surrogates(initial_system_text),
                    **({"cache_control": cache_control} if cache_control else {}),
                }
            )
    elif initial_system_text:
        # Add cache control to system prompt for non-OAuth tokens
        params["system"] = [
            {
                "type": "text",
                "text": sanitize_surrogates(initial_system_text),
                **({"cache_control": cache_control} if cache_control else {}),
            }
        ]

    # Temperature is incompatible with extended thinking and unsupported on Opus 4.7+.
    if (
        options.temperature is not None
        and not options.thinking_enabled
        and not supports_mid_convo_effort
        and compat.supports_temperature
    ):
        params["temperature"] = options.temperature

    tool_cache_control = cache_control if compat.supports_cache_control_on_tools else None
    if native_tool_changes:
        # Initial tools stay active with the cache breakpoint on the last one, followed by the
        # placeholder. The list never changes afterwards: later tools are defined by value in
        # `tool_addition` blocks and withdrawn by `tool_removal`, so the cached prefix survives
        # every tool change.
        params["tools"] = [*convert_tool_definitions(initial_tools, tool_cache_control), _deferred_tool_placeholder()]
    else:
        tools = get_current_tools(context.messages)
        if tools:
            params["tools"] = convert_tool_definitions(tools, tool_cache_control)

    if thinking_disabled:
        # No effort is sent, so the model default applies. Anthropic rejects `block_binding`
        # with disabled thinking.
        params["thinking"] = {"type": "disabled"}
    elif effort_messages:
        # Managed effort models use adaptive thinking so prefix mismatches can
        # be dropped instead of surfacing as persistent 400 responses.
        params["thinking"] = {
            "type": "adaptive",
            "display": options.thinking_display or "summarized",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        }
        # Effort markers set the level for every reply. The top-level effort is part of the cached
        # prompt, so it stays fixed. It is "low" because organizations can cap effort and reject
        # requests containing any level above the cap.
        params["output_config"] = {"effort": "low"}
    elif model.reasoning and options.thinking_enabled:
        # Default "summarized" so Opus 4.7/Mythos Preview behave like older
        # Claude 4 models (whose API default is also "summarized").
        display = options.thinking_display or "summarized"
        if _force_adaptive_thinking(model):
            params["thinking"] = {"type": "adaptive", "display": display}
            if options.effort:
                params["output_config"] = {"effort": options.effort}
        else:
            params["thinking"] = {
                "type": "enabled",
                "budget_tokens": options.thinking_budget_tokens or 1024,
                "display": display,
            }

    if options.metadata:
        user_id = options.metadata.get("user_id")
        if isinstance(user_id, str):
            params["metadata"] = {"user_id": user_id}

    if options.tool_choice:
        if isinstance(options.tool_choice, str):
            params["tool_choice"] = {"type": options.tool_choice}
        else:
            params["tool_choice"] = options.tool_choice

    model_compat = model.compat if isinstance(model.compat, AnthropicMessagesCompat) else None
    if model_compat and model_compat.allowed_fallback_models:
        params["fallbacks"] = [{"model": fallback.model} for fallback in model_compat.allowed_fallback_models]

    return params, has_preferred_strict_tools, active_effort if effort_messages else None
