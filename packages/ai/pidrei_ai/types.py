"""Port of pi's core types (packages/ai/src/types.ts).

Attribute names are snake_case; every observable string *value* (stop reasons,
roles, event type tags, thinking levels, …) is byte-identical to pi's, since
those appear in the event protocol and in serialized sessions.

Tool schemas are plain JSON Schema dicts, as pi's `Tool` takes any JSON Schema
object; validation and coercion are `utils/validation` over pi-schema's rules
(`utils/schema`).

Messages and content blocks are immutable values (frozen dataclasses): once
published they may be read from any task without coordination. Streaming
producers build them through the mutable mirrors in `builders.py` and the
`AssistantMessageEventStream.push()` seam freezes at publication. Two shallow
edges, on purpose: `content`/`diagnostics` are lists (rebuilt per snapshot,
never shared with a builder; pi's mirrored tests compare against
list-constructed messages), and user-owned dicts (`arguments`, `details`,
`data`) pass through by reference — producers rebind them, never mutate in
place.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, Protocol, TypedDict

from pidrei_http.http import FetchFunction
from pidrei_utils.cancel import CancelToken


type KnownApi = Literal[
    "openai-completions",
    "mistral-conversations",
    "openai-responses",
    "azure-openai-responses",
    "openai-codex-responses",
    "anthropic-messages",
    "bedrock-converse-stream",
    "google-generative-ai",
    "google-vertex",
    "google-interactions",
    "pi-messages",
]
type Api = str  # KnownApi or any custom string

type KnownImageApi = Literal["openrouter-chat-images", "openrouter-images", "pi-image"]
type ImageApi = str  # KnownImageApi or any custom string

type KnownClassifierApi = Literal[
    "typesafe-system-one", "cloudflare-workers-ai-system-one", "llama-cpp-classify", "openai-decisions", "pi-decision"
]
type ClassifierApi = str  # KnownClassifierApi or any custom string

type KnownProvider = Literal[
    "amazon-bedrock",
    "ant-ling",
    "anthropic",
    "google",
    "google-ai-ultra",
    "google-vertex",
    "openai",
    "azure",
    "openai-codex",
    "typesafe",
    "nvidia",
    "deepseek",
    "github-copilot",
    "xai",
    "groq",
    "cerebras",
    "openrouter",
    "vercel-ai-gateway",
    "zai",
    "zai-coding-cn",
    "mistral",
    "minimax",
    "minimax-cn",
    "moonshotai",
    "moonshotai-cn",
    "huggingface",
    "fireworks",
    "together",
    "baseten",
    "opencode",
    "opencode-go",
    "kimi-coding",
    "meta",
    "cloudflare-workers-ai",
    "cloudflare-ai-gateway",
    "qwen-token-plan",
    "qwen-token-plan-cn",
    "qwen-token-plan-individual",
    "qwen-token-plan-individual-cn",
    "xiaomi",
    "xiaomi-token-plan-cn",
    "xiaomi-token-plan-ams",
    "xiaomi-token-plan-sgp",
]
type ProviderId = str  # KnownProvider or any custom string

type ToolChoice = Literal["auto", "none"]
type ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
type ModelThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
# Maps pi thinking levels to provider/model-specific values; None marks a level unsupported.
type ThinkingLevelMap = Mapping[str, str | None]
type SamplingParams = dict[str, Any]
type SamplingParamsByThinkingLevel = dict[ModelThinkingLevel, SamplingParams]
type ChatTemplateKwargValue = str | float | bool | None | dict[str, Any]
# Top-level request field used to cap reasoning tokens on OpenAI-compatible servers.
type ThinkingTokenBudgetField = Literal["thinking_token_budget", "thinking_budget", "thinking_budget_tokens"]

type CacheRetention = Literal["none", "short", "long"]

# Best-effort prompt cache lifetime in seconds for each retention tier a request can ask for.
# A missing tier means the lifetime is unknown; pidrei does not warm such caches.
type ModelPromptCache = dict[Literal["short", "long"], float]
type Transport = Literal["sse", "websocket", "websocket-cached", "auto"]
type SessionAffinityFormat = Literal["openai", "openai-nosession", "openrouter"]
type PromptCacheKeyMode = Literal["auto", "enabled", "disabled"]

# Provider-scoped environment overrides. Values take precedence over os.environ.
type ProviderEnv = Mapping[str, str]
# A None value suppresses a provider/API default header with the same name.
type ProviderHeaders = Mapping[str, str | None]

type StopReason = Literal["pending", "stop", "length", "toolUse", "error", "aborted", "deferred"]


class TextSignatureV1(TypedDict, total=False):
    v: Literal[1]
    id: str
    phase: Literal["commentary", "final_answer"]


@dataclass(slots=True)
class ThinkingBudgets:
    """Token budgets for each thinking level (token-based providers only)."""

    minimal: int | None = None
    low: int | None = None
    medium: int | None = None
    high: int | None = None


# --- content blocks -----------------------------------------------------------


@dataclass(slots=True, frozen=True)
class TextContent:
    text: str
    # e.g., for OpenAI responses, message metadata (legacy id string or TextSignatureV1 JSON)
    text_signature: str | None = None
    type: Literal["text"] = "text"


@dataclass(slots=True, frozen=True)
class ThinkingContent:
    thinking: str
    thinking_signature: str | None = None  # Provider-specific opaque or serialized reasoning replay data
    # When True, the thinking content was redacted by safety filters. The opaque encrypted
    # payload is stored in `thinking_signature` so it can be replayed for multi-turn continuity.
    redacted: bool = False
    type: Literal["thinking"] = "thinking"


@dataclass(slots=True, frozen=True)
class ImageContent:
    data: str  # base64 encoded image data
    mime_type: str  # e.g., "image/jpeg", "image/png"
    type: Literal["image"] = "image"


@dataclass(slots=True, frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None  # Google-specific: opaque signature for thought context reuse
    # OpenAI Responses namespace for calls to dynamically loaded or namespaced tools.
    namespace: str | None = None
    # Set when the model's complete arguments text was not a valid JSON object; `arguments` is
    # then `{}`. Describes the problem and includes the text the model sent; tool argument
    # validation fails with it.
    arguments_error: str | None = None
    type: Literal["toolCall"] = "toolCall"


type UserContent = TextContent | ImageContent
type AssistantContent = TextContent | ThinkingContent | ToolCall
type ToolResultContent = TextContent | ImageContent


# --- usage / cost -------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class UsageCost:
    # Catalog-derived input cost.
    input: float = 0.0
    # Catalog-derived output cost.
    output: float = 0.0
    # Catalog-derived cache-read cost.
    cache_read: float = 0.0
    # Catalog-derived cache-write cost.
    cache_write: float = 0.0
    # Best available total: provider-reported billed cost when supported, otherwise the catalog estimate.
    total: float = 0.0
    # True when `total` is the billed cost reported by the provider. False when it is a catalog estimate;
    # absent (None) also means false.
    total_from_provider: bool | None = None


@dataclass(slots=True, frozen=True)
class Usage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    # Subset of `cache_write` written with 1h retention. Only Anthropic reports this split.
    cache_write_1h: int | None = None
    # Reasoning/thinking tokens when the provider reports them; a subset of `output`.
    # Set (possibly 0) by providers that expose a breakdown, None by providers that don't.
    reasoning: int | None = None
    # Image output tokens, when the provider reports them. This is a subset of `output`,
    # like `reasoning`; the rest of `output` is text and reasoning. None for providers
    # that don't report the split.
    image_output: int | None = None
    total_tokens: int = 0
    cost: UsageCost = field(default_factory=UsageCost)


# --- diagnostics --------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class DiagnosticErrorInfo:
    message: str
    name: str | None = None
    stack: str | None = None
    code: str | int | None = None


@dataclass(slots=True, frozen=True)
class AssistantMessageDiagnostic:
    """Redacted provider/runtime diagnostics for failures and recoveries."""

    type: str
    timestamp: int
    error: DiagnosticErrorInfo | None = None
    details: dict[str, Any] | None = None


# --- messages -----------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class DeferredHandle:
    """Provider handle for a deferred (background/batch) assistant response."""

    provider: str
    model_id: str
    api: str
    # Provider token, such as a response id or batch id plus row id.
    id: str
    expires_at: int | None = None
    poll_after_ms: int | None = None
    # Provider conversion data required to reconstruct the final assistant message.
    data: Any = None


@dataclass(slots=True, frozen=True)
class SystemMessage:
    """System instructions and tool declarations at one point in the transcript.

    The leading system message is the system prompt. Later system messages change it:
    `content` adds instructions from that point on, `sections` replace or remove named
    prompt sections, and `tools_added`/`tools_removed` change the tool set. Replaying
    every system message in order yields the current prompt and tools. Providers that
    accept system messages mid-conversation send each one in place; other providers
    rebuild the leading system message from the replayed state.
    """

    # Instruction text. On the leading message this is the base prompt; later, additional instructions.
    content: str | list[TextContent]
    timestamp: int  # Unix timestamp in milliseconds
    # Named, ordered prompt sections rendered verbatim after `content`. The leading message
    # declares them; later messages replace sections by name, and None removes one. Keep
    # each section self-delimiting (a tag, a heading) so the model can relate an update to
    # the original.
    sections: dict[str, str | None] | None = None
    # Complete definitions of tools that become available at this point.
    tools_added: list[Tool] | None = None
    # Tools that stop being available at this point.
    tools_removed: list[ToolReference] | None = None
    role: Literal["system"] = "system"


@dataclass(slots=True, frozen=True)
class UserMessage:
    content: str | list[UserContent]
    timestamp: int  # Unix timestamp in milliseconds
    role: Literal["user"] = "user"


@dataclass(slots=True, frozen=True)
class AssistantMessage:
    content: list[AssistantContent]
    api: Api
    provider: ProviderId
    model: str
    usage: Usage
    stop_reason: StopReason
    # Unix timestamp in milliseconds when the request started.
    timestamp: int
    # Concrete model reported by the provider, when reported. May equal the requested `model`.
    response_model: str | None = None
    response_id: str | None = None  # Provider-specific response/message identifier
    # Exact provider-native effort level used for this response. None for legacy or unmanaged responses.
    provider_thinking_level: str | None = None
    # pidrei thinking level the agent loop requested for this response. None outside the agent loop and for legacy responses.
    thinking_level: ModelThinkingLevel | None = None
    diagnostics: list[AssistantMessageDiagnostic] | None = None
    error_message: str | None = None
    raw_stop_reason: str | None = None
    # Provider indication of whether the model explicitly ended its turn.
    # Preserved for debugging and does not currently affect agent control flow.
    end_turn: bool | None = None
    # Present exactly when stop_reason == "deferred": the provider handle to redeem.
    deferred: DeferredHandle | None = None
    # Milliseconds from `timestamp` until the response ended, measured with a monotonic clock. Set by
    # `AssistantMessageEventStream` on the final message of a response it saw start; None for legacy
    # messages and for deferred results fetched later.
    duration_ms: int | None = None
    role: Literal["assistant"] = "assistant"


@dataclass(slots=True, frozen=True)
class NestedToolCallRecord:
    """A tool call that another tool made while it ran, for example from a codemode script."""

    id: str
    name: str
    # "unfinished": the call was still running when the calling tool finished.
    status: Literal["ok", "error", "unfinished"]
    # None when over the size limits; `arguments_bytes` then gives their size.
    arguments: dict[str, Any] | None = None
    # UTF-8 size of the arguments as JSON, set when `arguments` is None.
    arguments_bytes: int | None = None
    duration_ms: int | None = None
    # Error text, truncated.
    error: str | None = None


@dataclass(slots=True, frozen=True)
class NestedToolCalls:
    """Bounded record of the nested calls a tool made. Results are not recorded."""

    calls: list[NestedToolCallRecord]
    # False when calls were dropped, arguments omitted, or calls had not finished.
    complete: bool


@dataclass(slots=True, frozen=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: list[ToolResultContent]  # Supports text and images
    is_error: bool
    # Unix timestamp in milliseconds when the result was created.
    timestamp: int
    details: Any = None
    # Usage from the tool execution itself, if available. Not part of main LLM context accounting.
    usage: Usage | None = None
    # Calls this tool made to other tools. Kept for the session record; not sent to the model.
    nested_calls: NestedToolCalls | None = None
    # Milliseconds the tool's execution took, measured with a monotonic clock. None for legacy results.
    duration_ms: int | None = None
    role: Literal["toolResult"] = "toolResult"


type Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage


# --- tools / context ----------------------------------------------------------


type GrammarFormat = Literal["openai_lark", "openai_regex"]
type GrammarVariants = Mapping[str, str]


@dataclass(slots=True)
class JsonSchemaConstrainedSampling:
    strict: Literal["prefer", "require"]
    type: Literal["json_schema"] = "json_schema"


@dataclass(slots=True)
class GrammarConstrainedSampling:
    variants: GrammarVariants
    type: Literal["grammar"] = "grammar"


# `False` disables constrained sampling explicitly (pi: `constrainedSampling?: false | ...`).
type ConstrainedSamplingConfig = JsonSchemaConstrainedSampling | GrammarConstrainedSampling


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments (pi: any JSON Schema object)
    constrained_sampling: ConstrainedSamplingConfig | Literal[False] | None = None


@dataclass(slots=True, frozen=True)
class ToolReference:
    name: str


@dataclass(slots=True)
class Context:
    """Request input accepted by the public stream entry points (`Models.stream()`,
    `stream_simple()`, ...). `system_prompt` and `tools` are shorthand for a leading
    system message; `normalize_context()` folds them into one before the request
    reaches a provider."""

    messages: list[Message] = field(default_factory=list)
    system_prompt: str | None = None
    tools: list[Tool] | None = None


@dataclass(slots=True)
class TranscriptContext:
    """Normalized request context passed to providers and API implementations.

    The prompt and tool declarations are carried by the transcript's system messages.
    Only `normalize_context()` produces this type, so a raw `Context` cannot reach
    provider code by accident (pi brands the type; here it is a distinct class).
    """

    messages: list[Message]


# --- compat matrices ----------------------------------------------------------


class OpenRouterRouting(TypedDict, total=False):
    """OpenRouter provider routing preferences, sent verbatim as the `provider` body field."""

    allow_fallbacks: bool
    require_parameters: bool
    data_collection: Literal["deny", "allow"]
    zdr: bool
    enforce_distillable_text: bool
    order: list[str]
    only: list[str]
    ignore: list[str]
    quantizations: list[str]
    sort: str | dict[str, Any]
    max_price: dict[str, float | str]
    preferred_min_throughput: float | dict[str, float]
    preferred_max_latency: float | dict[str, float]


class VercelGatewayRouting(TypedDict, total=False):
    """Vercel AI Gateway routing preferences."""

    only: list[str]
    order: list[str]


type ThinkingFormat = Literal[
    "openai",
    "openrouter",
    "deepseek",
    "together",
    "baseten",
    "zai",
    "qwen",
    "chat-template",
    "qwen-chat-template",
    "string-thinking",
    "ant-ling",
]


@dataclass(slots=True)
class OpenAICompletionsCompat:
    """Compatibility settings for OpenAI-compatible completions APIs.

    `None` fields mean "auto-detect from baseUrl" (or the documented default),
    exactly like an absent key in pi's TS objects.
    """

    supports_store: bool | None = None
    supports_developer_role: bool | None = None
    supports_reasoning_effort: bool | None = None
    supports_usage_in_streaming: bool | None = None  # default True
    # Whether streamed responses include `finish_reason`. When False, pi infers
    # `stop` or `toolUse` when the stream ends. Default: True.
    supports_finish_reason: bool | None = None
    max_tokens_field: Literal["max_completion_tokens", "max_tokens"] | None = None
    requires_tool_result_name: bool | None = None
    requires_assistant_after_tool_result: bool | None = None
    # Whether replayed assistant messages with no text must send "" instead of null content. Default: False.
    requires_non_null_assistant_content: bool | None = None
    # Whether requests without tools must send `"tools": []` when the conversation contains tool calls or
    # tool results (some proxies in front of Anthropic, such as older LiteLLM versions). Default: False.
    requires_tools_with_tool_history: bool | None = None
    requires_thinking_as_text: bool | None = None
    requires_reasoning_content_on_assistant_messages: bool | None = None
    thinking_format: ThinkingFormat | None = None  # default "openai"
    chat_template_kwargs: dict[str, ChatTemplateKwargValue] | None = None
    # Arguments to send as `chat_template_args` when thinking_format is "baseten".
    chat_template_args: dict[str, ChatTemplateKwargValue] | None = None
    open_router_routing: OpenRouterRouting | None = None
    vercel_gateway_routing: VercelGatewayRouting | None = None
    zai_tool_stream: bool | None = None  # default False
    # Top-level request field used to cap reasoning tokens from `thinking_budgets`.
    # Reasoning and the answer share `max_tokens` on these endpoints, so without a
    # budget a reasoning-heavy turn can consume the whole response and emit no answer.
    # `"thinking_token_budget"` is vLLM, `"thinking_budget"` is Qwen/DashScope/SGLang,
    # `"thinking_budget_tokens"` is llama.cpp. Off by default; not set on the generated catalog.
    thinking_token_budget_field: ThinkingTokenBudgetField | None = None
    # vLLM scheduler priority sent as the top-level `priority` request field (lower values are
    # handled earlier; server default 0). Only meaningful when vLLM runs with
    # `--scheduling-policy priority`; useful for keeping background/batch work from stalling
    # interactive sessions. Off by default; not set on the generated catalog.
    vllm_priority: int | None = None
    # Alias for `thinking_token_budget_field="thinking_token_budget"` (vLLM).
    # Prefer `thinking_token_budget_field`. Default: False.
    supports_thinking_token_budget: bool | None = None
    supports_openai_grammar_tools: bool | None = None  # default False
    # Whether the exact model accepts system or developer messages after the conversation
    # has started. When False, later system messages are folded into the leading system
    # message. Default: False; the generated model catalog enables it for verified models.
    supports_mid_convo_system_messages: bool | None = None
    # Whether system messages can introduce additional tools mid-conversation. Requires
    # `supports_mid_convo_system_messages`. Default: False; the generated model catalog
    # enables it for capable models.
    supports_mid_convo_tool_additions: bool | None = None
    # Whether the provider supports the `strict` field in tool definitions. Default: False;
    # generated capable models enable it explicitly.
    supports_strict_mode: bool | None = None
    cache_control_format: Literal["anthropic"] | None = None
    send_session_affinity_headers: bool | None = None  # default True for OpenRouter endpoints, False otherwise
    session_affinity_format: SessionAffinityFormat | None = None
    # Controls the `prompt_cache_key` request field. "auto" sends it to api.openai.com, or with
    # long cache retention when `supports_long_cache_retention` is True; "enabled" sends it whenever
    # caching is active, for compatible proxies; "disabled" never sends it. Default: "auto".
    prompt_cache_key_mode: PromptCacheKeyMode | None = None
    supports_long_cache_retention: bool | None = None  # default True


@dataclass(slots=True)
class OpenAIResponsesCompat:
    """Compatibility settings for OpenAI Responses APIs."""

    supports_developer_role: bool | None = None  # default True
    # Whether the exact model accepts developer or system messages after the conversation
    # has started. When False, later system messages are folded into the leading system
    # message. Default: False; the generated model catalog enables it for verified models.
    supports_mid_convo_system_messages: bool | None = None
    session_affinity_format: SessionAffinityFormat | None = None
    # Controls the `prompt_cache_key` request field. "auto" and "enabled" send it whenever caching
    # is active; "disabled" never sends it, for compatible proxies that reject it. Default: "auto".
    prompt_cache_key_mode: PromptCacheKeyMode | None = None
    # Whether the provider supports long prompt cache retention. This uses
    # `prompt_cache_options.ttl: "30m"` on GPT-5.6+ and `prompt_cache_retention: "24h"`
    # on earlier models. Default: True.
    supports_long_cache_retention: bool | None = None
    supports_strict_mode: bool | None = None
    supports_openai_grammar_tools: bool | None = None  # default False
    # Whether the model supports message-anchored `additional_tools` input items. Default: False.
    supports_additional_tools: bool | None = None
    # Whether the model supports client-executed tool search for transcript-anchored additions. Default: False.
    supports_tool_search: bool | None = None
    # Whether the model accepts `prompt_cache_options` (OpenAI GPT-5.6+ prompt caching).
    # Older OpenAI models reject the parameter. Default: False.
    supports_explicit_prompt_cache_mode: bool | None = None
    # Whether thinking level changes are sent as `configuration_update` input items instead of
    # changing `reasoning.effort`, so a change keeps the prompt cache. Ignored with Sign in with
    # ChatGPT on the openai provider. Default: False.
    supports_mid_convo_effort: bool | None = None
    # Whether the provider accepts the `max_output_tokens` parameter. Some Codex-protocol gateways reject it. Default: True.
    supports_max_output_tokens: bool | None = None


@dataclass(slots=True)
class AnthropicMessagesCompat:
    """Compatibility settings for Anthropic Messages-compatible APIs."""

    # When False, omit `tools[].eager_input_streaming` and send the legacy
    # fine-grained-tool-streaming beta header for tool-enabled requests. Default True.
    supports_eager_tool_input_streaming: bool | None = None
    supports_long_cache_retention: bool | None = None  # default True
    # Send `x-session-affinity` from `options.session_id` when caching is enabled
    # (required by e.g. Fireworks for prompt-cache routing). Default False.
    send_session_affinity_headers: bool | None = None
    # Session-affinity format. "openrouter" sends `x-session-id`; when unset, sends `x-session-affinity`.
    session_affinity_format: Literal["openrouter"] | None = None
    supports_cache_control_on_tools: bool | None = None  # default True
    supports_temperature: bool | None = None  # default True; Opus 4.7+ rejects non-default
    # Force adaptive thinking (`thinking.type: "adaptive"` + `output_config.effort`)
    # regardless of the model id. Default False.
    force_adaptive_thinking: bool | None = None
    # Replay empty thinking signatures as `signature: ""` instead of converting to text.
    allow_empty_signature: bool | None = None  # default False
    supports_strict_tools: bool | None = None  # default False
    # Whether the exact model transport supports effort-only system messages and
    # thinking binding controls. Default False.
    supports_mid_convo_effort: bool | None = None
    # Whether the exact model accepts system-role messages inside the conversation. When
    # False, later system messages are folded into the top-level system prompt. Default False.
    supports_mid_convo_system_messages: bool | None = None
    # Whether the exact model accepts mid-conversation `tool_addition` blocks with inline tool
    # definitions (`inline-tools-2026-09-15`) and `tool_removal` blocks. Requires
    # `supports_mid_convo_system_messages`. Default False.
    supports_mid_convo_tool_changes: bool | None = None
    # Whether the endpoint supports Anthropic message threads, which let a request with a
    # session id send only the new messages and continue from the previous reply. Default
    # True for a base URL on api.anthropic.com, False otherwise.
    supports_message_threads: bool | None = None
    # Models Anthropic accepts in `fallbacks` for server-side refusal fallback, with
    # local pricing metadata for returned fallback responses. When absent or empty,
    # callers must omit `fallbacks`; Anthropic rejects the field for models with no
    # permitted fallback targets.
    allowed_fallback_models: list[AnthropicAllowedFallbackModel] | None = None


@dataclass(slots=True)
class BedrockCompat:
    """Compatibility settings for Amazon Bedrock models."""

    supports_strict_mode: bool | None = None  # default False
    # Whether the model accepts reasoning blocks from earlier assistant messages. When False,
    # earlier reasoning is not sent back. Default True.
    supports_reasoning_replay: bool | None = None


@dataclass(slots=True)
class MistralConversationsCompat:
    """Compatibility settings for the Mistral chat API."""

    # Whether the exact model accepts system messages after the conversation has started.
    # When False, later system messages are folded into the leading system message. Default False.
    supports_mid_convo_system_messages: bool | None = None
    # Whether the model supports strict (schema-constrained) function tools. Default False.
    supports_strict_mode: bool | None = None


@dataclass(slots=True)
class GoogleCompat:
    """Compatibility settings for the Google Generative AI and Vertex APIs."""

    # The built-in catalog sets all three; the defaults below apply when one is omitted.
    # Whether the model enforces strict tools through Gemini's VALIDATED function-calling mode.
    # Default: True for model ids containing gemini-3 or a later version, False otherwise.
    supports_strict_mode: bool | None = None
    # How the model takes its thinking setting: "level" sends `thinkingConfig.thinkingLevel` (Gemini 3
    # and later, Gemma 4), "budget" sends `thinkingConfig.thinkingBudget` in tokens (Gemini 2.5).
    # Default: from the model id (`api/google_model_id.py`).
    thinking_config: Literal["level", "budget"] | None = None
    # Whether function calls and responses must carry the tool call id. Default: True for model ids
    # containing gemini-3 or a later version and for claude-* and gpt-oss-* models, False otherwise.
    requires_tool_call_id: bool | None = None


# How a System One service takes classifier images (see `api/system_one_shared.py`).
type SystemOneImageInput = Literal["assets", "images", "state-image-urls"]


@dataclass(slots=True)
class SystemOneCompat:
    """Compatibility settings for System One classifier APIs."""

    # How the service takes classifier images. Default: auto-detected from the provider,
    # base URL, and model id.
    image_input: SystemOneImageInput | None = None
    # Whether requests with images send TypeSafe's `TypeSafe-Danger-Zone-Images: true` opt-in
    # header. Default: True for typesafe-system-one unless the model is detected as OpenRouter.
    send_image_opt_in_header: bool | None = None


type ModelCompat = (
    OpenAICompletionsCompat
    | OpenAIResponsesCompat
    | AnthropicMessagesCompat
    | BedrockCompat
    | MistralConversationsCompat
    | GoogleCompat
)


# --- model / cost -------------------------------------------------------------


@dataclass(slots=True)
class ModelCostTier:
    input: float  # $/million tokens
    output: float
    cache_read: float
    cache_write: float
    # Use this tier for requests whose total input usage exceeds this token count.
    input_tokens_above: int = 0


@dataclass(slots=True)
class ModelCost:
    input: float = 0.0  # $/million tokens
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    # Image output rate, for models that generate images: image output tokens use it and the
    # rest of output (text and reasoning) uses `output`. None means image tokens cost `output`.
    image_output: float | None = None
    # Request-wide pricing tiers; the highest matching input threshold applies to the full request.
    tiers: list[ModelCostTier] | None = None


@dataclass(slots=True)
class ModelImageResizeOptions:
    max_width: int | None = None
    max_height: int | None = None
    # Maximum base64-encoded payload size in bytes.
    max_bytes: int | None = None
    jpeg_quality: int | None = None


@dataclass(slots=True)
class ModelImageInputLimits:
    # Cache-safe resize profile applied before a new image enters conversation history.
    resize: ModelImageResizeOptions | None = None
    # Maximum images accepted in one provider message.
    max_per_message: int | None = None
    # Maximum images accepted across one provider request.
    max_per_request: int | None = None


@dataclass(slots=True)
class ModelInputLimits:
    # Maximum serialized provider request size in bytes.
    max_request_bytes: int | None = None
    images: ModelImageInputLimits | None = None


@dataclass(slots=True)
class Model:
    """Chat model: usable with `stream()` and friends."""

    id: str
    name: str
    api: Api
    provider: ProviderId
    base_url: str
    reasoning: bool
    input: list[Literal["text", "image"]]
    cost: ModelCost
    context_window: int
    max_tokens: int
    # Provider input limits and cache-safe preprocessing metadata.
    input_limits: ModelInputLimits | None = None
    # Prompt cache lifetimes per retention tier. None when the provider's cache behavior is unknown.
    prompt_cache: ModelPromptCache | None = None
    # Default sampling parameters for this model. See StreamOptions.sampling_params;
    # per-request keys override these.
    sampling_params: SamplingParams | None = None
    # Sampling parameter overrides selected by the effective pi thinking level.
    sampling_params_by_thinking_level: SamplingParamsByThinkingLevel | None = None
    thinking_level_map: ThinkingLevelMap | None = None
    headers: dict[str, str] | None = None
    # Place among similar matches in model lists and fuzzy model lookups. Lower sorts first; unset is 0.
    # One scale across all providers: lookups compare it between models of different providers.
    # Providers set it to demote secondary entries, such as llama.cpp's cached copy of a preset's model file.
    rank: float | None = None
    # Short note that model lists show next to the model and search, such as "preset" or "hf cache".
    label: str | None = None
    # Compatibility overrides; when None, auto-detected from base_url (API-specific).
    compat: ModelCompat | None = None
    # Optional: chat is the default model type, so models without `type` are chat
    # models. Narrow mixed model lists with `is_model_type()` instead of comparing
    # `type` directly.
    type: Literal["chat"] | None = None


# --- stream options / provider contracts --------------------------------------


@dataclass(slots=True)
class ProviderResponse:
    status: int
    headers: dict[str, str]


# Optional callbacks; awaitable-returning by contract (pi declares
# `T | Promise<T>` unions here, but two shapes per slot is what let dropped
# coroutines hide — decided 2026-07-28: callback contracts are async-only).
type OnPayload = Callable[[Any, Model], Awaitable[Any]]
type OnResponse = Callable[[ProviderResponse, Model], Awaitable[Any]]
type OnProviderStreamEvent = Callable[[Any, Model], Awaitable[Any]]


class CustomUserAgent(TypedDict):
    custom: str


# The `User-Agent` sent to providers (see `utils/identity.py::format_user_agent`):
# "detailed" (`pidrei/<version> (<platform>; python/<python version>; <machine>)`),
# "short" (`pidrei`), or `{"custom": ...}` (the given value).
type UserAgentMode = Literal["short", "detailed"] | CustomUserAgent


class ClientAttribution(TypedDict):
    """Who requests are attributed to. `get_attribution_headers()` maps the fields to each provider's headers."""

    # App name: OpenRouter app title, NVIDIA invoke origin (first letter upper-cased), OpenCode client.
    name: str
    # App URL: OpenRouter `HTTP-Referer`, the app's identity in OpenRouter's rankings, grouped by origin.
    url: str
    # App categories, e.g. `["cli-agent"]`: OpenRouter `X-OpenRouter-Categories`, comma-separated.
    categories: NotRequired[Sequence[str]]


class ClientIdentity(TypedDict, total=False):
    """How pidrei-ai identifies the calling app to providers.

    Every field is optional; absent fields use pidrei-ai's defaults: a detailed
    `User-Agent` with pidrei-ai's version and no attribution headers. Plain JSON,
    so it can be persisted. An absent `attribution` and a None one differ: None
    also turns off attribution set by a merged identity.
    """

    # Default: "detailed".
    user_agent: UserAgentMode
    # Provider attribution headers. Absent or None: none.
    attribution: ClientAttribution | None
    # Version in the detailed `User-Agent`. Default: the pidrei-ai version.
    version: str


@dataclass(slots=True)
class ProviderRequestOptions:
    """Authentication, HTTP transport, and lifecycle callbacks shared by provider requests."""

    cancel: CancelToken | None = None  # pi: `signal?: AbortSignal`
    api_key: str | None = None
    # Provider-scoped environment values, taking precedence over os.environ.
    env: ProviderEnv | None = None
    # Inspect or replace the provider payload before sending (return None to keep unchanged).
    on_payload: OnPayload | None = None
    # Invoked after each HTTP response is received, including error responses and
    # responses to retried attempts. Coverage depends on provider and transport: some
    # report empty headers or only some responses.
    on_response: OnResponse | None = None
    # Merged with provider defaults; caller values override; None suppresses a default header.
    headers: ProviderHeaders | None = None
    # How the request identifies the calling app: `User-Agent` and provider attribution headers.
    # Absent fields use pidrei-ai's defaults: a detailed `User-Agent` and no attribution.
    identity: ClientIdentity | None = None
    # Transport for this request's HTTP exchanges (pi: `fetch`). Receives the
    # prepared request and returns the response; the adapter's error handling,
    # retries and parsing run on what it returns. `http.default_fetch` is the
    # ambient transport to delegate to. Ignored by WebSocket transports; Vertex
    # ADC token requests do not go through it. The Bedrock adapter rejects any
    # fetch but `http.default_fetch`.
    fetch: FetchFunction | None = None
    timeout_ms: float | None = None
    max_retries: int | None = None
    # Cap on server-requested retry delays; beyond it the request fails immediately so
    # higher-level retry logic can surface it. Default 60000; 0 disables the cap.
    max_retry_delay_ms: float | None = None
    # Models-only (pi: ModelsRequestTransforms.transformHeaders): transform fully
    # assembled model/auth/request headers before provider dispatch.
    # Awaitable-returning; stripped before options reach the provider.
    transform_headers: Callable[[ProviderHeaders], Awaitable[ProviderHeaders]] | None = None


@dataclass(slots=True)
class StreamOptions(ProviderRequestOptions):
    # Optional observer for each parsed provider stream event before normalization.
    # Adapter support is explicit; unsupported adapters do not invoke it. The data
    # is passed by reference and is adapter-owned, read-only: it is awaited inline
    # on the adapter's coroutine before the adapter reads it, so nothing reads it
    # concurrently, but a mutating observer corrupts the adapter's view.
    on_provider_stream_event: OnProviderStreamEvent | None = None
    temperature: float | None = None
    # Arbitrary sampling parameters merged into the request body as-is, after the
    # named request fields, so keys here override them. Lets custom
    # OpenAI-compatible servers (llama.cpp, vLLM, SGLang, ...) receive parameters
    # pi does not model, e.g. `top_p`, `top_k`, `min_p`, `repetition_penalty`.
    # Merged over `Model.sampling_params` per key. Only applied by
    # OpenAI-compatible adapters (completions, responses, Azure responses);
    # other APIs ignore it.
    sampling_params: SamplingParams | None = None
    max_tokens: int | None = None
    # Preferred transport for providers that support multiple transports.
    transport: Transport | None = None
    # Prompt cache retention preference; providers map this to their supported values.
    cache_retention: CacheRetention | None = None  # default "short"
    # Session identifier for providers supporting session-based caching/routing.
    session_id: str | None = None
    # Do not use or record server-side continuation state for this request (for example
    # Anthropic message threads). Set this for replays such as cache warming, which must not
    # replace the state of the real conversation. Providers that do not keep continuation
    # state ignore it.
    disable_continuation: bool | None = None
    # WebSocket connect timeout (connection/open handshake only; stream idleness uses timeout_ms).
    websocket_connect_timeout_ms: float | None = None
    # Provider-extracted metadata (e.g. Anthropic `user_id`).
    metadata: dict[str, Any] | None = None
    # pi's ProviderStreamOptions allows arbitrary extra provider options.
    extra: dict[str, Any] | None = None


@dataclass(slots=True)
class DeferredFetchOptions(ProviderRequestOptions):
    # Maximum provider long-poll duration in milliseconds.
    # Defaults to 0, which performs one status check.
    wait: float | None = None


# Request options for best-effort deferred-response cancellation.
type DeferredCancelOptions = ProviderRequestOptions


@dataclass(slots=True)
class AnthropicAllowedFallbackModel:
    provider: str
    model: str
    cost: ModelCost


@dataclass(slots=True)
class SimpleStreamOptions(StreamOptions):
    """Unified options with reasoning, passed to `stream_simple`/`complete_simple`."""

    # Provider-neutral tool selection for simple requests. When omitted, adapters
    # use provider-specific behavior.
    tool_choice: ToolChoice | None = None
    reasoning: ThinkingLevel | None = None
    # Ask a capable provider to return a durable handle and continue the request
    # asynchronously. pi: `boolean | { window?: "15m" | "1h" | "24h" }`.
    deferred: bool | dict[str, Any] | None = None
    # Custom token budgets for thinking levels (token-based providers only).
    thinking_budgets: ThinkingBudgets | None = None


# --- event protocol -----------------------------------------------------------


@dataclass(slots=True)
class StartEvent:
    partial: AssistantMessage
    type: Literal["start"] = "start"


@dataclass(slots=True)
class TextStartEvent:
    content_index: int
    partial: AssistantMessage
    type: Literal["text_start"] = "text_start"


@dataclass(slots=True)
class TextDeltaEvent:
    content_index: int
    delta: str
    partial: AssistantMessage
    type: Literal["text_delta"] = "text_delta"


@dataclass(slots=True)
class TextEndEvent:
    content_index: int
    content: str
    partial: AssistantMessage
    type: Literal["text_end"] = "text_end"


@dataclass(slots=True)
class ThinkingStartEvent:
    content_index: int
    partial: AssistantMessage
    type: Literal["thinking_start"] = "thinking_start"


@dataclass(slots=True)
class ThinkingDeltaEvent:
    content_index: int
    delta: str
    partial: AssistantMessage
    type: Literal["thinking_delta"] = "thinking_delta"


@dataclass(slots=True)
class ThinkingEndEvent:
    content_index: int
    content: str
    partial: AssistantMessage
    type: Literal["thinking_end"] = "thinking_end"


@dataclass(slots=True)
class ToolCallStartEvent:
    content_index: int
    partial: AssistantMessage
    type: Literal["toolcall_start"] = "toolcall_start"


@dataclass(slots=True)
class ToolCallDeltaEvent:
    content_index: int
    delta: str
    partial: AssistantMessage
    type: Literal["toolcall_delta"] = "toolcall_delta"


@dataclass(slots=True)
class ToolCallEndEvent:
    content_index: int
    tool_call: ToolCall
    partial: AssistantMessage
    type: Literal["toolcall_end"] = "toolcall_end"


@dataclass(slots=True)
class DoneEvent:
    reason: Literal["stop", "length", "toolUse", "deferred"]
    message: AssistantMessage
    type: Literal["done"] = "done"


@dataclass(slots=True)
class ErrorEvent:
    reason: Literal["aborted", "error"]
    error: AssistantMessage
    type: Literal["error"] = "error"


# Event protocol for AssistantMessageEventStream.
#
# Successful streams emit `start` before partial updates and terminate with
# `done`. A stream may terminate directly with `error` when request setup fails
# before generation starts; after `start`, failures also terminate with `error`.
# Direct `stream_simple()` calls raise synchronously when request auth is missing.
# Updates and `done` must never appear before `start`.
#
# `partial` is the shared live response-so-far helper, not an event-time
# snapshot. Text and thinking blocks are empty when their `*_start` event is
# emitted and grow only through their corresponding `*_delta` events until the
# authoritative `*_end`. Redacted thinking may be complete at start and emit no
# deltas. Tool-call arguments at `toolcall_start` are provider-specific;
# `toolcall_delta` carries subsequent JSON updates.
type AssistantMessageEvent = (
    StartEvent
    | TextStartEvent
    | TextDeltaEvent
    | TextEndEvent
    | ThinkingStartEvent
    | ThinkingDeltaEvent
    | ThinkingEndEvent
    | ToolCallStartEvent
    | ToolCallDeltaEvent
    | ToolCallEndEvent
    | DoneEvent
    | ErrorEvent
)


class ProviderStreams(Protocol):
    """The uniform stream contract of an API implementation module.

    Every module under `pidrei_ai/api/` exports `stream` and `stream_simple`,
    so the module itself satisfies this protocol. Capable modules may also
    export deferred-response methods (`fetch_deferred(model, handle, options)`
    returning an event stream and `async cancel_deferred(model, handle,
    options)`); their presence is probed with `getattr`, mirroring pi's
    optional `ProviderStreams` members.
    """

    def stream(self, model: Model, context: TranscriptContext, options: StreamOptions | None = None) -> Any: ...

    def stream_simple(
        self, model: Model, context: TranscriptContext, options: SimpleStreamOptions | None = None
    ) -> Any: ...


# StreamFunction contract (pi types.ts:303-315): receives a normalized transcript (the
# system prompt and tools live in the leading system message, never on the context
# itself); must return an AssistantMessageEventStream; once invoked, failures are
# encoded in the stream (an `error` event with stopReason "error"/"aborted"), never thrown.
type StreamFunction = Callable[..., Any]


# --- images ------------------------------------------------------------------

type ImagesInputContent = TextContent | ImageContent
type ImagesOutputContent = TextContent | ImageContent
type ImagesStopReason = Literal["stop", "error", "aborted"]


@dataclass(slots=True)
class ImageModel:
    """Image-generation model: usable with `generate_images()` only."""

    id: str
    name: str
    api: ImageApi
    provider: ProviderId
    base_url: str
    input: list[Literal["text", "image"]]
    # Output modalities. Always includes "image"; "text" means the model can also return text blocks.
    output: list[Literal["text", "image"]]
    cost: ModelCost
    # Provider input limits and cache-safe preprocessing metadata.
    input_limits: ModelInputLimits | None = None
    headers: dict[str, str] | None = None
    # Place among similar matches in model lists and fuzzy model lookups. Lower sorts first; unset is 0.
    # One scale across all providers: lookups compare it between models of different providers.
    # Providers set it to demote secondary entries, such as llama.cpp's cached copy of a preset's model file.
    rank: float | None = None
    # Short note that model lists show next to the model and search, such as "preset" or "hf cache".
    label: str | None = None
    type: Literal["image"] = "image"


@dataclass(slots=True)
class ClassifierModel:
    """Structured classifier model: usable with `classify()` only."""

    id: str
    name: str
    api: ClassifierApi
    provider: ProviderId
    base_url: str
    input: list[Literal["text", "image"]]
    cost: ModelCost
    context_window: int
    # Provider input limits and cache-safe preprocessing metadata.
    input_limits: ModelInputLimits | None = None
    headers: dict[str, str] | None = None
    # Place among similar matches in model lists and fuzzy model lookups. Lower sorts first; unset is 0.
    # One scale across all providers: lookups compare it between models of different providers.
    # Providers set it to demote secondary entries, such as llama.cpp's cached copy of a preset's model file.
    rank: float | None = None
    # Short note that model lists show next to the model and search, such as "preset" or "hf cache".
    label: str | None = None
    # Compatibility overrides for System One APIs. If not set, auto-detected from provider, base URL, and id.
    compat: SystemOneCompat | None = None
    type: Literal["classifier"] = "classifier"


# What a catalog entry is for. Decides which `Models` operation accepts it.
type ModelType = Literal["chat", "image", "classifier"]
# Anything a provider can list. Narrow with `is_model_type()`.
type AnyModel = Model | ImageModel | ClassifierModel


@dataclass(slots=True)
class ImagesContext:
    input: list[ImagesInputContent] = field(default_factory=list)


@dataclass(slots=True)
class AssistantImages:
    api: ImageApi
    provider: ProviderId
    model: str
    output: list[ImagesOutputContent]
    stop_reason: ImagesStopReason
    timestamp: int  # Unix timestamp in milliseconds
    response_id: str | None = None
    usage: Usage | None = None
    error_message: str | None = None


@dataclass(slots=True)
class ImagesOptions(ProviderRequestOptions):
    # Desired aspect ratio, e.g. "1:1", "16:9", "4:3", "9:16". Sent to the provider unchanged; supported values
    # depend on the model.
    aspect_ratio: str | None = None
    # Desired resolution, e.g. "1K", "2K", "4K". Sent to the provider unchanged; supported values depend on the model.
    size: str | None = None
    # Optional session identifier.
    session_id: str | None = None
    metadata: dict[str, Any] | None = None


class ProviderImages(Protocol):
    """The uniform contract of an image-generation API implementation module:
    every image API module under `pidrei_ai/api/` exports exactly
    `generate_images`, so the module itself satisfies this protocol. Lazy
    wrappers and `create_provider(images=...)` pass these around as values."""

    async def generate_images(
        self, model: ImageModel, context: ImagesContext, options: ImagesOptions | None = None
    ) -> AssistantImages: ...


# --- classifiers ---------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class ClassifierChoiceQuestion:
    instructions: str
    criteria: dict[str, str]
    type: Literal["choice"] = "choice"


@dataclass(slots=True, frozen=True)
class ClassifierScoreQuestion:
    instructions: str
    criteria: list[str]
    type: Literal["score"] = "score"


@dataclass(slots=True, frozen=True)
class ClassifierBoolQuestion:
    instructions: str
    # pi: `{ true: string; false: string }`
    criteria: dict[Literal["true", "false"], str]
    type: Literal["bool"] = "bool"


type ClassifierQuestion = ClassifierChoiceQuestion | ClassifierScoreQuestion | ClassifierBoolQuestion


@dataclass(slots=True)
class ClassifierContext:
    state: dict[str, Any]
    questions: dict[str, ClassifierQuestion]
    # Images judged together with `state`. Only models whose `input` includes "image" accept
    # them; other models return an error result.
    images: list[ImageContent] | None = None


@dataclass(slots=True, frozen=True)
class ClassifierChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    type: Literal["choice"] = "choice"


@dataclass(slots=True, frozen=True)
class ClassifierScoreAnswer:
    score: float
    confidence: float
    type: Literal["score"] = "score"


@dataclass(slots=True, frozen=True)
class ClassifierBoolAnswer:
    probability: float
    type: Literal["bool"] = "bool"


type ClassifierAnswer = ClassifierChoiceAnswer | ClassifierScoreAnswer | ClassifierBoolAnswer
type ClassifierStopReason = Literal["stop", "error", "aborted"]


@dataclass(slots=True)
class ClassifierResult:
    api: ClassifierApi
    provider: ProviderId
    model: str
    answers: dict[str, ClassifierAnswer]
    stop_reason: ClassifierStopReason
    timestamp: int  # Unix timestamp in milliseconds
    # Provider-specific response identifier when the service reports one, such as OpenRouter's generation ID.
    # Declared before `usage`: pi sets it first, and the wire key order follows field order.
    response_id: str | None = None
    # Token usage and its cost, when the service reports token counts. The cost is the model's catalog price,
    # or the billed amount (`cost.total_from_provider`) when the service reports one, such as OpenRouter.
    usage: Usage | None = None
    error_message: str | None = None


@dataclass(slots=True)
class ClassifierOptions(ProviderRequestOptions):
    # Divides the answer logits by this value before they are normalized into
    # probabilities. Values above 1 soften the distribution; values below 1
    # sharpen it. Must be positive. APIs that cannot apply it ignore it.
    temperature: float | None = None
    # Optional session identifier.
    session_id: str | None = None


class ProviderClassifier(Protocol):
    """The uniform contract implemented by classifier API modules."""

    async def classify(
        self, model: ClassifierModel, context: ClassifierContext, options: ClassifierOptions | None = None
    ) -> ClassifierResult: ...
