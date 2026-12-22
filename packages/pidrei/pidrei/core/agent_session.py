"""Mirror of pi coding-agent src/core/agent-session.ts.

AgentSession - core abstraction for agent lifecycle and session management,
shared between all run modes (print, rpc; interactive is Phase 4). It
encapsulates agent state access, event subscription with automatic session
persistence, model and thinking-level management, compaction (manual and
auto), bash execution, and tree navigation. Modes add their own I/O layer.

pi's six AbortController scopes map to named CancelTokens: prompt (owned by
the Agent), compaction, auto-compaction, branch-summary, retry, and bash.

export_to_html landed with the Phase 4 export-html slice; export_to_jsonl
is here.
"""

import base64
import copy
import os
import re
import sys
import threading
import traceback
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime
from typing import Any, Literal

import tonio.colored as tonio
from tonio.colored import fs, sync as tonio_sync
from tonio.colored.exceptions import CancelledError

from pidrei_agent.agent import Agent
from pidrei_agent.agent_loop import RunToolCallOptions, run_tool_call
from pidrei_agent.types import (
    AfterToolCallContext,
    AfterToolCallResult,
    AgentContext,
    AgentEndEvent,
    AgentEvent,
    AgentLoopTurnUpdate,
    AgentRequestUpdate,
    AgentTool,
    AgentToolCallOutcome,
    AgentToolResult,
    AgentTurnContext,
    AgentTurnDecision,
    BeforeToolCallContext,
    BeforeToolCallResult,
    MessageEndEvent as AgentMessageEndEvent,
    MessageStartEvent as AgentMessageStartEvent,
    PrepareNextTurnContext,
    PrepareRequestContext,
)
from pidrei_ai.registry import clamp_thinking_level, get_supported_thinking_levels, models_are_equal
from pidrei_ai.types import (
    AssistantMessage,
    ImageContent,
    Model,
    ModelImageResizeOptions,
    SystemMessage,
    TextContent,
    ToolCall,
    Usage,
    UserMessage,
)
from pidrei_ai.utils.overflow import is_context_overflow, is_recoverable_length
from pidrei_ai.utils.retry import RetryCallbacks, RetryPolicy, is_retryable_assistant_error, retry_delay_ms
from pidrei_ai.utils.session_resources import cleanup_session_resources
from pidrei_ai.utils.tasks import gather
from pidrei_ai.utils.text import content_text
from pidrei_ai.utils.transcript import get_current_system_message, get_current_tools
from pidrei_utils import clock
from pidrei_utils.cancel import CancelToken

from ..utils.frontmatter import strip_frontmatter
from ..utils.image_process import process_image
from ..utils.sleep import sleep
from ..utils.tool_result_images import normalize_tool_result_images
from .auth_guidance import format_no_api_key_found_message, format_no_model_selected_message
from .bash_executor import BashResult, execute_bash_with_operations
from .cache_warmer import CacheWarmer, CacheWarmingStatus
from .compaction import (
    CompactionPreparation,
    CompactionResult,
    CompactionSettings,
    calculate_context_tokens,
    collect_entries_for_branch_summary,
    compact as run_compact,
    estimate_context_tokens,
    estimate_projected_context_tokens,
    estimate_tokens,
    generate_branch_summary,
    prepare_compaction,
    should_compact,
)
from .defaults import DEFAULT_THINKING_LEVEL, THINKING_LEVEL_OPTIONS
from .extensions import ExtensionRunner, wrap_registered_tools
from .extensions.runner import emit_session_shutdown_event
from .extensions.types import (
    AgentActivityOutcome,
    BoundaryContextPreview,
    ExtensionError,
    ToolAnnotations,
    ToolExposure,
    ToolLoadout,
    ToolNamespace,
    ToolReach,
    UsageRecord,
)
from .mcp_servers import create_tool_name_matcher, is_mcp_tool_name
from .messages import BashExecutionMessage, CustomMessage, convert_to_llm
from .model_registry import ModelRegistry
from .model_runtime import ModelRuntimeAuthOverrides
from .nested_tool_calls import ExecuteToolOptions, NestedCallScope, NestedToolCallRunner
from .prompt_templates import expand_prompt_template
from .session_manager import SessionManager, SessionProjection, get_latest_compaction_entry
from .settings_manager import DEFAULT_TOOL_NAMES, CacheWarmingMode, apply_tool_modifiers
from .source_info import BUILTIN_PATH_PREFIX, create_synthetic_source_info, is_synthetic_path
from .system_prompt import (
    BuildSystemPromptOptions,
    NormalizedBuildSystemPromptOptions,
    SystemPromptModel,
    build_system_prompt,
    build_system_prompt_sections,
    diff_system_prompt_sections,
    normalize_build_system_prompt_options,
)
from .tools import create_all_tool_definitions, create_local_bash_operations
from .tools.tool_definition_wrapper import create_tool_definition_from_agent_tool
from .virtual_models import (
    VIRTUAL_MODEL_STATE_ENTRY,
    RoutedResponse,
    find_latest_response,
    get_branch_selection,
    get_virtual_model_state,
    is_same_state,
    is_virtual_model,
)


@dataclass(slots=True, frozen=True)
class _QueuedUserMessageWithImages(UserMessage):
    """A queued user message whose images are normalized when it is delivered.

    pi marks such messages in a `WeakSet` and normalizes them in place at
    `message_start`. Messages are frozen here, so the class is the mark: it lives
    exactly as long as the message, and `message_start` replaces the message with a
    plain, normalized `UserMessage` (`_normalize_queued_message_images`)."""


class _NestedToolCallHost:
    """The session side of `ctx.execute_tool()` (pi's inline `NestedToolCallHost`).

    Nested `tool_execution_*` events go through `Agent.observe`: the run's
    dispatcher delivers them to the session's listener in one serialized
    stream with the loop's own events (0.99.1 delta port)."""

    __slots__ = ("_session",)

    def __init__(self, session: AgentSession):
        self._session = session

    def get_tools(self) -> list[AgentTool]:
        return self._session._get_callable_tools()

    def is_sequential(self) -> bool:
        return self._session.agent.tool_execution == "sequential"

    def run_tool_call(
        self,
        tool_call: Any,
        parent_tool_call_id: str,
        scope: NestedCallScope,
        cancel: CancelToken | None,
        on_update: Callable[[Any], Awaitable[None]],
    ) -> Awaitable[AgentToolCallOutcome]:
        return self._session._run_nested_tool_call(tool_call, parent_tool_call_id, scope, cancel, on_update)

    def emit(self, event: AgentEvent) -> Awaitable[None]:
        return self._session.agent.observe(event)


def _with_parent_tool_call_id(payload: dict[str, Any], event: Any) -> dict[str, Any]:
    """Nested calls' `tool_execution_*` events carry `parentToolCallId`; the loop's own do not."""
    if event.parent_tool_call_id is not None:
        payload["parentToolCallId"] = event.parent_tool_call_id
    return payload


def _with_description(tool: AgentTool, description: str) -> AgentTool:
    """pi: `{ ...tool, description }` — the declared copy of an active tool."""
    declared = copy.copy(tool)
    declared.description = description
    return declared


def _iso_to_epoch_ms(timestamp: Any) -> float:
    try:
        return datetime.fromisoformat(timestamp).timestamp() * 1000
    except TypeError, ValueError:
        return float("nan")


# ============================================================================
# Skill Block Parsing
# ============================================================================


@dataclass(slots=True)
class ParsedSkillBlock:
    """Parsed skill block from a user message."""

    name: str
    location: str
    content: str
    user_message: str | None


_SKILL_BLOCK_RE = re.compile(r'^<skill name="([^"]+)" location="([^"]+)">\n([\s\S]*?)\n</skill>(?:\n\n([\s\S]+))?$')


def parse_skill_block(text: str) -> ParsedSkillBlock | None:
    """Parse a skill block from message text. Returns None if absent."""
    match = _SKILL_BLOCK_RE.match(text)
    if not match:
        return None
    user_message = (match.group(4) or "").strip() or None
    return ParsedSkillBlock(
        name=match.group(1), location=match.group(2), content=match.group(3), user_message=user_message
    )


# ============================================================================
# Session-specific events extending the core AgentEvent
# ============================================================================


@dataclass(slots=True)
class SessionAgentEndEvent:
    """agent_end enriched with the session's retry decision."""

    messages: list[Any]
    will_retry: bool
    type: Literal["agent_end"] = "agent_end"


@dataclass(slots=True)
class AgentSettledEvent:
    # Whether the run ended because it was aborted, for example with Escape.
    aborted: bool
    type: Literal["agent_settled"] = "agent_settled"


@dataclass(slots=True)
class QueueUpdateEvent:
    steering: list[str]
    follow_up: list[str]
    type: Literal["queue_update"] = "queue_update"


@dataclass(slots=True)
class CompactionStartEvent:
    reason: str  # "manual" | "threshold" | "overflow"
    type: Literal["compaction_start"] = "compaction_start"


@dataclass(slots=True)
class EntryAppendedEvent:
    entry: dict[str, Any]
    type: Literal["entry_appended"] = "entry_appended"


@dataclass(slots=True)
class SessionInfoChangedEvent:
    name: str | None
    type: Literal["session_info_changed"] = "session_info_changed"


@dataclass(slots=True)
class ThinkingLevelChangedEvent:
    level: str
    type: Literal["thinking_level_changed"] = "thinking_level_changed"


@dataclass(slots=True)
class CompactionEndEvent:
    reason: str
    result: CompactionResult | None
    aborted: bool
    will_retry: bool
    error_message: str | None = None
    type: Literal["compaction_end"] = "compaction_end"


@dataclass(slots=True)
class AutoRetryStartEvent:
    attempt: int
    max_attempts: int
    delay_ms: float
    error_message: str
    type: Literal["auto_retry_start"] = "auto_retry_start"


@dataclass(slots=True)
class AutoRetryEndEvent:
    success: bool
    attempt: int
    final_error: str | None = None
    type: Literal["auto_retry_end"] = "auto_retry_end"


@dataclass(slots=True)
class SummarizationRetryScheduledEvent:
    attempt: int
    max_attempts: int
    delay_ms: float
    error_message: str
    type: Literal["summarization_retry_scheduled"] = "summarization_retry_scheduled"


@dataclass(slots=True)
class SummarizationRetryAttemptStartEvent:
    source: str  # "branchSummary" | "compaction"
    reason: str | None = None  # compaction only: "manual" | "threshold" | "overflow"
    type: Literal["summarization_retry_attempt_start"] = "summarization_retry_attempt_start"


@dataclass(slots=True)
class SummarizationRetryFinishedEvent:
    type: Literal["summarization_retry_finished"] = "summarization_retry_finished"


@dataclass(slots=True)
class BashExecutionUpdateEvent:
    delta: str
    id: str | None = None
    type: Literal["bash_execution_update"] = "bash_execution_update"


AgentSessionEventListener = Callable[[Any], None]


def _without_first(listeners: tuple, listener) -> tuple:
    """`listeners` minus the first occurrence of `listener` (pi's
    `indexOf` + `splice`: a listener subscribed twice unsubscribes once)."""
    if listener not in listeners:
        return listeners
    index = listeners.index(listener)
    return listeners[:index] + listeners[index + 1 :]


# ============================================================================
# Types
# ============================================================================


def _without_deleted_headers(headers: dict[str, Any] | None) -> dict[str, str] | None:
    if headers is None:
        return None
    return {key: value for key, value in headers.items() if value is not None}


@dataclass(slots=True)
class ScopedModel:
    model: Model
    thinking_level: str | None = None


@dataclass(slots=True, kw_only=True)
class AgentSessionConfig:
    agent: Agent
    session_manager: Any
    settings_manager: Any
    cwd: str
    # Resource loader for extensions, skills, prompts, themes, context files, system prompt
    resource_loader: Any
    # Canonical model/auth runtime used by coding-agent internals.
    model_runtime: Any
    # Models to cycle through (from --models flag)
    scoped_models: list[ScopedModel] | None = None
    # SDK custom tools registered outside extensions
    custom_tools: list[Any] | None = None
    # Keeps the prompt cache entry of the last session request warm.
    cache_warmer: CacheWarmer | None = None
    # Initial active built-in tool names. Default: [read, bash, edit, write]
    initial_active_tool_names: list[str] | None = None
    # Whether the initial tools come from the `defaultTools` setting. When true, a resumed session
    # replaces them with the loadout its transcript records, with `default_tool_modifiers` applied,
    # and reload activates tools newly added to the setting. Tools removed from it stay active.
    uses_default_tools: bool = False
    # `+name`/`-name` entries applied on top of the `defaultTools` setting, from `--tools`. Reload
    # applies them to the reloaded setting too, so a removed tool stays removed.
    default_tool_modifiers: list[str] | None = None
    # Optional allowlist of tool names or patterns (`*` matches any characters). When provided, only
    # matching tools are exposed. A non-empty list without `mcp__` entries also keeps MCP tools
    # registered for codemode and tool_search; only tool_search can declare them. An empty list
    # exposes no tools.
    allowed_tool_names: list[str] | None = None
    # Optional denylist of tool names or patterns. When provided, matching tools are not exposed.
    excluded_tool_names: list[str] | None = None
    # Override base tools (useful for custom runtimes).
    base_tools_override: dict[str, AgentTool] | None = None
    # Mutable ref used by the Agent stream fn to access the current ExtensionRunner
    extension_runner_ref: Any = None
    # Session start event metadata emitted when extensions bind to this runtime.
    session_start_event: dict[str, Any] | None = None
    # The agent's stream function when it resolves auth through `model_runtime` itself, as the one
    # create_agent_session installs. Summaries sent through it must not pass pre-resolved
    # credentials: the runtime would take them as an explicit API key instead of the stored OAuth
    # login (pi #11520). pi records it in a module-level WeakMap; here the session holds it.
    runtime_stream_function: Any = None


@dataclass(slots=True, kw_only=True)
class ExtensionBindings:
    ui_context: Any = None
    mode: str | None = None
    command_context_actions: dict[str, Any] | None = None
    abort_handler: Callable[[], None] | None = None
    shutdown_handler: Callable[[], None] | None = None
    on_error: Callable[[Any], None] | None = None


type QueuedInputDisposition = Literal["handled", "queued"]
type PromptDisposition = Literal["handled", "queued", "started"]


@dataclass(slots=True, kw_only=True)
class PromptOptions:
    """Options for AgentSession.prompt()."""

    # Whether to dispatch extension commands and expand skill commands and
    # prompt templates (default: True)
    expand_prompt_templates: bool = True
    # Image attachments
    images: list[ImageContent] | None = None
    # When streaming, how to queue: "steer" (interrupt) or "followUp" (wait).
    streaming_behavior: str | None = None
    # Source of input for extension input event handlers.
    source: str = "interactive"
    # Internal hook used by RPC mode to observe how an accepted prompt was
    # dispatched. Not called if the prompt is rejected.
    preflight_result: Callable[[PromptDisposition], None] | None = None


@dataclass(slots=True)
class ModelCycleResult:
    model: Model
    thinking_level: str
    # Whether cycling through scoped models (--models flag) or all available
    is_scoped: bool


@dataclass(slots=True)
class SessionTokens:
    input: int
    output: int
    cache_read: int
    cache_write: int
    total: int


@dataclass(slots=True)
class ContextUsage:
    tokens: int | None
    context_window: int
    percent: float | None


@dataclass(slots=True)
class SessionStats:
    """Session statistics for /session command."""

    session_file: str | None
    session_id: str
    user_messages: int
    assistant_messages: int
    tool_calls: int
    tool_results: int
    total_messages: int
    tokens: SessionTokens
    cost: float
    context_usage: ContextUsage | None = None


@dataclass(slots=True)
class ToolInfo:
    name: str
    description: str
    parameters: dict[str, Any]
    prompt_guidelines: list[str] | None
    source_info: Any
    exposure: ToolExposure = "direct"
    namespace: ToolNamespace | None = None
    annotations: ToolAnnotations | None = None
    reaches_tools: Callable[[dict[str, Any]], Awaitable[ToolReach]] | None = None
    output_schema: dict[str, Any] | None = None


@dataclass(slots=True, frozen=True)
class _ToolLoadoutEpoch:
    """The active tools as declared to the model and the declarations requests
    leave out, published together (pi writes them as two fields; a request
    prepared in parallel must never see one without the other). Readers pin it
    with one attribute read."""

    tools: tuple[AgentTool, ...] = ()
    hidden_declarations: frozenset[str] = frozenset()


@dataclass(slots=True)
class _ToolDefinitionEntry:
    definition: Any
    source_info: Any


@dataclass(slots=True)
class NavigateTreeResult:
    cancelled: bool
    editor_text: str | None = None
    aborted: bool | None = None
    summary_entry: dict[str, Any] | None = None


def _estimate_messages_tokens(messages: list[Any]) -> int:
    return sum(estimate_tokens(message) for message in messages)


@dataclass(frozen=True, slots=True)
class TreeNavigationTarget:
    """Where the leaf moves when the tree is navigated to an entry."""

    # New leaf, or None for the root
    new_leaf_id: str | None
    # Text of a selected user or custom message, put back in the editor
    editor_text: str | None = None


def resolve_tree_navigation_target(entry: dict[str, Any]) -> TreeNavigationTarget:
    """Resolve where the leaf moves when navigating the tree to an entry. A user or custom message
    moves the leaf to its parent and returns its text for the editor; any other entry becomes the leaf."""
    if entry.get("type") == "message" and getattr(entry.get("message"), "role", None) == "user":
        return TreeNavigationTarget(
            new_leaf_id=entry.get("parentId"), editor_text=content_text(entry["message"].content, "")
        )
    if entry.get("type") == "custom_message":
        return TreeNavigationTarget(
            new_leaf_id=entry.get("parentId"), editor_text=content_text(entry.get("content"), "")
        )
    return TreeNavigationTarget(new_leaf_id=entry["id"])


def _compaction_settings_from(settings: dict[str, Any]) -> CompactionSettings:
    return CompactionSettings(
        enabled=settings["enabled"],
        reserve_tokens=settings["reserve_tokens"],
        keep_recent_tokens=settings["keep_recent_tokens"],
    )


def _retry_policy_from(settings: dict[str, Any]) -> RetryPolicy:
    return RetryPolicy(
        enabled=settings["enabled"],
        max_retries=settings["max_retries"],
        base_delay_ms=settings["base_delay_ms"],
        max_agent_delay_ms=settings["max_agent_delay_ms"],
    )


# ============================================================================
# Constants
# ============================================================================

# ============================================================================
# AgentSession
# ============================================================================


def _get_next_cycle_index(current_index: int, length: int, direction: str) -> int | None:
    """Index of the model to cycle to, or None when there is nothing to switch to.
    When the current model is not in the list (current_index -1), forward picks the first
    entry and backward the last, so a one-entry list still selects its only model."""
    if length == 0:
        return None
    if current_index == -1:
        return 0 if direction == "forward" else length - 1
    if length == 1:
        return None
    return (current_index + 1) % length if direction == "forward" else (current_index - 1 + length) % length


class AgentSession:
    def __init__(self, config: AgentSessionConfig):
        self.agent = config.agent
        self.session_manager = config.session_manager
        self.settings_manager = config.settings_manager

        self._scoped_models: list[ScopedModel] = config.scoped_models or []
        # One model change at a time (spec/ui-island.md, the guards): repeated
        # `set_model` / `cycle_model` calls (Ctrl+P pressed twice, Enter on the
        # selector twice) apply in turn instead of reading the same current
        # model. The model_select event is emitted after it, so an extension
        # reacting to it may change the model again.
        self._model_change_lock = tonio_sync.Lock()

        # Event subscription state
        self._unsubscribe_agent: Callable[[], None] | None = None
        # Subscribed and unsubscribed from any task while `_emit` iterates:
        # a copy-on-write tuple, replaced under the guard.
        self._event_listeners: tuple[AgentSessionEventListener, ...] = ()
        self._event_listeners_guard = threading.Lock()
        self._is_agent_run_active = False
        # Prompts in their preflight (input hooks, template expansion, auth checks), which
        # tree navigation waits out (#9154). Under `_state_guard`, with the navigation
        # marker `_branch_summary_cancel` (see `prompt` and `navigate_tree`).
        self._prompt_preflight_count = 0
        # Set by abort() while a run is active; the post-run loop checks it so a retry,
        # compaction continuation or queued-message continuation cannot outlive the abort.
        self._agent_run_abort_requested = False
        # Bumped by every abort, run or not. An operation that publishes its cancel
        # token after an await captures it first, so an abort landing before the
        # token exists is still seen (`_run_auto_compaction`).
        self._abort_generation = 0
        self._idle_wait_event: tonio.Event | None = None
        self._state_guard = threading.RLock()
        # Serializes run activation against the idle-path writers (`record_bash_result`,
        # `_append_custom_message_when_idle`): their "no run is active" decision and the
        # persist + `_refresh_finalized_context()` that follows it span an await, and a
        # run starting inside that window would have its transcript rebound under it.
        self._run_admission = tonio_sync.Lock()
        # Makes `_refresh_finalized_context` compute-and-rebind atomic, so two writers
        # refreshing concurrently cannot publish an older projection last.
        self._finalized_context_guard = threading.Lock()

        # Pending steering/follow-up messages tracked for UI display.
        self._steering_messages: list[str] = []
        self._follow_up_messages: list[str] = []
        # pi changes a display list and the agent's queue in one synchronous step.
        # This makes each such pair one section: queueing (append the text, post the
        # message), clearing (take and rebind the lists, post the clear) and the
        # delivered text's removal at `message_start`. Sync sections only; it is the
        # inner lock when `_state_guard` is held, and nothing inside takes another.
        self._queued_input_guard = threading.Lock()
        # Messages queued to be included with the next user prompt as context.
        self._pending_next_turn_messages: list[CustomMessage] = []
        # Context-only custom messages queued during a run, flushed once the
        # current turn's tool results are in.
        self._pending_custom_messages: list[CustomMessage] = []

        # Compaction state
        self._compaction_cancel: CancelToken | None = None
        self._auto_compaction_cancel: CancelToken | None = None
        self._overflow_recovery_attempted = False

        # Branch summarization state
        self._branch_summary_cancel: CancelToken | None = None

        # Retry state
        self._retry_cancel: CancelToken | None = None
        self._retry_attempt = 0
        # Failed response that the next request repeats, set by auto-retry and overflow recovery. The
        # retry is routed with it as `failed`, since the context no longer contains it. Taken under
        # `_state_guard` (`_take_failed_response`).
        self._failed_response: AssistantMessage | None = None

        # Bash execution state
        self._bash_cancels: set[CancelToken] = set()
        self._pending_bash_messages: list[BashExecutionMessage] = []

        # Extension system
        self._extension_runner: ExtensionRunner | None = None
        self._turn_index = 0
        # State epochs (spec/concurrency.md): pi's `WeakMap<message, entryId>` and
        # `WeakSet<message>` become run-scoped strong tables keyed by id(). They hold only
        # messages persisted or dispatched during the current prompt-loop iteration (strong
        # refs pin each id for the run) and are cleared when it ends; older messages resolve
        # through the positional projection walk in `_find_persisted_message_entry_id`.
        # Written on the dispatcher (message_end) and read on the loop task after the fused
        # emit, which orders the two.
        self._entry_ids_by_message: dict[int, tuple[Any, str]] = {}
        self._boundary_dispatched_messages: dict[int, Any] = {}
        # pi's message_end replacement mutates the message in place, so the loop's own
        # reference sees it; pidrei swaps objects, so loop-held originals resolve here.
        self._message_replacements: dict[int, tuple[Any, Any]] = {}
        self._last_activity_outcome: AgentActivityOutcome = "completed"
        self._is_before_settle = False
        self._abort_during_before_settle = False
        self._is_emitting_agent_settled = False
        self._deferred_settled_actions: list[Callable[[], Awaitable[None]]] = []
        # Set (under `_state_guard`) when the run stops taking queued input, right
        # before its final queue check; set and cleared when the run reopens or has
        # settled. See `_close_run_input`.
        self._run_input_closed: tonio.Event | None = None

        self._resource_loader = config.resource_loader
        self._custom_tools: list[Any] = config.custom_tools or []
        self._base_tool_definitions: dict[str, Any] = {}
        self._cwd = config.cwd
        self._extension_runner_ref = config.extension_runner_ref
        self._initial_active_tool_names = config.initial_active_tool_names
        self._uses_default_tools = config.uses_default_tools
        self._default_tool_modifiers: list[str] = list(config.default_tool_modifiers or [])
        # Matches the `--tools` entries: tool names or patterns.
        self._allowed_tools: Callable[[str], bool] | None = None
        # Whether the allowlist filters MCP tools: it is empty (`--no-tools`) or names an MCP tool
        # (`mcp__*`). Otherwise it keeps MCP tools registered for codemode and tool_search.
        self._allowlist_filters_mcp = False
        if config.allowed_tool_names is not None:
            self._allowed_tools = create_tool_name_matcher(config.allowed_tool_names)
            self._allowlist_filters_mcp = len(config.allowed_tool_names) == 0 or any(
                entry.startswith("mcp__") for entry in config.allowed_tool_names
            )
        self._excluded_tools = (
            create_tool_name_matcher(config.excluded_tool_names) if config.excluded_tool_names is not None else None
        )
        self._base_tools_override = config.base_tools_override
        self._session_start_event = (
            config.session_start_event
            if config.session_start_event is not None
            else {"type": "session_start", "reason": "startup"}
        )
        self._extension_ui_context: Any = None
        self._extension_mode = "print"
        self._extension_command_context_actions: dict[str, Any] | None = None
        self._extension_abort_handler: Callable[[], None] | None = None
        self._extension_shutdown_handler: Callable[[], None] | None = None
        self._extension_error_listener: Callable[[Any], None] | None = None
        self._extension_error_unsubscriber: Callable[[], None] | None = None
        # Set by bind_extensions(): reload() restarts extensions only if the host started them.
        self._extensions_bound = False

        self._model_runtime = config.model_runtime
        self._runtime_stream_function = config.runtime_stream_function
        self._cache_warmer = config.cache_warmer
        if self._cache_warmer is not None:
            self._cache_warmer.on_warmed = lambda entry: self._emit(EntryAppendedEvent(entry=entry))

        # Tool registry for extension getTools/setTools
        self._tool_registry: dict[str, AgentTool] = {}
        # Active tools as declared to the model plus the declarations requests
        # leave out, from `prepare_loadout` hooks (`_apply_tool_loadout`).
        self._tool_loadout = _ToolLoadoutEpoch()
        # pi rebuilds the registry and applies a loadout on one thread; here an
        # extension can set active tools from a parallel tool while a refresh
        # rebinds `_tool_registry` and `_tool_definitions`. The rebind, a
        # loadout (computed from both, published with `agent.state.tools`), and
        # the callable-tools read each run under this. Sync sections only.
        self._tool_loadout_guard = threading.RLock()
        # Runs `ctx.execute_tool()` calls. pi creates it on the first call;
        # here nested calls of parallel tools could race that creation (and
        # each runner would have its own exclusive queue), so it exists from
        # the start.
        self._nested_tool_calls = NestedToolCallRunner(_NestedToolCallHost(self))
        self._tool_definitions: dict[str, _ToolDefinitionEntry] = {}
        # Tools of the restored or reloaded loadout that are not registered yet,
        # such as tools of MCP servers that are still connecting. They are
        # activated when they are registered, and dropped when
        # `set_active_tools_by_name()` deactivates a tool of that loadout or the
        # next agent run starts. Under `_tool_loadout_guard`. A dict, for pi's
        # insertion-ordered Set: the order is the order they are declared in.
        self._pending_tool_names: dict[str, None] = {}
        # The restored or reloaded loadout that `_pending_tool_names` belongs to.
        # Under `_tool_loadout_guard`.
        self._restored_tool_names: set[str] = set()
        self._tool_prompt_snippets: dict[str, str] = {}
        self._tool_prompt_guidelines: dict[str, list[str]] = {}

        self._base_system_prompt_options: NormalizedBuildSystemPromptOptions = normalize_build_system_prompt_options(
            BuildSystemPromptOptions(cwd=self._cwd)
        )
        # Prompt options after before_agent_start mutations for the active run.
        self._run_system_prompt_options: NormalizedBuildSystemPromptOptions | None = None

        # Track last assistant message for auto-compaction check
        self._last_assistant_message: AssistantMessage | None = None

        # Always subscribe to agent events for internal handling
        # (session persistence, extensions, auto-compaction, retry logic)
        self._unsubscribe_agent = self.agent.subscribe(self._handle_agent_event)
        self._install_agent_tool_hooks()
        self._install_agent_next_turn_refresh()
        self._install_agent_request_projection()
        self._install_agent_boundary_hooks()
        self._install_hidden_declarations_projection()
        self._install_agent_forced_prompt_projection()

        self._build_runtime(
            active_tool_names=self._initial_active_tool_names,
            include_all_extension_tools=True,
        )
        if self._uses_default_tools:
            self._restore_tools_from_transcript(self._default_tool_modifiers)

    @property
    def model_runtime(self) -> Any:
        return self._model_runtime

    async def _get_required_request_auth(self, model: Model, cancel: CancelToken | None = None) -> dict[str, Any]:
        try:
            result = await self._model_runtime.get_auth(model, ModelRuntimeAuthOverrides(cancel=cancel))
        except Exception as error:
            cause = error.__cause__
            if isinstance(cause, Exception) and str(cause) == "authHeader requires a resolved API key":
                raise Exception(format_no_api_key_found_message(model.provider))
            if str(error) == "authHeader requires a resolved API key":
                raise Exception(format_no_api_key_found_message(model.provider))
            raise
        if result is not None and (result.auth.api_key or result.auth.headers):
            return {
                "model": dataclass_replace(model, base_url=result.auth.base_url) if result.auth.base_url else model,
                "api_key": result.auth.api_key,
                "headers": _without_deleted_headers(result.auth.headers),
                "env": dict(result.env) if result.env is not None else None,
            }

        if self._model_runtime.is_using_oauth(model.provider):
            raise Exception(
                f'Authentication failed for "{model.provider}". '
                "Credentials may have expired or network is unavailable. "
                f"Run '/login {model.provider}' to re-authenticate."
            )
        raise Exception(format_no_api_key_found_message(model.provider))

    async def _get_summarization_request_auth(
        self, selected_model: Model, cancel: CancelToken | None = None
    ) -> dict[str, Any]:
        """Auth for summarization requests, plus the model and thinking level to send them with.

        A credential-resolved `base_url` (GitHub Copilot Business/Enterprise)
        must reach the request, so the resolved model comes back with it applied
        (pi #6768). A cancelled `cancel` propagates instead of degrading to
        unauthenticated.
        """
        # Route a virtual model first: summaries size their input and output from the model they get.
        if is_virtual_model(selected_model):
            route = await self._model_runtime.resolve_model(
                selected_model,
                convert_to_llm(self.messages),
                reason="direct",
                thinking_level=self.thinking_level,
                cancel=cancel,
            )
            model, thinking_level = route.model, route.thinking_level
        else:
            model, thinking_level = selected_model, self.thinking_level
        unauthenticated = {
            "model": model,
            "api_key": None,
            "headers": None,
            "env": None,
            "thinking_level": thinking_level,
        }
        # The runtime resolves auth once, as for normal prompts. A replaced stream function gets
        # resolved credentials again.
        if self._runtime_stream_function is not None and self.agent.stream_function is self._runtime_stream_function:
            return unauthenticated
        try:
            result = await self._model_runtime.get_auth(model, ModelRuntimeAuthOverrides(cancel=cancel))
            if result is None:
                return unauthenticated
            return {
                "model": dataclass_replace(model, base_url=result.auth.base_url) if result.auth.base_url else model,
                "api_key": result.auth.api_key,
                "headers": _without_deleted_headers(result.auth.headers),
                "env": dict(result.env) if result.env is not None else None,
                "thinking_level": thinking_level,
            }
        except Exception:
            if cancel is not None and cancel.cancelled:
                raise
            return unauthenticated

    def _model_for_message(self, message: AssistantMessage) -> Model | None:
        """The model whose limits apply to `message`, or None when the message
        came from another model. Under a virtual selection, that is the physical
        model that produced it."""
        model = self.model
        if model is not None and is_virtual_model(model):
            return self._model_runtime.get_physical_model(message.provider, message.model)
        return model if model is not None and model.provider == message.provider and model.id == message.model else None

    async def _record_selection(self) -> None:
        """Record the live model and thinking level on the current branch, so a resume restores them."""
        branch = self.session_manager.get_branch()
        await self._record_model_selection(branch)
        await self._record_thinking_level(branch)

    async def _record_model_selection(self, branch: list[dict[str, Any]]) -> None:
        """Record the model on the current branch when the branch implies another
        one. Tree navigation can leave the latest `model_change` on another branch;
        responses cannot record a virtual selection because they name physical
        models. Responses do record a physical selection unless the branch holds a
        virtual one; checking a physical selection against responses would record
        it on every prompt while `prepare_request` redirects to another model.

        pi compares and appends in one synchronous step. Here the append suspends
        on the session manager, and `set_model` can change the live model and
        append its own `model_change` meanwhile, leaving the older model last on
        the branch. So the branch is read again after each append, and the live
        model recorded again while they differ."""
        get_model = self._model_runtime.get_model
        while True:
            model = self.model
            if model is None:
                return
            recorded = get_branch_selection(branch, get_model)
            if recorded is None or recorded == (model.provider, model.id):
                return
            recorded_model = get_model(*recorded)
            if not is_virtual_model(model) and not (recorded_model is not None and is_virtual_model(recorded_model)):
                return
            await self.session_manager.append_model_change(model.provider, model.id)
            branch = self.session_manager.get_branch()

    async def _record_thinking_level(self, branch: list[dict[str, Any]]) -> None:
        """Record the thinking level on the current branch when the branch implies
        another one (#11451). Tree navigation can leave the latest
        `thinking_level_change` on another branch. The recorded level is compared
        after clamping to the current model, so a level clamped on resume (e.g.
        `xhigh` running as `high`) is not recorded over the requested one.

        pi compares and appends in one synchronous step. Here the append suspends
        on the session manager, and `set_thinking_level` can change the live level
        meanwhile, leaving the older level last on the branch. So the branch is read
        again after each append, and the live level recorded again while they differ."""
        while True:
            recorded = next((entry for entry in reversed(branch) if entry.get("type") == "thinking_level_change"), None)
            if recorded is None:
                return
            recorded_level = recorded["thinkingLevel"]
            available_levels = self.get_available_thinking_levels()
            effective = (
                recorded_level
                if recorded_level in available_levels
                else self._clamp_thinking_level(recorded_level, available_levels)
            )
            level = self.thinking_level
            if effective == level:
                return
            await self.session_manager.append_thinking_level_change(level)
            branch = self.session_manager.get_branch()

    def _limits_model(self) -> Model | None:
        """The model whose limits apply to the conversation."""
        routed = self.routed_model
        return routed.model if routed is not None else self.model

    def _install_agent_tool_hooks(self) -> None:
        """Install tool hooks once on the Agent instance.

        The callbacks read `self._extension_runner` at execution time, so
        extension reload swaps in the new runner without reinstalling hooks."""
        self.agent.before_tool_call = self._before_tool_call
        self.agent.after_tool_call = self._after_tool_call
        self.agent.missing_tool_error = lambda tool_call: self._direct_call_error(tool_call.name)

    def _direct_call_error(self, name: str) -> str | None:
        """The error text of the model's call of `name`, a tool the turn does
        not have: the first answer of the active tools' `direct_call_error`,
        with the loadout as it is now. None: the loop's `Tool <name> not found`.

        One hold of the guard: the active tools, the registry and the loadout
        are read as one state, while other calls of the batch may change them.
        A hook's error is reported after the hold: the UI's listener takes the
        UI state lock, and the input path takes that lock before this guard."""
        answer: str | None = None
        errors: list[ExtensionError] = []
        with self._tool_loadout_guard:
            # The registered tools: the agent's carry the descriptions `prepare_loadout` replaced.
            tools = [
                tool
                for tool in (self._tool_registry.get(active) for active in self.get_active_tool_names())
                if tool is not None
            ]
            loadout: ToolLoadout | None = None
            for tool in tools:
                entry = self._tool_definitions.get(tool.name)
                if entry is None or entry.definition.direct_call_error is None:
                    continue
                if loadout is None:
                    loadout = self._create_tool_loadout(tools)
                try:
                    answer = entry.definition.direct_call_error(name, loadout)
                    if answer is not None:
                        break
                except Exception as err:
                    errors.append(
                        ExtensionError(
                            extension_path=entry.source_info.path,
                            event="direct_call_error",
                            error=str(err),
                            stack=traceback.format_exc(),
                        )
                    )
        for error in errors:
            self._extension_runner.emit_error(error)
        return answer

    async def _before_tool_call(
        self, ctx: BeforeToolCallContext, _cancel: CancelToken | None = None, parent_tool_call_id: str | None = None
    ) -> BeforeToolCallResult | None:
        """`tool_call` handlers. `parent_tool_call_id` is set for calls another tool made."""
        runner = self._extension_runner
        if not runner.has_handlers("tool_call"):
            return None

        event: dict[str, Any] = {"type": "tool_call", "toolName": ctx.tool_call.name, "toolCallId": ctx.tool_call.id}
        if parent_tool_call_id:
            event["parentToolCallId"] = parent_tool_call_id
        event["input"] = ctx.args
        try:
            result = await runner.emit_tool_call(event)
        except Exception as err:
            if isinstance(err, Exception):
                raise
            raise Exception(f"Extension failed, blocking execution: {err}")
        if result is None:
            return None

        return BeforeToolCallResult(
            block=result.get("block"), reason=result.get("reason"), terminate=result.get("terminate")
        )

    async def _after_tool_call(
        self, ctx: AfterToolCallContext, _cancel: CancelToken | None = None, parent_tool_call_id: str | None = None
    ) -> AfterToolCallResult | None:
        """`tool_result` handlers and image normalization. `parent_tool_call_id` is set for calls another tool made."""
        runner = self._extension_runner
        hook_result: dict[str, Any] | None = None
        if runner.has_handlers("tool_result"):
            event: dict[str, Any] = {
                "type": "tool_result",
                "toolName": ctx.tool_call.name,
                "toolCallId": ctx.tool_call.id,
            }
            if parent_tool_call_id:
                event["parentToolCallId"] = parent_tool_call_id
            event["input"] = ctx.args
            event["content"] = ctx.result.content
            event["details"] = ctx.result.details
            if ctx.result.structured_content is not None:
                event["structuredContent"] = ctx.result.structured_content
            event["isError"] = ctx.is_error
            event["usage"] = ctx.result.usage
            hook_result = await runner.emit_tool_result(event)

        # pi's `hookResult?.content ?? result.content ?? []`: an empty list from the hook replaces the content.
        content = hook_result.get("content") if hook_result is not None else None
        if content is None:
            content = ctx.result.content if ctx.result.content is not None else []
        # Runs after the extension hook so images injected or replaced by
        # extensions are normalized too.
        normalized_content = await normalize_tool_result_images(
            content,
            auto_resize_images=self.settings_manager.get_image_auto_resize(),
            resize_options=self._model_image_resize_options(),
        )

        if hook_result is None and normalized_content is content:
            return None

        # The hook result already dropped structured content that replaced content no longer matches.
        structured_content = (
            hook_result.get("structuredContent") if hook_result is not None else ctx.result.structured_content
        )
        hook_result = hook_result or {}
        return AfterToolCallResult(
            content=normalized_content,
            details=hook_result.get("details"),
            structured_content=structured_content,
            is_error=hook_result.get("isError") if hook_result.get("isError") is not None else ctx.is_error,
            usage=hook_result.get("usage"),
        )

    async def _run_nested_tool_call(
        self,
        tool_call: Any,
        parent_tool_call_id: str,
        scope: NestedCallScope,
        cancel: CancelToken | None,
        on_update: Callable[[Any], Awaitable[None]],
    ) -> AgentToolCallOutcome:
        """Run a call that the tool call `parent_tool_call_id` made through
        `ctx.execute_tool()`. It goes through the agent's tool pipeline with the
        session's hooks, against the callable tools; the target runs bound to
        `scope`, so the calls it makes in turn land in the same record."""
        assistant_message = self._find_last_assistant_message()
        if assistant_message is None:
            return AgentToolCallOutcome(
                tool_call=tool_call,
                result=AgentToolResult(content=[TextContent(text="No assistant message issued this call")], details={}),
                is_error=True,
            )
        # Registry tools are all wrapped definitions (`_refresh_tool_registry`).
        tools = [
            tool.with_nested_scope(scope) if tool.name == tool_call.name else tool
            for tool in self._get_callable_tools()
        ]

        def before_tool_call(ctx: BeforeToolCallContext, hook_cancel: CancelToken | None = None):
            return self._before_tool_call(ctx, hook_cancel, parent_tool_call_id)

        def after_tool_call(ctx: AfterToolCallContext, hook_cancel: CancelToken | None = None):
            return self._after_tool_call(ctx, hook_cancel, parent_tool_call_id)

        return await run_tool_call(
            tool_call,
            RunToolCallOptions(
                tools=tools,
                assistant_message=assistant_message,
                context=AgentContext(messages=list(self.agent.state.messages), tools=list(self.agent.state.tools)),
                before_tool_call=before_tool_call,
                after_tool_call=after_tool_call,
                cancel=cancel,
                on_update=on_update,
            ),
        )

    def _execute_nested_tool_call(
        self, scope: NestedCallScope, name: str, args: Any, options: ExecuteToolOptions
    ) -> Awaitable[AgentToolCallOutcome]:
        """Backs `ctx.execute_tool()` for the call that owns `scope`."""
        return self._nested_tool_calls.execute(scope, name, args, options)

    def _exceeds_compaction_threshold(self, model: Model, projection: SessionProjection) -> bool:
        """Whether `projection`, the current session projection, exceeds the compaction threshold of `model`."""
        if model.context_window <= 0:
            return False
        return should_compact(
            estimate_projected_context_tokens(projection, self.session_manager.get_branch()).tokens,
            model.context_window,
            _compaction_settings_from(self.settings_manager.get_compaction_settings(self.model)),
        )

    async def _compact_before_next_assistant_response(self, context: AgentContext) -> AgentContext:
        projection = self.session_manager.build_session_projection()
        # A virtual selection is checked in prepare_request, against the model the request is routed to.
        model = self.model
        if model is None or is_virtual_model(model) or not self._exceeds_compaction_threshold(model, projection):
            return dataclass_replace(context, messages=list(projection.messages))

        await self._run_auto_compaction("threshold", False)
        return dataclass_replace(context, messages=list(self.session_manager.build_session_projection().messages))

    def _take_failed_response(self) -> AssistantMessage | None:
        with self._state_guard:
            failed = self._failed_response
            self._failed_response = None
            return failed

    def _install_agent_request_projection(self) -> None:
        previous_prepare_request = self.agent.prepare_request

        async def prepare(
            request: PrepareRequestContext, cancel: CancelToken | None
        ) -> tuple[AgentRequestUpdate | None, AgentContext, SessionProjection]:
            projection = self.session_manager.build_session_projection()
            canonical_context = dataclass_replace(
                request.context,
                messages=list(projection.messages),
                # Messages declare the provider-visible loadout; context.tools keeps executable
                # implementations. Read from the loadout epoch the hidden declarations come from.
                tools=list(self._tool_loadout.tools),
            )
            previous = (
                await previous_prepare_request(
                    dataclass_replace(
                        request,
                        context=canonical_context,
                        model=self.agent.state.model,
                        thinking_level=self.agent.state.thinking_level,
                    ),
                    cancel,
                )
                if previous_prepare_request is not None
                else None
            )
            context = previous.context if previous is not None and previous.context is not None else canonical_context
            return previous, context, projection

        async def prepare_request(request: PrepareRequestContext, cancel=None) -> AgentRequestUpdate:
            failed = self._take_failed_response()
            previous, context, projection = await prepare(request, cancel)
            model = previous.model if previous is not None and previous.model is not None else self.agent.state.model
            thinking_level = (
                previous.thinking_level
                if previous is not None and previous.thinking_level is not None
                else self.agent.state.thinking_level
            )
            if not is_virtual_model(model):
                return AgentRequestUpdate(context=context, model=model, thinking_level=thinking_level)

            # The selection stays in agent state; only this request uses the routed model. A routing
            # failure raises, which ends the run with an error response. Only messages the user wrote
            # start a turn; extension messages can follow them, e.g. from before_agent_start.
            messages = context.messages
            last_response = next(
                (index for index in range(len(messages) - 1, -1, -1) if messages[index].role == "assistant"), -1
            )
            user_turn = any(message.role == "user" for message in messages[last_response + 1 :])
            state = get_virtual_model_state(self.session_manager.get_branch(), model.provider, model.id)
            route = await self._model_runtime.resolve_model(
                model,
                convert_to_llm(messages),
                reason="retry" if failed is not None else "user" if user_turn else "continuation",
                thinking_level=thinking_level,
                cancel=cancel,
                failed=failed,
                state=state,
            )
            if route.state is not None and not is_same_state(route.state, state):
                data = {"provider": model.provider, "modelId": model.id, "state": route.state}
                entry = self.session_manager.get_entry(
                    await self.session_manager.append_custom_entry(VIRTUAL_MODEL_STATE_ENTRY, data)
                )
                if entry is not None:
                    self._emit(EntryAppendedEvent(entry=entry))
            # The route stands: the router already decided this request. The state entry does not change
            # the projection.
            if self._exceeds_compaction_threshold(route.model, projection):
                await self._run_auto_compaction("threshold", False)
                previous, context, projection = await prepare(request, cancel)
            return AgentRequestUpdate(context=context, model=route.model, thinking_level=route.thinking_level)

        self.agent.prepare_request = prepare_request

    async def _dispatch_turn_end_boundary(self, message: AssistantMessage, tool_results: list[Any]) -> bool:
        message = self._current_message(message)
        tool_results = [self._current_message(result) for result in tool_results]
        self._last_activity_outcome = (
            "aborted"
            if message.stop_reason == "aborted"
            else "error"
            if message.stop_reason == "error"
            else "completed"
        )
        message_entry_id = self._find_persisted_message_entry_id(message)
        if not self._extension_runner.has_handlers("turn_end"):
            return False
        if not message_entry_id:
            self._extension_runner.emit_error(
                ExtensionError(
                    extension_path="<boundary>",
                    event="turn_end",
                    error="turn_end could not resolve the persisted assistant entry ID",
                )
            )
            return False
        tool_result_entry_ids = [
            entry_id
            for entry_id in (self._find_persisted_message_entry_id(result) for result in tool_results)
            if entry_id
        ]

        def build_context(entries: list[dict[str, Any]]) -> Awaitable[BoundaryContextPreview]:
            return self._build_boundary_context(entries, "turn_end")

        boundary = await self._extension_runner.emit_boundary(
            {
                "type": "turn_end",
                "turnIndex": self._turn_index,
                "message": message,
                "toolResults": tool_results,
                "messageEntryId": message_entry_id,
                "toolResultEntryIds": tool_result_entry_ids,
                "outcome": self._last_activity_outcome,
            },
            build_context,
        )
        await self._commit_boundary_drafts(boundary.entries)
        if boundary.continue_ and not (await self._build_boundary_context([], "turn_end")).can_continue:
            self._report_invalid_boundary_continuation("turn_end")
            return False
        return boundary.continue_

    def _install_agent_boundary_hooks(self) -> None:
        previous_finish_turn = self.agent.finish_turn

        async def finish_turn(turn: AgentTurnContext, cancel=None) -> AgentTurnDecision | None:
            self._boundary_dispatched_messages[id(turn.message)] = turn.message
            extension_continue = await self._dispatch_turn_end_boundary(turn.message, turn.tool_results)
            previous_decision = await previous_finish_turn(turn, cancel) if previous_finish_turn is not None else None
            if previous_decision is not None and previous_decision.action == "end":
                return previous_decision
            if extension_continue or (previous_decision is not None and previous_decision.action == "continue"):
                return AgentTurnDecision("continue")
            return None

        self.agent.finish_turn = finish_turn

    def _install_agent_next_turn_refresh(self) -> None:
        previous_with_context = self.agent.prepare_next_turn_with_context
        if previous_with_context is None and self.agent.prepare_next_turn is not None:
            previous_plain = self.agent.prepare_next_turn

            async def adapted(_turn: PrepareNextTurnContext, cancel=None):
                return await previous_plain(cancel)

            previous_with_context = adapted

        async def prepare_next_turn_with_context(turn: PrepareNextTurnContext, cancel=None):
            context = await self._compact_before_next_assistant_response(turn.context)
            previous_snapshot = None
            if previous_with_context is not None:
                previous_snapshot = await previous_with_context(dataclass_replace(turn, context=context), cancel)
            next_context = (
                previous_snapshot.context if previous_snapshot is not None and previous_snapshot.context else context
            )
            # One read of each published value: both are rebound from other tasks.
            base_options = self._base_system_prompt_options
            run_options = self._run_system_prompt_options
            if run_options is None:
                run_options = base_options
            options = normalize_build_system_prompt_options(
                dataclass_replace(
                    run_options,
                    selected_tools=self.get_active_tool_names(),
                    tool_snippets={
                        **(base_options.tool_snippets or {}),
                        **(run_options.tool_snippets or {}),
                    },
                    tool_guidelines={
                        **(base_options.tool_guidelines or {}),
                        **(run_options.tool_guidelines or {}),
                    },
                )
            )
            update_message = self._prepare_prompt_and_tool_loadout(options, next_context.messages)
            # Keep session.system_prompt and ctx.get_system_prompt() in step with what the provider sees.
            self._run_system_prompt_options = options

            previous_messages = previous_snapshot.messages if previous_snapshot is not None else None
            return AgentLoopTurnUpdate(
                context=AgentContext(messages=next_context.messages, tools=list(self.agent.state.tools)),
                messages=[*(previous_messages or []), update_message]
                if update_message is not None
                else previous_messages,
                model=self.agent.state.model,
                thinking_level=self.agent.state.thinking_level,
            )

        self.agent.prepare_next_turn_with_context = prepare_next_turn_with_context

    # =========================================================================
    # Event Subscription
    # =========================================================================

    def _refresh_finalized_context(self) -> None:
        """Rebind the finalized transcript to the canonical session projection.

        pi also records every projected message's entry id here; the run-scoped
        table only holds messages persisted this run, and projected messages
        resolve through the positional walk (state epochs, option P)."""
        with self._finalized_context_guard:
            self.agent.state.messages = self.session_manager.build_session_projection().messages

    async def _apply_boundary_drafts(
        self, manager: SessionManager, drafts: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        appended: list[dict[str, Any]] = []
        for draft in drafts:
            draft_type = draft.get("type")
            if draft_type == "custom":
                entry_id = await manager.append_custom_entry(draft["customType"], draft.get("data"))
            elif draft_type == "custom_message":
                entry_id = await manager.append_custom_message_entry(
                    draft["customType"], draft["content"], draft["display"], draft.get("details")
                )
            elif draft_type == "context_edit":
                entry_id = await manager.append_context_edit(draft["targetId"], draft["replacement"])
            elif draft_type == "compaction":
                tokens_before = estimate_projected_context_tokens(
                    manager.build_session_projection(), manager.get_branch()
                ).tokens
                entry_id = await manager.append_compaction(
                    draft["summary"],
                    draft["firstKeptEntryId"],
                    tokens_before,
                    draft.get("details"),
                    True,
                    draft.get("usage"),
                )
            else:
                continue
            entry = manager.get_entry(entry_id)
            if entry is not None:
                appended.append(entry)
        return appended

    async def _create_boundary_preview_manager(self, drafts: list[dict[str, Any]]) -> SessionManager:
        header = self.session_manager.get_header()
        if header is None:
            raise Exception("Session header is missing")
        manager = SessionManager.in_memory(
            self._cwd, None, [dict(header), *(dict(entry) for entry in self.session_manager.get_branch())]
        )
        await self._apply_boundary_drafts(manager, drafts)
        return manager

    async def _get_pending_boundary_messages(self) -> list[Any]:
        return [*(await self.agent.peek_queued_messages()), *self._pending_custom_messages]

    async def _build_boundary_context(self, drafts: list[dict[str, Any]], boundary: str) -> BoundaryContextPreview:
        projection = (await self._create_boundary_preview_manager(drafts)).build_session_projection()
        pending_messages = await self._get_pending_boundary_messages()
        llm_messages = convert_to_llm(projection.messages)
        final_role = getattr(llm_messages[-1], "role", None) if llm_messages else None
        has_non_system_context = any(getattr(message, "role", None) != "system" for message in llm_messages)
        context_can_continue = has_non_system_context and final_role != "assistant"
        pending_custom_context = len(self._pending_custom_messages) > 0
        has_queued = await self.agent.has_queued_messages()
        return BoundaryContextPreview(
            context_entries=projection.entries,
            context_messages=projection.messages,
            llm_messages=llm_messages,
            pending_messages=pending_messages,
            can_continue=(
                context_can_continue
                or pending_custom_context
                or (has_queued if boundary == "turn_end" else final_role == "assistant" and has_queued)
            ),
        )

    async def _commit_boundary_drafts(self, drafts: list[dict[str, Any]]) -> None:
        appended = await self._apply_boundary_drafts(self.session_manager, drafts)
        self._refresh_finalized_context()
        for entry in appended:
            self._emit(EntryAppendedEvent(entry=entry))

    def _report_invalid_boundary_continuation(self, event: str) -> None:
        self._extension_runner.emit_error(
            ExtensionError(
                extension_path="<boundary>",
                event=event,
                error=f"{event} requested continuation without runnable model context",
            )
        )

    def _emit(self, event: Any) -> None:
        for listener in self._event_listeners:
            listener(event)

    def _emit_queue_update(self) -> None:
        # Both lists from one hold; the listeners run outside it.
        with self._queued_input_guard:
            steering, follow_up = list(self._steering_messages), list(self._follow_up_messages)
        self._emit(QueueUpdateEvent(steering=steering, follow_up=follow_up))

    async def _emit_session_compact_failed(
        self,
        *,
        reason: str,
        aborted: bool,
        will_retry: bool,
        from_extension: bool,
        error_message: str | None = None,
    ) -> None:
        if self._extension_runner.has_handlers("session_compact_failed"):
            await self._extension_runner.emit(
                {
                    "type": "session_compact_failed",
                    "reason": reason,
                    "errorMessage": error_message,
                    "aborted": aborted,
                    "willRetry": will_retry,
                    "fromExtension": from_extension,
                }
            )

    def _get_idle_wait_event(self) -> tonio.Event:
        with self._state_guard:
            if self._idle_wait_event is None:
                self._idle_wait_event = tonio.Event()
            return self._idle_wait_event

    def _resolve_idle_wait_if_idle(self) -> None:
        with self._state_guard:
            if not self.is_idle or self._idle_wait_event is None:
                return
            event = self._idle_wait_event
            self._idle_wait_event = None
        event.set()

    async def _emit_agent_settled(self) -> None:
        # `_is_agent_run_active` is cleared by the caller, before the pending
        # bash flush (see `_release_run`).
        if self._cache_warmer is not None:
            self._cache_warmer.on_agent_settled()
        with self._state_guard:
            self._is_emitting_agent_settled = True
        try:
            # Still set: the next run resets it.
            aborted = self._agent_run_abort_requested
            await self._extension_runner.emit({"type": "agent_settled", "aborted": aborted})
            self._emit(AgentSettledEvent(aborted=aborted))
        finally:
            # Clearing the flag and taking the list is one critical section, paired
            # with `_defer_until_settled`: an action either lands in the list taken
            # here or sees the flag cleared and runs directly — never on a list
            # nobody drains.
            with self._state_guard:
                self._is_emitting_agent_settled = False
                deferred, self._deferred_settled_actions = self._deferred_settled_actions, []
                # The run has settled: input that found it closing now takes the idle path.
                closed, self._run_input_closed = self._run_input_closed, None
            if closed is not None:
                closed.set()

        # Runs started from settled handlers were deferred until settlement finished.
        if deferred:
            try:
                for action in deferred:
                    await action()
            finally:
                self._resolve_idle_wait_if_idle()
            return
        self._resolve_idle_wait_if_idle()

    def _defer_until_settled(self, action: Callable[[], Awaitable[None]]) -> bool:
        """Queue `action` behind the running `agent_settled` emission; False when
        none is running and the caller should run it itself."""
        with self._state_guard:
            if not self._is_emitting_agent_settled:
                return False
            self._deferred_settled_actions.append(action)
            return True

    def _close_run_input(self) -> None:
        """Stop the run taking queued input, right before its final queue check.

        pi's final `hasQueuedMessages()` and the end of the run are one synchronous
        step, so input that saw the run streaming is always seen by that check. Here
        the check is a mailbox job, so the enqueue sites decide and post under
        `_state_guard` while `_run_input_closed` is None, and the run closes under the
        same guard before posting its check: every accepted post is in the mailbox
        ahead of the check (FIFO). Input arriving while the run is closed waits on the
        event, then queues (the run reopened) or takes the idle path (it settled) —
        in pi it would have found the run finished."""
        with self._state_guard:
            if self._run_input_closed is None:
                self._run_input_closed = tonio.Event()

    def _reopen_run_input(self) -> None:
        """The final check found queued input, so the run continues and takes input again."""
        with self._state_guard:
            closed, self._run_input_closed = self._run_input_closed, None
        if closed is not None:
            closed.set()

    def _post_queued_input(self, behavior: str, text: str, images: list[ImageContent] | None) -> None:
        """The synchronous body of `_queue_steer`/`_queue_follow_up`, without the update event."""
        content: list[TextContent | ImageContent] = [TextContent(text=text)]
        if images:
            content.extend(images)
        # A message with images is marked by its class; it is normalized on delivery.
        message_type = _QueuedUserMessageWithImages if images else UserMessage
        message = message_type(content=content, timestamp=clock.now_ms())
        # The display entry and the agent's queue change together (`_queued_input_guard`).
        with self._queued_input_guard:
            if behavior == "followUp":
                self._follow_up_messages.append(text)
                self.agent.follow_up(message)
            else:
                self._steering_messages.append(text)
                self.agent.steer(message)

    async def _normalize_queued_message_images(self, event: AgentMessageStartEvent) -> None:
        """Replace a queued user message's images with normalized ones, appending hints to its text.

        pi does this to the message in place. Here a plain `UserMessage` replaces it on this
        event, and the loop's `message_end` for the same message resolves to it through
        `_message_replacements`, so state and persistence get the replacement. The loop's
        own copy (the `agent_end` messages) keeps the original, as for message_end
        replacements."""
        message = event.message
        if isinstance(message.content, str) or not message.content:
            return
        first, *rest = message.content
        if first.type != "text":
            return
        images = [block for block in rest if block.type == "image"]
        normalized_images, hints = await self._normalize_prompt_images(images)
        text = f"{first.text}\n\n{chr(10).join(hints)}" if hints else first.text
        # Constructed as the base class: `dataclasses.replace` would keep the mark.
        replacement = UserMessage(
            content=[
                TextContent(text=text),
                *(block for block in rest if block.type != "image"),
                *normalized_images,
            ],
            timestamp=message.timestamp,
        )
        self._message_replacements[id(message)] = (message, replacement)
        event.message = replacement

    async def _handle_agent_event(self, event: AgentEvent, _cancel=None) -> None:
        """Internal handler for agent events - shared by subscribe and reconnect."""
        # An abort requested while the run was starting, e.g. during before_agent_start, stops it
        # here. agent_start is awaited before the first request.
        if event.type == "agent_start" and self._agent_run_abort_requested:
            self.agent.abort()
        # When a user message starts, check if it's from either queue and remove it
        # BEFORE emitting so the UI sees the updated queue state.
        if event.type == "message_start" and getattr(event.message, "role", None) == "user":
            self._overflow_recovery_attempted = False
            message_text = content_text(event.message.content, "")
            # The lookup and the removal are one section with the queueing and
            # `clear_queue()` (`_queued_input_guard`); the update is emitted after it.
            with self._queued_input_guard:
                # Check steering queue first
                if message_text in self._steering_messages:
                    self._steering_messages.remove(message_text)
                    removed = True
                # Check follow-up queue
                elif message_text in self._follow_up_messages:
                    self._follow_up_messages.remove(message_text)
                    removed = True
                else:
                    removed = False
            if removed:
                self._emit_queue_update()
            # Normalize queued images at delivery, before events and persistence see the message,
            # so they get the same resize as idle prompts with the current model's limits (#11738).
            if isinstance(event.message, _QueuedUserMessageWithImages):
                await self._normalize_queued_message_images(event)
        # The loop ends the message it started (the original); it resolves to the
        # normalized replacement before extensions, listeners and persistence see it.
        elif event.type == "message_end" and isinstance(event.message, _QueuedUserMessageWithImages):
            replacement = self._current_message(event.message)
            if replacement is not event.message:
                self._replace_message_in_state(event, replacement)

        # Emit to extensions first
        await self._emit_extension_event(event)

        # Notify all listeners
        if event.type == "agent_end":
            self._emit(
                SessionAgentEndEvent(messages=event.messages, will_retry=self._will_retry_after_agent_end(event))
            )
        else:
            self._emit(event)

        # Handle session persistence
        if event.type == "message_end":
            message = event.message
            role = getattr(message, "role", None)
            entry_id: str | None = None
            if role == "custom":
                # Persist as CustomMessageEntry
                entry_id = await self.session_manager.append_custom_message_entry(
                    message.custom_type,
                    message.content,
                    message.display,
                    message.details,
                )
            elif role in ("system", "user", "assistant", "toolResult"):
                # Regular LLM message - persist as SessionMessageEntry
                entry_id = await self.session_manager.append_message(message)
            if entry_id:
                self._entry_ids_by_message[id(message)] = (message, entry_id)
            # Other message types (bashExecution, compactionSummary, branchSummary)
            # are persisted elsewhere.

            # Track assistant message for auto-compaction (checked on agent_end)
            if role == "assistant":
                self._last_assistant_message = message

                if message.stop_reason != "error" and message.stop_reason != "length":
                    self._overflow_recovery_attempted = False

                # Reset retry counter immediately on successful assistant response.
                # This prevents accumulation across multiple LLM calls within a turn.
                if message.stop_reason != "error" and self._retry_attempt > 0:
                    self._emit(AutoRetryEndEvent(success=True, attempt=self._retry_attempt))
                    self._retry_attempt = 0

        # A turn ends after its assistant message and every tool result has been appended,
        # so this is the first point in the run where a context-only custom message can be
        # inserted without landing between a tool call and its result. Flushing after the
        # extension and listener dispatch above also picks up messages that turn_end
        # handlers queued.
        if event.type == "turn_end":
            await self._flush_pending_custom_messages()

    def _will_retry_after_agent_end(self, event: AgentEndEvent) -> bool:
        if self._agent_run_abort_requested:
            return False
        settings = self.settings_manager.get_retry_settings()
        if not settings["enabled"] or self._retry_attempt >= settings["max_retries"]:
            return False

        for message in reversed(event.messages):
            if getattr(message, "role", None) == "assistant":
                return self._is_retryable_error(message)
        return False

    def _find_persisted_message_entry_id(self, message: Any) -> str | None:
        mapped = self._entry_ids_by_message.get(id(message))
        if mapped is not None and mapped[0] is message:
            return mapped[1]
        for entry in reversed(self.session_manager.get_branch()):
            if entry.get("type") == "message" and entry.get("message") is message:
                return entry["id"]

        messages = self.agent.state.messages
        message_index = next((index for index, candidate in enumerate(messages) if candidate is message), -1)
        if message_index < 0:
            return None
        projected_index = 0
        for entry in self.session_manager.build_session_projection().entries:
            for _ in entry.messages:
                if projected_index == message_index:
                    return entry.source_entry["id"]
                projected_index += 1
        return None

    async def _omit_recovery_attempt(self, message: AssistantMessage) -> None:
        """Persistently omit a failed attempt and its tool results from model context. Results are
        found in the projected context, so the pair stays together whether the attempt comes from
        the current run or a resumed session. An unpaired result fails the next request (#11227)."""
        tool_call_ids = {block.id for block in message.content if isinstance(block, ToolCall)}
        entry_id = self._find_persisted_message_entry_id(message)
        messages = self.agent.state.messages
        index = next((index for index, candidate in enumerate(messages) if candidate is message), -1)
        if index < 0 and entry_id is not None:
            # A context edit replaces the projected copy, so match it by source entry as well. The copy
            # is not in the run-scoped table or on the branch: it sits at its source entry's projected
            # position, the positional match `_find_persisted_message_entry_id` relies on.
            position = 0
            for entry in self.session_manager.build_session_projection().entries:
                if entry.source_entry["id"] == entry_id and entry.messages:
                    index = position if position < len(messages) else -1
                    break
                position += len(entry.messages)
        tool_results: list[Any] = []
        for candidate in messages[index + 1 :] if index >= 0 else []:
            role = getattr(candidate, "role", None)
            if role == "assistant":
                break
            if role == "toolResult" and candidate.tool_call_id in tool_call_ids:
                tool_results.append(candidate)
        targets = [message, *tool_results]
        target_ids = [self._find_persisted_message_entry_id(target) for target in targets]
        unresolved_projected_target = any(
            target_ids[index] is None and any(candidate is target for candidate in messages)
            for index, target in enumerate(targets)
        )
        if unresolved_projected_target:
            raise Exception("Cannot persist recovery omission because a projected message has no source entry")
        for target_id in target_ids:
            if not target_id:
                continue
            edit_id = await self.session_manager.append_context_edit(target_id, None)
            entry = self.session_manager.get_entry(edit_id)
            if entry is not None:
                self._emit(EntryAppendedEvent(entry=entry))
        self._refresh_finalized_context()

    def _find_last_assistant_message(self) -> AssistantMessage | None:
        """Find the last assistant message in agent state (including aborted ones)."""
        for message in reversed(self.agent.state.messages):
            if getattr(message, "role", None) == "assistant":
                return message
        return None

    async def _emit_extension_event(self, event: AgentEvent) -> None:
        """Emit extension events based on agent events."""
        runner = self._extension_runner
        if event.type == "agent_start":
            self._turn_index = 0
            await runner.emit({"type": "agent_start"})
        elif event.type == "agent_end":
            await runner.emit({"type": "agent_end", "messages": event.messages})
        elif event.type == "turn_start":
            await runner.emit({"type": "turn_start", "turnIndex": self._turn_index, "timestamp": clock.now_ms()})
        elif event.type == "turn_end":
            # finish_turn already dispatched the boundary for turns the loop finished;
            # this covers turn_end events that did not pass through it.
            if (
                getattr(event.message, "role", None) == "assistant"
                and self._boundary_dispatched_messages.pop(id(event.message), None) is not event.message
            ):
                await self._dispatch_turn_end_boundary(event.message, event.tool_results)
            self._turn_index += 1
        elif event.type == "message_start":
            await runner.emit({"type": "message_start", "message": event.message})
        elif event.type == "message_update":
            # Per token: skip the emit entirely when nobody listens.
            if runner.has_handlers("message_update"):
                await runner.emit(
                    {
                        "type": "message_update",
                        "message": event.message,
                        "assistantMessageEvent": event.assistant_message_event,
                    }
                )
        elif event.type == "message_end":
            replacement = await runner.emit_message_end({"type": "message_end", "message": event.message})
            if replacement is not None:
                # Untyped extension handlers can return messages with null/missing
                # content; normalize so it never enters agent state or history.
                if (
                    getattr(replacement, "role", None) in ("user", "assistant", "toolResult", "custom")
                    and getattr(replacement, "content", None) is None
                ):
                    replacement = dataclass_replace(replacement, content=[])
                self._replace_message_in_state(event, replacement)
        elif event.type == "tool_execution_start":
            await runner.emit(
                _with_parent_tool_call_id(
                    {
                        "type": "tool_execution_start",
                        "toolCallId": event.tool_call_id,
                        "toolName": event.tool_name,
                        "args": event.args,
                    },
                    event,
                )
            )
        elif event.type == "tool_execution_update":
            if runner.has_handlers("tool_execution_update"):
                await runner.emit(
                    _with_parent_tool_call_id(
                        {
                            "type": "tool_execution_update",
                            "toolCallId": event.tool_call_id,
                            "toolName": event.tool_name,
                            "args": event.args,
                            "partialResult": event.partial_result,
                        },
                        event,
                    )
                )
        elif event.type == "tool_execution_end":
            await runner.emit(
                _with_parent_tool_call_id(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": event.tool_call_id,
                        "toolName": event.tool_name,
                        "result": event.result,
                        "isError": event.is_error,
                        **({} if event.duration_ms is None else {"durationMs": event.duration_ms}),
                    },
                    event,
                )
            )

    def _replace_message_in_state(self, event: AgentMessageEndEvent, replacement: Any) -> None:
        """pi mutates the finalized message object in place so agent state, later
        events, and persistence stay in sync. Frozen-ish dataclasses cannot be
        gutted the same way; instead swap the reference in agent state and on the
        event (persistence in _handle_agent_event reads event.message)."""
        target = event.message
        if target is replacement:
            return
        messages = self.agent.state.messages
        for index in range(len(messages) - 1, -1, -1):
            if messages[index] is target:
                # State epochs: messages is a rebind-only tuple.
                self.agent.state.messages = (*messages[:index], replacement, *messages[index + 1 :])
                break
        self._message_replacements[id(target)] = (target, replacement)
        event.message = replacement

    def _current_message(self, message: Any) -> Any:
        """Resolve a loop-held message to its message_end replacement, if any."""
        replaced = self._message_replacements.get(id(message))
        return replaced[1] if replaced is not None and replaced[0] is message else message

    def subscribe(self, listener: AgentSessionEventListener) -> Callable[[], None]:
        """Subscribe to agent session events. Session persistence is handled
        internally. Returns an unsubscribe function for this listener."""
        with self._event_listeners_guard:
            self._event_listeners = (*self._event_listeners, listener)

        def unsubscribe() -> None:
            with self._event_listeners_guard:
                self._event_listeners = _without_first(self._event_listeners, listener)

        return unsubscribe

    def _disconnect_from_agent(self) -> None:
        """Disconnect from agent events during disposal."""
        if self._unsubscribe_agent is not None:
            self._unsubscribe_agent()
            self._unsubscribe_agent = None

    def dispose(self) -> None:
        """Remove all listeners and disconnect from agent."""
        try:
            self.abort_retry()
            self.abort_compaction()
            self.abort_branch_summary()
            self.abort_bash()
            self.agent.abort()
        except Exception:
            # Dispose must succeed even if an abort hook throws.
            pass

        self._extension_runner.invalidate()
        self._disconnect_from_agent()
        with self._event_listeners_guard:
            self._event_listeners = ()
        if self._cache_warmer is not None:
            self._cache_warmer.on_warmed = None
            self._cache_warmer.cancel()
        cleanup_session_resources(self.session_id)

    # =========================================================================
    # Read-only State Access
    # =========================================================================

    def refresh_context(self) -> None:
        """Refresh the public finalized transcript from the canonical session projection."""
        self._refresh_finalized_context()

    @property
    def state(self) -> Any:
        return self.agent.state

    @property
    def cache_warming_status(self) -> CacheWarmingStatus | None:
        """Current cache-warming state and the policy inputs that produced it."""
        return self._cache_warmer.status if self._cache_warmer is not None else None

    def set_cache_warming_mode(self, mode: CacheWarmingMode) -> None:
        """Persist the cache-warming mode and immediately reconcile active warming."""
        self.settings_manager.set_cache_warming_mode(mode)
        if self._cache_warmer is not None:
            self._cache_warmer.on_mode_changed()

    @property
    def model(self) -> Model | None:
        return self.agent.state.model

    @property
    def thinking_level(self) -> str:
        return self.agent.state.thinking_level

    @property
    def routed_model(self) -> RoutedResponse | None:
        """Under a virtual selection, the physical model and thinking level of the latest successful response."""
        model = self.model
        if model is None or not is_virtual_model(model):
            return None
        latest = find_latest_response(self.agent.state.messages)
        physical = self._model_runtime.get_physical_model(latest.provider, latest.model) if latest is not None else None
        if physical is None or latest is None:
            return None
        return RoutedResponse(model=physical, thinking_level=latest.thinking_level)

    @property
    def is_streaming(self) -> bool:
        """Whether the session is currently processing an agent run or post-run continuation."""
        return self._is_agent_run_active

    @property
    def is_idle(self) -> bool:
        """Whether the session has no active agent run, compaction, branch summary, retry, or queued continuation."""
        return not self._is_agent_run_active and not self.is_compacting

    @property
    def system_prompt(self) -> str:
        """Current effective system prompt, including changes not yet sent to the model."""
        # One read: the prompt task clears the run options when the run ends.
        run_options = self._run_system_prompt_options
        return build_system_prompt(
            dataclass_replace(
                run_options if run_options is not None else self._base_system_prompt_options,
                model=self._prompt_model(),
            )
        )

    def _prompt_model(self) -> SystemPromptModel:
        """The model section's identity: always the model the next request goes to."""
        # One read: the three fields come from the same model, which other threads rebind.
        model = self.agent.state.model
        return SystemPromptModel(id=model.id, name=model.name, provider=model.provider)

    def _current_base_system_prompt_options(
        self, base: NormalizedBuildSystemPromptOptions
    ) -> NormalizedBuildSystemPromptOptions:
        """A copy of the base prompt options `base`, naming the model the next request goes to.
        A model switch does not rebuild them, so `before_agent_start` and `get_system_prompt_options()`
        would otherwise show the model of the last rebuild, and a prompt an extension builds from them
        would send it. pi sets the model on its live base object; here the base is a published value
        that is only rebound, so readers get a copy."""
        return dataclass_replace(base, model=self._prompt_model())

    @property
    def retry_attempt(self) -> int:
        return self._retry_attempt

    def get_active_tool_names(self) -> list[str]:
        """The names of the active tools, which are the tools declared to the
        model. Tools with "codemode" or "deferred" exposure are callable from
        other tools without being active."""
        return [tool.name for tool in self.agent.state.tools]

    def get_callable_tool_names(self) -> list[str]:
        """The names of the tools that tools can call through `ctx.execute_tool()`."""
        return [tool.name for tool in self._get_callable_tools()]

    def get_all_tools(self) -> list[ToolInfo]:
        """All configured tools with parameter and output schemas, prompt guidelines, exposure, and source metadata."""
        return [
            ToolInfo(
                name=entry.definition.name,
                description=entry.definition.description,
                parameters=entry.definition.parameters,
                output_schema=entry.definition.output_schema,
                prompt_guidelines=entry.definition.prompt_guidelines,
                source_info=entry.source_info,
                # From the entry itself: a refresh can replace the table during this walk.
                exposure=entry.definition.exposure if entry.definition.exposure is not None else "direct",
                namespace=entry.definition.namespace,
                annotations=entry.definition.annotations,
                reaches_tools=entry.definition.reaches_tools,
            )
            for entry in self._tool_definitions.values()
        ]

    def get_tool_definition(self, name: str) -> Any:
        entry = self._tool_definitions.get(name)
        return entry.definition if entry is not None else None

    def set_active_tools_by_name(self, tool_names: list[str]) -> None:
        """Set active tools by name. Unknown and "hidden" tool names are ignored.
        Also rebuilds the system prompt. Changes take effect on the next agent turn."""
        with self._tool_loadout_guard:
            previous = self.get_active_tool_names()
            self._set_active_tools(tool_names)
            # A loadout that deactivates a tool of the restored one replaces it, and its pending tools are
            # dropped. One that only adds tools, like activating tool_search, keeps them, and so does one
            # that only deactivates tools outside the restored loadout, such as an extension's own tool that
            # the restore or reload activated as newly registered.
            active = set(self.get_active_tool_names())
            if any(name not in active and name in self._restored_tool_names for name in previous):
                self._pending_tool_names.clear()

    def update_active_tools(self, update: Callable[[list[str]], list[str] | None]) -> None:
        """Set the active tools to what `update` returns for the current active
        tool names, as one step: no other change to the active tools lands
        between the read and the write. None sets nothing. `update` runs
        synchronously under the loadout guard, so it must be quick and must
        not block."""
        with self._tool_loadout_guard:
            tool_names = update(self.get_active_tool_names())
            if tool_names is not None:
                self.set_active_tools_by_name(tool_names)

    def _set_active_tools(self, tool_names: list[str]) -> None:
        """Callers hold `_tool_loadout_guard`."""
        tools = self._apply_tool_loadout(tool_names)
        for tool in tools:
            self._pending_tool_names.pop(tool.name, None)
        self._rebuild_system_prompt([tool.name for tool in tools])

    def _is_allowed_tool(self, name: str) -> bool:
        """Whether `--tools` and `--exclude-tools` keep the tool registered. MCP tools stay registered
        unless the allowlist filters them (see `_allowlist_filters_mcp`)."""
        if self._excluded_tools is not None and self._excluded_tools(name):
            return False
        if self._allowed_tools is None or self._allowed_tools(name):
            return True
        return not self._allowlist_filters_mcp and is_mcp_tool_name(name)

    def _is_activatable(self, name: str) -> bool:
        """Whether the tool may be active, which declares it to the model. MCP tools the allowlist keeps
        without matching them are only for codemode and tool_search: they may be declared only when
        tool_search can load them (non-`direct` exposure and tool_search registered). This also applies
        to tools restored from the transcript or set by extensions. Callers hold `_tool_loadout_guard`."""
        if self._allowed_tools is None or self._allowed_tools(name) or not is_mcp_tool_name(name):
            return True
        return self._get_tool_exposure(name) != "direct" and "tool_search" in self._tool_registry

    def _get_tool_exposure(self, name: str) -> ToolExposure:
        entry = self._tool_definitions.get(name)
        exposure = entry.definition.exposure if entry is not None else None
        return exposure if exposure is not None else "direct"

    def _get_callable_tools(self, active: set[str] | None = None) -> list[AgentTool]:
        """Tools callable through `ctx.execute_tool()`: the active "direct"
        tools and every registered "codemode" or "deferred" tool."""
        with self._tool_loadout_guard:
            if active is None:
                active = set(self.get_active_tool_names())
            callable_tools: list[AgentTool] = []
            for tool in self._tool_registry.values():
                exposure = self._get_tool_exposure(tool.name)
                if exposure in ("codemode", "deferred") or (exposure == "direct" and tool.name in active):
                    callable_tools.append(tool)
            return callable_tools

    def _create_tool_loadout(self, declared: list[AgentTool]) -> ToolLoadout:
        """The session's tools as `prepare_loadout` and `direct_call_error` see
        them, with `declared` the active tools. Callers hold
        `_tool_loadout_guard`."""

        def get_namespace(name: str) -> ToolNamespace | None:
            entry = self._tool_definitions.get(name)
            return entry.definition.namespace if entry is not None else None

        return ToolLoadout(
            declared=tuple(declared),
            callable=tuple(self._get_callable_tools({tool.name for tool in declared})),
            registered=tuple(self._tool_registry.values()),
            get_exposure=self._get_tool_exposure,
            get_namespace=get_namespace,
            get_prompt_guidelines=lambda name: self._tool_prompt_guidelines.get(name) or [],
        )

    def _apply_tool_loadout(self, tool_names: list[str]) -> list[AgentTool]:
        """Set the agent's tools for the given active tool names and return
        them. The active tools are the registered, non-hidden ones; they are
        declared to the model. Active tools with a `prepare_loadout` hook can
        change the declared descriptions and hide declarations from requests
        (see `_install_hidden_declarations_projection`). Callers hold
        `_tool_loadout_guard`.

        The active tools are a set: tools that stay active keep their current
        order and newly active ones are appended, so reordering the same names
        does not change the prompt (pi #11495)."""
        requested = dict.fromkeys(tool_names)
        kept = [name for name in self.get_active_tool_names() if name in requested]
        tools: list[AgentTool] = []
        for name in dict.fromkeys([*kept, *requested]):
            tool = self._tool_registry.get(name)
            if tool is not None and self._get_tool_exposure(name) != "hidden" and self._is_activatable(name):
                tools.append(tool)
        hooks = [
            entry
            for entry in (self._tool_definitions.get(tool.name) for tool in tools)
            if entry is not None and entry.definition.prepare_loadout is not None
        ]
        hidden: set[str] = set()
        declared = tools
        if hooks:
            loadout = self._create_tool_loadout(tools)
            descriptions: dict[str, str] = {}
            for entry in hooks:
                try:
                    changes = entry.definition.prepare_loadout(loadout)
                    if changes is not None:
                        descriptions.update(changes.descriptions or {})
                        hidden.update(changes.hidden_declarations or ())
                except Exception as error:
                    self._extension_runner.emit_error(
                        ExtensionError(
                            extension_path=entry.source_info.path,
                            event="prepare_loadout",
                            error=str(error),
                            stack=traceback.format_exc(),
                        )
                    )
            declared = [
                tool if tool.name not in descriptions else _with_description(tool, descriptions[tool.name])
                for tool in tools
            ]
        epoch = _ToolLoadoutEpoch(tools=tuple(declared), hidden_declarations=frozenset(hidden))
        self._tool_loadout = epoch
        self.agent.state.tools = list(epoch.tools)
        return declared

    @property
    def is_compacting(self) -> bool:
        return (
            self._auto_compaction_cancel is not None
            or self._compaction_cancel is not None
            or self._branch_summary_cancel is not None
        )

    @property
    def messages(self) -> list[Any]:
        """All messages including custom types like BashExecutionMessage."""
        return self.agent.state.messages

    @property
    def steering_mode(self) -> str:
        return self.agent.steering_mode

    @property
    def follow_up_mode(self) -> str:
        return self.agent.follow_up_mode

    @property
    def session_file(self) -> str | None:
        return self.session_manager.get_session_file()

    @property
    def session_id(self) -> str:
        return self.session_manager.get_session_id()

    @property
    def session_name(self) -> str | None:
        return self.session_manager.get_session_name()

    @property
    def scoped_models(self) -> list[ScopedModel]:
        return self._scoped_models

    def set_scoped_models(self, scoped_models: list[ScopedModel]) -> None:
        self._scoped_models = scoped_models

    @property
    def prompt_templates(self) -> list[Any]:
        return self._resource_loader.get_prompts().prompts

    def _normalize_prompt_snippet(self, text: str | None) -> str | None:
        if not text:
            return None
        one_line = re.sub(r"\s+", " ", re.sub(r"[\r\n]+", " ", text)).strip()
        return one_line if one_line else None

    def _normalize_prompt_guidelines(self, guidelines: list[str] | None) -> list[str]:
        if not guidelines:
            return []
        unique: dict[str, None] = {}
        for guideline in guidelines:
            normalized = guideline.strip()
            if normalized:
                unique[normalized] = None
        return list(unique)

    def _rebuild_system_prompt(self, tool_names: list[str]) -> None:
        """Callers hold `_tool_loadout_guard`."""
        valid_tool_names = [name for name in tool_names if name in self._tool_registry]
        hidden = self._tool_loadout.hidden_declarations
        tool_snippets: dict[str, str] = {}
        for name in self._tool_registry:
            snippet = self._tool_prompt_snippets.get(name)
            # Tools without a snippet are not listed.
            if snippet:
                tool_snippets[name] = snippet

        loader_system_prompt = self._resource_loader.get_system_prompt()
        loader_append_system_prompt = self._resource_loader.get_append_system_prompt()
        append_system_prompt = "\n\n".join(loader_append_system_prompt) if loader_append_system_prompt else ""
        loaded_skills = self._resource_loader.get_skills().skills
        loaded_context_files = self._resource_loader.get_agents_files()

        options = normalize_build_system_prompt_options(
            BuildSystemPromptOptions(
                cwd=self._cwd,
                skills=loaded_skills,
                context_files=loaded_context_files,
                custom_prompt=loader_system_prompt,
                append_system_prompt=append_system_prompt,
                selected_tools=valid_tool_names,
                hidden_tools=sorted(hidden),
                model=self._prompt_model(),
                tool_snippets=tool_snippets,
                tool_guidelines=dict(self._tool_prompt_guidelines),
            )
        )
        # Under the guard `_publish_system_prompt_options` swaps under.
        with self._state_guard:
            self._base_system_prompt_options = options

    def _check_out_system_prompt_options(self) -> tuple[Any, NormalizedBuildSystemPromptOptions]:
        """A command's private copy of the base prompt options, with the value it was
        copied from (`ctx.get_system_prompt_options()`)."""
        source = self._base_system_prompt_options
        return source, normalize_build_system_prompt_options(self._current_base_system_prompt_options(source))

    def _publish_system_prompt_options(self, source: Any, options: NormalizedBuildSystemPromptOptions) -> None:
        """Publish a command's copy once its handler returns — only if the base is still
        the value it was copied from. In pi a rebuild replaces the base object, so later
        mutations of the old one have no effect; a stale copy is dropped the same way."""
        published = normalize_build_system_prompt_options(options)
        with self._state_guard:
            if self._base_system_prompt_options is source:
                self._base_system_prompt_options = published

    def _prepare_prompt_and_tool_loadout(
        self,
        options: NormalizedBuildSystemPromptOptions,
        messages: list[Any] | None = None,
        *,
        live_loadout: bool = False,
    ) -> SystemMessage | None:
        """Apply a prompt and tool loadout for the next request. Sets the executable tools and
        returns a system message patching the prompt sections the model currently has (replayed
        from `messages`), or None when the prompt is unchanged. Tool changes are declared by
        the agent loop before the request. With `live_loadout` the tools are the active ones as
        they are now, not `options.selected_tools`.

        A forced prompt does not affect the transcript: the structured sections are still diffed
        and persisted, and the forced text is projected onto the request by
        `_install_agent_forced_prompt_projection`.
        """
        with self._tool_loadout_guard:
            selected = self.get_active_tool_names() if live_loadout else options.selected_tools or []
            options.selected_tools = [tool.name for tool in self._apply_tool_loadout(selected)]
            hidden = self._tool_loadout.hidden_declarations
        # The tool list and rules must match the declarations the request carries.
        options.hidden_tools = sorted(hidden)
        # The model may have changed since the options were built (set_model, cycle_model, extensions).
        options.model = self._prompt_model()
        current = get_current_system_message(messages if messages is not None else self.agent.state.messages)
        sections = diff_system_prompt_sections(
            (current.sections if current is not None else None) or {}, build_system_prompt_sections(options)
        )
        if sections is None:
            return None
        return SystemMessage(content="", sections=sections, timestamp=clock.now_ms())

    def _install_agent_forced_prompt_projection(self) -> None:
        """Send a forced prompt as the provider's leading system prompt without recording it.

        A `before_agent_start` handler that returns `systemPrompt` needs that exact text at the
        head of the request; a mid-conversation system message would leave the original prompt
        in place. The forced text is a rendering of the current prompt, so the transcript keeps
        its structured sections and the request is projected instead: the system messages
        collapse into one head holding the forced text and the current tools. Runs after the
        `context` extension handlers.
        """
        previous_transform_context = self.agent.transform_context

        async def transform_context(messages: list[Any], cancel=None) -> list[Any]:
            transformed = (
                await previous_transform_context(messages, cancel)
                if previous_transform_context is not None
                else messages
            )
            run_options = self._run_system_prompt_options
            forced = run_options.force_system_prompt if run_options is not None else None
            if forced is None:
                return transformed
            current = get_current_system_message(transformed)
            head = SystemMessage(
                content=forced,
                tools_added=current.tools_added if current is not None else None,
                timestamp=current.timestamp if current is not None else clock.now_ms(),
            )
            return [head, *(message for message in transformed if getattr(message, "role", None) != "system")]

        self.agent.transform_context = transform_context

    def _install_hidden_declarations_projection(self) -> None:
        """Remove the declarations that `prepare_loadout` hooks hide from every
        request. The whole transcript is filtered with the current set, so the
        projected declarations stay consistent across requests and only change
        when the loadout does."""
        previous_transform_context = self.agent.transform_context

        async def transform_context(messages: list[Any], cancel=None) -> list[Any]:
            transformed = (
                await previous_transform_context(messages, cancel)
                if previous_transform_context is not None
                else messages
            )
            hidden = self._tool_loadout.hidden_declarations
            if not hidden:
                return transformed
            projected: list[Any] = []
            for message in transformed:
                if getattr(message, "role", None) != "system" or (
                    message.tools_added is None and message.tools_removed is None
                ):
                    projected.append(message)
                    continue
                added = [tool for tool in message.tools_added or [] if tool.name not in hidden]
                removed = [tool for tool in message.tools_removed or [] if tool.name not in hidden]
                projected.append(dataclass_replace(message, tools_added=added or None, tools_removed=removed or None))
            return projected

        self.agent.transform_context = transform_context

    def _restore_tools_from_transcript(self, modifiers: Sequence[str] = ()) -> None:
        """Restore the active tool loadout declared by the session transcript, if
        it declares one. Tools reachable only from other tools are never
        declared, but they do not depend on the active set, so the transcript's
        declarations are the whole loadout. `modifiers` are `+name`/`-name`
        entries applied to the restored loadout."""
        # All system messages on the branch, including those before a compaction. Compaction snapshots
        # are derived from these, so replaying them gives the current loadout.
        system_messages = [
            entry["message"]
            for entry in self.session_manager.get_branch()
            if entry["type"] == "message" and entry["message"].role == "system"
        ]
        # Tools the branch ever added or removed. Removed tools stay inactive.
        mentioned = {
            tool.name
            for message in system_messages
            for tool in [*(message.tools_added or []), *(message.tools_removed or [])]
        }
        with self._tool_loadout_guard:
            self._pending_tool_names.clear()
            self._restored_tool_names.clear()
            # No recorded loadout: keep the current tools.
            if not system_messages:
                return
            # Extension tools the branch never mentioned were registered after it recorded its loadout, so
            # they are activated like newly registered tools. Built-in tools follow `defaultTools` instead.
            new_tools = [
                name
                for name in self._tool_registry
                if name not in mentioned
                and name not in self._base_tool_definitions
                and self._is_activated_on_registration(name)
            ]
            # The recorded loadout plus the new tools, with `--tools +name`/`-name` applied.
            names = apply_tool_modifiers(
                [*(tool.name for tool in get_current_tools(system_messages)), *new_tools], modifiers
            )
            # Recorded tools that are not registered yet, such as MCP tools of servers still connecting, are
            # activated when they register. Excluded tools never register, so they are not kept pending.
            self._pending_tool_names = dict.fromkeys(name for name in names if self._is_allowed_tool(name))
            self._restored_tool_names = set(
                apply_tool_modifiers([tool.name for tool in get_current_tools(system_messages)], modifiers)
            )
            # Ignores names that are not registered.
            self._set_active_tools(names)

    # =========================================================================
    # Prompting
    # =========================================================================

    def _claim_run_locked(self) -> None:
        """Mark the session busy for a run that `_start_run` is about to start. Called
        under `_state_guard`, in the critical section that found no run active and
        the run input open, so two callers cannot both claim."""
        self._is_agent_run_active = True
        self._agent_run_abort_requested = False

    async def _start_run(self, trigger: dict[str, Any], on_started: Callable[[], None] | None = None) -> None:
        """Start a run from a user or custom message (`trigger`, see
        `emit_before_agent_start`). The caller claimed the run (`_claim_run_locked`),
        so the session counts as busy from there on: messages sent while
        before_agent_start handlers run are queued into this run instead of starting
        another, and an abort requested meanwhile aborts the run as soon as it exists
        (`_handle_agent_event`). `on_started` is called once the run's messages are
        prepared, before the first request.

        Every exit hands the claim back (`_end_run`, `_abandon_run`). pi leaves the
        session busy when a flush or `onStarted` throws after its preparation; and
        a pidrei caller can be cancelled, where every await on the unwinding chain
        raises again."""
        try:
            # An idle-path writer (`record_bash_result`, `_append_custom_message_when_idle`)
            # that decided before the claim may still be persisting: it finishes before
            # the run reads the transcript, and later ones see the claim and queue. Not
            # held across the preparation, whose handlers can reach those writers.
            async with self._run_admission:
                pass
            messages = await self._prepare_run(trigger)
            # Messages held while the run was starting go before its starting messages, as they would
            # have while idle. No run exists yet, so they cannot split a tool call from its result.
            await self._flush_pending_bash_messages()
            await self._flush_pending_custom_messages()
            if on_started is not None:
                on_started()
        except CancelledError:
            self._abandon_run(settle=False)
            raise
        except Exception:
            # No run started: no agent_settled.
            await self._end_run(settle=False)
            raise

        try:
            with self._state_guard:
                # Compaction before the prompt may have scheduled a retry; the new prompt replaces it.
                self._failed_response = None
            await self._record_selection()
            # The run records the loadout in the transcript; restored tools that did not register by now
            # are dropped, so a tool that never registers does not stay pending.
            with self._tool_loadout_guard:
                self._pending_tool_names.clear()
            await self.agent.prompt(messages)
            while not self._agent_run_abort_requested:
                if await self._handle_post_agent_run():
                    if self._agent_run_abort_requested:
                        break
                    await self.agent.continue_()
                    continue
                if self._agent_run_abort_requested or not await self._run_before_settle_boundary():
                    break
                if self._agent_run_abort_requested:
                    break
                await self.agent.continue_()
        finally:
            if isinstance(sys.exception(), CancelledError):
                # The caller was cancelled: the agent's run was aborted with it (the
                # agent fires its run's token when its awaiter unwinds). Input arriving
                # before the claim is handed back waits for the settlement, then takes
                # the idle path, instead of being posted into a run that is gone.
                with self._state_guard:
                    self._agent_run_abort_requested = True
                self._close_run_input()
                self._abandon_run(settle=True)
            else:
                await self._end_run(settle=True)

    def _clear_run_state(self) -> None:
        """Drop what the run set up for itself; synchronous, so the cancel path can run it."""
        if self._agent_run_abort_requested:
            self._finish_cancelled_retry()
        with self._state_guard:
            self._failed_response = None
        self._run_system_prompt_options = None
        # Post-run recovery was the last reader of the run-scoped identity tables.
        self._entry_ids_by_message = {}
        self._boundary_dispatched_messages = {}
        self._message_replacements = {}

    async def _end_run(self, *, settle: bool) -> None:
        """Hand the claim back at the end of a run, or after a start that failed.
        The release runs as its own coroutine (`_release_run`): a cancel reaching
        this caller while it waits does not cut it short."""
        self._clear_run_state()
        await gather(self._release_run(settle=settle))

    def _abandon_run(self, *, settle: bool) -> None:
        """`_end_run` for a caller unwinding a cancel, which cannot await: the
        release is detached once the agent has wound its aborted run down, so the
        next run cannot be admitted while the agent still holds this one."""
        self._clear_run_state()

        async def release() -> None:
            try:
                await self.agent.wait_for_idle()
                await self._release_run(settle=settle)
            except Exception as error:
                self._extension_runner.emit_error(
                    ExtensionError(extension_path="<runtime>", event="agent_settled", error=str(error))
                )

        tonio.spawn.without_tracking(release())

    async def _release_run(self, *, settle: bool) -> None:
        """Clear the busy flag and flush what was queued during the run, then settle
        (`agent_settled`, which also releases idle waiters) or, when no run started,
        release idle waiters. The waiters are released even if a flush fails."""
        try:
            # The flag flips before the flush, under the guard that
            # `record_bash_result` takes for its pending-vs-direct decision:
            # a bash result recorded in the settle window then persists
            # directly instead of landing in `_pending_bash_messages` after
            # this flush already ran — such a message was stranded until a
            # future run settled (surfaced on CI as a bashExecution entry
            # missing from the session file).
            # `_run_admission` spans the flip and both flushes: an idle-path writer
            # arriving in the settle window waits, then persists after the messages
            # queued during the run, keeping session order. `_emit_agent_settled`
            # stays outside — its deferred actions start runs, which take the lock.
            async with self._run_admission:
                with self._state_guard:
                    self._is_agent_run_active = False
                await self._flush_pending_bash_messages()
                await self._flush_pending_custom_messages()
        finally:
            if settle:
                await self._emit_agent_settled()
            else:
                self._resolve_idle_wait_if_idle()

    async def _prepare_run(self, trigger: dict[str, Any]) -> list[Any]:
        """Prepare a run and return its starting messages: compact first when needed,
        emit before_agent_start, apply the run's prompt options and tool loadout, and
        build the starting message followed by pending nextTurn messages (consumed
        here) and handler messages, with a system patch first when the prompt changed."""
        # Check if we need to compact before sending (catches aborted responses).
        # The starting message is sent below, so do not call agent.continue_() here.
        last_assistant = self._find_last_assistant_message()
        if last_assistant is not None:
            await self._check_compaction(last_assistant, False)

        base_options = self._base_system_prompt_options  # one read: rebound from other tasks
        selected_tools_before = list(base_options.selected_tools or [])
        result = await self._extension_runner.emit_before_agent_start(
            trigger, self._current_base_system_prompt_options(base_options)
        )
        system_prompt_options = result["systemPromptOptions"]
        # Handlers may edit event["systemPromptOptions"].selected_tools or call set_active_tools(),
        # which updates the live loadout instead. An explicit edit wins; otherwise the live
        # loadout is authoritative, so a set_active_tools() call is not undone here. It is read where
        # it is applied below, in one hold: a tool registered meanwhile (an MCP server connecting
        # while the images are normalized) stays active.
        live_loadout = system_prompt_options.selected_tools == selected_tools_before

        messages: list[Any] = []
        if trigger["messageType"] == "custom":
            messages.append(trigger["message"])
        else:
            # Normalize images after before_agent_start so extension-driven model
            # selection determines the resize profile used for the request and history.
            normalized_images, image_hints = await self._normalize_prompt_images(trigger["images"])
            prompt = trigger["prompt"]
            text = f"{prompt}\n\n{chr(10).join(image_hints)}" if image_hints else prompt
            messages.append(UserMessage(content=[TextContent(text=text), *normalized_images], timestamp=clock.now_ms()))

        # Inject any pending "nextTurn" messages as context alongside the starting message
        with self._state_guard:
            next_turn, self._pending_next_turn_messages = self._pending_next_turn_messages, []
        messages.extend(next_turn)

        for msg in result["messages"]:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            messages.append(
                CustomMessage(
                    custom_type=msg.get("customType") if isinstance(msg, dict) else msg.custom_type,
                    # Untyped extensions can pass null content; normalize at ingestion.
                    content=content if content is not None else [],
                    display=msg.get("display") if isinstance(msg, dict) else msg.display,
                    details=msg.get("details") if isinstance(msg, dict) else getattr(msg, "details", None),
                    timestamp=clock.now_ms(),
                )
            )
        update_message = self._prepare_prompt_and_tool_loadout(system_prompt_options, live_loadout=live_loadout)
        self._run_system_prompt_options = system_prompt_options
        if update_message is not None:
            messages.insert(0, update_message)
        return messages

    async def _handle_post_agent_run(self) -> bool:
        message = self._last_assistant_message
        self._last_assistant_message = None
        if self._agent_run_abort_requested:
            self._finish_cancelled_retry()
            return False
        if message is None:
            return await self.agent.has_queued_messages()

        if self._is_retryable_error(message) and await self._prepare_retry(message):
            if self._agent_run_abort_requested:
                self._finish_cancelled_retry()
            with self._state_guard:
                self._failed_response = message
            return not self._agent_run_abort_requested
        if self._agent_run_abort_requested:
            self._finish_cancelled_retry()
            return False

        if message.stop_reason == "error" and self._retry_attempt > 0:
            self._emit(AutoRetryEndEvent(success=False, attempt=self._retry_attempt, final_error=message.error_message))
            self._retry_attempt = 0

        if await self._check_compaction(message):
            return not self._agent_run_abort_requested

        # The low-level loop drains both queues before agent_end. Messages queued by
        # agent_end handlers require a fresh run before pre-settlement handlers fire.
        return not self._agent_run_abort_requested and await self.agent.has_queued_messages()

    async def _run_before_settle_boundary(self) -> bool:
        if not self._extension_runner.has_handlers("agent_before_settle"):
            # The run's final queue check: close its input first (`_close_run_input`).
            self._close_run_input()
            queued = await self.agent.has_queued_messages()
            if queued:
                self._reopen_run_input()
            return queued
        # Both flags move under the guard `_request_abort` checks them with, so an
        # abort cannot land between entering the window and resetting its record.
        with self._state_guard:
            self._abort_during_before_settle = False
            self._is_before_settle = True
        try:

            def build_context(entries: list[dict[str, Any]]) -> Awaitable[BoundaryContextPreview]:
                return self._build_boundary_context(entries, "agent_before_settle")

            result = await self._extension_runner.emit_boundary(
                {"type": "agent_before_settle", "outcome": self._last_activity_outcome}, build_context
            )
            await self._commit_boundary_drafts(result.entries)
            await self._flush_pending_custom_messages()
            final_context = await self._build_boundary_context([], "agent_before_settle")
            if self._abort_during_before_settle:
                return False
            # The run's final queue check: close its input first (`_close_run_input`);
            # input queued by the hooks above is still accepted.
            self._close_run_input()
            should_continue = result.continue_ or await self.agent.has_queued_messages()
            if should_continue and not final_context.can_continue:
                if result.continue_:
                    self._report_invalid_boundary_continuation("agent_before_settle")
                return False
            if should_continue:
                self._reopen_run_input()
            return should_continue
        finally:
            with self._state_guard:
                self._is_before_settle = False

    def _model_image_resize_options(self) -> ModelImageResizeOptions | None:
        model = self._limits_model()
        limits = model.input_limits if model is not None else None
        return limits.images.resize if limits is not None and limits.images is not None else None

    async def _normalize_prompt_images(self, images: list[ImageContent] | None) -> tuple[list[ImageContent], list[str]]:
        if not images:
            return [], []

        normalized_images: list[ImageContent] = []
        hints: list[str] = []
        auto_resize_images = self.settings_manager.get_image_auto_resize()
        resize_options = self._model_image_resize_options()
        decoded = [base64.b64decode(image.data) for image in images]
        # Pillow work is CPU-bound, so it stays off the runtime; the images are processed at the same time.
        results = await gather(
            *(
                tonio.spawn_blocking(
                    process_image,
                    data,
                    image.mime_type,
                    auto_resize_images=auto_resize_images,
                    resize_options=resize_options,
                )
                for image, data in zip(images, decoded, strict=True)
            )
        )
        for processed in results:
            if not processed.ok:
                hints.append(processed.message)
                continue
            normalized_images.append(ImageContent(data=processed.data, mime_type=processed.mime_type))
            hints.extend(processed.hints or [])
        return normalized_images, hints

    async def _run_input_handlers(
        self,
        text: str,
        images: list[ImageContent] | None,
        source: str,
        streaming_behavior: str | None = None,
    ) -> tuple[str, list[ImageContent] | None] | None:
        """Run `input` extension handlers; None when a handler handled the input."""
        if not self._extension_runner.has_handlers("input"):
            return text, images

        input_result = await self._extension_runner.emit_input(text, images, source, streaming_behavior)
        if input_result.action == "handled":
            return None
        if input_result.action == "transform":
            return input_result.text, input_result.images if input_result.images is not None else images
        return text, images

    async def prompt(self, text: str, options: PromptOptions | None = None) -> None:
        """Send a prompt to the agent.

        - Handles extension commands immediately, even during streaming
        - Expands file-based prompt templates by default
        - During streaming, queues via steer()/follow_up() based on streaming_behavior,
          also when another prompt starts a run while this one is being prepared
        - Validates model and API key before sending (when not streaming)
        """
        deferred_options = options
        if self._defer_until_settled(lambda: self.prompt(text, deferred_options)):
            return
        options = options if options is not None else PromptOptions()
        expand_prompt_templates = options.expand_prompt_templates
        preflight_result = options.preflight_result
        # Handle extension commands first (execute immediately, even during
        # streaming). Extension commands manage their own LLM interaction.
        if expand_prompt_templates and text.startswith("/"):
            handled = await self._try_execute_extension_command(text)
            if handled:
                # Extension command executed, no prompt to send
                if preflight_result:
                    preflight_result("handled")
                return

        # The check and the reservation are one section under the guard tree navigation
        # decides and sets its marker under.
        with self._state_guard:
            if self._compaction_cancel is not None or self._branch_summary_cancel is not None:
                raise Exception(
                    "Cannot submit a prompt while compaction is in progress. Wait for compaction to finish and retry."
                )

            # Reserve the context through async input hooks and auth checks so tree navigation cannot
            # start meanwhile (#9154). The preflight claims the run (`_admit_prompt`) before the
            # reservation is released, so there is no gap.
            self._prompt_preflight_count += 1
        try:
            trigger = await self._prepare_prompt(text, options)
        finally:
            # Synchronous: also runs on a cancelled chain.
            with self._state_guard:
                self._prompt_preflight_count -= 1
        if trigger is not None:
            await self._start_run(trigger, (lambda: preflight_result("started")) if preflight_result else None)

    async def _prepare_prompt(self, text: str, options: PromptOptions) -> dict[str, Any] | None:
        """Run input hooks, expand templates, queue while streaming, and validate model and auth.
        Returns the run trigger, with the run claimed, or None when the prompt was handled or queued."""
        expand_prompt_templates = options.expand_prompt_templates
        preflight_result = options.preflight_result

        # Emit input event for extension interception (before skill/template expansion)
        processed_input = await self._run_input_handlers(
            text,
            options.images,
            options.source,
            options.streaming_behavior if self.is_streaming else None,
        )
        if processed_input is None:
            if preflight_result:
                preflight_result("handled")
            return None
        current_text, current_images = processed_input

        # Expand skill commands (/skill:name args) and prompt templates (/template args)
        expanded_text = current_text
        if expand_prompt_templates:
            expanded_text = await self._expand_skill_command(expanded_text)
            expanded_text = expand_prompt_template(expanded_text, list(self.prompt_templates))

        # If streaming, queue via steer() or follow_up() based on option.
        streaming = await self._admit_prompt(options.streaming_behavior, expanded_text, current_images, claim=False)
        if not streaming:
            # Validate model
            if self.model is None:
                raise Exception(format_no_model_selected_message())

            has_configured_auth = (
                self._model_runtime.has_configured_auth(self.model.provider)
                or (await self._model_runtime.check_auth(self.model.provider)) is not None
            )
            if not has_configured_auth:
                if self._model_runtime.is_using_oauth(self.model.provider):
                    raise Exception(
                        f'Authentication failed for "{self.model.provider}". '
                        "Credentials may have expired or network is unavailable. "
                        f"Run '/login {self.model.provider}' to re-authenticate."
                    )
                raise Exception(format_no_api_key_found_message(self.model.provider))

            # A run may have started during the validation: decide again, claiming the
            # run when the session is still idle.
            streaming = await self._admit_prompt(options.streaming_behavior, expanded_text, current_images, claim=True)
        if streaming:
            if not options.streaming_behavior:
                raise Exception(
                    "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') "
                    "to queue the message."
                )
            # After the post, as in `_queue_user_input`.
            self._emit_queue_update()
            if preflight_result:
                preflight_result("queued")
            return None

        return {"messageType": "user", "prompt": expanded_text, "images": current_images}

    async def _admit_prompt(
        self, behavior: str | None, text: str, images: list[ImageContent] | None, *, claim: bool
    ) -> bool:
        """Whether a run is streaming, in which case the prompt is posted to it when
        `behavior` is set; otherwise, with `claim`, the run is claimed for the prompt.
        The decision and the post or claim are one critical section (see
        `_close_run_input`); a run that is closing is waited out, then the prompt
        queues or takes the idle path."""
        while True:
            with self._state_guard:
                closed = self._run_input_closed
                if closed is None:
                    if self._is_agent_run_active:
                        if behavior:
                            self._post_queued_input(behavior, text, images)
                        return True
                    if claim:
                        self._claim_run_locked()
                    return False
            await closed.wait()

    async def _try_execute_extension_command(self, text: str) -> bool:
        """Try to execute an extension command. Returns True if found and executed."""
        space_index = text.find(" ")
        command_name = text[1:] if space_index == -1 else text[1:space_index]
        args = "" if space_index == -1 else text[space_index + 1 :]

        command = self._extension_runner.get_command(command_name)
        if command is None:
            return False

        # Get command context from extension runner (includes session control methods)
        ctx = self._extension_runner.create_command_context()

        try:
            try:
                await command.handler(args, ctx)
            finally:
                # pi's live options object keeps a command's mutations even when it throws.
                ctx.publish_system_prompt_options()
            return True
        except Exception as err:
            # lazy: import cycle within core
            from .extensions.types import ExtensionError

            self._extension_runner.emit_error(
                ExtensionError(extension_path=f"command:{command_name}", event="command", error=str(err))
            )
            return True

    async def _expand_skill_command(self, text: str) -> str:
        """Expand skill commands (/skill:name args) to their full content."""
        if not text.startswith("/skill:"):
            return text

        space_index = text.find(" ")
        skill_name = text[7:] if space_index == -1 else text[7:space_index]
        args = "" if space_index == -1 else text[space_index + 1 :].strip()

        skill = next((s for s in self.resource_loader.get_skills().skills if s.name == skill_name), None)
        if skill is None:
            return text  # Unknown skill, pass through

        try:
            content = await fs.Path(skill.file_path).read_text(encoding="utf-8")
            body = strip_frontmatter(content).strip()
            skill_block = (
                f'<skill name="{skill.name}" location="{skill.file_path}">\n'
                f"References are relative to {skill.base_dir}.\n\n{body}\n</skill>"
            )
            return f"{skill_block}\n\n{args}" if args else skill_block
        except Exception as err:
            # lazy: import cycle within core
            from .extensions.types import ExtensionError

            self._extension_runner.emit_error(
                ExtensionError(extension_path=skill.file_path, event="skill_expansion", error=str(err))
            )
            return text  # Return original on error

    async def _queue_user_input(
        self, text: str, images: list[ImageContent] | None, behavior: str, source: str
    ) -> QueuedInputDisposition:
        if text.startswith("/"):
            self._throw_if_extension_command(text)

        processed_input = await self._run_input_handlers(text, images, source, behavior if self.is_streaming else None)
        if processed_input is None:
            return "handled"
        processed_text, processed_images = processed_input

        expanded_text = await self._expand_skill_command(processed_text)
        expanded_text = expand_prompt_template(expanded_text, list(self.prompt_templates))

        # pi queues here whether or not a run is active (input queued while idle is
        # delivered by the next run), so no streaming decision is made.
        self._post_queued_input(behavior, expanded_text, processed_images)
        # Emitted after the mailbox post (pi emits before; on one thread nothing can
        # run in between): a listener woken by the update then observes the queue —
        # mailbox FIFO puts any `has_queued_messages()` behind the post.
        self._emit_queue_update()
        return "queued"

    def steer(
        self, text: str, images: list[ImageContent] | None = None, *, source: str = "interactive"
    ) -> Awaitable[QueuedInputDisposition]:
        """Queue a steering message while the agent is running. Delivered after the
        current assistant turn finishes executing its tool calls, before the next
        LLM call. Runs input handlers, expands skill commands and prompt
        templates. Errors on extension commands. `source` is the input source
        reported to input handlers."""
        return self._queue_user_input(text, images, "steer", source)

    def follow_up(
        self, text: str, images: list[ImageContent] | None = None, *, source: str = "interactive"
    ) -> Awaitable[QueuedInputDisposition]:
        """Queue a follow-up message to be processed after the agent finishes.
        Delivered only when agent has no more tool calls or steering messages.
        Runs input handlers, expands skill commands and prompt templates. Errors
        on extension commands. `source` is the input source reported to input
        handlers."""
        return self._queue_user_input(text, images, "followUp", source)

    def _throw_if_extension_command(self, text: str) -> None:
        space_index = text.find(" ")
        command_name = text[1:] if space_index == -1 else text[1:space_index]
        command = self._extension_runner.get_command(command_name)

        if command is not None:
            raise Exception(
                f'Extension command "/{command_name}" cannot be queued. '
                "Use prompt() or execute the command when not streaming."
            )

    async def send_custom_message(
        self,
        message: CustomMessage | dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> None:
        """Send a custom message to the session. Creates a CustomMessageEntry.

        - Streaming: queues message, processed when loop pulls from queue
        - Streaming + trigger_turn False: appended to state/session once the current turn ends
        - Not streaming + trigger_turn: appends to state/session, starts new turn
        - Not streaming + no trigger: appends to state/session, no turn
        """
        remainder = self._dispatch_custom_message(message, options)
        if remainder is not None:
            await remainder()

    def _dispatch_custom_message(
        self,
        message: CustomMessage | dict[str, Any],
        options: dict[str, Any] | None,
    ) -> Callable[[], Awaitable[None]] | None:
        """pi's sendCustomMessage queues or defers in its synchronous prefix, so
        extension actions observe the delivery decision before they return. Returns
        the async remainder (starting a run or appending to the session), if any."""
        options = options or {}
        if isinstance(message, dict):
            custom_type = message.get("customType", message.get("custom_type"))
            content = message.get("content")
            display = message.get("display")
            details = message.get("details")
        else:
            custom_type = message.custom_type
            content = message.content
            display = message.display
            details = message.details

        app_message = CustomMessage(
            custom_type=custom_type,
            # Untyped extensions can pass null/missing content; normalize at ingestion.
            content=content if content is not None else [],
            display=display,
            details=details,
            timestamp=clock.now_ms(),
        )
        deliver_as = options.get("deliver_as", options.get("deliverAs"))
        trigger_turn = options.get("trigger_turn", options.get("triggerTurn"))
        if deliver_as == "nextTurn":
            # Under the guard `_prepare_run` takes the list under.
            with self._state_guard:
                self._pending_next_turn_messages.append(app_message)
            return None
        if trigger_turn is not False:
            # Decided and posted (or the run claimed) under the guard the run closes its
            # input under (see `_close_run_input`).
            with self._state_guard:
                closed = self._run_input_closed
                if self._is_agent_run_active and closed is None:
                    if deliver_as == "followUp":
                        self.agent.follow_up(app_message)
                    else:
                        self.agent.steer(app_message)
                    return None
                # Not while `agent_settled` is emitted: its handlers take the branches
                # below (deferred or appended), and one awaiting this remainder would
                # wait on its own settlement.
                wait_for_close = closed is not None and not self._is_emitting_agent_settled
                if trigger_turn and not wait_for_close:
                    if self._defer_until_settled(lambda: self.send_custom_message(message, options)):
                        return None
                    self._claim_run_locked()
                    return lambda: self._start_run({"messageType": "custom", "message": app_message})
            if wait_for_close:

                async def dispatch_after_close() -> None:
                    # The run was closing: once it has reopened or settled, decide again.
                    await closed.wait()
                    remainder = self._dispatch_custom_message(message, options)
                    if remainder is not None:
                        await remainder()

                return dispatch_after_close
        # While a run is active, appending now would put the message between an
        # assistant tool call and its result, which providers that validate message
        # order reject on replay. Defer to the end of the turn. Nothing is emitted
        # yet: message events must not describe messages the session tree does not
        # contain. Decided and queued under the guard the flush swaps under.
        with self._state_guard:
            if self._is_agent_run_active:
                self._pending_custom_messages.append(app_message)
                return None
        return lambda: self._append_custom_message_when_idle(app_message)

    async def _append_custom_message_when_idle(self, app_message: CustomMessage) -> None:
        """The idle path of `_dispatch_custom_message`. The idle decision was made
        synchronously, but a run can start before this remainder runs; re-deciding
        under `_run_admission` either queues the message for that run's flush or
        persists it with no run able to start until the transcript is refreshed."""
        async with self._run_admission:
            with self._state_guard:
                if self._is_agent_run_active:
                    self._pending_custom_messages.append(app_message)
                    return
            await self._append_custom_message(app_message)

    async def _append_custom_message(self, app_message: CustomMessage) -> None:
        await self.session_manager.append_custom_message_entry(
            app_message.custom_type,
            app_message.content,
            app_message.display,
            app_message.details,
        )
        self._refresh_finalized_context()
        self._emit(AgentMessageStartEvent(message=app_message))
        self._emit(AgentMessageEndEvent(message=app_message))

    async def _flush_pending_custom_messages(self) -> None:
        """Append custom messages queued while the agent was running.

        Called once the current turn's tool results are in agent state and
        session history. Drains with a swap-under-guard loop, like
        `_flush_pending_bash_messages`, so a concurrent dispatch append can never
        be dropped by the list reset."""
        while True:
            with self._state_guard:
                pending, self._pending_custom_messages = self._pending_custom_messages, []
            if not pending:
                return
            for app_message in pending:
                await self._append_custom_message(app_message)

    async def send_user_message(
        self,
        content: str | list[TextContent | ImageContent],
        options: dict[str, Any] | None = None,
    ) -> None:
        """Send a user message to the agent. Always triggers a turn.

        When streaming, options["deliver_as"] specifies how to queue. Set
        options["expand_prompt_templates"] to dispatch extension commands and
        expand skill commands and prompt templates (default: False)."""
        options = options or {}
        if isinstance(content, str):
            text = content
            images: list[ImageContent] | None = None
        else:
            text_parts: list[str] = []
            images = []
            for part in content:
                if getattr(part, "type", None) == "text":
                    text_parts.append(part.text)
                else:
                    images.append(part)
            text = "\n".join(text_parts)
            if not images:
                images = None

        await self.prompt(
            text,
            PromptOptions(
                expand_prompt_templates=bool(
                    options.get("expand_prompt_templates", options.get("expandPromptTemplates", False))
                ),
                streaming_behavior=options.get("deliver_as", options.get("deliverAs")),
                images=images,
                source="extension",
            ),
        )

    def clear_queue(self) -> dict[str, list[str]]:
        """Clear all queued messages and return them."""
        # The lists and the agent's queues are cleared together (`_queued_input_guard`).
        with self._queued_input_guard:
            steering = list(self._steering_messages)
            follow_up = list(self._follow_up_messages)
            self._steering_messages = []
            self._follow_up_messages = []
            self.agent.clear_all_queues()
        self._emit_queue_update()
        return {"steering": steering, "followUp": follow_up}

    @property
    def pending_message_count(self) -> int:
        """Number of pending messages (includes both steering and follow-up)."""
        return len(self._steering_messages) + len(self._follow_up_messages)

    def get_steering_messages(self) -> list[str]:
        return list(self._steering_messages)

    def get_follow_up_messages(self) -> list[str]:
        return list(self._follow_up_messages)

    @property
    def resource_loader(self) -> Any:
        return self._resource_loader

    def _request_abort(self) -> None:
        """The synchronous prefix of `abort()`: everything pi runs before its
        first await, so an extension's `ctx.abort()` cancels the agent before
        control returns to the tool loop (regression #8935)."""
        with self._state_guard:
            self._abort_generation += 1
            if self._is_agent_run_active:
                self._agent_run_abort_requested = True
            if self._is_before_settle:
                self._abort_during_before_settle = True
        self.abort_retry()
        self.abort_compaction()
        self.abort_branch_summary()
        self.agent.abort()

    async def abort(self) -> None:
        """Abort current operation and wait for agent to become idle."""
        self._request_abort()
        await self.wait_for_idle()

    async def wait_for_idle(self) -> None:
        # The check and the waiter are one step under the guard
        # `_resolve_idle_wait_if_idle` takes: a session that turns idle in
        # between would find no waiter to wake.
        with self._state_guard:
            if self.is_idle:
                return
            event = self._get_idle_wait_event()
        await event.wait()

    # =========================================================================
    # Model Management
    # =========================================================================

    async def _emit_model_select(self, next_model: Model, previous_model: Model | None, source: str) -> None:
        if models_are_equal(previous_model, next_model):
            return
        await self._extension_runner.emit(
            {"type": "model_select", "model": next_model, "previousModel": previous_model, "source": source}
        )

    async def set_model(self, model: Model, *, persist: bool = False) -> None:
        """Set model directly. Validates auth and saves to the session transcript.

        Persists to global defaults only when `persist` is true. pi passes a
        `ModelMutationOptions` object here; the interface has the single
        `persist` field and no other caller, so it stays a keyword argument.
        """
        async with self._model_change_lock:
            if await self._model_runtime.check_auth(model.provider) is None:
                raise Exception(f"No API key for {model.provider}/{model.id}")

            previous_model = self.model
            thinking_level = self._get_thinking_level_for_model_switch(model)
            self.agent.state.model = model
            await self.session_manager.append_model_change(model.provider, model.id)
            if persist:
                self.settings_manager.set_default_model_and_provider(model.provider, model.id)
                self._add_persisted_default_to_non_empty_scope(model)

            # Apply thinking level for the new model.
            # Per-model thinking level overrides take priority over the global default.
            # Model persistence does not implicitly rewrite the global thinking default.
            await self.set_thinking_level(thinking_level)

        await self._emit_model_select(model, previous_model, "set")

    def _add_persisted_default_to_non_empty_scope(self, model: Model) -> None:
        if not self._scoped_models:
            return
        if any(models_are_equal(scoped.model, model) for scoped in self._scoped_models):
            return

        self._scoped_models = [*self._scoped_models, ScopedModel(model=model)]

        enabled_models = self.settings_manager.get_enabled_models()
        if not enabled_models:
            return

        model_reference = f"{model.provider}/{model.id}"
        if any(pattern.lower() == model_reference.lower() for pattern in enabled_models):
            return
        self.settings_manager.set_enabled_models([*enabled_models, model_reference])

    async def cycle_model(self, direction: str = "forward", *, persist: bool = False) -> ModelCycleResult | None:
        """Cycle to next/previous model. Uses scoped models (--models flag) if
        available, otherwise all available models."""
        async with self._model_change_lock:
            if self._scoped_models:
                cycled = await self._cycle_scoped_model(direction, persist=persist)
            else:
                cycled = await self._cycle_available_model(direction, persist=persist)
        if cycled is None:
            return None
        result, previous_model = cycled
        await self._emit_model_select(result.model, previous_model, "cycle")
        return result

    async def _cycle_scoped_model(self, direction: str, *, persist: bool) -> tuple[ModelCycleResult, Model] | None:
        available_ids = {(model.provider, model.id) for model in self._model_runtime.get_available_snapshot()}
        scoped_models = [
            scoped for scoped in self._scoped_models if (scoped.model.provider, scoped.model.id) in available_ids
        ]
        current_model = self.model
        current_index = next((i for i, sm in enumerate(scoped_models) if models_are_equal(sm.model, current_model)), -1)
        next_index = _get_next_cycle_index(current_index, len(scoped_models), direction)
        if next_index is None:
            return None
        next_scoped = scoped_models[next_index]
        thinking_level = self._get_thinking_level_for_model_switch(next_scoped.model, next_scoped.thinking_level)

        # Apply model
        self.agent.state.model = next_scoped.model
        await self.session_manager.append_model_change(next_scoped.model.provider, next_scoped.model.id)
        if persist:
            self.settings_manager.set_default_model_and_provider(next_scoped.model.provider, next_scoped.model.id)
            self._add_persisted_default_to_non_empty_scope(next_scoped.model)

        # Apply thinking level for the new model.
        # - An explicit scoped model thinking level overrides defaults
        # - Per-model thinking level overrides take priority over the global default
        # set_thinking_level clamps to model capabilities.
        # Model persistence does not implicitly rewrite the global thinking default.
        await self.set_thinking_level(thinking_level)

        return (
            ModelCycleResult(model=next_scoped.model, thinking_level=self.thinking_level, is_scoped=True),
            current_model,
        )

    async def _cycle_available_model(self, direction: str, *, persist: bool) -> tuple[ModelCycleResult, Model] | None:
        available_models = self._model_runtime.get_available_snapshot()
        current_model = self.model
        current_index = next((i for i, m in enumerate(available_models) if models_are_equal(m, current_model)), -1)
        next_index = _get_next_cycle_index(current_index, len(available_models), direction)
        if next_index is None:
            return None
        next_model = available_models[next_index]

        thinking_level = self._get_thinking_level_for_model_switch(next_model)
        self.agent.state.model = next_model
        await self.session_manager.append_model_change(next_model.provider, next_model.id)
        if persist:
            self.settings_manager.set_default_model_and_provider(next_model.provider, next_model.id)
            self._add_persisted_default_to_non_empty_scope(next_model)

        # Apply thinking level for the new model.
        # Model persistence does not implicitly rewrite the global thinking default.
        await self.set_thinking_level(thinking_level)

        return ModelCycleResult(model=next_model, thinking_level=self.thinking_level, is_scoped=False), current_model

    # =========================================================================
    # Thinking Level Management
    # =========================================================================

    async def set_thinking_level(self, level: str, *, persist: bool = False) -> None:
        """Set thinking level, clamped to model capabilities.

        Saves the clamped level to the session transcript only if the level
        actually changes; persists the *requested* level to global defaults
        only when `persist` is true.
        """
        available_levels = self.get_available_thinking_levels()
        effective_level = level if level in available_levels else self._clamp_thinking_level(level, available_levels)

        # Only append to the session if actually changing
        previous_level = self.agent.state.thinking_level
        is_changing = effective_level != previous_level

        self.agent.state.thinking_level = effective_level

        if persist:
            self.settings_manager.set_default_thinking_level(level)

        if is_changing:
            await self.session_manager.append_thinking_level_change(effective_level)
            self._emit(ThinkingLevelChangedEvent(level=effective_level))
            tonio.spawn.without_tracking(
                self._extension_runner.emit(
                    {"type": "thinking_level_select", "level": effective_level, "previousLevel": previous_level}
                )
            )

    async def cycle_thinking_level(self, *, persist: bool = False) -> str | None:
        """Cycle to next thinking level. None if model doesn't support thinking."""
        if not self.supports_thinking():
            return None

        levels = self.get_available_thinking_levels()
        current_index = levels.index(self.thinking_level) if self.thinking_level in levels else -1
        next_level = levels[(current_index + 1) % len(levels)]

        await self.set_thinking_level(next_level, persist=persist)
        return next_level

    def get_available_thinking_levels(self) -> list[str]:
        """Available thinking levels for the current model."""
        if self.model is None:
            return list(THINKING_LEVEL_OPTIONS)
        return list(get_supported_thinking_levels(self.model))

    def supports_thinking(self) -> bool:
        return bool(self.model is not None and self.model.reasoning)

    def _get_thinking_level_for_model_switch(
        self, target_model: Model | None = None, explicit_level: str | None = None
    ) -> str:
        if explicit_level is not None:
            return explicit_level
        # Per-model default takes priority when switching to a model that has one
        if target_model is not None:
            per_model = self.settings_manager.get_model_thinking_level(target_model.provider, target_model.id)
            if per_model is not None:
                return per_model
        return self.settings_manager.get_default_thinking_level() or self.thinking_level or DEFAULT_THINKING_LEVEL

    def _clamp_thinking_level(self, level: str, _available_levels: list[str]) -> str:
        return clamp_thinking_level(self.model, level) if self.model is not None else "off"

    # =========================================================================
    # Queue Mode Management
    # =========================================================================

    def sync_queue_modes_from_settings(self) -> None:
        self.agent.steering_mode = self.settings_manager.get_steering_mode()
        self.agent.follow_up_mode = self.settings_manager.get_follow_up_mode()

    def set_steering_mode(self, mode: str) -> None:
        self.agent.steering_mode = mode
        self.settings_manager.set_steering_mode(mode)

    def set_follow_up_mode(self, mode: str) -> None:
        self.agent.follow_up_mode = mode
        self.settings_manager.set_follow_up_mode(mode)

    # =========================================================================
    # Compaction
    # =========================================================================

    async def _run_default_compaction(
        self,
        preparation: CompactionPreparation,
        model: Model,
        custom_instructions: str | None,
        cancel,
        reason: str,
    ) -> CompactionResult:
        """Generate Pi's built-in compaction summary for manual and automatic compaction."""
        # Resolve the request only when pidrei summarizes itself: routing may call models or fail.
        request = await self._get_summarization_request_auth(model, cancel)
        return await run_compact(
            preparation,
            request["model"],
            request["api_key"],
            request["headers"],
            custom_instructions,
            cancel,
            request["thinking_level"],
            self.agent.stream_function,
            request["env"],
            _retry_policy_from(self.settings_manager.get_retry_settings()),
            self._summarization_retry_callbacks({"source": "compaction", "reason": reason}),
            None,  # session_id
        )

    async def compact(self, custom_instructions: str | None = None) -> CompactionResult:
        """Manually compact the session context.

        This is the manual entry point used by `/compact`, RPC, and extensions. It is
        separate from automatic threshold/overflow compaction, which enters through
        `_check_compaction()` and `_run_auto_compaction()`. After preparation and the
        `session_before_compact` hook, both paths call the lower-level `compact()`
        function imported from `./compaction`, unless the hook cancels or supplies a
        custom result.

        Aborts the current agent operation first. Manual compaction never retries or
        continues the interrupted agent turn.

        `custom_instructions`: optional instructions for the compaction summary."""
        await self.abort()
        compaction_cancel = CancelToken()
        self._compaction_cancel = compaction_cancel
        self._emit(CompactionStartEvent(reason="manual"))
        from_extension = False
        cancelled_by_extension = False

        try:
            model = self.model
            if model is None:
                raise Exception(format_no_model_selected_message())

            settings = _compaction_settings_from(self.settings_manager.get_compaction_settings(model))
            path_entries = self.session_manager.get_branch()

            preparation = prepare_compaction(path_entries, settings)
            if preparation is None:
                # Check why we can't compact
                last_entry = path_entries[-1] if path_entries else None
                if last_entry is not None and last_entry.get("type") == "compaction":
                    raise Exception("Already compacted")
                raise Exception("Nothing to compact (session too small)")

            extension_compaction: CompactionResult | None = None

            if self._extension_runner.has_handlers("session_before_compact"):
                result = await self._extension_runner.emit(
                    {
                        "type": "session_before_compact",
                        "preparation": preparation,
                        "branchEntries": path_entries,
                        "customInstructions": custom_instructions,
                        "reason": "manual",
                        "willRetry": False,
                        "signal": self._compaction_cancel,
                    }
                )

                if isinstance(result, dict) and result.get("cancel"):
                    cancelled_by_extension = True
                    raise Exception("Compaction cancelled")

                if isinstance(result, dict) and result.get("compaction") is not None:
                    extension_compaction = result["compaction"]
                    from_extension = True

            if extension_compaction is not None:
                # Extension provided compaction content
                summary = extension_compaction.summary
                first_kept_entry_id = extension_compaction.first_kept_entry_id
                tokens_before = extension_compaction.tokens_before
                usage = extension_compaction.usage
                details = extension_compaction.details
            else:
                # Shared default summary generator, also used by automatic compaction.
                result = await self._run_default_compaction(
                    preparation,
                    model,
                    custom_instructions,
                    self._compaction_cancel,
                    "manual",
                )
                summary = result.summary
                first_kept_entry_id = result.first_kept_entry_id
                tokens_before = result.tokens_before
                usage = result.usage
                details = result.details

            if self._compaction_cancel.cancelled:
                raise Exception("Compaction cancelled")

            await self.session_manager.append_compaction(
                summary, first_kept_entry_id, tokens_before, details, from_extension, usage
            )
            new_entries = self.session_manager.get_entries()
            self._refresh_finalized_context()
            estimated_tokens_after = _estimate_messages_tokens(self.session_manager.build_session_projection().messages)

            # Get the saved compaction entry for the extension event
            saved_compaction_entry = next(
                (e for e in new_entries if e.get("type") == "compaction" and e.get("summary") == summary), None
            )

            if self._extension_runner is not None and saved_compaction_entry is not None:
                await self._extension_runner.emit(
                    {
                        "type": "session_compact",
                        "compactionEntry": saved_compaction_entry,
                        "fromExtension": from_extension,
                        "reason": "manual",
                        "willRetry": False,
                    }
                )

            compaction_result = CompactionResult(
                summary=summary,
                first_kept_entry_id=first_kept_entry_id,
                tokens_before=tokens_before,
                estimated_tokens_after=estimated_tokens_after,
                usage=usage,
                details=details,
            )
            # compaction_end listeners may submit queued prompts, so expose idle
            # state before notifying them.
            self._clear_manual_compaction_state()
            self._emit(CompactionEndEvent(reason="manual", result=compaction_result, aborted=False, will_retry=False))
            return compaction_result
        except Exception as error:
            message = str(error)
            aborted = compaction_cancel.cancelled or cancelled_by_extension
            error_message = None if aborted else f"Compaction failed: {message}"
            self._clear_manual_compaction_state()
            self._emit(
                CompactionEndEvent(
                    reason="manual",
                    result=None,
                    aborted=aborted,
                    will_retry=False,
                    error_message=error_message,
                )
            )
            await self._emit_session_compact_failed(
                reason="manual",
                error_message=error_message,
                aborted=aborted,
                will_retry=False,
                from_extension=from_extension,
            )
            raise
        finally:
            self._clear_manual_compaction_state()

    def _clear_manual_compaction_state(self) -> None:
        self._compaction_cancel = None
        self._resolve_idle_wait_if_idle()

    def abort_compaction(self) -> None:
        """Cancel in-progress compaction (manual or auto)."""
        # One read each: the compaction clears its field from another coroutine.
        compaction_cancel = self._compaction_cancel
        if compaction_cancel is not None:
            compaction_cancel.cancel()
        auto_compaction_cancel = self._auto_compaction_cancel
        if auto_compaction_cancel is not None:
            auto_compaction_cancel.cancel()

    def abort_branch_summary(self) -> None:
        """Cancel in-progress branch summarization."""
        # One read: a navigation clears the field from another coroutine.
        branch_summary_cancel = self._branch_summary_cancel
        if branch_summary_cancel is not None:
            branch_summary_cancel.cancel()

    async def _check_compaction(self, assistant_message: AssistantMessage, skip_aborted_check: bool = True) -> bool:
        """Dispatch automatic compaction after `agent_end` or before prompt submission.
        Manual compaction does not call this method; it enters through `compact()`.

        Automatic cases:
        1. Overflow with retry: a context-overflow error or recoverable length stop;
           remove the failed assistant message, compact, and retry the turn once.
        2. Overflow without retry: a successful response exceeded the configured
           context window; compact but preserve the completed response.
        3. Threshold without retry: valid or estimated context usage crossed the
           configured threshold; compact without retrying the completed response.

        Each case calls `_run_auto_compaction()`. After preparation and the
        `session_before_compact` hook, that method calls the lower-level `compact()`
        function imported from `./compaction`, unless the hook cancels or supplies a
        custom result.

        `skip_aborted_check`: when False, include aborted messages (for the pre-prompt
        check). Returns whether the post-run loop should call `agent.continue_()` for
        overflow recovery or queued messages."""
        # Captured before the overflow path's omission await, so an abort landing
        # there cancels the compaction whose token does not exist yet.
        abort_generation = self._abort_generation
        settings = _compaction_settings_from(self.settings_manager.get_compaction_settings(self.model))
        if not settings.enabled:
            return False

        # Skip if message was aborted (user cancelled) - unless skip_aborted_check is False
        if skip_aborted_check and assistant_message.stop_reason == "aborted":
            return False

        # Skip overflow check if the message came from a different model (e.g. the
        # user switched from a smaller-context to a larger-context model). Under a
        # virtual selection, the physical model that produced the message supplies
        # the limits.
        message_model = self._model_for_message(assistant_message)
        same_model = message_model is not None
        limits_model = message_model if message_model is not None else self.model
        context_window = (limits_model.context_window if limits_model is not None else 0) or 0

        # Skip compaction checks if this assistant message is older than the latest
        # compaction boundary. This prevents a stale pre-compaction usage/error
        # from retriggering compaction on the first prompt after compaction.
        compaction_entry = get_latest_compaction_entry(self.session_manager.get_branch())
        assistant_is_from_before_compaction = (
            compaction_entry is not None
            and assistant_message.timestamp <= _iso_to_epoch_ms(compaction_entry.get("timestamp"))
        )
        if assistant_is_from_before_compaction:
            return False

        # Automatic cases 1 and 2: context overflow. A length stop is recoverable when
        # output ended below the model's original desired limit, independent of the
        # configured context size or any context-clamped provider request limit.
        current_projection = self.session_manager.build_session_projection()
        assistant_entry_id = self._find_persisted_message_entry_id(assistant_message)
        assistant_is_projected = assistant_entry_id is None or any(
            entry.source_entry["id"] == assistant_entry_id
            and any(getattr(message, "role", None) == "assistant" for message in entry.messages)
            for entry in current_projection.entries
        )
        branch = self.session_manager.get_branch()
        assistant_index = (
            next((i for i, entry in enumerate(branch) if entry["id"] == assistant_entry_id), -1)
            if assistant_entry_id
            else -1
        )
        entries_after_assistant = branch[assistant_index + 1 :] if assistant_index >= 0 else []
        has_post_assistant_context_edit = any(entry.get("type") == "context_edit" for entry in entries_after_assistant)
        latest_assistant_edit = next(
            (
                entry
                for entry in reversed(entries_after_assistant)
                if entry.get("type") == "context_edit" and entry.get("targetId") == assistant_entry_id
            ),
            None,
        )
        assistant_retained_for_explicit_recovery = assistant_entry_id is None or (
            not any(entry.get("type") == "compaction" for entry in entries_after_assistant)
            and (latest_assistant_edit is None or latest_assistant_edit.get("replacement") is not None)
        )
        assistant_usage_matches_projection = assistant_is_projected and not has_post_assistant_context_edit
        explicit_overflow = assistant_message.stop_reason == "error" and is_context_overflow(assistant_message)
        context_overflow = same_model and (
            (explicit_overflow and assistant_retained_for_explicit_recovery)
            or (assistant_usage_matches_projection and is_context_overflow(assistant_message, context_window))
        )
        recoverable_length = (
            message_model is not None
            and assistant_is_projected
            and is_recoverable_length(assistant_message, message_model.max_tokens)
        )
        if context_overflow or recoverable_length:
            will_retry = assistant_message.stop_reason != "stop"

            # Case 2: the response completed successfully. Compact, but do not retry
            # because agent.continue_() cannot continue from a completed assistant
            # response.
            if not will_retry:
                return await self._run_auto_compaction("overflow", False, abort_generation)

            if self._overflow_recovery_attempted:
                error_message = (
                    (
                        "Context overflow recovery failed after one compact-and-retry attempt. "
                        "Try reducing context or switching to a larger-context model."
                    )
                    if context_overflow
                    else "Truncated response recovery failed after one compact-and-retry attempt."
                )
                self._emit(
                    CompactionEndEvent(
                        reason="overflow",
                        result=None,
                        aborted=False,
                        will_retry=False,
                        error_message=error_message,
                    )
                )
                await self._emit_session_compact_failed(
                    reason="overflow",
                    error_message=error_message,
                    aborted=False,
                    will_retry=False,
                    from_extension=False,
                )
                return False

            # Persistently omit the selected final attempt before post-run recovery compaction.
            self._overflow_recovery_attempted = True
            await self._omit_recovery_attempt(assistant_message)
            retry = await self._run_auto_compaction("overflow", will_retry, abort_generation)
            if retry:
                with self._state_guard:
                    self._failed_response = assistant_message
            return retry

        # Case 3: threshold compaction without retry. For error messages or all-zero
        # usage messages, estimate from the last valid response so sessions hitting
        # persistent API errors can still compact and do not reset context accounting.
        projection = current_projection
        has_context_edits = any(entry.source_entry.get("type") == "context_edit" for entry in projection.entries)
        direct_context_tokens = (
            calculate_context_tokens(assistant_message.usage) if assistant_message.usage is not None else 0
        )
        if has_context_edits:
            context_tokens = estimate_projected_context_tokens(projection, branch).tokens
        elif assistant_message.stop_reason == "error" or direct_context_tokens == 0:
            messages = self.agent.state.messages
            estimate = estimate_context_tokens(messages)
            # Without provider usage, estimate.tokens is the pure message-size estimate.
            # Only usage-backed estimates need the stale pre-compaction check.
            if estimate.last_usage_index is not None:
                # Verify the usage source is post-compaction. Kept pre-compaction messages
                # have stale usage reflecting the old (larger) context and would falsely
                # trigger compaction right after one just finished.
                usage_msg = messages[estimate.last_usage_index]
                if (
                    compaction_entry is not None
                    and getattr(usage_msg, "role", None) == "assistant"
                    and usage_msg.timestamp <= _iso_to_epoch_ms(compaction_entry.get("timestamp"))
                ):
                    return False
            context_tokens = estimate.tokens
        else:
            context_tokens = direct_context_tokens
        if should_compact(context_tokens, context_window, settings):
            return await self._run_auto_compaction("threshold", False, abort_generation)
        return False

    async def _run_auto_compaction(self, reason: str, will_retry: bool, abort_generation: int | None = None) -> bool:
        """Execute threshold or overflow compaction. Manual compaction uses
        `AgentSession.compact()` instead. Both paths call the lower-level `compact()`
        function imported from `./compaction` after preparation and extension
        interception.

        `reason`: the automatic trigger selected by `_check_compaction()`.
        `will_retry`: whether to continue the interrupted turn after overflow
        compaction. Returns whether the post-run loop should call
        `agent.continue_()`.
        `abort_generation`: `_abort_generation` as captured by the caller before
        its own awaits; defaults to the value on entry."""
        if abort_generation is None:
            abort_generation = self._abort_generation
        model = self.model
        settings = _compaction_settings_from(self.settings_manager.get_compaction_settings(model))
        compaction_cancel: CancelToken | None = None
        started = False
        from_extension = False
        cancelled_by_extension = False

        try:
            if model is None:
                return False

            path_entries = self.session_manager.get_branch()
            preparation = prepare_compaction(path_entries, settings)
            if preparation is None:
                return False

            # Publishing the token and checking for an earlier abort is one critical
            # section, paired with `_request_abort` (flag + generation under the same
            # guard, then `abort_compaction()`): an abort either finds the token or
            # is seen here. The run flag covers an abort since the run was claimed; the
            # generation covers one since the caller captured it.
            compaction_cancel = CancelToken()
            with self._state_guard:
                self._auto_compaction_cancel = compaction_cancel
                abort_requested = self._abort_generation != abort_generation or (
                    self._is_agent_run_active and self._agent_run_abort_requested
                )
            if abort_requested:
                compaction_cancel.cancel()
            started = True
            self._emit(CompactionStartEvent(reason=reason))
            compaction_cancel.raise_if_cancelled()

            extension_compaction: CompactionResult | None = None

            if self._extension_runner.has_handlers("session_before_compact"):
                extension_result = await self._extension_runner.emit(
                    {
                        "type": "session_before_compact",
                        "preparation": preparation,
                        "branchEntries": path_entries,
                        "customInstructions": None,
                        "reason": reason,
                        "willRetry": will_retry,
                        "signal": compaction_cancel,
                    }
                )

                if isinstance(extension_result, dict) and extension_result.get("cancel"):
                    cancelled_by_extension = True
                    raise Exception("Compaction cancelled")

                if isinstance(extension_result, dict) and extension_result.get("compaction") is not None:
                    extension_compaction = extension_result["compaction"]
                    from_extension = True
            compaction_cancel.raise_if_cancelled()

            if extension_compaction is not None:
                summary = extension_compaction.summary
                first_kept_entry_id = extension_compaction.first_kept_entry_id
                tokens_before = extension_compaction.tokens_before
                usage = extension_compaction.usage
                details = extension_compaction.details
            else:
                # Shared default summary generator, also used by manual compaction.
                compact_result = await self._run_default_compaction(
                    preparation,
                    model,
                    None,
                    compaction_cancel,
                    reason,
                )
                summary = compact_result.summary
                first_kept_entry_id = compact_result.first_kept_entry_id
                tokens_before = compact_result.tokens_before
                usage = compact_result.usage
                details = compact_result.details
            compaction_cancel.raise_if_cancelled()

            await self.session_manager.append_compaction(
                summary, first_kept_entry_id, tokens_before, details, from_extension, usage
            )
            new_entries = self.session_manager.get_entries()
            self._refresh_finalized_context()
            estimated_tokens_after = _estimate_messages_tokens(self.session_manager.build_session_projection().messages)

            saved_compaction_entry = next(
                (e for e in new_entries if e.get("type") == "compaction" and e.get("summary") == summary), None
            )

            if self._extension_runner is not None and saved_compaction_entry is not None:
                await self._extension_runner.emit(
                    {
                        "type": "session_compact",
                        "compactionEntry": saved_compaction_entry,
                        "fromExtension": from_extension,
                        "reason": reason,
                        "willRetry": will_retry,
                    }
                )

            result = CompactionResult(
                summary=summary,
                first_kept_entry_id=first_kept_entry_id,
                tokens_before=tokens_before,
                estimated_tokens_after=estimated_tokens_after,
                usage=usage,
                details=details,
            )
            self._emit(CompactionEndEvent(reason=reason, result=result, aborted=False, will_retry=will_retry))

            if will_retry:
                return True

            # Auto-compaction can complete while follow-up/steering/custom messages
            # are waiting. Continue once so queued messages are delivered.
            return await self.agent.has_queued_messages()
        except Exception as error:
            message = str(error) or "compaction failed"
            aborted = (compaction_cancel is not None and compaction_cancel.cancelled) or cancelled_by_extension
            if started:
                error_message = (
                    None
                    if aborted
                    else f"Context overflow recovery failed: {message}"
                    if reason == "overflow"
                    else f"Auto-compaction failed: {message}"
                )
                self._emit(
                    CompactionEndEvent(
                        reason=reason,
                        result=None,
                        aborted=aborted,
                        will_retry=False,
                        error_message=error_message,
                    )
                )
                await self._emit_session_compact_failed(
                    reason=reason,
                    error_message=error_message,
                    aborted=aborted,
                    will_retry=False,
                    from_extension=from_extension,
                )
            return False
        finally:
            if self._auto_compaction_cancel is compaction_cancel:
                self._auto_compaction_cancel = None
            self._resolve_idle_wait_if_idle()

    def set_auto_compaction_enabled(self, enabled: bool) -> None:
        self.settings_manager.set_compaction_enabled(enabled)

    @property
    def auto_compaction_enabled(self) -> bool:
        return self.settings_manager.get_compaction_enabled()

    # =========================================================================
    # Extension bindings
    # =========================================================================

    async def bind_extensions(self, bindings: ExtensionBindings) -> None:
        if bindings.ui_context is not None:
            self._extension_ui_context = bindings.ui_context
        if bindings.mode is not None:
            self._extension_mode = bindings.mode
        if bindings.command_context_actions is not None:
            self._extension_command_context_actions = bindings.command_context_actions
        if bindings.abort_handler is not None:
            self._extension_abort_handler = bindings.abort_handler
        if bindings.shutdown_handler is not None:
            self._extension_shutdown_handler = bindings.shutdown_handler
        if bindings.on_error is not None:
            self._extension_error_listener = bindings.on_error

        self._extensions_bound = True
        self._apply_extension_bindings(self._extension_runner)
        await self._extension_runner.emit(self._session_start_event)
        self._extension_runner.report_unhandled_mcp_servers()
        await self._extend_resources_from_extensions(
            "reload" if self._session_start_event.get("reason") == "reload" else "startup"
        )

    async def _extend_resources_from_extensions(self, reason: str) -> None:
        if not self._extension_runner.has_handlers("resources_discover"):
            return

        discovered = await self._extension_runner.emit_resources_discover(self._cwd, reason)

        if not discovered.skill_paths and not discovered.prompt_paths and not discovered.theme_paths:
            return

        extension_paths = {
            "skill_paths": self._build_extension_resource_paths(discovered.skill_paths),
            "prompt_paths": self._build_extension_resource_paths(discovered.prompt_paths),
            "theme_paths": self._build_extension_resource_paths(discovered.theme_paths),
        }

        await self._resource_loader.extend_resources(extension_paths)
        # The active names, the registry and the hidden set are read as one loadout.
        with self._tool_loadout_guard:
            self._rebuild_system_prompt(self.get_active_tool_names())

    def _build_extension_resource_paths(self, entries: list[dict[str, str]]) -> list[dict[str, Any]]:
        results = []
        for entry in entries:
            extension_path = entry["extension_path"]
            source = self._get_extension_source_label(extension_path)
            base_dir = None if is_synthetic_path(extension_path) else os.path.dirname(extension_path)
            results.append(
                {
                    "path": entry["path"],
                    "metadata": {
                        "source": source,
                        "scope": "temporary",
                        "origin": "top-level",
                        "base_dir": base_dir,
                    },
                }
            )
        return results

    def _get_extension_source_label(self, extension_path: str) -> str:
        if is_synthetic_path(extension_path):
            return "extension:" + extension_path.replace("<", "").replace(">", "")
        base = os.path.basename(extension_path)
        name = re.sub(r"\.(py|ts|js)$", "", base)
        return f"extension:{name}"

    def _apply_extension_bindings(self, runner: ExtensionRunner) -> None:
        runner.set_ui_context(self._extension_ui_context, self._extension_mode)
        runner.bind_command_context(self._extension_command_context_actions)

        if self._extension_error_unsubscriber is not None:
            self._extension_error_unsubscriber()
        self._extension_error_unsubscriber = (
            runner.on_error(self._extension_error_listener) if self._extension_error_listener is not None else None
        )

    def _refresh_current_model_from_registry(self) -> None:
        current_model = self.model
        if current_model is None:
            return

        refreshed_model = self._model_runtime.get_model(current_model.provider, current_model.id)
        if refreshed_model is None or refreshed_model is current_model:
            return

        self.agent.state.model = refreshed_model

    def _bind_extension_core(self, runner: ExtensionRunner) -> None:
        def get_commands() -> list[Any]:
            # lazy: import cycle within core
            from .slash_commands import SlashCommandInfo

            extension_commands = [
                SlashCommandInfo(
                    name=command.invocation_name,
                    description=command.description,
                    source="extension",
                    source_info=command.source_info,
                )
                for command in runner.get_registered_commands()
            ]

            templates = [
                SlashCommandInfo(
                    name=template.name,
                    description=template.description,
                    source="prompt",
                    source_info=template.source_info,
                )
                for template in self.prompt_templates
            ]

            skills = [
                SlashCommandInfo(
                    name=f"skill:{skill.name}",
                    description=skill.description,
                    source="skill",
                    source_info=skill.source_info,
                )
                for skill in self._resource_loader.get_skills().skills
            ]

            return [*extension_commands, *templates, *skills]

        def send_message_action(message: Any, options: Any = None) -> None:
            # lazy: import cycle within core
            from .extensions.types import ExtensionError

            # Queueing and settled deferral happen before returning, as in pi's synchronous
            # prefix; a spawned dispatch would race the loop's next queue poll.
            try:
                remainder = self._dispatch_custom_message(message, options)
            except Exception as err:
                runner.emit_error(ExtensionError(extension_path="<runtime>", event="send_message", error=str(err)))
                return
            if remainder is None:
                return

            async def run() -> None:
                try:
                    await remainder()
                except Exception as err:
                    runner.emit_error(ExtensionError(extension_path="<runtime>", event="send_message", error=str(err)))

            tonio.spawn.without_tracking(run())

        def send_user_message_action(content: Any, options: Any = None) -> None:
            async def run() -> None:
                try:
                    await self.send_user_message(content, options)
                except Exception as err:
                    # lazy: import cycle within core
                    from .extensions.types import ExtensionError

                    runner.emit_error(
                        ExtensionError(extension_path="<runtime>", event="send_user_message", error=str(err))
                    )

            # A user message always triggers a turn; pi defers it synchronously during agent_settled.
            if self._defer_until_settled(run):
                return
            tonio.spawn.without_tracking(run())

        async def append_entry_action(custom_type: str, data: Any = None) -> None:
            entry_id = await self.session_manager.append_custom_entry(custom_type, data)
            entry = self.session_manager.get_entry(entry_id)
            if entry is not None:
                self._emit(EntryAppendedEvent(entry=entry))

        async def append_usage_action(record: UsageRecord) -> None:
            entry = await self.session_manager.append_usage(
                record.kind, record.provider, record.model, record.usage, record.note
            )
            self._emit(EntryAppendedEvent(entry=entry))

        async def set_model_action(model: Model) -> bool:
            if not self._model_runtime.has_configured_auth(model.provider):
                return False
            await self.set_model(model)
            return True

        def compact_action(options: Any = None) -> None:
            async def run() -> None:
                options_dict = options or {}
                try:
                    result = await self.compact(options_dict.get("custom_instructions"))
                    on_complete = options_dict.get("on_complete")
                    if on_complete is not None:
                        on_complete(result)
                except Exception as error:
                    on_error = options_dict.get("on_error")
                    if on_error is not None:
                        on_error(error)

            tonio.spawn.without_tracking(run())

        def abort_action() -> None:
            if self._extension_abort_handler is not None:
                self._extension_abort_handler()
                return
            # pi: `void this.abort()` — the cancel lands synchronously; only
            # the idle wait is discarded.
            self._request_abort()

        runner.bind_core(
            {
                "send_message": send_message_action,
                "send_user_message": send_user_message_action,
                "append_entry": append_entry_action,
                "append_usage": append_usage_action,
                "set_session_name": lambda name: self.set_session_name(name),
                "get_session_name": lambda: self.session_manager.get_session_name(),
                "set_label": lambda entry_id, label: self.session_manager.append_label_change(entry_id, label),
                # `set_session_name`/`set_label`/`append_entry`/`append_usage`/`set_thinking_level`
                # now return coroutines; `loader.py` awaits them.
                "get_active_tools": lambda: self.get_active_tool_names(),
                "get_all_tools": lambda: self.get_all_tools(),
                "get_settings": lambda: self.settings_manager.get_settings(),
                "set_active_tools": lambda tool_names: self.set_active_tools_by_name(tool_names),
                "update_active_tools": lambda update: self.update_active_tools(update),
                "register_tools": self._register_extension_tools,
                "get_commands": get_commands,
                "set_model": set_model_action,
                "get_thinking_level": lambda: self.thinking_level,
                "set_thinking_level": lambda level: self.set_thinking_level(level),
            },
            {
                "get_model": lambda: self.model,
                "get_scoped_models": lambda: self._scoped_models,
                "is_idle": lambda: self.is_idle,
                "is_project_trusted": lambda: self.settings_manager.is_project_trusted(),
                "get_signal": lambda: self.agent.signal,
                "abort": abort_action,
                "has_pending_messages": lambda: self.pending_message_count > 0,
                "shutdown": lambda: (
                    self._extension_shutdown_handler() if self._extension_shutdown_handler is not None else None
                ),
                "get_context_usage": lambda: self.get_context_usage(),
                "compact": compact_action,
                "get_system_prompt": lambda: self.system_prompt,
                "check_out_system_prompt_options": self._check_out_system_prompt_options,
                "publish_system_prompt_options": self._publish_system_prompt_options,
                "execute_tool": self._execute_nested_tool_call,
                "get_callable_tools": self._get_callable_tools,
            },
            {
                "register_provider": lambda name, provider_config: (
                    self._model_runtime.register_provider(name, provider_config),
                    self._refresh_current_model_from_registry(),
                )[0],
                "register_native_provider": lambda provider: (
                    self._model_runtime.register_native_provider(provider),
                    self._refresh_current_model_from_registry(),
                )[0],
                "unregister_provider": lambda name: (
                    self._model_runtime.unregister_provider(name),
                    self._refresh_current_model_from_registry(),
                )[0],
                "register_virtual_model": lambda definition: (
                    self._model_runtime.register_virtual_model(definition),
                    self._refresh_current_model_from_registry(),
                )[0],
                "unregister_virtual_model": lambda provider, model_id: (
                    self._model_runtime.unregister_virtual_model(provider, model_id),
                    self._refresh_current_model_from_registry(),
                )[0],
            },
        )

    def _refresh_tool_registry(
        self, active_tool_names: list[str] | None = None, include_all_extension_tools: bool | None = None
    ) -> None:
        with self._tool_loadout_guard:
            self._refresh_tool_registry_locked(active_tool_names, include_all_extension_tools)

    def _register_extension_tools(
        self,
        extension: Any,
        registered: list[Any],
        update_active: Callable[[list[str]], list[str] | None] | None,
    ) -> None:
        """`pi.register_tools()` once the session is bound: the tools are recorded and the
        session refreshed in one step, so a refresh never walks an extension's tools while
        they change and readers see every tool of the call or none, then `update_active`
        is applied in the same hold."""
        with self._tool_loadout_guard:
            extension.tools.update({tool.definition.name: tool for tool in registered})
            self._refresh_tool_registry_locked(None, None)
            if update_active is not None:
                self.update_active_tools(update_active)

    def _refresh_tool_registry_locked(
        self, active_tool_names: list[str] | None, include_all_extension_tools: bool | None
    ) -> None:
        # Tools that were already activated on registration. A tool whose exposure changes to
        # "direct" or "model-only" (for example from "hidden") is activated like a new tool.
        previous_activated_on_registration = {
            name for name in self._tool_registry if self._is_activated_on_registration(name)
        }
        previous_active_tool_names = self.get_active_tool_names()
        allowed_tools = self._allowed_tools
        is_allowed_tool = self._is_allowed_tool

        # lazy: import cycle within core
        from .extensions.types import RegisteredTool

        registered_tools = self._extension_runner.get_all_registered_tools()
        all_custom_tools = [
            *registered_tools,
            *(
                RegisteredTool(
                    definition=definition,
                    source_info=create_synthetic_source_info(f"<sdk:{definition.name}>", source="sdk"),
                )
                for definition in self._custom_tools
            ),
        ]
        all_custom_tools = [tool for tool in all_custom_tools if is_allowed_tool(tool.definition.name)]

        definition_registry: dict[str, _ToolDefinitionEntry] = {
            name: _ToolDefinitionEntry(
                definition=definition,
                source_info=create_synthetic_source_info(f"{BUILTIN_PATH_PREFIX}{name}", source="builtin"),
            )
            for name, definition in self._base_tool_definitions.items()
            if is_allowed_tool(name)
        }
        for tool in all_custom_tools:
            definition_registry[tool.definition.name] = _ToolDefinitionEntry(
                definition=tool.definition, source_info=tool.source_info
            )
        self._tool_definitions = definition_registry
        self._tool_prompt_snippets = {}
        self._tool_prompt_guidelines = {}
        for entry in definition_registry.values():
            snippet = self._normalize_prompt_snippet(entry.definition.prompt_snippet)
            if snippet:
                self._tool_prompt_snippets[entry.definition.name] = snippet
            guidelines = self._normalize_prompt_guidelines(entry.definition.prompt_guidelines)
            if guidelines:
                self._tool_prompt_guidelines[entry.definition.name] = guidelines

        runner = self._extension_runner
        wrapped_extension_tools = wrap_registered_tools(all_custom_tools, runner)
        wrapped_built_in_tools = wrap_registered_tools(
            [
                RegisteredTool(
                    definition=definition,
                    source_info=create_synthetic_source_info(
                        f"{BUILTIN_PATH_PREFIX}{definition.name}", source="builtin"
                    ),
                )
                for definition in self._base_tool_definitions.values()
                if is_allowed_tool(definition.name)
            ],
            runner,
        )

        tool_registry: dict[str, AgentTool] = {tool.name: tool for tool in wrapped_built_in_tools}
        for tool in wrapped_extension_tools:
            tool_registry[tool.name] = tool
        self._tool_registry = tool_registry

        next_active_tool_names = [
            name
            for name in (list(active_tool_names) if active_tool_names is not None else list(previous_active_tool_names))
            if is_allowed_tool(name)
        ]

        if allowed_tools is not None:
            for tool_name in self._tool_registry:
                # Naming or matching a tool activates it even when it is not active by default. MCP tools
                # kept registered without being named stay inactive.
                if allowed_tools(tool_name) and self._is_declarable(tool_name):
                    next_active_tool_names.append(tool_name)
        elif include_all_extension_tools:
            for tool in wrapped_extension_tools:
                if self._is_activated_on_registration(tool.name):
                    next_active_tool_names.append(tool.name)
        elif active_tool_names is None:
            for tool_name in self._tool_registry:
                if tool_name not in previous_activated_on_registration and self._is_activated_on_registration(
                    tool_name
                ):
                    next_active_tool_names.append(tool_name)
        # Pending tools that are registered now become active.
        next_active_tool_names.extend(self._pending_tool_names)

        self._set_active_tools(list(dict.fromkeys(next_active_tool_names)))

    def _is_declarable(self, name: str) -> bool:
        """Whether activating the tool declares it to the model."""
        return self._get_tool_exposure(name) in ("direct", "model-only")

    def _is_activated_on_registration(self, name: str) -> bool:
        """Whether registering the tool activates it, which declares it to the model."""
        entry = self._tool_definitions.get(name)
        return self._is_declarable(name) and not (entry is not None and entry.definition.default_active is False)

    def _build_runtime(
        self,
        active_tool_names: list[str] | None = None,
        flag_values: dict[str, Any] | None = None,
        include_all_extension_tools: bool | None = None,
    ) -> None:
        auto_resize_images = self.settings_manager.get_image_auto_resize()
        shell_command_prefix = self.settings_manager.get_shell_command_prefix()
        shell_path = self.settings_manager.get_shell_path()
        if self._base_tools_override is not None:
            base_tool_definitions = {
                name: create_tool_definition_from_agent_tool(tool) for name, tool in self._base_tools_override.items()
            }
        else:
            base_tool_definitions = create_all_tool_definitions(
                self._cwd,
                {
                    "read": {"auto_resize_images": auto_resize_images},
                    "bash": {"command_prefix": shell_command_prefix, "shell_path": shell_path},
                },
            )

        self._base_tool_definitions = dict(base_tool_definitions)

        extensions_result = self._resource_loader.get_extensions()
        if flag_values:
            for name, value in flag_values.items():
                extensions_result.runtime.flag_values[name] = value

        self._extension_runner = ExtensionRunner(
            extensions_result.extensions,
            extensions_result.runtime,
            self._cwd,
            self.session_manager,
            ModelRegistry(self._model_runtime),
        )
        if self._extension_runner_ref is not None:
            self._extension_runner_ref.current = self._extension_runner
        self._bind_extension_core(self._extension_runner)
        self._apply_extension_bindings(self._extension_runner)

        default_active_tool_names = (
            list(self._base_tools_override.keys())
            if self._base_tools_override is not None
            else ["read", "bash", "edit", "write"]
        )
        base_active_tool_names = active_tool_names if active_tool_names is not None else default_active_tool_names
        self._refresh_tool_registry(
            active_tool_names=base_active_tool_names,
            include_all_extension_tools=include_all_extension_tools,
        )

    def _default_tool_names(self) -> list[str]:
        """pi's `getDefaultTools` in `reload`: the `defaultTools` setting with the `--tools`
        modifiers applied, or nothing when the session's tools do not come from the setting."""
        if not self._uses_default_tools:
            return []
        default_tools = self.settings_manager.get_default_tools()
        return apply_tool_modifiers(
            default_tools if default_tools is not None else DEFAULT_TOOL_NAMES, self._default_tool_modifiers
        )

    async def reload(self, before_session_start: Callable[[], Awaitable[None]] | None = None) -> None:
        # Entry checks, as in pi: they do not keep a prompt or compaction from
        # starting while the reload runs.
        if self.is_streaming:
            raise Exception("Wait for the current response to finish before reloading.")
        if self.is_compacting:
            raise Exception("Wait for compaction to finish before reloading.")

        old_runner = self._extension_runner
        previous_flag_values = old_runner.get_flag_values()
        await emit_session_shutdown_event(old_runner, {"type": "session_shutdown", "reason": "reload"})
        old_runner.invalidate()
        previous_default_tools = set(self._default_tool_names())
        await self.settings_manager.reload()  # drains queued writes first, like pi
        self.sync_queue_modes_from_settings()
        # pi calls resetApiProviders() (the pi-ai compat registry); pidrei's
        # adapters are stateless modules composed per ModelRuntime, so there is
        # no global provider cache to reset.
        await self._resource_loader.reload()
        # Activate tools newly added to defaultTools. Removed ones stay active, and tools disabled
        # during the session stay disabled unless the setting newly adds them.
        added_default_tools = [name for name in self._default_tool_names() if name not in previous_default_tools]
        with self._tool_loadout_guard:
            active_tool_names = self.get_active_tool_names()
            # Tools the new extensions register later, such as MCP tools, are pending until then.
            self._pending_tool_names.update(dict.fromkeys(active_tool_names))
            self._restored_tool_names = set(active_tool_names)
            self._build_runtime(
                active_tool_names=[*active_tool_names, *added_default_tools],
                flag_values=previous_flag_values,
                include_all_extension_tools=True,
            )

        if self._extensions_bound:
            if before_session_start is not None:
                await before_session_start()
            await self._extension_runner.emit({"type": "session_start", "reason": "reload"})
            self._extension_runner.report_unhandled_mcp_servers()
            await self._extend_resources_from_extensions("reload")

    # =========================================================================
    # Auto-Retry
    # =========================================================================

    def _is_retryable_error(self, message: AssistantMessage) -> bool:
        """Retryable = overloaded, rate limit, server errors. Context overflow is
        NOT retryable (handled by compaction instead)."""
        message_model = self._model_for_message(message)
        limits_model = message_model if message_model is not None else self.model
        context_window = limits_model.context_window if limits_model is not None else 0
        if is_context_overflow(message, context_window or 0):
            return False
        return is_retryable_assistant_error(message)

    def _summarization_retry_callbacks(self, source: dict[str, Any]) -> RetryCallbacks:
        """Retry callbacks shared by compaction and branch-summary summarization
        calls. `source` carries the context the TUI needs to render the retry."""

        async def on_retry_scheduled(attempt: int, max_attempts: int, delay_ms: float, error_message: str) -> None:
            self._emit(
                SummarizationRetryScheduledEvent(
                    attempt=attempt,
                    max_attempts=max_attempts,
                    delay_ms=delay_ms,
                    error_message=error_message,
                )
            )

        async def on_retry_attempt_start() -> None:
            self._emit(SummarizationRetryAttemptStartEvent(source=source["source"], reason=source.get("reason")))

        async def on_retry_finished(*_args: Any) -> None:
            self._emit(SummarizationRetryFinishedEvent())

        return RetryCallbacks(
            on_retry_scheduled=on_retry_scheduled,
            on_retry_attempt_start=on_retry_attempt_start,
            on_retry_finished=on_retry_finished,
        )

    def _finish_cancelled_retry(self) -> None:
        if self._retry_attempt == 0:
            return
        attempt = self._retry_attempt
        self._retry_attempt = 0
        self._emit(AutoRetryEndEvent(success=False, attempt=attempt, final_error="Retry cancelled"))

    async def _prepare_retry(self, message: AssistantMessage) -> bool:
        """Prepare a retryable error for continuation with exponential backoff.
        Returns True if the caller should continue the agent."""
        settings = self.settings_manager.get_retry_settings()
        if not settings["enabled"]:
            return False

        self._retry_attempt += 1

        if self._retry_attempt > settings["max_retries"]:
            # Preserve the completed attempt count so post-run handling can emit
            # the final failure.
            self._retry_attempt -= 1
            return False

        delay_ms = retry_delay_ms(_retry_policy_from(settings), self._retry_attempt)

        # The token is published before anything can observe the retry (the start
        # event, `is_retrying`) and before the omission's await, so `abort_retry()`
        # always has something to cancel. Publishing it and reading the abort flag
        # in one critical section pairs with `_request_abort`, which sets the flag
        # under the same guard before calling `abort_retry()`: an abort either
        # finds the token or is seen here.
        retry_cancel = CancelToken()
        with self._state_guard:
            self._retry_cancel = retry_cancel
            abort_requested = self._agent_run_abort_requested
        if abort_requested:
            retry_cancel.cancel()

        try:
            self._emit(
                AutoRetryStartEvent(
                    attempt=self._retry_attempt,
                    max_attempts=settings["max_retries"],
                    delay_ms=delay_ms,
                    error_message=message.error_message or "Unknown error",
                )
            )

            # Keep the failed attempt in raw history while durably omitting it from model projection.
            await self._omit_recovery_attempt(message)

            # Wait with exponential backoff (abortable)
            try:
                await sleep(delay_ms, retry_cancel)
            except Exception:
                # Aborted during sleep - emit end event so UI can clean up
                self._finish_cancelled_retry()
                return False
        finally:
            self._retry_cancel = None

        return True

    def abort_retry(self) -> None:
        """Cancel in-progress retry."""
        if self._retry_cancel is not None:
            self._retry_cancel.cancel()

    @property
    def is_retrying(self) -> bool:
        return self._retry_cancel is not None

    @property
    def auto_retry_enabled(self) -> bool:
        return self.settings_manager.get_retry_enabled()

    def set_auto_retry_enabled(self, enabled: bool) -> None:
        self.settings_manager.set_retry_enabled(enabled)

    # =========================================================================
    # Bash Execution
    # =========================================================================

    async def execute_bash(
        self,
        command: str,
        on_chunk: Callable[[str], None] | None = None,
        options: dict[str, Any] | None = None,
    ) -> BashResult:
        """Execute a bash command. Adds result to agent context and session."""
        options = options or {}
        bash_cancel = CancelToken()
        self._bash_cancels.add(bash_cancel)

        # Apply command prefix if configured (e.g. "shopt -s expand_aliases")
        prefix = self.settings_manager.get_shell_command_prefix()
        shell_path = self.settings_manager.get_shell_path()
        resolved_command = f"{prefix}\n{command}" if prefix else command

        def chunk_callback(delta: str) -> None:
            if on_chunk is not None:
                on_chunk(delta)
            self._emit(BashExecutionUpdateEvent(id=options.get("id"), delta=delta))

        try:
            operations = options.get("operations")
            result = await execute_bash_with_operations(
                resolved_command,
                self.session_manager.get_cwd(),
                operations if operations is not None else create_local_bash_operations(shell_path=shell_path),
                on_chunk=chunk_callback,
                cancel=bash_cancel,
            )

            await self.record_bash_result(command, result, options)
            return result
        finally:
            self._bash_cancels.discard(bash_cancel)

    async def record_bash_result(self, command: str, result: BashResult, options: dict[str, Any] | None = None) -> None:
        """Record a bash execution result in session history. Used by execute_bash
        and by extensions that handle bash execution themselves."""
        options = options or {}
        bash_message = BashExecutionMessage(
            command=command,
            output=result.output,
            exit_code=result.exit_code,
            cancelled=result.cancelled,
            truncated=result.truncated,
            full_output_path=result.full_output_path,
            full_output_error=result.full_output_error,
            timestamp=clock.now_ms(),
            exclude_from_context=options.get("exclude_from_context", options.get("excludeFromContext")),
        )

        # If agent is streaming, defer adding to avoid breaking tool_use/tool_result
        # ordering; flushed on agent settle. Decision and append happen under
        # the guard the settle path clears the flag under, so a recording that
        # saw the run as active is guaranteed visible to the settle flush.
        # `_run_admission` spans the decision and the direct persist + refresh, so
        # no run can start (and have its transcript rebound) in between.
        async with self._run_admission:
            with self._state_guard:
                if self._is_agent_run_active:
                    self._pending_bash_messages.append(bash_message)
                    return
            await self.session_manager.append_message(bash_message)
            self._refresh_finalized_context()

    def abort_bash(self) -> None:
        """Cancel running bash commands."""
        for bash_cancel in list(self._bash_cancels):
            bash_cancel.cancel()

    @property
    def is_bash_running(self) -> bool:
        return len(self._bash_cancels) > 0

    @property
    def has_pending_bash_messages(self) -> bool:
        return len(self._pending_bash_messages) > 0

    async def _flush_pending_bash_messages(self) -> None:
        """Flush pending bash messages to agent state and session. Called after the
        agent turn completes to maintain proper message ordering. Drains with a
        swap-under-guard loop so a concurrent `record_bash_result` append can
        never be dropped by the list reset."""
        while True:
            with self._state_guard:
                pending, self._pending_bash_messages = self._pending_bash_messages, []
            if not pending:
                return
            for bash_message in pending:
                await self.session_manager.append_message(bash_message)
            self._refresh_finalized_context()

    # =========================================================================
    # Session Management
    # =========================================================================

    async def set_session_name(self, name: str) -> None:
        """Set a display name for the current session."""
        await self.session_manager.append_session_info(name)
        event = SessionInfoChangedEvent(name=self.session_manager.get_session_name())
        self._emit(event)
        tonio.spawn.without_tracking(self._extension_runner.emit({"type": "session_info_changed", "name": event.name}))

    # =========================================================================
    # Tree Navigation
    # =========================================================================

    def _raise_if_tree_navigation_blocked(self) -> None:
        # A prompt in its preflight counts as running (#9154). Authoritative under
        # `_state_guard`, where the prompt reserves the context.
        if self.is_streaming or self._prompt_preflight_count > 0:
            raise RuntimeError("Wait for the current response to finish before navigating the session tree.")
        if self.is_compacting:
            raise RuntimeError(
                "Wait for the current compaction or tree navigation to finish before navigating the session tree."
            )

    async def navigate_tree(self, target_id: str, options: dict[str, Any] | None = None) -> NavigateTreeResult:
        """Navigate to a different node in the session tree. Unlike fork() this
        stays in the same file."""
        options = options or {}
        self._raise_if_tree_navigation_blocked()

        old_leaf_id = self.session_manager.get_leaf_id()
        target_entry = self.session_manager.get_entry(target_id)
        if target_entry is None:
            raise Exception(f"Entry {target_id} not found")
        navigation_target = resolve_tree_navigation_target(target_entry)
        new_leaf_id = navigation_target.new_leaf_id
        editor_text = navigation_target.editor_text

        # No-op only when the selected entry is the leaf and stays the leaf. A user or custom message at the
        # leaf moves it to the parent; one whose parent is the leaf still returns its text for the editor.
        if target_id == old_leaf_id and new_leaf_id == target_id:
            return NavigateTreeResult(cancelled=False)

        # Model required for summarization
        if options.get("summarize") and self.model is None:
            raise Exception("No model available for summarization")

        # Collect entries to summarize (from old leaf to the common ancestor with the new leaf). A selected
        # user or custom message leaves the context too, so it is summarized with the rest of the branch.
        collected = collect_entries_for_branch_summary(self.session_manager, old_leaf_id, new_leaf_id)
        entries_to_summarize = collected.entries

        # Prepare event data - mutable so extensions can override
        custom_instructions = options.get("custom_instructions")
        replace_instructions = options.get("replace_instructions")
        label = options.get("label")

        preparation = {
            "targetId": target_id,
            "oldLeafId": old_leaf_id,
            "commonAncestorId": collected.common_ancestor_id,
            "entriesToSummarize": entries_to_summarize,
            "userWantsSummary": bool(options.get("summarize")),
            "customInstructions": custom_instructions,
            "replaceInstructions": replace_instructions,
            "label": label,
        }

        # Set up cancel token for summarization. The check above fails fast in pi's order; this one and
        # the claim are one critical section, so two navigations cannot both pass it.
        branch_summary_cancel = CancelToken()
        with self._state_guard:
            self._raise_if_tree_navigation_blocked()
            self._branch_summary_cancel = branch_summary_cancel

        try:
            extension_summary: dict[str, Any] | None = None
            from_extension = False

            # Emit session_before_tree event
            if self._extension_runner.has_handlers("session_before_tree"):
                result = await self._extension_runner.emit(
                    {
                        "type": "session_before_tree",
                        "preparation": preparation,
                        "signal": branch_summary_cancel,
                    }
                )

                if isinstance(result, dict):
                    if result.get("cancel"):
                        return NavigateTreeResult(cancelled=True)

                    if result.get("summary") is not None and options.get("summarize"):
                        extension_summary = result["summary"]
                        from_extension = True

                    # Allow extensions to override instructions and label
                    if "customInstructions" in result:
                        custom_instructions = result["customInstructions"]
                    if "replaceInstructions" in result:
                        replace_instructions = result["replaceInstructions"]
                    if "label" in result:
                        label = result["label"]

            # Run default summarizer if needed
            summary_text: str | None = None
            summary_details: Any = None
            summary_usage: Usage | None = None
            if options.get("summarize") and entries_to_summarize and extension_summary is None:
                auth = await self._get_summarization_request_auth(self.model, branch_summary_cancel)
                branch_summary_settings = self.settings_manager.get_branch_summary_settings()
                result = await generate_branch_summary(
                    entries_to_summarize,
                    model=auth["model"],
                    api_key=auth["api_key"],
                    headers=auth["headers"],
                    env=auth["env"],
                    cancel=branch_summary_cancel,
                    thinking_level=auth["thinking_level"],
                    custom_instructions=custom_instructions,
                    replace_instructions=replace_instructions,
                    reserve_tokens=branch_summary_settings["reserve_tokens"],
                    stream_fn=self.agent.stream_function,
                    retry=_retry_policy_from(self.settings_manager.get_retry_settings()),
                    callbacks=self._summarization_retry_callbacks({"source": "branchSummary"}),
                )
                if result.aborted:
                    return NavigateTreeResult(cancelled=True, aborted=True)
                if result.error:
                    raise Exception(result.error)
                summary_text = result.summary
                summary_usage = result.usage
                summary_details = {
                    "readFiles": result.read_files or [],
                    "modifiedFiles": result.modified_files or [],
                }
            elif extension_summary is not None:
                summary_text = extension_summary.get("summary")
                summary_details = extension_summary.get("details")
                summary_usage = extension_summary.get("usage")

            # Switch leaf (with or without summary). The summary is attached at the
            # navigation target position (new_leaf_id), not the old branch.
            summary_entry: dict[str, Any] | None = None
            if summary_text:
                summary_id = await self.session_manager.branch_with_summary(
                    new_leaf_id, summary_text, summary_details, from_extension, summary_usage
                )
                summary_entry = self.session_manager.get_entry(summary_id)

                # Attach label to the summary entry
                if label:
                    await self.session_manager.append_label_change(summary_id, label)
            elif new_leaf_id is None:
                # No summary, navigating to root - reset leaf
                self.session_manager.reset_leaf()
            else:
                # No summary, navigating to non-root
                self.session_manager.branch(new_leaf_id)

            # Attach label to target entry when not summarizing
            if label and not summary_text:
                await self.session_manager.append_label_change(target_id, label)

            # Update finalized context from the canonical session projection.
            self._refresh_finalized_context()
            self._restore_tools_from_transcript()

            # The selected context is installed; session_tree handlers may now prompt or navigate again.
            # Compare-and-clear under the guard prompts and navigations decide under: from here any
            # caller can start the next navigation, whose marker this must not clear.
            with self._state_guard:
                if self._branch_summary_cancel is branch_summary_cancel:
                    self._branch_summary_cancel = None
            await self._extension_runner.emit(
                {
                    "type": "session_tree",
                    "newLeafId": self.session_manager.get_leaf_id(),
                    "oldLeafId": old_leaf_id,
                    "summaryEntry": summary_entry,
                    "fromExtension": from_extension if summary_text else None,
                }
            )

            return NavigateTreeResult(cancelled=False, editor_text=editor_text, summary_entry=summary_entry)
        finally:
            # A navigation started from session_tree owns the marker now; do not clear it.
            with self._state_guard:
                if self._branch_summary_cancel is branch_summary_cancel:
                    self._branch_summary_cancel = None
            self._resolve_idle_wait_if_idle()

    def get_user_messages_for_forking(self) -> list[dict[str, str]]:
        """All user messages from session for fork selector."""
        result: list[dict[str, str]] = []

        for entry in self.session_manager.get_entries():
            if entry.get("type") != "message":
                continue
            message = entry.get("message")
            if getattr(message, "role", None) != "user":
                continue

            text = content_text(message.content, "")
            if text:
                result.append({"entryId": entry["id"], "text": text})

        return result

    async def export_to_html(self, output_path: str | None = None, options: dict | None = None) -> str:
        """Export session to HTML; returns the path to the exported file.

        ``options`` mirrors pi's export presentation settings (``{"themeName"?}``)."""
        # lazy: core <-> modes import cycle (see modes/__init__.py); export_html
        # closes the same loop back through here
        from ..modes.interactive.theme import get_theme_by_name, theme
        from .export_html import create_tool_html_renderer, export_session_to_html

        options = options or {}
        theme_name = None
        for candidate in (options.get("themeName"), self.settings_manager.get_theme()):
            if candidate is not None and await get_theme_by_name(candidate) is not None:
                theme_name = candidate
                break

        # Create tool renderer for custom tool HTML rendering
        tool_renderer = create_tool_html_renderer(
            {
                "getToolRenderers": lambda name: self._extension_runner.resolve_tool_renderers(
                    name, lambda: self.get_tool_definition(name)
                ),
                "theme": theme,
                "cwd": self.session_manager.get_cwd(),
            }
        )

        return await export_session_to_html(
            self.session_manager,
            self.state,
            {"outputPath": output_path, "themeName": theme_name, "toolRenderer": tool_renderer},
        )

    def get_session_stats(self) -> SessionStats:
        """Session statistics. Aggregates over ALL session entries (including
        history that was compacted away), so token/cost totals reflect what was
        actually billed."""
        # lazy: import cycle within core
        from .usage_totals import add_usage_to_totals, create_usage_totals

        user_messages = 0
        assistant_messages = 0
        tool_results = 0
        total_messages = 0
        tool_calls = 0
        usage_totals = create_usage_totals()

        for entry in self.session_manager.get_entries():
            if entry.get("type") == "usage" or (
                entry.get("type") in ("branch_summary", "compaction") and entry.get("usage")
            ):
                add_usage_to_totals(usage_totals, entry["usage"])
            if entry.get("type") != "message":
                continue
            total_messages += 1
            message = entry.get("message")
            role = getattr(message, "role", None)
            if role == "user":
                user_messages += 1
            elif role == "toolResult":
                tool_results += 1
                if message.usage is not None:
                    add_usage_to_totals(usage_totals, message.usage)
            elif role == "assistant":
                assistant_messages += 1
                if isinstance(message.content, list):
                    tool_calls += sum(1 for block in message.content if getattr(block, "type", None) == "toolCall")
                add_usage_to_totals(usage_totals, message.usage)

        return SessionStats(
            session_file=self.session_file,
            session_id=self.session_id,
            user_messages=user_messages,
            assistant_messages=assistant_messages,
            tool_calls=tool_calls,
            tool_results=tool_results,
            total_messages=total_messages,
            tokens=SessionTokens(
                input=usage_totals.input,
                output=usage_totals.output,
                cache_read=usage_totals.cache_read,
                cache_write=usage_totals.cache_write,
                total=usage_totals.input + usage_totals.output + usage_totals.cache_read + usage_totals.cache_write,
            ),
            cost=usage_totals.cost,
            context_usage=self.get_context_usage(),
        )

    def get_context_usage(self) -> ContextUsage | None:
        model = self._limits_model()
        if model is None:
            return None

        context_window = model.context_window or 0
        if context_window <= 0:
            return None

        # After compaction, the last assistant usage reflects pre-compaction context
        # size. We can only trust usage from an assistant that responded after the
        # latest compaction; until then the context token count is unknown.
        projection = self.session_manager.build_session_projection()
        branch = self.session_manager.get_branch()
        latest_compaction = get_latest_compaction_entry(branch)

        if latest_compaction is not None:
            projected_assistants = {
                entry.source_entry["id"]
                for entry in projection.entries
                if any(
                    getattr(message, "role", None) == "assistant"
                    and message.stop_reason not in ("aborted", "error")
                    and calculate_context_tokens(message.usage) > 0
                    for message in entry.messages
                )
            }
            compaction_index = next((i for i, entry in enumerate(branch) if entry["id"] == latest_compaction["id"]), -1)
            has_post_compaction_usage = any(
                entry["id"] in projected_assistants for entry in branch[compaction_index + 1 :]
            )
            if not has_post_compaction_usage:
                return ContextUsage(tokens=None, context_window=context_window, percent=None)

        estimate = estimate_projected_context_tokens(projection, branch)
        percent = (estimate.tokens / context_window) * 100

        return ContextUsage(tokens=estimate.tokens, context_window=context_window, percent=percent)

    async def export_to_jsonl(self, output_path: str | None = None) -> str:
        """Export the current session branch to a JSONL file: session header
        followed by all entries on the current branch path (re-chained linear)."""

        # lazy: import cycle within core
        from .session_export import export_session_to_jsonl

        return await export_session_to_jsonl(self.session_manager, output_path)

    # =========================================================================
    # Utilities
    # =========================================================================

    def get_last_assistant_text(self) -> str | None:
        """Text content of the last assistant reply (for /copy). None if no
        assistant message exists or the last reply has no text."""
        last_assistant = None
        for message in reversed(self.messages):
            if getattr(message, "role", None) != "assistant":
                continue
            # Skip messages without text from a turn that did not end normally: aborted, failed or only
            # calling tools (#12119). A reply that ended normally stays the last reply even without text.
            if message.stop_reason != "stop" and not any(
                block.type == "text" and block.text.strip() for block in message.content
            ):
                continue
            last_assistant = message
            break

        if last_assistant is None:
            return None

        text = "".join(block.text for block in last_assistant.content if getattr(block, "type", None) == "text")
        return text.strip() or None

    # =========================================================================
    # Extension System
    # =========================================================================

    def create_replaced_session_context(self) -> Any:
        context = self._extension_runner.create_command_context()
        context.send_message = self.send_custom_message
        context.send_user_message = self.send_user_message
        return context

    def has_extension_handlers(self, event_type: str) -> bool:
        return self._extension_runner.has_handlers(event_type)

    @property
    def extension_runner(self) -> ExtensionRunner:
        return self._extension_runner
