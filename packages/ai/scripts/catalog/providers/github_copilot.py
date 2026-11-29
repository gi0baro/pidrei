"""GitHub Copilot (pi: catalog/providers/github-copilot.ts)."""

import copy
import re
from typing import Any

from catalog.define import (
    ChatModel,
    ProviderContext,
    ProviderDefinition,
    add_missing,
    merge_compat,
    merge_thinking,
    models_dev_models,
)
from catalog.families.anthropic import (
    CLAUDE_55_THINKING_LEVELS,
    enable_claude_mid_convo_effort,
    supports_claude_mid_convo_changes,
    supports_claude_mid_convo_effort,
)
from catalog.families.openai import (
    OPENAI_DECISIONS_COST,
    OPENAI_MID_CONVO_EFFORT_MODEL_IDS,
    enable_openai_grammar_tools,
    enable_openai_mid_convo_system_messages,
    openai_standard_cost,
)
from catalog.sources.models_dev import ModelsDevModel


_BASE_URL = "https://api.individual.githubcopilot.com"
_STATIC_HEADERS = {
    "User-Agent": "GitHubCopilotChat/0.35.0",
    "Editor-Version": "vscode/1.107.0",
    "Editor-Plugin-Version": "copilot-chat/0.35.0",
    "Copilot-Integration-Id": "vscode-chat",
}

# GitHub's "Models with extended capabilities" table lists these Copilot models as supporting
# the extended 1 million token context window.
_EXTENDED_CONTEXT_MODEL_IDS = frozenset(
    {
        "claude-fable-5",
        "claude-opus-4.8",
        "claude-opus-5.5",
        "claude-sonnet-4.6",
        "claude-sonnet-5",
        "gpt-5.3-codex",
        "gpt-6-astra",
        "gpt-6-luna",
        "gpt-6-sol",
    }
)

_EAGER_TOOL_INPUT_STREAMING_UNSUPPORTED_MODEL_IDS = frozenset(
    {
        "claude-haiku-4.5",
        "claude-sonnet-4",
        "claude-sonnet-4.5",
    }
)

# Copilot-served Responses models outside OpenAI's verified list that follow a developer message sent
# mid-conversation and keep the prompt cache with it; folded into the leading prompt, the flash models
# and gpt-5.3-codex ignored it (#12316, checked 2026-11-25).
_MID_CONVO_SYSTEM_MESSAGE_MODEL_IDS = frozenset(
    {
        "gpt-5.3-codex",
        "mai-code-1.1-flash",
        "mai-code-2",
        "mai-code-2-flash",
    }
)

# Checked manually against the authenticated GitHub Copilot /models endpoint on 2026-06-15.
# Keep this to narrow corrections over models.dev metadata instead of snapshotting Copilot's catalog.
_THINKING_LEVEL_OVERRIDES: dict[str, dict[str, str | None]] = {
    "claude-opus-4.8": {"minimal": "low"},
    "claude-sonnet-4.6": {"minimal": "low", "max": "max"},
}

_MESSAGES_RE = re.compile(r"^claude-(haiku|sonnet|opus|fable)-[45]([.-]|$)")
_RESPONSES_RE = re.compile(r"^(gpt-|grok-|oswe|mai-)")


def _copilot_api(model_id: str) -> str:
    """Claude 4.x and 5.x use Messages; GPT, Grok, OSWE, and MAI-Code are only served on /responses."""
    if _MESSAGES_RE.search(model_id) is not None:
        return "anthropic-messages"
    if _RESPONSES_RE.search(model_id) is not None:
        return "openai-responses"
    return "openai-completions"


# The authenticated Copilot catalog advertised these models on 2026-09-22,
# but models.dev did not include them yet.
_GPT_6_LUNA: ChatModel = {
    "id": "gpt-6-luna",
    "name": "GPT-6 Luna",
    "api": "openai-responses",
    "provider": "github-copilot",
    "baseUrl": _BASE_URL,
    "reasoning": True,
    "input": ["text", "image"],
    "cost": openai_standard_cost("gpt-6-luna"),
    "contextWindow": 1000000,
    "maxTokens": 128000,
    "headers": {**_STATIC_HEADERS},
}

# The authenticated Copilot catalog lists this decision model on /v1/systemone (checked 2026-11-02) without
# a context window or price, and GitHub's Copilot pricing page does not list it. These are Azure's values,
# which OpenRouter and Vercel AI Gateway also list.
_MICROSOFT_DECISION_1: dict[str, Any] = {
    "type": "classifier",
    "id": "microsoft-decision-1",
    "name": "Microsoft-Decision-1",
    "api": "typesafe-system-one",
    "provider": "github-copilot",
    "baseUrl": _BASE_URL,
    "input": ["text"],
    "cost": {"input": 0.042, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    "contextWindow": 32768,
    "headers": {**_STATIC_HEADERS},
}

# The authenticated Copilot catalog lists this decision model on /v1/decisions with an 872K prompt limit and
# restricts it to the Pro, Pro+, Business, and Enterprise plans, among others (checked 2026-11-22), while
# Microsoft-Decision-1 is restricted to Business and Enterprise. It answers as gpt-6-luna and accepts images.
# GitHub's Copilot pricing page does not list it; these are OpenAI's Decisions API prices.
_GPT_6_LUNA_DECISIONS: dict[str, Any] = {
    "type": "classifier",
    "id": "gpt-6-luna-decisions",
    "name": "GPT-6 Luna Decisions",
    "api": "openai-decisions",
    "provider": "github-copilot",
    "baseUrl": _BASE_URL,
    "input": ["text", "image"],
    "cost": OPENAI_DECISIONS_COST,
    "contextWindow": 872000,
    "headers": {**_STATIC_HEADERS},
}


def _map_model(model: ChatModel, source: ModelsDevModel) -> ChatModel:
    api = _copilot_api(model["id"])
    result: ChatModel = {**model, "api": api}
    if api == "openai-completions":
        result["compat"] = {
            "supportsStore": False,
            "supportsReasoningEffort": any(option.get("type") == "effort" for option in source.reasoning_options or []),
        }
    if model["id"] == "claude-opus-5.5":
        merge_thinking(result, CLAUDE_55_THINKING_LEVELS)
    return result


def _models(ctx: ProviderContext) -> list[ChatModel]:
    return [
        {**model, "contextWindow": 1000000} if model["id"] in _EXTENDED_CONTEXT_MODEL_IDS else model
        for model in add_missing(
            models_dev_models(
                ctx,
                "github-copilot",
                api="openai-completions",
                base_url=_BASE_URL,
                headers=_STATIC_HEADERS,
                skip_deprecated=True,
                default_context_window=128000,
                default_max_tokens=8192,
                map_model=_map_model,
            ),
            [copy.deepcopy(_GPT_6_LUNA)],
        )
    ]


def _classifiers(_ctx: ProviderContext) -> list[dict[str, Any]]:
    return [copy.deepcopy(_GPT_6_LUNA_DECISIONS), copy.deepcopy(_MICROSOFT_DECISION_1)]


def _finalize(model: ChatModel, _ctx: ProviderContext) -> None:
    if model["id"].startswith("gpt-5"):
        merge_thinking(model, {"minimal": "low"})
    override = _THINKING_LEVEL_OVERRIDES.get(model["id"])
    if override is not None:
        merge_thinking(model, override)
    if model["api"] == "anthropic-messages":
        # Copilot forwards per-message `output_config` effort, mid-conversation system messages, and
        # `tool_addition`/`tool_removal` blocks with their betas (#12316, checked 2026-11-23 on
        # Opus, Sonnet, and Haiku 5.5).
        if supports_claude_mid_convo_effort(model["id"]):
            enable_claude_mid_convo_effort(model)
        if supports_claude_mid_convo_changes(model["id"]):
            merge_compat(model, {"supportsMidConvoSystemMessages": True, "supportsMidConvoToolChanges": True})
        # Copilot keeps Anthropic's cache lifetimes: a default entry was hit after 270 s and missed
        # after 330 s, a `ttl: "1h"` entry was hit after 420 s (#12316, checked 2026-11-23).
        model["promptCache"] = {"short": 300, "long": 3600}
        if model["id"] in _EAGER_TOOL_INPUT_STREAMING_UNSUPPORTED_MODEL_IDS:
            merge_compat(model, {"supportsEagerToolInputStreaming": False})
    # Copilot forwards Kimi K3's system text but silently drops its tool-bearing message.
    if model["api"] == "openai-completions" and model["id"] == "kimi-k3":
        merge_compat(model, {"supportsMidConvoSystemMessages": True})
    # Copilot passes mid-conversation developer messages and `additional_tools`
    # through to OpenAI unchanged; tool search is not verified through it.
    enable_openai_mid_convo_system_messages(model, proxy=True)
    if model["api"] == "openai-responses" and model["id"] in _MID_CONVO_SYSTEM_MESSAGE_MODEL_IDS:
        merge_compat(model, {"supportsMidConvoSystemMessages": True})
    enable_openai_grammar_tools(model)
    # Copilot applies `configuration_update` effort items and keeps the prompt cache across
    # effort changes, which a changed `reasoning.effort` drops (#12316, checked 2026-11-23).
    if model["api"] == "openai-responses" and model["id"] in OPENAI_MID_CONVO_EFFORT_MODEL_IDS:
        merge_compat(model, {"supportsMidConvoEffort": True})


PROVIDER = ProviderDefinition(
    id="github-copilot",
    models=_models,
    classifiers=_classifiers,
    # Copilot's /responses treats a function tool without `strict` as strict and fills omitted optional arguments
    # with "" or invented values (#12286); it accepts both `strict: false` and `strict: true` (checked 2026-11-19).
    # Its Messages endpoint accepts strict tools on Claude and passes Claude's strict tool limit errors through.
    compat={
        "anthropic-messages": {"supportsStrictTools": True},
        "openai-completions": {"supportsStrictMode": True},
        "openai-responses": {"supportsStrictMode": True},
    },
    finalize=_finalize,
)
