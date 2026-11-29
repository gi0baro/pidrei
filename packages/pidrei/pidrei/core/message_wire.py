"""Message-level (de)serialization to pi's camelCase wire shape.

pi persists raw JS objects with `JSON.stringify`, so wire payloads carry
camelCase keys and omit `undefined` fields. This module maps the port's
snake_case message/usage dataclasses to and from that exact shape with
explicit per-type field maps — mechanical key conversion would corrupt
user-owned dicts (`arguments`, `details`, `data`, `metadata`), which pass
through with their keys untouched. `details` values that are port-side
*dataclasses* (pi's are plain JSON objects) are converted to camelCase dicts
on the way out, or `json.dumps` would refuse them; they parse back as dicts,
which every consumer already accepts (renderers probe dict-or-attribute).

Unknown message roles round-trip as their raw parsed dicts, exactly like pi's
blind cast. The session store (`session_manager`) and the event/RPC wire
conversion (`json_wire`) build on these converters.
"""

import dataclasses
from typing import Any

from pidrei_ai.types import (
    AssistantMessage,
    AssistantMessageDiagnostic,
    DeferredHandle,
    DiagnosticErrorInfo,
    GrammarConstrainedSampling,
    ImageContent,
    JsonSchemaConstrainedSampling,
    NestedToolCallRecord,
    NestedToolCalls,
    SystemMessage,
    TextContent,
    ThinkingContent,
    Tool,
    ToolCall,
    ToolReference,
    ToolResultMessage,
    Usage,
    UsageCost,
    UserMessage,
)

from .messages import BashExecutionMessage, BranchSummaryMessage, CompactionSummaryMessage, CustomMessage


def _put(target: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        target[key] = value


# --- usage --------------------------------------------------------------------


def serialize_usage(usage: Any) -> Any:
    if usage is None or isinstance(usage, dict):
        return usage
    data: dict[str, Any] = {
        "input": usage.input,
        "output": usage.output,
        "cacheRead": usage.cache_read,
        "cacheWrite": usage.cache_write,
    }
    _put(data, "cacheWrite1h", usage.cache_write_1h)
    _put(data, "reasoning", usage.reasoning)
    _put(data, "imageOutput", usage.image_output)
    data["totalTokens"] = usage.total_tokens
    cost = usage.cost
    data["cost"] = {
        "input": cost.input,
        "output": cost.output,
        "cacheRead": cost.cache_read,
        "cacheWrite": cost.cache_write,
        "total": cost.total,
    }
    _put(data["cost"], "totalFromProvider", cost.total_from_provider)
    return data


def parse_usage(data: Any) -> Usage | None:
    if not isinstance(data, dict):
        return None
    cost = data.get("cost") or {}
    return Usage(
        input=data.get("input", 0),
        output=data.get("output", 0),
        cache_read=data.get("cacheRead", 0),
        cache_write=data.get("cacheWrite", 0),
        cache_write_1h=data.get("cacheWrite1h"),
        reasoning=data.get("reasoning"),
        image_output=data.get("imageOutput"),
        total_tokens=data.get("totalTokens", 0),
        cost=UsageCost(
            input=cost.get("input", 0.0),
            output=cost.get("output", 0.0),
            cache_read=cost.get("cacheRead", 0.0),
            cache_write=cost.get("cacheWrite", 0.0),
            total=cost.get("total", 0.0),
            total_from_provider=cost.get("totalFromProvider"),
        ),
    )


# --- content blocks ------------------------------------------------------------


def serialize_content_block(block: Any) -> Any:
    if isinstance(block, dict):
        return block
    block_type = getattr(block, "type", None)
    if block_type == "text":
        data = {"type": "text", "text": block.text}
        _put(data, "textSignature", block.text_signature)
        return data
    if block_type == "thinking":
        data = {"type": "thinking", "thinking": block.thinking}
        _put(data, "thinkingSignature", block.thinking_signature)
        if block.redacted:
            data["redacted"] = True
        return data
    if block_type == "toolCall":
        data = {"type": "toolCall", "id": block.id, "name": block.name, "arguments": block.arguments}
        _put(data, "thoughtSignature", block.thought_signature)
        _put(data, "namespace", block.namespace)
        _put(data, "argumentsError", block.arguments_error)
        return data
    if block_type == "image":
        return {"type": "image", "data": block.data, "mimeType": block.mime_type}
    return block


def parse_content_block(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    block_type = data.get("type")
    if block_type == "text":
        return TextContent(text=data.get("text", ""), text_signature=data.get("textSignature"))
    if block_type == "thinking":
        return ThinkingContent(
            thinking=data.get("thinking", ""),
            thinking_signature=data.get("thinkingSignature"),
            redacted=bool(data.get("redacted", False)),
        )
    if block_type == "toolCall":
        return ToolCall(
            id=data.get("id", ""),
            name=data.get("name", ""),
            arguments=data.get("arguments") or {},
            thought_signature=data.get("thoughtSignature"),
            namespace=data.get("namespace"),
            arguments_error=data.get("argumentsError"),
        )
    if block_type == "image":
        return ImageContent(data=data.get("data", ""), mime_type=data.get("mimeType", ""))
    return data


def serialize_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return [serialize_content_block(block) for block in content]
    return content


def _parse_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return [parse_content_block(block) for block in content]
    return content


# --- tool declarations ------------------------------------------------------------


def serialize_tool(tool: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
    constrained_sampling = tool.constrained_sampling
    if constrained_sampling is False:
        data["constrainedSampling"] = False
    elif isinstance(constrained_sampling, JsonSchemaConstrainedSampling):
        data["constrainedSampling"] = {"type": "json_schema", "strict": constrained_sampling.strict}
    elif isinstance(constrained_sampling, GrammarConstrainedSampling):
        data["constrainedSampling"] = {"type": "grammar", "variants": dict(constrained_sampling.variants)}
    return data


def parse_tool(data: dict[str, Any]) -> Tool:
    raw = data.get("constrainedSampling")
    constrained_sampling: Any = None
    if raw is False:
        constrained_sampling = False
    elif isinstance(raw, dict) and raw.get("type") == "json_schema":
        constrained_sampling = JsonSchemaConstrainedSampling(strict=raw.get("strict", "prefer"))
    elif isinstance(raw, dict) and raw.get("type") == "grammar":
        constrained_sampling = GrammarConstrainedSampling(variants=raw.get("variants") or {})
    return Tool(
        name=data.get("name", ""),
        description=data.get("description", ""),
        parameters=data.get("parameters") or {},
        constrained_sampling=constrained_sampling,
    )


# --- messages -------------------------------------------------------------------


def serialize_message(message: Any) -> Any:
    if message is None or isinstance(message, dict):
        return message
    role = getattr(message, "role", None)
    if role == "system":
        # Key order follows the agent loop's `withToolChanges`, which writes every persisted
        # system message: the tool fields land after `timestamp`.
        data: dict[str, Any] = {"role": "system", "content": serialize_content(message.content)}
        _put(data, "sections", message.sections)
        data["timestamp"] = message.timestamp
        if message.tools_added is not None:
            data["toolsAdded"] = [serialize_tool(tool) for tool in message.tools_added]
        if message.tools_removed is not None:
            data["toolsRemoved"] = [{"name": tool.name} for tool in message.tools_removed]
        return data
    if role == "user":
        return {"role": "user", "content": serialize_content(message.content), "timestamp": message.timestamp}
    if role == "assistant":
        data = {
            "role": "assistant",
            "content": serialize_content(message.content),
            "api": message.api,
            "provider": message.provider,
            "model": message.model,
            "usage": serialize_usage(message.usage),
            "stopReason": message.stop_reason,
            "timestamp": message.timestamp,
        }
        _put(data, "responseModel", message.response_model)
        _put(data, "responseId", message.response_id)
        _put(data, "providerThinkingLevel", message.provider_thinking_level)
        if message.diagnostics is not None:
            data["diagnostics"] = [_serialize_diagnostic(diagnostic) for diagnostic in message.diagnostics]
        _put(data, "errorMessage", message.error_message)
        _put(data, "rawStopReason", message.raw_stop_reason)
        _put(data, "endTurn", message.end_turn)
        _put(data, "deferred", _serialize_deferred_handle(message.deferred))
        # The response stream assigns it when the response ends, before the agent loop's thinkingLevel.
        _put(data, "durationMs", message.duration_ms)
        # The agent loop assigns it onto the finished message, so it lands last.
        _put(data, "thinkingLevel", message.thinking_level)
        return data
    if role == "toolResult":
        data = {
            "role": "toolResult",
            "toolCallId": message.tool_call_id,
            "toolName": message.tool_name,
            "content": serialize_content(message.content),
        }
        _put(data, "details", to_wire_value(message.details))
        _put(data, "usage", serialize_usage(message.usage))
        data["isError"] = message.is_error
        _put(data, "durationMs", message.duration_ms)
        data["timestamp"] = message.timestamp
        # pi's session assigns it onto the finished message, so it lands last.
        if message.nested_calls is not None:
            data["nestedCalls"] = _serialize_nested_calls(message.nested_calls)
        return data
    if role == "custom":
        data = {"role": "custom", "customType": message.custom_type, "content": serialize_content(message.content)}
        data["display"] = message.display
        _put(data, "details", to_wire_value(message.details))
        data["timestamp"] = message.timestamp
        return data
    if role == "bashExecution":
        data = {"role": "bashExecution", "command": message.command, "output": message.output}
        _put(data, "exitCode", message.exit_code)
        data["cancelled"] = message.cancelled
        data["truncated"] = message.truncated
        _put(data, "fullOutputPath", message.full_output_path)
        _put(data, "fullOutputError", message.full_output_error)
        data["timestamp"] = message.timestamp
        _put(data, "excludeFromContext", message.exclude_from_context)
        return data
    if role == "branchSummary":
        return {
            "role": "branchSummary",
            "summary": message.summary,
            "fromId": message.from_id,
            "timestamp": message.timestamp,
        }
    if role == "compactionSummary":
        return {
            "role": "compactionSummary",
            "summary": message.summary,
            "tokensBefore": message.tokens_before,
            "timestamp": message.timestamp,
        }
    return message


def parse_message(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    role = data.get("role")
    if role == "system":
        tools_added = data.get("toolsAdded")
        tools_removed = data.get("toolsRemoved")
        return SystemMessage(
            content=_parse_content(data.get("content", "")),
            timestamp=data.get("timestamp", 0),
            sections=data.get("sections"),
            tools_added=[parse_tool(tool) for tool in tools_added] if isinstance(tools_added, list) else None,
            tools_removed=(
                [ToolReference(name=tool.get("name", "")) for tool in tools_removed]
                if isinstance(tools_removed, list)
                else None
            ),
        )
    if role == "user":
        return UserMessage(content=_parse_content(data.get("content")), timestamp=data.get("timestamp", 0))
    if role == "assistant":
        return AssistantMessage(
            content=_parse_content(data.get("content")) or [],
            api=data.get("api", ""),
            provider=data.get("provider", ""),
            model=data.get("model", ""),
            usage=parse_usage(data.get("usage")) or Usage(),
            stop_reason=data.get("stopReason", "stop"),
            timestamp=data.get("timestamp", 0),
            response_model=data.get("responseModel"),
            response_id=data.get("responseId"),
            provider_thinking_level=data.get("providerThinkingLevel"),
            thinking_level=data.get("thinkingLevel"),
            diagnostics=(
                [_parse_diagnostic(diagnostic) for diagnostic in data["diagnostics"]]
                if isinstance(data.get("diagnostics"), list)
                else None
            ),
            error_message=data.get("errorMessage"),
            raw_stop_reason=data.get("rawStopReason"),
            end_turn=data.get("endTurn"),
            deferred=_parse_deferred_handle(data.get("deferred")),
            duration_ms=data.get("durationMs"),
        )
    if role == "toolResult":
        return ToolResultMessage(
            tool_call_id=data.get("toolCallId", ""),
            tool_name=data.get("toolName", ""),
            content=_parse_content(data.get("content")) or [],
            is_error=bool(data.get("isError", False)),
            timestamp=data.get("timestamp", 0),
            details=data.get("details"),
            usage=parse_usage(data.get("usage")),
            nested_calls=_parse_nested_calls(data.get("nestedCalls")),
            duration_ms=data.get("durationMs"),
        )
    if role == "custom":
        return CustomMessage(
            custom_type=data.get("customType", ""),
            content=_parse_content(data.get("content")),
            display=bool(data.get("display", False)),
            details=data.get("details"),
            timestamp=data.get("timestamp", 0),
        )
    if role == "bashExecution":
        return BashExecutionMessage(
            command=data.get("command", ""),
            output=data.get("output", ""),
            exit_code=data.get("exitCode"),
            cancelled=bool(data.get("cancelled", False)),
            truncated=bool(data.get("truncated", False)),
            full_output_path=data.get("fullOutputPath"),
            full_output_error=data.get("fullOutputError"),
            timestamp=data.get("timestamp", 0),
            exclude_from_context=data.get("excludeFromContext"),
        )
    if role == "branchSummary":
        return BranchSummaryMessage(
            summary=data.get("summary", ""), from_id=data.get("fromId", ""), timestamp=data.get("timestamp", 0)
        )
    if role == "compactionSummary":
        return CompactionSummaryMessage(
            summary=data.get("summary", ""),
            tokens_before=data.get("tokensBefore", 0),
            timestamp=data.get("timestamp", 0),
        )
    return data


def _serialize_nested_calls(nested: NestedToolCalls) -> dict[str, Any]:
    calls = []
    for call in nested.calls:
        data: dict[str, Any] = {"id": call.id, "name": call.name, "status": call.status}
        _put(data, "arguments", call.arguments)
        _put(data, "argumentsBytes", call.arguments_bytes)
        _put(data, "durationMs", call.duration_ms)
        _put(data, "error", call.error)
        calls.append(data)
    return {"calls": calls, "complete": nested.complete}


def _parse_nested_calls(data: Any) -> NestedToolCalls | None:
    if not isinstance(data, dict) or not isinstance(data.get("calls"), list):
        return None
    return NestedToolCalls(
        calls=[
            NestedToolCallRecord(
                id=call.get("id", ""),
                name=call.get("name", ""),
                status=call.get("status", "unfinished"),
                arguments=call.get("arguments"),
                arguments_bytes=call.get("argumentsBytes"),
                duration_ms=call.get("durationMs"),
                error=call.get("error"),
            )
            for call in data["calls"]
            if isinstance(call, dict)
        ],
        complete=bool(data.get("complete", False)),
    )


def _serialize_deferred_handle(handle: Any) -> Any:
    if handle is None or isinstance(handle, dict):
        return handle
    data: dict[str, Any] = {
        "provider": handle.provider,
        "modelId": handle.model_id,
        "api": handle.api,
        "id": handle.id,
    }
    _put(data, "expiresAt", handle.expires_at)
    _put(data, "pollAfterMs", handle.poll_after_ms)
    _put(data, "data", handle.data)
    return data


def _parse_deferred_handle(data: Any) -> DeferredHandle | None:
    if not isinstance(data, dict):
        return None
    return DeferredHandle(
        provider=data.get("provider", ""),
        model_id=data.get("modelId", ""),
        api=data.get("api", ""),
        id=data.get("id", ""),
        expires_at=data.get("expiresAt"),
        poll_after_ms=data.get("pollAfterMs"),
        data=data.get("data"),
    )


def _serialize_diagnostic(diagnostic: Any) -> Any:
    if isinstance(diagnostic, dict):
        return diagnostic
    data: dict[str, Any] = {"type": diagnostic.type, "timestamp": diagnostic.timestamp}
    if diagnostic.error is not None:
        error: dict[str, Any] = {"message": diagnostic.error.message}
        _put(error, "name", diagnostic.error.name)
        _put(error, "stack", diagnostic.error.stack)
        _put(error, "code", diagnostic.error.code)
        data["error"] = error
    _put(data, "details", diagnostic.details)
    return data


def _parse_diagnostic(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    error = data.get("error")
    return AssistantMessageDiagnostic(
        type=data.get("type", ""),
        timestamp=data.get("timestamp", 0),
        error=(
            DiagnosticErrorInfo(
                message=error.get("message", ""),
                name=error.get("name"),
                stack=error.get("stack"),
                code=error.get("code"),
            )
            if isinstance(error, dict)
            else None
        ),
        details=data.get("details"),
    )


# --- details --------------------------------------------------------------------


def _camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])


def to_wire_value(value: Any) -> Any:
    """pi's `details` are plain JSON objects; the port's tools produce
    dataclasses. Convert those to pi's wire shape (camelCase keys, None
    dropped, like JSON.stringify over a JS object). Dicts keep their keys —
    they are user- or wire-owned already."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        wire: dict[str, Any] = {}
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            if item is None:
                continue
            wire[_camel(field.name)] = to_wire_value(item)
        return wire
    if isinstance(value, dict):
        return {key: to_wire_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_wire_value(item) for item in value]
    return value


def _serialize_details(details: Any) -> Any:
    read_files = getattr(details, "read_files", None)
    modified_files = getattr(details, "modified_files", None)
    if isinstance(read_files, list) and isinstance(modified_files, list):
        return {"readFiles": read_files, "modifiedFiles": modified_files}
    return to_wire_value(details)
