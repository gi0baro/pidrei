"""Mirror of pi mcp src/protocol/stateless.ts.

Wire rules of the stateless MCP revision (2026-07-28): request metadata,
result types, and the `server/discover` result. Values are parsed JSON;
pi's `=== undefined` checks are key-absent checks here, and a present
`null` is a value that fails the type check.
"""

from dataclasses import dataclass
from typing import Any, Literal

from .jsonrpc import JSON_RPC_ERROR_CODES, McpError, is_object, js_string
from .types import ClientCapabilities, DiscoverResult, Implementation, InputRequest, LoggingLevel, SubscriptionFilter


# Error code of a request whose `Mcp-*` headers do not match its body (MCP 2026-07-28).
HEADER_MISMATCH_ERROR_CODE = -32020

# Error codes MCP 2026-07-28 reserves: header mismatch, missing required
# client capability, and unsupported protocol version. Only servers of that
# revision send them.
STATELESS_ERROR_CODES: tuple[int, ...] = (HEADER_MISMATCH_ERROR_CODE, -32021, -32022)


@dataclass(frozen=True, slots=True)
class StatelessRequestMeta:
    """What every stateless request declares about the client in its `_meta`.
    Built once per client; the dicts it holds are never changed."""

    protocol_version: Literal["2026-07-28"]
    client_info: Implementation
    client_capabilities: ClientCapabilities
    log_level: LoggingLevel | None


def with_stateless_meta(params: dict[str, Any] | None, meta: StatelessRequestMeta) -> dict[str, Any]:
    """`params` with the stateless request metadata added to its `_meta`,
    keeping the `_meta` keys it has."""
    existing = params.get("_meta") if params is not None else None
    request_meta: dict[str, Any] = {
        **(existing if is_object(existing) else {}),
        "io.modelcontextprotocol/protocolVersion": meta.protocol_version,
        "io.modelcontextprotocol/clientInfo": meta.client_info,
        "io.modelcontextprotocol/clientCapabilities": meta.client_capabilities,
    }
    if meta.log_level is not None:
        request_meta["io.modelcontextprotocol/logLevel"] = meta.log_level
    return {**(params or {}), "_meta": request_meta}


@dataclass(frozen=True, slots=True)
class StatelessComplete:
    result: Any
    kind: Literal["complete"] = "complete"


@dataclass(frozen=True, slots=True)
class StatelessInputRequired:
    input_requests: dict[str, InputRequest]
    request_state: str | None
    kind: Literal["input_required"] = "input_required"


@dataclass(frozen=True, slots=True)
class StatelessExtension:
    """A result type an MCP extension defines (`upload_required`, say); the
    whole result, unchecked."""

    result_type: str
    result: dict[str, Any]
    kind: Literal["extension"] = "extension"


# A result of a stateless request, by `resultType`.
type StatelessResult = StatelessComplete | StatelessInputRequired | StatelessExtension


def read_stateless_result(method: str, value: Any) -> StatelessResult:
    """Read the `resultType` of a stateless result (wire input). A result
    without one is complete; other result types than the base protocol's are
    left to the caller, which knows the extensions it supports."""
    if not is_object(value):
        raise _invalid(f"Invalid MCP {method} result")
    if "resultType" not in value or value["resultType"] == "complete":
        return StatelessComplete(value)
    result_type = value["resultType"]
    if not isinstance(result_type, str):
        raise _invalid(f"Unsupported MCP {method} result type: {_string_of(result_type)}")
    if result_type != "input_required":
        return StatelessExtension(result_type, value)
    if "inputRequests" in value and not _is_input_requests(value["inputRequests"]):
        raise _invalid(f"Invalid input requests in MCP {method} result")
    if "requestState" in value and not isinstance(value["requestState"], str):
        raise _invalid(f"Invalid request state in MCP {method} result")
    if "inputRequests" not in value and "requestState" not in value:
        raise _invalid(f"MCP {method} result requires input but names neither input requests nor request state")
    return StatelessInputRequired(value.get("inputRequests", {}), value.get("requestState"))


def _is_input_requests(value: Any) -> bool:
    if not is_object(value):
        return False
    return all(
        is_object(request)
        and isinstance(request.get("method"), str)
        and ("params" not in request or is_object(request["params"]))
        for request in value.values()
    )


def validate_discover_result(value: Any) -> tuple[DiscoverResult, Implementation | None]:
    """Validate a `server/discover` result (wire input), with the server's
    name and version from its `_meta` (None when it does not name itself)."""
    if (
        not is_object(value)
        or not isinstance(value.get("supportedVersions"), list)
        or not all(isinstance(version, str) for version in value["supportedVersions"])
        or not is_object(value.get("capabilities"))
        or ("instructions" in value and not isinstance(value["instructions"], str))
    ):
        raise _invalid("Invalid MCP server/discover result")
    result: DiscoverResult = value
    # Servers SHOULD name themselves, but need not.
    meta = value.get("_meta")
    info = meta.get("io.modelcontextprotocol/serverInfo") if is_object(meta) else None
    if not is_object(info) or not isinstance(info.get("name"), str) or not isinstance(info.get("version"), str):
        return result, None
    server_info: Implementation = {"name": info["name"], "version": info["version"]}
    if isinstance(info.get("title"), str):
        server_info["title"] = info["title"]
    return result, server_info


def subscription_id_of(params: Any) -> Any:
    """The subscription a notification belongs to (`_meta`), by the id of its
    `subscriptions/listen` request; None when it names none."""
    meta = params.get("_meta") if is_object(params) else None
    return meta.get("io.modelcontextprotocol/subscriptionId") if is_object(meta) else None


_SUBSCRIPTION_FLAGS = ("toolsListChanged", "promptsListChanged", "resourcesListChanged")


def read_subscription_filter(params: Any) -> SubscriptionFilter:
    """The notification types a `notifications/subscriptions/acknowledged`
    agrees to (wire input); others are left out."""
    value = params.get("notifications") if is_object(params) else None
    if not is_object(value):
        return {}
    agreed: SubscriptionFilter = {}
    for key in _SUBSCRIPTION_FLAGS:
        # pi's `typeof === "boolean"`: a JSON number is never a flag.
        if isinstance(value.get(key), bool):
            agreed[key] = value[key]  # type: ignore[literal-required]
    uris = value.get("resourceSubscriptions")
    if isinstance(uris, list) and all(isinstance(uri, str) for uri in uris):
        agreed["resourceSubscriptions"] = uris
    return agreed


def _string_of(value: Any) -> str:
    """JavaScript's `String(value)` for parsed JSON."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join("" if item is None else _string_of(item) for item in value)
    if isinstance(value, dict):
        return "[object Object]"
    return js_string(value)


def _invalid(message: str) -> McpError:
    return McpError(JSON_RPC_ERROR_CODES.invalid_request, message)
