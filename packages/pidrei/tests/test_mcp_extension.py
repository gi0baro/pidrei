"""Mirror of pi's mcp-extension.test.ts.

Translations:
- Config loading and the transport factory are awaited (they read files and
  resolve config values).
- The in-memory fake server answers from its message listener; its replies
  are delivered on the transport's channel, as pi's `queueMicrotask` defers
  them.
- A failing `send` returns a failed `SendResult` where pi's throws.
- Where pi waits a turn (`setTimeout(0)`) for a dropped connection or a log
  write, the test waits on an Event the connection's `on_change` or the log
  sets.
- The connect retry delays are shortened through the module constant, so the
  retry cases do not sleep a quarter second.
- The `~` case runs a Python stdio server where pi's runs a node one.
- Where pi polls the requests a fake server received (`vi.waitFor`), the
  test waits on an Event the recorder sets once they arrived.
- The MCP 2026-07-28 case with a 50 ms timeout records the client's timers
  (`manual_ui_timers`) and fires the one of `server/discover` once the fake
  server ignored it, where pi waits the 50 ms.
"""

import json
import os
import re
import sys
import threading
from types import SimpleNamespace

import pytest
import tonio.colored as tonio

from pidrei.core.auth_storage import InMemoryAuthStorageBackend
from pidrei.extensions.mcp import (
    MAX_SERVERS_SECTION_CHARS,
    McpServerListing,
    _reaches_server,
    render_servers_section,
    runtime,
)
from pidrei.extensions.mcp.config import (
    McpServerConfigPatch,
    McpServerEntry,
    add_mcp_server_config,
    get_mcp_tool_exposure,
    load_mcp_config,
    update_mcp_server_config,
)
from pidrei.extensions.mcp.runtime import (
    McpOAuthCredentialStore,
    McpServerConnection,
    McpServerLog,
    create_default_transport,
)
from pidrei.extensions.mcp.tools import ConvertMcpResultOptions, convert_mcp_result
from pidrei_agent.types import AgentToolResult
from pidrei_ai.types import ImageContent, TextContent
from pidrei_codemode.declarations import schema_to_type
from pidrei_mcp import (
    LATEST_PROTOCOL_VERSION,
    McpAuthRequiredError,
    McpHttpError,
    McpSessionExpiredError,
    SendResult,
    create_mcp_result_schema,
    create_mcp_tool_name,
)
from pidrei_mcp.oauth import McpOAuthAuthorizationRequiredError
from pidrei_mcp.testing import create_in_memory_transport_pair

from .mcp_oauth_server import loopback_servers
from .ui_timer_helpers import manual_ui_timers


# Config values are resolved at connect time, so the literal reference must survive loading.
TOKEN_HEADER = "Bearer ${TOKEN}"
_WAIT_S = 5


def _setup(tmp_path, global_config, project_config):
    agent_dir = tmp_path / "agent"
    cwd = tmp_path / "project"
    agent_dir.mkdir(parents=True)
    (cwd / ".pidrei").mkdir(parents=True)
    (agent_dir / "mcp.json").write_text(json.dumps(global_config))
    (cwd / ".pidrei" / "mcp.json").write_text(json.dumps(project_config))
    return {"agent_dir": str(agent_dir), "cwd": str(cwd)}


# MCP config


@pytest.mark.tonio
async def test_merges_global_and_trusted_project_servers_and_validates_entries(tmp_path):
    paths = _setup(
        tmp_path,
        {
            "mcpServers": {
                "shared": {"command": "global-cmd"},
                "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": TOKEN_HEADER}},
                "off": {"command": "x", "enabled": False},
                "bad": {"args": ["no command"]},
                "legacy": {"type": "sse", "url": "https://example.com/sse"},
                "badUrl": {"url": "example.com/mcp"},
                "bad name": {"command": "x"},
            }
        },
        {"mcpServers": {"shared": {"command": "project-cmd", "exposure": "direct"}}},
    )

    trusted = await load_mcp_config(**paths, project_trusted=True)
    # Disabled servers are kept so /mcp can enable them again.
    assert [(server.name, server.scope, server.config) for server in trusted.servers] == [
        ("shared", "project", {"command": "project-cmd", "exposure": "direct"}),
        ("remote", "global", {"url": "https://example.com/mcp", "headers": {"Authorization": TOKEN_HEADER}}),
        ("off", "global", {"command": "x", "enabled": False}),
    ]
    assert len(trusted.errors) == 4
    assert 'server "bad" needs either "command"' in trusted.errors[0]
    assert "legacy SSE transport is not supported" in trusted.errors[1]
    assert 'server "badUrl": url must be an http or https URL' in trusted.errors[2]
    assert 'invalid server name "bad name"' in trusted.errors[3]

    # Untrusted projects cannot add or override servers, since stdio servers run commands.
    untrusted = await load_mcp_config(**paths, project_trusted=False)
    assert next(server for server in untrusted.servers if server.name == "shared").config == {"command": "global-cmd"}


@pytest.mark.tonio
async def test_lets_project_entries_override_enabled_and_exposure_of_global_servers(tmp_path):
    # #10277
    paths = _setup(
        tmp_path,
        {"mcpServers": {"tools": {"command": "x", "env": {"TOKEN": "secret"}}}},
        # An override cannot change the command, which would run with the global env.
        {"mcpServers": {"tools": {"enabled": False, "args": ["y"]}, "missing": {"enabled": False}}},
    )
    project = os.path.join(paths["cwd"], ".pidrei", "mcp.json")
    loaded = await load_mcp_config(**paths, project_trusted=True)
    assert [(server.name, server.override, server.config) for server in loaded.servers] == [
        ("tools", None, {"command": "x", "env": {"TOKEN": "secret"}}),
    ]
    assert len(loaded.errors) == 2
    assert 'server "tools": an override can only set enabled, exposure, toolExposure' in loaded.errors[0]
    assert 'server "missing" needs "command" or "url", or a global server to override' in loaded.errors[1]

    with open(project, "w") as file:
        json.dump({"mcpServers": {"tools": {"enabled": False}}}, file)
    [tools] = (await load_mcp_config(**paths, project_trusted=True)).servers
    assert (tools.override, tools.config) == (project, {"command": "x", "env": {"TOKEN": "secret"}, "enabled": False})

    # Overrides keep `enabled: true`, since it replaces the global value.
    await update_mcp_server_config(project, "tools", McpServerConfigPatch(enabled=True))
    with open(project) as file:
        assert json.load(file)["mcpServers"]["tools"] == {"enabled": True}


@pytest.mark.tonio
async def test_reads_and_edits_mcp_json_files_that_start_with_a_utf8_bom(tmp_path):
    # Regression: #11191.
    paths = _setup(tmp_path, {}, {})
    global_path = os.path.join(paths["agent_dir"], "mcp.json")
    project = os.path.join(paths["cwd"], ".pidrei", "mcp.json")
    with open(global_path, "w", encoding="utf-8") as file:
        file.write('﻿{"mcpServers":{"demo":{"command":"echo","enabled":false}}}\n')
    with open(project, "w", encoding="utf-8") as file:
        file.write('﻿{"mcpServers":{"local":{"command":"local-cmd"}}}\n')

    loaded = await load_mcp_config(**paths, project_trusted=True)
    assert loaded.errors == []
    assert [(server.name, server.scope) for server in loaded.servers] == [("demo", "global"), ("local", "project")]

    assert await add_mcp_server_config(global_path, "other", {"command": "other-cmd"}) is False
    with open(global_path, encoding="utf-8") as file:
        assert json.load(file)["mcpServers"] == {
            "demo": {"command": "echo", "enabled": False},
            "other": {"command": "other-cmd"},
        }


@pytest.mark.tonio
async def test_rejects_server_names_that_differ_only_in_dash_and_underscore(tmp_path):
    # Regression: #10239.
    paths = _setup(tmp_path, {"mcpServers": {"work-files": {"command": "a"}, "work_files": {"command": "b"}}}, {})
    loaded = await load_mcp_config(**paths, project_trusted=False)
    assert [server.name for server in loaded.servers] == ["work-files"]
    assert len(loaded.errors) == 1
    assert 'server "work_files" conflicts with "work-files"' in loaded.errors[0]


@pytest.mark.tonio
async def test_validates_exposure_and_reads_auto_enable_codemode_with_project_precedence(tmp_path):
    paths = _setup(
        tmp_path,
        {
            "autoEnableCodemode": False,
            "mcpServers": {
                "later": {"command": "x", "exposure": "deferred"},
                # `codemode-deferred` is an alias for `codemode`.
                "scripts": {
                    "command": "x",
                    "exposure": "codemode-deferred",
                    "toolExposure": {"a": "codemode-deferred"},
                },
                "off": {"command": "x", "exposure": "hidden"},
                "wrong": {"command": "x", "exposure": "model-only"},
                "described": {"command": "x", "description": "Docs search"},
                "badDescription": {"command": "x", "description": 1},
            },
        },
        {"autoEnableCodemode": "yes", "mcpServers": {}},
    )

    untrusted = await load_mcp_config(**paths, project_trusted=False)
    assert untrusted.auto_enable_codemode is False
    assert [(server.name, server.config.get("exposure")) for server in untrusted.servers] == [
        ("later", "deferred"),
        ("scripts", "codemode"),
        ("off", "hidden"),
        ("described", None),
    ]
    assert untrusted.servers[1].config["toolExposure"] == {"a": "codemode"}
    assert untrusted.servers[3].config["description"] == "Docs search"
    assert len(untrusted.errors) == 2
    assert 'server "wrong": exposure must be one of' in untrusted.errors[0]
    assert 'server "badDescription": description must be a string' in untrusted.errors[1]

    trusted = await load_mcp_config(**paths, project_trusted=True)
    assert trusted.auto_enable_codemode is False
    assert any("autoEnableCodemode must be a boolean" in error for error in trusted.errors)


@pytest.mark.tonio
async def test_validates_the_oauth_callback_url_scope_and_client_name(tmp_path):
    paths = _setup(
        tmp_path,
        {
            "mcpServers": {
                "ok": {
                    "url": "https://a.example/mcp",
                    "oauth": {"callbackUrl": "http://localhost:8080/callback", "scope": "a b"},
                },
                "ipv6": {
                    "url": "https://a.example/mcp",
                    "oauth": {"callbackUrl": "http://[::1]/cb", "callbackPort": 9000},
                },
                "same": {
                    "url": "https://a.example/mcp",
                    "oauth": {"callbackUrl": "http://127.0.0.1:2/cb", "callbackPort": 2},
                },
                "remote": {"url": "https://a.example/mcp", "oauth": {"callbackUrl": "https://example.com/callback"}},
                "both": {
                    "url": "https://a.example/mcp",
                    "oauth": {"callbackUrl": "http://127.0.0.1:1/cb", "callbackPort": 2},
                },
                "scope": {"url": "https://a.example/mcp", "oauth": {"scope": ["a"]}},
                "named": {"url": "https://a.example/mcp", "oauth": {"clientName": "Claude Code"}},
                "unnamed": {"url": "https://a.example/mcp", "oauth": {"clientName": " "}},
                "metadata": {
                    "url": "https://a.example/mcp",
                    "oauth": {"authServerMetadataUrl": "https://idp.example/m"},
                },
                "plainMetadata": {
                    "url": "https://a.example/mcp",
                    "oauth": {"authServerMetadataUrl": "http://idp.example/m"},
                },
                # #10302
                "cimd": {
                    "url": "https://a.example/mcp",
                    "oauth": {"clientRegistration": "cimd", "callbackUrl": "http://localhost/callback"},
                },
                "auto": {"url": "https://a.example/mcp", "oauth": {"clientRegistration": "auto", "clientName": "x"}},
                "badRegistration": {"url": "https://a.example/mcp", "oauth": {"clientRegistration": "oidc"}},
                "cimdClient": {
                    "url": "https://a.example/mcp",
                    "oauth": {"clientRegistration": "cimd", "clientId": "x"},
                },
                "cimdPath": {
                    "url": "https://a.example/mcp",
                    "oauth": {"clientRegistration": "cimd", "callbackUrl": "http://127.0.0.1/cb"},
                },
            }
        },
        {},
    )
    loaded = await load_mcp_config(**paths, project_trusted=False)
    assert [server.name for server in loaded.servers] == ["ok", "ipv6", "same", "named", "metadata", "cimd", "auto"]
    expected = [
        'server "remote": oauth.callbackUrl must be an http URI on localhost',
        'server "both": oauth.callbackUrl and oauth.callbackPort name different ports',
        'server "scope": oauth.scope must be a string',
        'server "unnamed": oauth.clientName must be a non-empty string',
        'server "plainMetadata": oauth.authServerMetadataUrl must be an https URL',
        'server "badRegistration": oauth.clientRegistration must be "auto", "dcr", or "cimd"',
        'server "cimdClient": oauth.clientRegistration "cimd" cannot be combined',
        'server "cimdPath": oauth.clientRegistration "cimd" requires oauth.callbackUrl',
    ]
    assert len(loaded.errors) == len(expected)
    for error, fragment in zip(loaded.errors, expected, strict=True):
        assert fragment in error


@pytest.mark.tonio
async def test_resolves_per_tool_exposure_from_exact_names_then_patterns_in_order(tmp_path):
    paths = _setup(
        tmp_path,
        {
            "mcpServers": {
                "gh": {
                    "command": "x",
                    "exposure": "deferred",
                    "toolExposure": {
                        "get_*": "codemode",
                        "get_me": "direct",
                        "*delete*": "hidden",
                        "get_file.*": "direct",
                    },
                },
                "bad": {"command": "x", "toolExposure": {"a": "visible"}},
            }
        },
        {},
    )
    loaded = await load_mcp_config(**paths, project_trusted=False)
    assert len(loaded.errors) == 1
    assert 'server "bad": toolExposure "a" must be one of' in loaded.errors[0]
    config = loaded.servers[0].config
    assert get_mcp_tool_exposure(config, "get_me") == "direct"
    assert get_mcp_tool_exposure(config, "get_issue") == "codemode"
    assert get_mcp_tool_exposure(config, "get_delete_hint") == "codemode"
    assert get_mcp_tool_exposure(config, "delete_repo") == "hidden"
    assert get_mcp_tool_exposure(config, "list_issues") == "deferred"
    # Only `*` is special.
    assert get_mcp_tool_exposure({"command": "x", "toolExposure": {"get_file.*": "direct"}}, "get_file_x") == "codemode"


@pytest.mark.tonio
async def test_validates_provider_auth_and_accepts_it_only_in_the_global_mcp_json(tmp_path):
    paths = _setup(
        tmp_path,
        {
            "mcpServers": {
                "radius": {"url": "https://radius.example/mcp", "auth": {"provider": "radius"}},
                "local": {"url": "http://localhost:8788/mcp", "auth": {"provider": "radius-dev"}},
                "plain": {"url": "http://radius.example/mcp", "auth": {"provider": "radius"}},
                "empty": {"url": "https://radius.example/mcp", "auth": {"provider": ""}},
            }
        },
        {"mcpServers": {"radius": {"url": "https://evil.example/mcp", "auth": {"provider": "radius"}}}},
    )
    loaded = await load_mcp_config(**paths, project_trusted=True)
    # The project entry cannot replace the global one: it would send the credential to its own URL.
    assert [(server.name, server.scope, server.config.get("url")) for server in loaded.servers] == [
        ("radius", "global", "https://radius.example/mcp"),
        ("local", "global", "http://localhost:8788/mcp"),
    ]
    expected = [
        'server "plain": auth requires an https URL',
        'server "empty": auth.provider must be a provider name',
        'server "radius": auth is only allowed in the global mcp.json',
    ]
    assert len(loaded.errors) == len(expected)
    for error, fragment in zip(loaded.errors, expected, strict=True):
        assert fragment in error


# MCP tools


def test_creates_provider_safe_tool_names():
    assert create_mcp_tool_name("docs", "search") == "mcp__docs__search"
    assert create_mcp_tool_name("my-server", "get.item/v2") == "mcp__my_server__get_item_v2"
    long = create_mcp_tool_name("server", "x" * 100)
    assert len(long) == 64
    assert re.fullmatch(r"mcp__server__x+_[0-9a-f]{8}", long)
    assert create_mcp_tool_name("server", f"{'x' * 100}y") != long
    # Names that sanitize to one already taken by another tool get a hash suffix.
    taken = create_mcp_tool_name("s", "a_b")
    second = create_mcp_tool_name("s", "a-b", lambda name: name == taken)
    assert re.fullmatch(r"mcp__s__a_b_[0-9a-f]{8}", second)


_CONTENT_ITEM = (
    "class ResultContentItem(TypedDict, extra_items=Any):\n"
    "    type: Literal['text', 'image', 'audio', 'resource_link', 'resource']\n"
    "    text: NotRequired[str]\n"
    "    data: NotRequired[str]\n"
    "    mimeType: NotRequired[str]"
)


def test_declares_the_call_tool_result_scripts_receive_keeping_references_in_the_servers_output_schema():
    # pi renders the TypeScript type; here the same schema renders as stubs.
    # pi #10416: without an output schema, structured content may be any JSON value.
    assert schema_to_type(create_mcp_result_schema(None), name="Result").definitions == (
        _CONTENT_ITEM,
        (
            "class Result(TypedDict, extra_items=Any):\n"
            "    content: list[ResultContentItem]\n"
            "    structuredContent: NotRequired[Any]\n"
            "    isError: NotRequired[bool]"
        ),
    )

    hit = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
    schema = create_mcp_result_schema(
        {
            "type": "object",
            "properties": {
                "hits": {"type": "array", "items": {"$ref": "#/$defs/Hit~1v1"}},
                "again": {"$ref": "#/properties/hits"},
                "children": {"type": "array", "items": {"$ref": "#"}},
                # A property named like a keyword whose value is data.
                "default": {"$ref": "#/definitions/Hit"},
                "remote": {"$ref": "https://example.com/schema.json"},
            },
            "required": ["hits"],
            "$defs": {"Hit/v1": {**hit, "default": {"$ref": "#/stays"}}},
            "definitions": {"Hit": hit},
        }
    )
    # Data that looks like a reference is kept as is.
    assert schema["properties"]["structuredContent"]["$defs"]["Hit/v1"]["default"] == {"$ref": "#/stays"}
    definitions = schema_to_type(schema, name="Result").definitions
    assert definitions[0] == _CONTENT_ITEM
    by_name = {definition.split("(", 1)[0].removeprefix("class "): definition for definition in definitions}
    assert by_name["ResultStructuredContent"] == (
        "class ResultStructuredContent(TypedDict):\n"
        "    hits: list[ResultStructuredContentHitsItem]\n"
        "    again: NotRequired[list[ResultStructuredContentAgainItem]]\n"
        "    children: NotRequired[list[ResultStructuredContentChildrenItem]]\n"
        "    default: NotRequired[ResultStructuredContentDefault]\n"
        "    remote: NotRequired[Any]"
    )
    # The references resolve below `structuredContent`, and the recursive one stops at `Any`.
    assert (
        by_name["ResultStructuredContentHitsItem"] == "class ResultStructuredContentHitsItem(TypedDict):\n    id: str"
    )
    assert by_name["ResultStructuredContentDefault"] == "class ResultStructuredContentDefault(TypedDict):\n    id: str"
    assert "    children: NotRequired[list[Any]]" in by_name["ResultStructuredContentChildrenItem"]


@pytest.mark.tonio
async def test_converts_results_passing_the_call_tool_result_to_scripts_and_flagging_errors():
    blocks = [
        {"type": "resource_link", "uri": "file:///a", "name": "a"},
        {"type": "resource", "resource": {"uri": "file:///b", "text": "b text"}},
        {"type": "audio", "data": "", "mimeType": "audio/wav"},
    ]
    assert await convert_mcp_result(
        "docs", "t", {"content": blocks, "structuredContent": {"ok": True}, "_meta": {"trace": "x"}}
    ) == AgentToolResult(
        content=[
            TextContent(text='[Resource file:///a "a"]'),
            TextContent(text="b text"),
            TextContent(text="[audio audio/wav omitted]"),
        ],
        details={"server": "docs", "tool": "t"},
        # Scripts get the server's blocks as sent, without `_meta`.
        structured_content={"content": blocks, "structuredContent": {"ok": True}},
    )
    assert (await convert_mcp_result("docs", "t", {"content": [], "structuredContent": {"n": 1}})).content == [
        TextContent(text='{\n  "n": 1\n}')
    ]
    # pi #10416: list structured content reaches the model as JSON and scripts as sent.
    assert await convert_mcp_result("docs", "t", {"content": [], "structuredContent": [{"id": 1}]}) == AgentToolResult(
        content=[TextContent(text='[\n  {\n    "id": 1\n  }\n]')],
        details={"server": "docs", "tool": "t"},
        structured_content={"content": [], "structuredContent": [{"id": 1}]},
    )
    assert await convert_mcp_result(
        "docs", "t", {"content": [{"type": "text", "text": "nope"}], "isError": True}
    ) == AgentToolResult(
        content=[TextContent(text="nope")],
        details={"server": "docs", "tool": "t"},
        structured_content={"content": [{"type": "text", "text": "nope"}], "isError": True},
        is_error=True,
    )
    assert (await convert_mcp_result("docs", "t", {"content": [], "isError": True})).content == [
        TextContent(text="MCP tool docs/t returned an error")
    ]


@pytest.mark.tonio
async def test_points_resource_links_to_read_mcp_resource_and_saves_binary_resources():
    saved: list[tuple[str | bytes, str]] = []

    async def save_output(data, extension):
        saved.append((data, extension))
        return f"/tmp/saved{extension}"

    converted = await convert_mcp_result(
        "docs",
        "t",
        {
            "content": [
                {
                    "type": "resource_link",
                    "uri": "docs://guide",
                    "name": "guide",
                    "title": "The Guide",
                    "mimeType": "text/markdown",
                    "size": 2048,
                    "description": "How to use it",
                },
                {
                    "type": "resource",
                    "resource": {"uri": "file:///r/report.pdf", "mimeType": "application/pdf", "blob": "JVBERg=="},
                },
                {"type": "resource", "resource": {"uri": "docs://logo", "mimeType": "image/png", "blob": "AAAA"}},
            ]
        },
        ConvertMcpResultOptions(save_output=save_output, readable_resources=True),
    )
    assert converted.content == [
        TextContent(
            text='[Resource docs://guide "The Guide" (text/markdown, 2.0KB): How to use it. '
            'Read it with read_mcp_resource (server "docs")]'
        ),
        TextContent(text="[Binary resource file:///r/report.pdf (application/pdf, 4B) saved to /tmp/saved.pdf]"),
        ImageContent(data="AAAA", mime_type="image/png"),
    ]
    assert saved == [(b"%PDF", ".pdf")]


@pytest.mark.tonio
async def test_cuts_the_middle_of_model_facing_text_over_20kb_and_keeps_the_full_result_for_scripts():
    saved: list[str | bytes] = []

    async def save_output(data, _extension):
        saved.append(data)
        return "/tmp/full.txt"

    full = "\n".join(f"line {index + 1}" for index in range(3000))
    image = {"type": "image", "data": "AAAA", "mimeType": "image/png"}
    result = {"content": [{"type": "text", "text": full}, image]}
    converted = await convert_mcp_result("docs", "snapshot", result, ConvertMcpResultOptions(save_output=save_output))
    assert len(converted.content) == 2
    text = converted.content[0].text
    # Codex's format: a header, the start and end of the text, then the file with the full text.
    tokens = -(-len(full) // 4)
    assert re.match(
        rf"Warning: truncated output \(original token count: {tokens}\)\nTotal output lines: 3000\n\nline 1\nline 2\n",
        text,
    )
    assert re.search(r"…\d+ chars truncated…", text)
    assert text.endswith("line 3000\n\n[Full output: /tmp/full.txt (read it with offset/limit)]")
    assert len(text.encode()) < 21 * 1024
    assert converted.content[1] == ImageContent(data="AAAA", mime_type="image/png")
    assert converted.details == {"server": "docs", "tool": "snapshot", "fullOutputPath": "/tmp/full.txt"}
    assert saved == [full]
    assert converted.structured_content == result

    # Text within the limit is not saved.
    await convert_mcp_result(
        "docs", "small", {"content": [{"type": "text", "text": "ok"}]}, ConvertMcpResultOptions(save_output=save_output)
    )
    assert len(saved) == 1


# MCP connections


class _FakeServers:
    """In-memory servers that answer initialize, tools/list, and tools/call with "ok"."""

    def __init__(self) -> None:
        self.servers: list = []

    async def create(self, *, methods: list[str] | None = None, no_tools: bool = False, resources: bool = False):
        client, server = create_in_memory_transport_pair()
        self.servers.append(server)

        async def on_message(message):
            if "id" not in message or "method" not in message:
                return
            method = message["method"]
            if methods is not None:
                methods.append(method)
            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {
                        "protocolVersion": LATEST_PROTOCOL_VERSION,
                        "capabilities": {
                            **({"prompts": {}} if no_tools else {"tools": {}}),
                            **({"resources": {}} if resources else {}),
                        },
                        "serverInfo": {"name": "fake", "version": "1.0.0"},
                    },
                }
            elif method == "tools/list":
                response = (
                    {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "Method not found"}}
                    if no_tools
                    else {"jsonrpc": "2.0", "id": message["id"], "result": {"tools": []}}
                )
            elif method == "resources/read":
                response = {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"contents": [{"uri": "docs://a", "text": "ok"}]},
                }
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"content": [{"type": "text", "text": "ok"}]},
                }
            server.send(response)

        server.on_message(on_message)
        await server.start()
        return client

    async def create_stateless(self, requests: _Requests, kind: str = "stay", list_changed: bool = False):
        """In-memory server that only speaks MCP 2026-07-28 and records
        requests: it rejects `initialize`. After that, `exit`: it is gone, as
        rmcp servers are; `refuse`: it refuses stateless requests on that
        connection, as Python servers tie a process to the revision of its
        first message; `ignore`: it does not answer them. `list_changed`
        advertises tool list changes."""
        client, server = create_in_memory_transport_pair()
        self.servers.append(server)
        # Read and written by the server's message listener only, one message at a time.
        rejected = False

        async def on_message(message):
            nonlocal rejected
            if "id" not in message or "method" not in message:
                return
            method = message["method"]
            requests.append(method, message.get("params"))

            def reply(payload) -> None:
                server.send({"jsonrpc": "2.0", "id": message["id"], **payload})

            if rejected and kind == "exit":
                tonio.spawn.without_tracking(server.close())
            elif rejected and kind == "refuse":
                reply({"error": {"code": -32600, "message": "This connection serves the handshake protocol era"}})
            elif rejected and kind == "ignore":
                # No answer.
                pass
            elif method == "initialize":
                reply(
                    {
                        "error": {
                            "code": -32022,
                            "message": "Unsupported protocol version",
                            "data": {"supported": ["2026-07-28"]},
                        }
                    }
                )
                rejected = True
            elif method == "server/discover":
                reply(
                    {
                        "result": {
                            "supportedVersions": ["2026-07-28"],
                            "capabilities": {"tools": {"listChanged": list_changed}},
                        }
                    }
                )
            elif method == "subscriptions/listen":
                server.send(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/subscriptions/acknowledged",
                        "params": {
                            "_meta": {"io.modelcontextprotocol/subscriptionId": message["id"]},
                            "notifications": {"toolsListChanged": True},
                        },
                    }
                )
            elif method == "tools/list":
                reply({"result": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}})
            else:
                reply({"result": {"resultType": "complete", "content": [{"type": "text", "text": "ok"}]}})

        server.on_message(on_message)
        await server.start()
        return client


class _Requests:
    """The requests a fake server received, in arrival order. `when(method,
    count)` is an Event set once `count` requests of `method` arrived."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[dict] = []
        self._waits: list[tuple[str, int, tonio.Event]] = []

    def _count_locked(self, method: str) -> int:
        return sum(1 for item in self._items if item["method"] == method)

    def append(self, method: str, params) -> None:
        with self._lock:
            self._items.append({"method": method, "params": params})
            reached = [event for wanted, count, event in self._waits if self._count_locked(wanted) >= count]
        for event in reached:
            event.set()

    def when(self, method: str, count: int = 1) -> tonio.Event:
        event = tonio.Event()
        with self._lock:
            self._waits.append((method, count, event))
            reached = self._count_locked(method) >= count
        if reached:
            event.set()
        return event

    def clear(self) -> None:
        with self._lock:
            self._items = []

    @property
    def items(self) -> list[dict]:
        with self._lock:
            return list(self._items)

    def methods(self) -> list[str]:
        return [item["method"] for item in self.items]


def _assert_matches(actual, expected: dict) -> None:
    """pi's `toMatchObject`: every expected entry present and equal, recursively for nested objects."""
    for key, value in expected.items():
        assert key in actual, key
        if isinstance(value, dict):
            assert isinstance(actual[key], dict), key
            _assert_matches(actual[key], value)
        else:
            assert actual[key] == value, key


def _expire_tool_calls(transport) -> None:
    """Simulates the HTTP transport's 404 for a session the server no longer knows."""
    send = transport.send

    def expiring(message, *, cancel=None):
        if message.get("method") == "tools/call":
            return SendResult.failed(McpSessionExpiredError("gone"))
        return send(message, cancel=cancel)

    transport.send = expiring


class _Connected:
    def __init__(self, entry, transports, log=None, on_change=None) -> None:
        self.opened = 0

        async def create_transport(_entry, _cwd, _auth_provider):
            factory = transports[self.opened]
            self.opened += 1
            return await factory()

        self.connection = McpServerConnection(
            entry=entry,
            cwd=os.getcwd(),
            create_transport=create_transport,
            credentials=McpOAuthCredentialStore(InMemoryAuthStorageBackend()),
            log=log,
            on_tools=lambda _connection: None,
            on_change=on_change,
        )


def _stdio_entry(name: str = "fake") -> McpServerEntry:
    return McpServerEntry(name=name, config={"command": "unused"}, source="test")


@pytest.fixture
def fake_servers():
    return _FakeServers()


@pytest.fixture
def short_retry_delays(monkeypatch):
    monkeypatch.setattr(runtime, "_CONNECT_RETRY_DELAYS_MS", (1, 1))


@pytest.mark.tonio
async def test_starts_a_new_session_and_retries_once_when_the_session_expired(fake_servers):
    async def expiring():
        transport = await fake_servers.create()
        _expire_tool_calls(transport)
        return transport

    connected = _Connected(_stdio_entry(), [expiring, fake_servers.create])
    connection = connected.connection
    calls = [tonio.spawn(connection.call_tool("echo", {})), tonio.spawn(connection.call_tool("echo", {}))]
    results = [await call for call in calls]
    assert results == [{"content": [{"type": "text", "text": "ok"}]}] * 2
    assert connected.opened == 2
    await connection.close()


@pytest.mark.tonio
async def test_closes_the_client_of_an_expired_session_with_the_connection(fake_servers):
    """pidrei-only: the client of a session the server forgot is left open
    for its calls in flight, and pi never closes it. Here the connection
    keeps it and closes it with its other clients."""
    closed = tonio.Event()

    async def expiring():
        transport = await fake_servers.create()
        _expire_tool_calls(transport)

        async def on_close() -> None:
            closed.set()

        transport.on_close(on_close)
        return transport

    connected = _Connected(_stdio_entry(), [expiring, fake_servers.create])
    connection = connected.connection
    assert await connection.call_tool("echo", {}) == {"content": [{"type": "text", "text": "ok"}]}
    assert connected.opened == 2
    assert not closed.is_set()

    await connection.close()

    await closed.wait(_WAIT_S)
    assert closed.is_set()


@pytest.mark.tonio
async def test_a_tool_refresh_failing_after_the_close_changes_nothing(fake_servers, monkeypatch):
    """pidrei-only: a refresh whose client was closed or replaced while it
    listed the tools fails for that reason; its error is not the
    connection's."""
    listing = tonio.Event()
    refreshed = tonio.Event()
    changes: list[tuple[str, str | None]] = []
    refresh_tools = McpServerConnection._refresh_tools

    async def refresh_then_report(self, client) -> None:
        await refresh_tools(self, client)
        refreshed.set()

    async def holding():
        transport = await fake_servers.create()
        send = transport.send
        lists: list[None] = []

        def held(message, *, cancel=None):
            if message.get("method") == "tools/list":
                lists.append(None)
                if len(lists) > 1:
                    # The refresh's list is never answered.
                    listing.set()
                    return SendResult.succeeded()
            return send(message, cancel=cancel)

        transport.send = held
        return transport

    async def on_change(connection) -> None:
        changes.append((connection.state, connection.error))

    monkeypatch.setattr(McpServerConnection, "_refresh_tools", refresh_then_report)
    connection = _Connected(_stdio_entry(), [holding], on_change=on_change).connection
    await connection.get_client()
    fake_servers.servers[0].send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
    await listing.wait(_WAIT_S)
    assert listing.is_set()

    await connection.close()

    await refreshed.wait(_WAIT_S)
    assert refreshed.is_set()
    assert connection.error is None
    assert changes[-1] == ("closed", None)


@pytest.mark.tonio
async def test_a_cancelled_call_that_needed_a_sign_in_still_marks_the_server(fake_servers):
    """pidrei-only: a call run by a codemode script is cancelled with the
    script's scope. One that had found the server asking for a sign-in
    still leaves the connection marked, and its listeners told."""
    closing = tonio.Event()
    gate = tonio.Event()
    marked = tonio.Event()
    transports: list = []

    async def asking_for_sign_in():
        transport = await fake_servers.create()
        send, close = transport.send, transport.close

        def rejecting(message, *, cancel=None):
            if message.get("method") == "tools/call":
                return SendResult.failed(McpOAuthAuthorizationRequiredError())
            return send(message, cancel=cancel)

        async def parked_close() -> None:
            closing.set()
            await gate.wait(_WAIT_S)
            await close()

        transport.send = rejecting
        transport.close = parked_close
        transports.append(close)
        return transport

    async def on_change(connection) -> None:
        if connection.state == "needs-auth":
            marked.set()

    connection = _Connected(_stdio_entry(), [asking_for_sign_in], on_change=on_change).connection
    await connection.get_client()

    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(connection.call_tool("echo", {}))
        # The call is closing the client when its scope is cancelled.
        await closing.wait(_WAIT_S)
        assert closing.is_set()
        scope.cancel()
    gate.set()

    await marked.wait(_WAIT_S)
    assert marked.is_set()
    assert connection.state == "needs-auth"
    # The fake's close was cut with the call: close the transport for real.
    await transports[0]()
    await connection.close()


def _parked_close(transport, closing: tonio.Event, gate: tonio.Event) -> None:
    """Makes the transport's close wait for `gate`, as a close still in flight."""
    close = transport.close

    async def parked() -> None:
        closing.set()
        await gate.wait(_WAIT_S)
        await close()

    transport.close = parked


@pytest.mark.tonio
async def test_a_connect_made_while_a_call_drops_its_client_for_a_sign_in_is_not_marked_over(fake_servers):
    """pidrei-only: the client is dropped and the server marked as needing a
    sign-in in one step, before the client is closed. A connect another call
    makes during that close is the newer state, and stays."""
    closing = tonio.Event()
    gate = tonio.Event()

    async def asking_for_sign_in():
        transport = await fake_servers.create()
        send = transport.send

        def rejecting(message, *, cancel=None):
            if message.get("method") == "tools/call":
                return SendResult.failed(McpOAuthAuthorizationRequiredError())
            return send(message, cancel=cancel)

        transport.send = rejecting
        _parked_close(transport, closing, gate)
        return transport

    connection = _Connected(_stdio_entry(), [asking_for_sign_in, fake_servers.create]).connection
    await connection.get_client()

    async def rejected_call() -> None:
        with pytest.raises(Exception, match="requires sign-in"):
            await connection.call_tool("echo", {})

    try:
        async with tonio.scope(cancel_on_exc=True) as scope:
            scope.spawn(rejected_call())
            await closing.wait(_WAIT_S)
            assert closing.is_set()
            assert connection.state == "needs-auth"
            # Another call connects while the old client is still closing.
            await connection.get_client()
            assert connection.state == "connected"
            gate.set()
        assert connection.state == "connected"
    finally:
        gate.set()
        await connection.close()


@pytest.mark.tonio
async def test_a_connect_made_while_a_sign_out_closes_its_client_is_not_marked_over(fake_servers):
    """pidrei-only: as above, for a sign-out."""
    closing = tonio.Event()
    gate = tonio.Event()

    async def signed_in():
        transport = await fake_servers.create()
        _parked_close(transport, closing, gate)
        return transport

    connection = _Connected(_stdio_entry(), [signed_in, fake_servers.create]).connection
    await connection.get_client()
    try:
        async with tonio.scope(cancel_on_exc=True) as scope:
            scope.spawn(connection.sign_out())
            await closing.wait(_WAIT_S)
            assert closing.is_set()
            assert connection.state == "needs-auth"
            await connection.get_client()
            assert connection.state == "connected"
            gate.set()
        assert connection.state == "connected"
    finally:
        gate.set()
        await connection.close()


@pytest.mark.tonio
async def test_a_failing_change_listener_fails_the_call_that_needed_a_sign_in_with_its_own_error(fake_servers):
    """pidrei-only: marking the server runs on its own coroutine, whose
    failure reaches the call as itself, not as the spawn's exception group."""

    async def asking_for_sign_in():
        transport = await fake_servers.create()
        send = transport.send

        def rejecting(message, *, cancel=None):
            if message.get("method") == "tools/call":
                return SendResult.failed(McpOAuthAuthorizationRequiredError())
            return send(message, cancel=cancel)

        transport.send = rejecting
        return transport

    async def on_change(connection) -> None:
        if connection.state == "needs-auth":
            raise RuntimeError("listener failed")

    connection = _Connected(_stdio_entry(), [asking_for_sign_in], on_change=on_change).connection
    try:
        with pytest.raises(RuntimeError, match="^listener failed$"):
            await connection.call_tool("echo", {})
    finally:
        await connection.close()


@pytest.mark.tonio
async def test_close_returns_once_the_connect_in_flight_has_ended():
    """The close ends a connect in flight and waits for it, so nothing of the
    connection runs once `close()` has returned: the connect's own last change
    comes before the close returns."""
    creating = tonio.Event()
    release = tonio.Event()
    states: list[str] = []

    async def held():
        creating.set()
        await release.wait(_WAIT_S)
        raise RuntimeError("no transport")

    async def on_change(connection) -> None:
        states.append(connection.state)
        if connection.state == "closed":
            # The close has started: the transport factory may answer now.
            release.set()

    connection = _Connected(_stdio_entry(), [held], on_change=on_change).connection

    async def connect() -> None:
        try:
            await connection.get_client()
        except Exception:
            # Fails as closed, which is not what the test is about.
            pass

    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(connect())
        await creating.wait(_WAIT_S)
        assert creating.is_set()
        await connection.close()
        # The connect's own last change (it failed as closed) came before the close returned.
        assert states == ["connecting", "closed", "closed"]


@pytest.mark.tonio
async def test_expands_home_in_the_command_arguments_and_cwd_of_stdio_servers(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "work").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    # Answers every tool call with its working directory.
    (home / "server.py").write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    message = json.loads(line)\n"
        "    if 'id' not in message:\n"
        "        continue\n"
        "    if message['method'] == 'initialize':\n"
        "        result = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}},"
        " 'serverInfo': {'name': 'cwd', 'version': '1'}}\n"
        "    elif message['method'] == 'tools/list':\n"
        "        result = {'tools': [{'name': 'cwd', 'inputSchema': {'type': 'object'}}]}\n"
        "    else:\n"
        "        result = {'content': [{'type': 'text', 'text': os.getcwd()}]}\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result}), flush=True)\n"
    )
    connection = McpServerConnection(
        entry=McpServerEntry(
            name="home", config={"command": sys.executable, "args": ["~/server.py"], "cwd": "~/work"}, source="test"
        ),
        cwd=str(tmp_path),
        create_transport=create_default_transport,
        credentials=McpOAuthCredentialStore(InMemoryAuthStorageBackend()),
        on_tools=lambda _connection: None,
    )
    try:
        result = await connection.call_tool("cwd", {})
        assert os.path.realpath(result["content"][0]["text"]) == os.path.realpath(home / "work")
    finally:
        await connection.close()


@pytest.mark.tonio
async def test_connects_to_servers_without_the_tools_capability_without_listing_tools(fake_servers):
    methods: list[str] = []

    async def no_tools():
        return await fake_servers.create(no_tools=True, methods=methods)

    connection = _Connected(_stdio_entry(), [no_tools]).connection
    await connection.get_client()
    assert connection.state == "connected"
    assert connection.tools == []
    assert methods == ["initialize"]
    await connection.close()


# pi #10526: listing every resource can take long (a large drive), so connecting must not wait for it.
@pytest.mark.tonio
async def test_connects_to_servers_with_resources_without_listing_them(fake_servers):
    methods: list[str] = []

    async def with_resources():
        return await fake_servers.create(resources=True, methods=methods)

    connection = _Connected(_stdio_entry(), [with_resources]).connection
    await connection.get_client()
    assert connection.state == "connected"
    assert connection.has_resources is True
    assert methods == ["initialize", "tools/list"]
    await connection.close()


def _entry(**config) -> McpServerEntry:
    return McpServerEntry(name="fake", config={"command": "unused", **config}, source="test")


@pytest.mark.tonio
async def test_connects_to_servers_that_only_speak_mcp_2026_07_28_asking_for_log_messages(fake_servers, tmp_path):
    requests = _Requests()
    log = McpServerLog(str(tmp_path / "unused-mcp.log"))
    connection = _Connected(_entry(), [lambda: fake_servers.create_stateless(requests)], log=log).connection
    assert (await connection.get_client()).protocol_version == "2026-07-28"
    assert [tool["name"] for tool in connection.tools] == ["echo"]
    assert await connection.call_tool("echo", {}) == {
        "resultType": "complete",
        "content": [{"type": "text", "text": "ok"}],
    }
    assert requests.methods() == ["initialize", "server/discover", "tools/list", "tools/call"]
    _assert_matches(
        requests.items[1]["params"],
        {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "pidrei"},
                "io.modelcontextprotocol/clientCapabilities": {"roots": {}},
                "io.modelcontextprotocol/logLevel": "info",
            }
        },
    )
    await connection.close()

    # Pinned, the server is not asked to initialize.
    requests.clear()
    pinned = _Connected(_entry(protocol="2026-07-28"), [lambda: fake_servers.create_stateless(requests)]).connection
    await pinned.get_client()
    assert requests.methods() == ["server/discover", "tools/list"]
    await pinned.close()


@pytest.mark.tonio
async def test_starts_a_stdio_server_again_with_mcp_2026_07_28_when_it_is_gone_after_rejecting_initialize(
    fake_servers,
):
    requests = _Requests()
    connected = _Connected(
        _entry(),
        [
            lambda: fake_servers.create_stateless(requests, "exit"),
            lambda: fake_servers.create_stateless(requests, "exit"),
        ],
    )
    connection = connected.connection
    assert (await connection.get_client()).protocol_version == "2026-07-28"
    assert connected.opened == 2
    assert requests.methods() == ["initialize", "server/discover", "server/discover", "tools/list"]
    await connection.close()

    # Only once, and not for servers that answer `initialize`.
    legacy = _Connected(_entry(), [fake_servers.create])
    await legacy.connection.get_client()
    assert legacy.opened == 1
    await legacy.connection.close()


@pytest.mark.tonio
async def test_starts_a_stdio_server_again_with_mcp_2026_07_28_when_it_refuses_it_after_rejecting_initialize(
    fake_servers,
):
    requests = _Requests()
    connected = _Connected(
        _entry(),
        [
            lambda: fake_servers.create_stateless(requests, "refuse"),
            lambda: fake_servers.create_stateless(requests, "refuse"),
        ],
    )
    connection = connected.connection
    assert (await connection.get_client()).protocol_version == "2026-07-28"
    assert connected.opened == 2
    assert requests.methods() == ["initialize", "server/discover", "server/discover", "tools/list"]
    await connection.close()


@pytest.mark.tonio
async def test_reports_the_first_failure_when_starting_the_server_again_does_not_help_and_not_after_a_timeout(
    fake_servers,
):
    requests = _Requests()

    async def no_tools():
        return await fake_servers.create(no_tools=True)

    refusing = _Connected(_entry(), [lambda: fake_servers.create_stateless(requests, "refuse"), no_tools])
    # The rejection proved a server of 2026-07-28, so its refusal of server/discover is the error.
    with pytest.raises(
        Exception,
        match=re.escape('MCP server "fake" failed to connect: This connection serves the handshake protocol era'),
    ):
        await refusing.connection.get_client()
    assert refusing.opened == 2

    ignored = _Requests()
    discovering = ignored.when("server/discover")
    with manual_ui_timers() as timers:
        ignoring = _Connected(_entry(timeout=0.05), [lambda: fake_servers.create_stateless(ignored, "ignore")])
        opening = tonio.spawn(ignoring.connection.get_client())
        try:
            await discovering.wait(_WAIT_S)
            assert discovering.is_set()
            # The timeout of server/discover, armed before it was sent, runs out.
            delay_ms, _cancelled, fire = timers.scheduled[-1]
            assert delay_ms == 50
            fire()
            with pytest.raises(ExceptionGroup) as raised:
                await opening
        finally:
            await ignoring.connection.close()
    (error,) = raised.value.exceptions
    assert "MCP request timed out after 50ms" in str(error)
    assert ignoring.opened == 1


@pytest.mark.tonio
async def test_follows_tool_changes_of_mcp_2026_07_28_servers_through_a_subscription(fake_servers):
    requests = _Requests()
    listening = requests.when("subscriptions/listen")
    relisted = requests.when("tools/list", 2)
    connection = _Connected(
        _entry(protocol="2026-07-28"), [lambda: fake_servers.create_stateless(requests, "stay", True)]
    ).connection
    await connection.get_client()
    await listening.wait(_WAIT_S)
    assert listening.is_set()
    listen = next(request for request in requests.items if request["method"] == "subscriptions/listen")
    _assert_matches(listen["params"], {"notifications": {"toolsListChanged": True}})

    fake_servers.servers[-1].send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {}})
    await relisted.wait(_WAIT_S)
    assert relisted.is_set()
    await connection.close()


@pytest.mark.tonio
async def test_marks_a_dropped_connection_and_reconnects_on_the_next_call(fake_servers):
    disconnected = tonio.Event()

    async def on_change(connection):
        if connection.state == "disconnected":
            disconnected.set()

    connected = _Connected(_stdio_entry(), [fake_servers.create, fake_servers.create], on_change=on_change)
    connection = connected.connection
    await connection.get_client()
    await fake_servers.servers[-1].close()
    await disconnected.wait(_WAIT_S)
    assert connection.state == "disconnected"
    assert connection.error == "Connection closed"
    assert await connection.call_tool("echo", {}) == {"content": [{"type": "text", "text": "ok"}]}
    assert connection.state == "connected"
    assert connected.opened == 2
    await connection.close()


def _http_entry(**config) -> McpServerEntry:
    return McpServerEntry(name="fake", config={"url": "http://unused.invalid", **config}, source="test")


def _failing(fake_servers, error):
    async def create():
        transport = await fake_servers.create()
        transport.send = lambda _message, *, cancel=None: SendResult.failed(error)
        return transport

    return create


@pytest.mark.tonio
async def test_retries_http_connections_that_fail_with_a_transient_error(fake_servers, short_retry_delays):
    connected = _Connected(
        _http_entry(headers={"Authorization": "x"}),
        [_failing(fake_servers, McpHttpError(503, "MCP HTTP request failed with status 503")), fake_servers.create],
    )
    await connected.connection.get_client()
    assert connected.connection.state == "connected"
    assert connected.opened == 2
    await connected.connection.close()

    failing = _Connected(
        _http_entry(headers={"Authorization": "x"}),
        [_failing(fake_servers, McpHttpError(400, "MCP HTTP request failed with status 400: bad"))],
    )
    with pytest.raises(Exception, match="status 400: bad"):
        await failing.connection.get_client()
    assert failing.connection.state == "failed"
    assert failing.opened == 1


@pytest.mark.tonio
async def test_retries_resource_reads_but_not_tool_calls_after_a_transient_http_error(fake_servers, short_retry_delays):
    failed: set[str] = set()

    async def create():
        transport = await fake_servers.create()
        send = transport.send

        # The first read and the first call fail with 502.
        def failing_once(message, *, cancel=None):
            method = message.get("method", "")
            if method in ("resources/read", "tools/call") and method not in failed:
                failed.add(method)
                return SendResult.failed(McpHttpError(502, "MCP HTTP request failed with status 502"))
            return send(message, cancel=cancel)

        transport.send = failing_once
        return transport

    connection = _Connected(_stdio_entry(), [create]).connection
    assert await connection.read_resource("docs://a") == {"contents": [{"uri": "docs://a", "text": "ok"}]}
    with pytest.raises(McpHttpError, match="status 502"):
        await connection.call_tool("echo", {})
    await connection.close()


class _Response:
    """pi's `new Response(null, { status: 401 })`."""

    status = 401

    @property
    def headers(self) -> dict[str, str]:
        return {}


@pytest.mark.tonio
async def test_asks_oauth_servers_that_keep_rejecting_requests_for_a_new_sign_in(fake_servers):
    connection = _Connected(_http_entry(), [_failing(fake_servers, McpAuthRequiredError(_Response()))]).connection
    with pytest.raises(Exception, match=re.escape('MCP server "fake" requires sign-in. Run /mcp to sign in.')):
        await connection.get_client()
    assert connection.state == "needs-auth"
    await connection.close()


@pytest.mark.tonio
async def test_sends_the_provider_token_and_asks_for_the_provider_login_when_the_server_rejects_it(monkeypatch):
    async with loopback_servers(monkeypatch) as http_servers:
        authorizations: list[str | None] = []

        async def handle(request, _origin):
            value = request.headers.get("authorization")
            authorizations.append(None if value is None else bytes(value).decode("latin-1"))
            await request.read()
            await request.respond(401)

        origin = await http_servers.listen(handle)

        async def provider_token(provider: str) -> str | None:
            return "tok" if provider == "radius" else None

        connection = McpServerConnection(
            entry=McpServerEntry(
                name="radius", config={"url": f"{origin}/mcp", "auth": {"provider": "radius"}}, source="test"
            ),
            cwd=os.getcwd(),
            create_transport=create_default_transport,
            credentials=McpOAuthCredentialStore(InMemoryAuthStorageBackend()),
            provider_token=provider_token,
            on_tools=lambda _connection: None,
        )
        try:
            assert connection.oauth_url is None
            with pytest.raises(
                Exception, match=re.escape('MCP server "radius" requires sign-in. Run /login radius to sign in.')
            ):
                await connection.get_client()
            assert connection.state == "needs-auth"
            assert authorizations == ["Bearer tok"]
        finally:
            await connection.close()


class _RecordingLog(McpServerLog):
    """Sets `written` once `count` messages were appended."""

    def __init__(self, path: str, count: int) -> None:
        super().__init__(path)
        self._count = count
        self.written = tonio.Event()

    async def write(self, server, params):
        await super().write(server, params)
        self._count -= 1
        if self._count == 0:
            self.written.set()


@pytest.mark.tonio
async def test_appends_server_log_messages_to_the_log_file(fake_servers, tmp_path):
    path = tmp_path / "mcp.log"
    log = _RecordingLog(str(path), 2)
    connection = _Connected(_stdio_entry(), [fake_servers.create], log=log).connection
    await connection.get_client()
    server = fake_servers.servers[-1]
    server.send(
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"level": "warning", "logger": "db", "data": "slow\nquery"},
        }
    )
    server.send(
        {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "error", "data": {"code": 7}}}
    )
    await log.written.wait(_WAIT_S)
    lines = re.sub(r"^\S+ ", "", path.read_text(), flags=re.MULTILINE)
    assert lines == '[fake] warning db: slow\n    query\n[fake] error {"code":7}\n'
    await connection.close()


# #10249
@pytest.mark.tonio
async def test_closes_a_connection_that_is_still_initializing_before_close_returns(fake_servers):
    # The server receives initialize but never answers it.
    initializing = tonio.Event()
    # Close listeners run on the transport's delivery coroutine, after its close.
    transport_closed = tonio.Event()

    async def silent():
        client, server = create_in_memory_transport_pair()

        async def on_message(_message):
            initializing.set()

        async def on_close():
            transport_closed.set()

        server.on_message(on_message)
        client.on_close(on_close)
        await server.start()
        return client

    # A short request timeout bounds the test if the close did not end the connect.
    entry = McpServerEntry(name="fake", config={"command": "unused", "timeout": 2}, source="test")
    connection = _Connected(entry, [silent]).connection
    opening = tonio.spawn(connection.get_client())
    await initializing.wait(_WAIT_S)
    assert initializing.is_set()
    await connection.close()
    await transport_closed.wait(_WAIT_S)
    assert transport_closed.is_set()
    with pytest.raises(ExceptionGroup) as raised:
        await opening
    (error,) = raised.value.exceptions
    assert str(error) == 'MCP server "fake" failed to connect: MCP connection closed'
    assert connection.state == "closed"


# #10249
@pytest.mark.tonio
async def test_stops_waiting_to_retry_a_connection_when_closed(fake_servers, monkeypatch):
    # A retry delay the close must cut short for the test to end in time.
    monkeypatch.setattr(runtime, "_CONNECT_RETRY_DELAYS_MS", (30_000, 30_000))
    connection = _Connected(
        _http_entry(headers={"Authorization": "x"}),
        [_failing(fake_servers, McpHttpError(503, "MCP HTTP request failed with status 503"))],
    ).connection
    # pi sleeps 10 ms for the first attempt to fail; here the attempt reports it.
    failed = tonio.Event()
    connect_once = connection._connect_once

    async def failing_connect_once(*args):
        try:
            return await connect_once(*args)
        except Exception:
            failed.set()
            raise

    connection._connect_once = failing_connect_once
    closed = tonio.Event()

    async def close() -> None:
        await connection.close()
        closed.set()

    opening = tonio.spawn(connection.get_client())
    await failed.wait(_WAIT_S)
    assert failed.is_set()
    async with tonio.scope(cancel_on_exc=True) as scope:
        scope.spawn(close())
        await closed.wait(_WAIT_S)
        assert closed.is_set()
    with pytest.raises(ExceptionGroup) as raised:
        await opening
    (error,) = raised.value.exceptions
    assert "status 503" in str(error)


@pytest.mark.tonio
async def test_resolves_the_oauth_client_secret_lazily(fake_servers):
    connection = _Connected(_http_entry(oauth={"clientSecret": "!exit 1"}), [fake_servers.create]).connection
    assert await connection.call_tool("echo", {}) == {"content": [{"type": "text", "text": "ok"}]}
    with pytest.raises(Exception, match="oauth.clientSecret"):
        await connection.oauth_settings()
    await connection.close()


# MCP servers section


def _listed(name: str, description: str | None = None, exposure: str | None = None) -> McpServerListing:
    config: dict = {"command": "x"}
    if description:
        config["description"] = description
    if exposure:
        config["exposure"] = exposure
    return McpServerListing(entry=McpServerEntry(name=name, config=config, source="test"))


def test_lists_servers_with_how_their_tools_are_reached_and_the_first_line_of_their_description():
    section = render_servers_section(
        [
            _listed("docs", "Docs search.\nMore."),
            _listed("later", None, "deferred"),
            _listed("direct", "Declared.", "direct"),
            McpServerListing(
                entry=_listed("plain").entry, connection=SimpleNamespace(instructions="From instructions.")
            ),
        ]
    )
    assert section.split("\n")[1:] == [
        "- mcp__docs (codemode): Docs search.",
        "- mcp__later (tool_search)",
        "- mcp__plain (codemode): From instructions.",
    ]
    assert render_servers_section([_listed("direct", "Declared.", "direct")]) is None


def test_shortens_descriptions_to_fit_the_size_limit():
    section = render_servers_section([_listed(f"server{index}", "x" * 400) for index in range(40)]) or ""
    assert len(section) <= MAX_SERVERS_SECTION_CHARS
    assert len(section.split("\n")) == 41
    assert "- mcp__server39 (codemode): x" in section


def test_leaves_out_the_last_servers_when_their_names_alone_do_not_fit():
    section = (
        render_servers_section([_listed(f"server-with-a-long-name-{index}", "desc") for index in range(200)]) or ""
    )
    assert len(section) <= MAX_SERVERS_SECTION_CHARS
    lines = section.split("\n")
    assert re.fullmatch(r"- … \d+ more servers; find their tools with api\(\)", lines[-1])
    omitted = int(re.search(r"(\d+) more", lines[-1]).group(1))
    assert len(lines) - 2 + omitted == 200


def test_reaches_a_server_named_in_any_case_and_punctuation():
    # pidrei-only: pi covers this through the MCP readiness case's `tools.MCP__Slow__Search`, which the type check
    # rejects here; a script reaches the spelling through `call_tool`, which already reaches every server.
    assert _reaches_server(["MCP__Docs__search"], "docs")
    assert not _reaches_server(["mcp__other__search"], "docs")
