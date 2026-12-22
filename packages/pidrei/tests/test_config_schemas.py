"""Mirror of pi coding-agent test/config-schemas.test.ts.

pi checks documents with TypeBox's compiled validator; here the rendered
schemas run through `jsonschema`. The schemas live at PiDrei's own URLs and
describe PiDrei's settings (see `pidrei/core/settings_schema.py`), so the
theme title and the schema URLs follow the app-name rename.

pi's compile-time key-parity guard of the `mcp.json` schema against its
runtime config types is TypeScript-only: not mirrored. Neither is its check
that the models schema carries no TypeBox-internal keywords.
"""

import importlib.util
import json
from pathlib import Path

import jsonschema
import pytest

from pidrei.core.keybindings import KeybindingsManager
from pidrei.core.mcp_servers import validate_mcp_server_config
from pidrei.core.model_config import ModelConfig
from pidrei.core.settings_manager import SettingsManager
from pidrei.core.settings_schema import SETTINGS_SCHEMA
from pidrei.extensions.mcp.config import (
    OVERRIDE_KEYS,
    McpServerConfigPatch,
    load_mcp_config,
    update_mcp_server_config,
)
from pidrei.modes.interactive.theme import validate_theme_json


SCHEMA_BASE_URL = "https://raw.githubusercontent.com/gi0baro/pidrei/master/packages/pidrei/pidrei/schemas"
PACKAGE_DIRECTORY = Path(__file__).parents[1] / "pidrei"


def _load_generate_schemas():
    """Import the generator script (not an installed module)."""
    path = Path(__file__).parents[1] / "scripts" / "generate_schemas.py"
    spec = importlib.util.spec_from_file_location("pidrei_scripts_generate_schemas", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render_config_schemas = _load_generate_schemas().render_config_schemas


def _schema_url(name: str) -> str:
    return f"{SCHEMA_BASE_URL}/{name}.schema.json"


def _rendered(relative_path: str) -> dict:
    return json.loads(render_config_schemas()[relative_path])


def _validator(schema: dict) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(schema)


def test_matches_the_five_committed_artifacts():
    rendered = render_config_schemas()
    assert list(rendered) == [
        "schemas/models.schema.json",
        "schemas/settings.schema.json",
        "schemas/keybindings.schema.json",
        "schemas/theme.schema.json",
        "schemas/mcp.schema.json",
    ]
    for relative_path, expected in rendered.items():
        committed = (PACKAGE_DIRECTORY / relative_path).read_text(encoding="utf-8")
        assert committed == expected, f"{relative_path} is stale; run make config-schemas"


def test_preserves_editor_guidance_in_the_generated_theme_schema():
    schema = _rendered("schemas/theme.schema.json")
    assert schema["title"] == "PiDrei Coding Agent Theme"
    assert schema["description"] == "Theme schema for PiDrei coding agent"
    colors = schema["properties"]["colors"]
    assert "use compatible fallbacks" in colors["description"]
    assert "falls back to muted" in colors["properties"]["scrollbarTrack"]["description"]
    accent = colors["properties"]["accent"]
    assert accent["description"] == "Primary accent color (logo, selected items, cursor)"
    assert "defaults derived from userMessageBg" in schema["properties"]["export"]["description"]
    color_value = schema["$defs"]["ColorValue"] if "$ref" in accent else accent
    assert len(color_value["anyOf"]) == 2
    assert "Hex color" in color_value["anyOf"][0]["description"]


def test_preserves_moved_model_and_settings_guidance():
    models = _rendered("schemas/models.schema.json")
    cost = models["$defs"]["ModelCost"]["properties"]
    assert "USD per million tokens" in cost["input"]["description"]
    assert "highest matching input threshold" in cost["tiers"]["description"]
    input_limits = models["$defs"]["ModelInputLimits"]["properties"]
    assert "serialized provider request size" in input_limits["maxRequestBytes"]["description"]

    settings = _rendered("schemas/settings.schema.json")["properties"]
    assert "hide all startup output" in settings["quietStartup"]["description"]
    assert "+name and -name" in settings["defaultTools"]["description"]
    assert "1 to 100" in settings["fullscreenWheelScrollLines"]["description"]


@pytest.mark.parametrize(
    ("artifact", "valid", "invalid"),
    [
        pytest.param(
            "schemas/models.schema.json",
            {
                "providers": {
                    "local": {
                        "compat": {
                            "zaiToolStream": True,
                            "thinkingTokenBudgetField": "thinking_budget",
                            "chatTemplateKwargs": {"budget": {"$var": "thinking.budget"}},
                            "supportsMidConvoSystemMessages": True,
                        },
                        "models": [
                            {
                                "id": "model",
                                "inputLimits": {"maxRequestBytes": 1024, "images": {"maxPerRequest": 2}},
                                "promptCache": {"short": 300},
                            }
                        ],
                    }
                }
            },
            {"providers": {"local": {"models": [{"id": ""}]}}},
            id="models.json",
        ),
        pytest.param(
            "schemas/settings.schema.json",
            {
                "theme": "dark",
                "cacheWarming": "idle",
                "extensionSetting": {"enabled": True},
                "queueMode": "all",
                "websockets": True,
                "skills": {"enableSkillCommands": True, "customDirectories": ["./skills"]},
                "retry": {"maxDelayMs": 1000},
            },
            {"cacheWarming": "always"},
            id="settings.json",
        ),
        pytest.param(
            "schemas/keybindings.schema.json",
            {"app.session.new": "ctrl+n", "extension.action": ["alt+x"]},
            {"app.session.new": 42},
            id="keybindings.json",
        ),
        pytest.param(
            "schemas/mcp.schema.json",
            {
                "$schema": _schema_url("mcp"),
                "mcpServers": {
                    "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]},
                    "docs": {
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"},
                        "oauth": {"clientId": "my-client", "callbackPort": 8765},
                        "exposure": "deferred",
                        "toolExposure": {"search": "direct", "delete_*": "hidden"},
                    },
                    "internal-tools": {"enabled": False},
                },
                "autoEnableCodemode": False,
            },
            {"mcpServers": {"server": {"command": 42}}},
            id="mcp.json",
        ),
    ],
)
def test_validates_representative_documents(artifact, valid, invalid):
    validator = _validator(_rendered(artifact))
    assert validator.is_valid(valid)
    assert not validator.is_valid(invalid)


def test_names_exactly_the_fields_the_loader_lets_project_override_entries_set():
    schema = _rendered("schemas/mcp.schema.json")
    entries = schema["properties"]["mcpServers"]["patternProperties"]["^[A-Za-z0-9_-]+$"]["anyOf"]
    override = next((entry for entry in entries if "required" not in entry), {})
    assert sorted(override.get("properties", {})) == sorted(OVERRIDE_KEYS)


@pytest.mark.tonio
async def test_accepts_schema_in_mcp_json_and_keeps_it_when_mcp_saves_a_change(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({"$schema": _schema_url("mcp"), "mcpServers": {"docs": {"command": "server"}}}), encoding="utf-8"
    )

    loaded = await load_mcp_config(agent_dir=str(tmp_path), cwd=str(tmp_path), project_trusted=False)
    assert loaded.errors == []
    assert [server.name for server in loaded.servers] == ["docs"]

    await update_mcp_server_config(str(path), "docs", McpServerConfigPatch(enabled=False))
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "$schema": _schema_url("mcp"),
        "mcpServers": {"docs": {"command": "server", "enabled": False}},
    }


def test_agrees_with_the_mcp_json_runtime_validator():
    validator = _validator(_rendered("schemas/mcp.schema.json"))

    def check_entry(entry) -> bool:
        return validator.is_valid({"mcpServers": {"server": entry}})

    # Entries the runtime accepts must validate.
    for entry in (
        {"command": "npx", "args": ["-y", "server"], "env": {"KEY": "${KEY}"}, "cwd": "./tools", "timeout": 30},
        {"type": "stdio", "command": "server", "description": "Local tools", "enabled": False},
        {"command": "server", "exposure": "codemode-deferred"},
        {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer x"}},
        {"type": "streamable-http", "url": "https://example.com/mcp", "auth": {"provider": "anthropic"}},
        {
            "url": "https://example.com/mcp",
            "oauth": {
                "clientId": "client",
                "clientSecret": "${SECRET}",
                "callbackUrl": "http://127.0.0.1:8080/cb",
                "callbackPort": 8080,
                "scope": "read write",
                "clientName": "pi",
                "clientRegistration": "dcr",
                "authServerMetadataUrl": "https://example.okta.com/.well-known/openid-configuration",
            },
        },
        {"url": "https://example.com/mcp", "exposure": "hidden", "toolExposure": {"get_*": "direct"}},
    ):
        assert not isinstance(validate_mcp_server_config("server", entry), str), json.dumps(entry)
        assert check_entry(entry), json.dumps(entry)

    # Entries both the runtime and the schema reject.
    for entry in (
        {"command": "server", "exposure": "codemod"},
        {"command": "server", "timeout": 0},
        {"command": "server", "toolExposure": {"tool": "everywhere"}},
        {"command": "server", "args": "-y server"},
        {"command": "server", "env": {"A\nB": 42}},
        {"type": "sse", "url": "https://example.com/sse"},
        {"url": "ftp://example.com/mcp"},
        {"url": "https://"},
        {"url": "https://example.com/mcp", "auth": {"provider": ""}},
        {"url": "https://example.com/mcp", "oauth": {"callbackPort": 0}},
        {"url": "https://example.com/mcp", "oauth": {"callbackUrl": "http://example.com/cb"}},
        {"url": "https://example.com/mcp", "oauth": {"callbackUrl": "http://localhost/cb?x=1"}},
        {"url": "https://example.com/mcp", "oauth": {"clientName": ""}},
        {"url": "https://example.com/mcp", "oauth": {"clientName": "  "}},
        {"url": "https://example.com/mcp", "oauth": {"clientRegistration": "manual"}},
        {"url": "https://example.com/mcp", "oauth": {"authServerMetadataUrl": "http://example.com/metadata"}},
    ):
        assert isinstance(validate_mcp_server_config("server", entry), str), json.dumps(entry)
        assert not check_entry(entry), json.dumps(entry)

    # The runtime keeps unknown fields; the schema flags them so editors catch mistyped keys.
    typo = {"command": "server", "exposur": "direct"}
    assert not isinstance(validate_mcp_server_config("server", typo), str)
    assert not check_entry(typo)

    # Same at the top level, where a mistyped key silently loads zero servers.
    assert validator.is_valid({})
    assert not validator.is_valid({"mcpSevers": {"server": {"command": "server"}}})
    assert not validator.is_valid({"autoEnableCodeMode": True})

    # Server names outside the runtime's allowed characters are rejected.
    assert not validator.is_valid({"mcpServers": {"bad name": {"command": "server"}}})

    # Documented intentional strictness (see mcp_config_schema.py): the runtime accepts these.
    uppercase_scheme = {"url": "HTTPS://example.com/mcp"}
    assert not isinstance(validate_mcp_server_config("server", uppercase_scheme), str)
    assert not check_entry(uppercase_scheme)
    both_transports = {"url": "https://example.com/mcp", "command": "server"}
    assert not isinstance(validate_mcp_server_config("server", both_transports), str)
    assert not check_entry(both_transports)

    # Documented cross-field looseness: the runtime rejects auth over plain http off loopback.
    auth_over_http = {"url": "http://example.com/mcp", "auth": {"provider": "corp"}}
    assert isinstance(validate_mcp_server_config("server", auth_over_http), str)
    assert check_entry(auth_over_http)


def test_rejects_non_positive_model_token_limits():
    validator = _validator(_rendered("schemas/models.schema.json"))
    for field in ("contextWindow", "maxTokens"):
        for value in (0, -1):
            assert not validator.is_valid({"providers": {"local": {"models": [{"id": "model", field: value}]}}}), (
                f"models[].{field}={value}"
            )
            assert not validator.is_valid({"providers": {"local": {"modelOverrides": {"model": {field: value}}}}}), (
                f"modelOverrides.{field}={value}"
            )
    assert validator.is_valid(
        {
            "providers": {
                "local": {
                    "models": [{"id": "model", "contextWindow": 1, "maxTokens": 1}],
                    "modelOverrides": {"model": {"contextWindow": 1, "maxTokens": 1}},
                }
            }
        }
    )


@pytest.mark.tonio
async def test_reports_models_errors_against_the_schema_of_the_entrys_type_next_to_other_errors(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "local": {
                        "models": [
                            {"type": "classifier", "id": "jev", "api": "typesafe-system-one"},
                            {"type": "video", "id": "clip"},
                            {"type": None, "id": "nothing"},
                        ],
                        "classifierModelOverrides": {"jev-latest": {"contextWindow": 0}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    error = (await ModelConfig.load(str(path))).get_error() or ""
    assert "  - providers.local.models.0.contextWindow: " in error
    assert '  - providers.local.models.1.type: must be "chat", "image" or "classifier"' in error
    assert '  - providers.local.models.2.type: must be "chat", "image" or "classifier"' in error
    assert "  - providers.local.classifierModelOverrides.jev-latest.contextWindow: " in error
    # Errors of the other types' schemas would only confuse (pi: no "anyOf", no "constant").
    assert "any of the given schemas" not in error
    assert "was expected" not in error


def test_validates_keybinding_syntax():
    validator = _validator(_rendered("schemas/keybindings.schema.json"))
    for binding in ("a", "9", "pageUp", "+", "ctrl+shift+x", "alt+ctrl+?", "ctrl+shift+alt+super+f12"):
        assert validator.is_valid({"extension.action": binding}), binding
    for binding in ("", "Ctrl+x", "control+x", "ctrl+not-a-key", "ctrl+ctrl+x", "ctrl+shift+alt+super+ctrl+x"):
        assert not validator.is_valid({"extension.action": binding}), binding


def test_rejects_settings_values_that_runtime_accessors_reject():
    validator = _validator(SETTINGS_SCHEMA)
    max_safe_integer = 2**53 - 1
    for invalid in (
        {"compaction": {"reserveTokens": -1}},
        {"compaction": {"keepRecentTokens": 1.5}},
        {"compaction": {"modelOverrides": {"provider/model": {"reserveTokens": max_safe_integer + 1}}}},
        {"httpIdleTimeoutMs": -1},
        {"websocketConnectTimeoutMs": -1},
        {"httpIdleTimeoutMs": "bogus"},
        {"websocketConnectTimeoutMs": "30000"},
        {"codemode": {"inlineBudget": -1}},
    ):
        assert not validator.is_valid(invalid), invalid
    assert validator.is_valid(
        {
            "compaction": {
                "reserveTokens": 0,
                "keepRecentTokens": max_safe_integer,
                "modelOverrides": {"provider/model": {"reserveTokens": 0}},
            },
            "httpIdleTimeoutMs": 0,
            "websocketConnectTimeoutMs": "disabled",
            "codemode": {"inlineBudget": 0},
        }
    )


def test_describes_legacy_settings_migrations_accurately():
    schema = _rendered("schemas/settings.schema.json")
    assert "provider.maxRetryDelayMs" in schema["properties"]["retry"]["properties"]["maxDelayMs"]["description"]
    assert schema["properties"]["queueMode"]["description"] == "Legacy setting migrated to steeringMode."


@pytest.mark.tonio
async def test_accepts_custom_compatibility_settings_and_rejects_malformed_known_fields(tmp_path):
    path = tmp_path / "models.json"
    compat = {"customOption": "value", "supportsStore": True, "supportsAdditionalTools": True}
    path.write_text(json.dumps({"providers": {"demo": {"api": "custom-api", "compat": compat}}}), encoding="utf-8")

    config = await ModelConfig.load(str(path))
    assert config.get_error() is None
    assert config.get_provider("demo")["compat"] == compat

    path.write_text(
        json.dumps({"providers": {"demo": {"compat": {"supportsLongCacheRetention": "yes"}}}}), encoding="utf-8"
    )
    assert "Invalid models.json schema" in (await ModelConfig.load(str(path))).get_error()


@pytest.mark.tonio
async def test_validates_schema_in_models_json_at_runtime(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "$schema": _schema_url("models"),
                "providers": {"demo": {"baseUrl": "http://localhost:8080/v1", "models": [{"id": "demo"}]}},
            }
        ),
        encoding="utf-8",
    )

    config = await ModelConfig.load(str(path))
    assert config.get_error() is None
    assert config.get_provider("demo")["models"][0]["id"] == "demo"

    path.write_text(
        json.dumps({"$schema": _schema_url("models"), "providers": {"demo": {"models": [{"id": ""}]}}}),
        encoding="utf-8",
    )
    assert "Invalid models.json schema" in (await ModelConfig.load(str(path))).get_error()

    path.write_text(json.dumps({"$schema": 42, "providers": {}}), encoding="utf-8")
    assert "$schema" in (await ModelConfig.load(str(path))).get_error()


@pytest.mark.tonio
async def test_accepts_schema_in_settings_json_and_preserves_unknown_settings(tmp_path):
    (tmp_path / "settings.json").write_text(
        json.dumps({"$schema": _schema_url("settings"), "theme": "light", "extensionSetting": {"enabled": True}}),
        encoding="utf-8",
    )

    manager = await SettingsManager(str(tmp_path), str(tmp_path))
    assert manager.get_theme() == "light"
    global_settings = manager.get_global_settings()
    assert global_settings["$schema"] == _schema_url("settings")
    assert global_settings["extensionSetting"] == {"enabled": True}


@pytest.mark.tonio
async def test_accepts_schema_in_keybindings_json_without_treating_it_as_an_action(tmp_path):
    (tmp_path / "keybindings.json").write_text(
        json.dumps(
            {
                "$schema": _schema_url("keybindings"),
                "app.session.new": "ctrl+n",
                "extension.invalid": "ctrl+not-a-key",
                # pidrei-only: Python's `$` matches before a final newline; ECMAScript's does not.
                "app.session.rename": "ctrl+r\n",
                "app.session.delete": ["ctrl+d", "ctrl+x\n"],
            }
        ),
        encoding="utf-8",
    )

    manager = await KeybindingsManager(str(tmp_path))
    assert manager.get_user_bindings() == {"app.session.new": "ctrl+n"}
    assert manager.get_effective_config()["app.session.new"] == "ctrl+n"


def test_accepts_schema_in_themes_and_rejects_malformed_themes():
    built_in = json.loads(
        (PACKAGE_DIRECTORY / "modes" / "interactive" / "theme" / "dark.json").read_text(encoding="utf-8")
    )
    assert validate_theme_json("custom", {**built_in, "$schema": _schema_url("theme"), "name": "custom"})["name"] == (
        "custom"
    )
    with pytest.raises(ValueError, match="theme names cannot contain"):
        validate_theme_json("invalid", {**built_in, "name": "invalid/name"})
    with pytest.raises(ValueError, match="Missing required color tokens"):
        validate_theme_json("invalid", {**built_in, "colors": {}})
    for invalid in (
        {**built_in, "unexpected": True},
        {**built_in, "colors": {**built_in["colors"], "scrollbarThmb": ""}},
        {**built_in, "export": {"unexpected": ""}},
    ):
        with pytest.raises(ValueError, match="(?i)additional properties"):
            validate_theme_json("invalid", invalid)
