"""Mirror of pi coding-agent src/core/package-manager.ts.

Resolves local resources (settings-configured entries with include/exclude
patterns, and auto-discovery from the user/project resource directories) and
`packages` sources.

**Package sources are git and local only** (decided 2026-07-26). pi also
supports `npm:`, and roughly a third of its package-manager is the npm/pnpm/bun
side of that: install roots, version ranges, `npm view` update checks, legacy
global-install migration. A pidrei extension is a directory of `.py` modules,
which is exactly what a git checkout hands you, so `npm:` has no analogue worth
inventing — a PyPI story would buy a package-manager dependency and its own
update path for a distribution channel we have not committed to yet (Phase 7).
`npm:` sources are refused by name rather than silently ignored.

Two further consequences of that decision, both deliberate:

- pi runs `npm install --omit=dev` in a freshly cloned git package. The Python
  equivalent would be installing a cloned package's dependencies into the host
  interpreter, which is not something a config file should be able to do
  silently; a git package is expected to be self-contained or to declare its
  needs in its README.
- pi's manifest is `package.json`'s `pi` key; here it is `pyproject.toml`'s
  `[tool.pidrei]` table, the same file the extension loader reads.
"""

import glob
import hashlib
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import tonio.colored as tonio
from tonio.colored import fs

from pidrei_ai.utils.tasks import gather

from ..config import CONFIG_DIR_NAME
from ..utils.git import parse_git_url
from ..utils.paths import get_path_comparison_key, is_local_path, normalize_path, paths_equal, resolve_path
from .exec import exec_command
from .extensions.loader import is_extension_file, resolve_extension_entries_blocking
from .pidrei_manifest import read_pidrei_manifest_blocking
from .settings_manager import SettingsManager
from .skills import IgnoreMatcher, add_ignore_rules_blocking
from .source_info import BUILTIN_PATH_PREFIX, PathMetadata, get_resource_path_key_blocking


RESOURCE_TYPES = ("extensions", "skills", "prompts", "themes")
# Git packages updated at once.
GIT_UPDATE_CONCURRENCY = 4
# Bound on each captured git read (`_run_command`'s `timeout_ms`).
NETWORK_TIMEOUT_MS = 10_000
# A ref that is (an abbreviation of) a commit hash, not a branch or tag name.
_COMMIT_HASH_REF = re.compile(r"[0-9a-f]{7,64}", re.IGNORECASE)

_FILE_PATTERNS: dict[str, re.Pattern] = {
    # pi matches `.ts`/`.js`; a pidrei extension is a Python module.
    "extensions": re.compile(r"\.py$"),
    "skills": re.compile(r"\.md$"),
    "prompts": re.compile(r"\.md$"),
    "themes": re.compile(r"\.json$"),
}


@dataclass(slots=True)
class ResolvedResource:
    path: str
    enabled: bool
    metadata: PathMetadata


@dataclass(slots=True)
class ResolvedPaths:
    extensions: list[ResolvedResource] = field(default_factory=list)
    skills: list[ResolvedResource] = field(default_factory=list)
    prompts: list[ResolvedResource] = field(default_factory=list)
    themes: list[ResolvedResource] = field(default_factory=list)
    #: Configured packages that were skipped because installing them failed.
    install_failures: list[PackageInstallFailure] = field(default_factory=list)


@dataclass(slots=True)
class PackageInstallFailure:
    """A configured package that could not be installed while resolving resources."""

    source: str
    scope: str
    message: str


@dataclass(slots=True)
class ProgressEvent:
    """pi's ProgressEvent: `type` is start|progress|complete|error|result,
    `action` is install|pull|remove|update.

    `start` is followed by exactly one `complete` or `error` for the same
    source. `result` reports an outcome outside that pairing, e.g. one changed
    package after update(): `git:github.com/user/repo abc1234 -> def5678`.
    `progress` is an intermediate warning; its one sender here is the failed
    `git clean` of an update (pi's other sender is npm's stale-metadata
    warning).
    """

    type: str
    action: str
    source: str
    message: str | None = None


@dataclass(slots=True)
class ConfiguredPackage:
    source: str
    scope: str  # "user" | "project"
    installed_path: str | None = None


@dataclass(slots=True)
class PackageUpdate:
    source: str
    display_name: str
    scope: str  # "user" | "project"
    #: pi carries "npm" | "git"; only git sources exist here.
    type: str = "git"


@dataclass(slots=True)
class LocalSource:
    path: str
    type: str = "local"


@dataclass(slots=True)
class GitSource:
    repo: str
    host: str
    path: str
    ref: str | None = None
    type: str = "git"

    @property
    def pinned(self) -> bool:
        """True if a ref was specified. `pidrei update` reconciles the checkout
        to the ref but does not move the ref."""
        return self.ref is not None


class UnsupportedSourceError(Exception):
    """Raised for a source pidrei deliberately does not support (`npm:`)."""


def is_offline_mode_enabled() -> bool:
    """Whether PIDREI_OFFLINE is set; package installs and updates then skip all network access."""
    value = os.environ.get("PIDREI_OFFLINE")
    if not value:
        return False
    return value == "1" or value.lower() in ("true", "yes")


def _get_non_interactive_git_env() -> dict[str, str]:
    """Variables for a git command that cannot answer a prompt. ssh opens the
    terminal directly and would draw its passphrase prompt over the TUI (#8417)."""
    return {
        "GIT_TERMINAL_PROMPT": "0",
        # A user-defined GIT_SSH_COMMAND is kept: it may be needed to reach the host at all.
        "GIT_SSH_COMMAND": os.environ.get("GIT_SSH_COMMAND", "ssh -o BatchMode=yes"),
    }


def _format_git_head(head: str | None) -> str:
    """A commit in an update result: cut to 7 characters, `(none)` when the
    package was not installed before."""
    return "(none)" if head is None else head[:7]


async def get_extension_temp_folder(agent_dir: str) -> str:
    temp_folder = os.path.join(agent_dir, "tmp", "extensions")

    def ensure_blocking() -> None:
        os.makedirs(temp_folder, mode=0o700, exist_ok=True)
        os.chmod(temp_folder, 0o700)

    await tonio.spawn_blocking(ensure_blocking)
    return temp_folder


def _get_home_dir() -> str:
    return os.environ.get("HOME") or os.path.expanduser("~")


def _resource_precedence_rank(metadata: PathMetadata) -> int:
    # Built-in extensions load after file and package extensions, whichever scope enables them.
    if metadata.source == "builtin":
        return 5
    if metadata.origin == "package":
        return 4
    scope_base = 0 if metadata.scope == "project" else 2
    return scope_base + (0 if metadata.source == "local" else 1)


def _is_pattern(value: str) -> bool:
    return value.startswith(("!", "+", "-")) or "*" in value or "?" in value


def _split_patterns(entries: list[str]) -> tuple[list[str], list[str]]:
    plain: list[str] = []
    patterns: list[str] = []
    for entry in entries:
        if _is_pattern(entry):
            patterns.append(entry)
        else:
            plain.append(entry)
    return plain, patterns


def _minimatch(value: str, pattern: str) -> bool:
    """minimatch subset used by resource patterns (`*`/`?` don't cross `/`)."""
    regex = ""
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "*":
            if pattern[index : index + 2] == "**":
                regex += ".*"
                index += 2
                continue
            regex += "[^/]*"
        elif char == "?":
            regex += "[^/]"
        elif char == "[":
            end = pattern.find("]", index + 1)
            if end == -1:
                regex += re.escape(char)
            else:
                regex += pattern[index : end + 1]
                index = end + 1
                continue
        else:
            regex += re.escape(char)
        index += 1
    return re.fullmatch(regex, value) is not None


def _matches_any_pattern(file_path: str, patterns: list[str], base_dir: str) -> bool:
    rel = os.path.relpath(file_path, base_dir)
    name = os.path.basename(file_path)
    is_skill_file = name == "SKILL.md"
    parent_dir = os.path.dirname(file_path) if is_skill_file else None
    parent_rel = os.path.relpath(parent_dir, base_dir) if is_skill_file else None
    parent_name = os.path.basename(parent_dir) if is_skill_file else None

    for pattern in patterns:
        normalized_pattern = normalize_path(pattern)
        if (
            _minimatch(rel, normalized_pattern)
            or _minimatch(name, normalized_pattern)
            or _minimatch(file_path, normalized_pattern)
        ):
            return True
        if not is_skill_file:
            continue
        if (
            _minimatch(parent_rel, normalized_pattern)
            or _minimatch(parent_name, normalized_pattern)
            or _minimatch(parent_dir, normalized_pattern)
        ):
            return True
    return False


def _normalize_exact_pattern(pattern: str) -> str:
    return normalize_path(pattern.removeprefix("./"))


def _matches_any_exact_pattern(file_path: str, patterns: list[str], base_dir: str) -> bool:
    if not patterns:
        return False
    rel = os.path.relpath(file_path, base_dir)
    name = os.path.basename(file_path)
    is_skill_file = name == "SKILL.md"
    parent_dir = os.path.dirname(file_path) if is_skill_file else None
    parent_rel = os.path.relpath(parent_dir, base_dir) if is_skill_file else None

    for pattern in patterns:
        normalized = _normalize_exact_pattern(pattern)
        if normalized in (rel, file_path):
            return True
        if not is_skill_file:
            continue
        if normalized in (parent_rel, parent_dir):
            return True
    return False


def _is_override_pattern(value: str) -> bool:
    return value.startswith(("!", "+", "-"))


def _has_glob_pattern(value: str) -> bool:
    return "*" in value or "?" in value


def _expand_package_glob_blocking(pattern: str, root: str) -> list[str]:
    """Glob entries discover visible paths; exact entries can target dot paths or symlinked trees."""
    matches = []
    for match in glob.glob(pattern, root_dir=root, recursive=True):
        path = os.path.abspath(os.path.join(root, match))
        relative = os.path.relpath(path, root)
        if any(segment != ".." and segment.startswith(".") for segment in relative.split(os.sep)):
            continue
        matches.append(path)
    return sorted(matches)


def _get_override_patterns(entries: list[str]) -> list[str]:
    return [pattern for pattern in entries if _is_override_pattern(pattern)]


def apply_autoload_disabled_patterns(all_paths: list[str], patterns: list[str], base_dir: str) -> dict[str, bool]:
    """Patterns for an `autoload: false` package: only what a pattern names is
    decided at all, so the package contributes nothing by default."""
    result: dict[str, bool] = {}
    for pattern in patterns:
        target = pattern[1:] if pattern.startswith(("+", "-", "!")) else pattern
        enabled = not pattern.startswith(("-", "!"))
        exact = pattern.startswith(("+", "-"))
        for file_path in all_paths:
            matched = (
                _matches_any_exact_pattern(file_path, [target], base_dir)
                if exact
                else _matches_any_pattern(file_path, [target], base_dir)
            )
            if matched:
                result[file_path] = enabled
    return result


def is_enabled_by_overrides(file_path: str, patterns: list[str], base_dir: str) -> bool:
    overrides = _get_override_patterns(patterns)
    excludes = [pattern[1:] for pattern in overrides if pattern.startswith("!")]
    force_includes = [pattern[1:] for pattern in overrides if pattern.startswith("+")]
    force_excludes = [pattern[1:] for pattern in overrides if pattern.startswith("-")]

    enabled = True
    if excludes and _matches_any_pattern(file_path, excludes, base_dir):
        enabled = False
    if force_includes and _matches_any_exact_pattern(file_path, force_includes, base_dir):
        enabled = True
    if force_excludes and _matches_any_exact_pattern(file_path, force_excludes, base_dir):
        enabled = False
    return enabled


def apply_patterns(all_paths: list[str], patterns: list[str], base_dir: str) -> set[str]:
    """Apply include/exclude/force patterns to paths, returning the enabled set."""
    includes: list[str] = []
    excludes: list[str] = []
    force_includes: list[str] = []
    force_excludes: list[str] = []

    for pattern in patterns:
        if pattern.startswith("+"):
            force_includes.append(pattern[1:])
        elif pattern.startswith("-"):
            force_excludes.append(pattern[1:])
        elif pattern.startswith("!"):
            excludes.append(pattern[1:])
        else:
            includes.append(pattern)

    # Step 1: Apply includes (or all if no includes)
    if not includes:
        result = list(all_paths)
    else:
        result = [path for path in all_paths if _matches_any_pattern(path, includes, base_dir)]

    # Step 2: Apply excludes
    if excludes:
        result = [path for path in result if not _matches_any_pattern(path, excludes, base_dir)]

    # Step 3: Force-include (add back from all_paths, overriding exclusions)
    if force_includes:
        for path in all_paths:
            if path not in result and _matches_any_exact_pattern(path, force_includes, base_dir):
                result.append(path)

    # Step 4: Force-exclude (remove even if included or force-included)
    if force_excludes:
        result = [path for path in result if not _matches_any_exact_pattern(path, force_excludes, base_dir)]

    return set(result)


def _stat_kind_blocking(full_path: str) -> tuple[bool, bool] | None:
    try:
        is_dir = os.path.isdir(full_path)
        is_file = os.path.isfile(full_path)
    except OSError:
        return None
    if not is_dir and not is_file and not os.path.exists(full_path):
        return None  # Broken symlink
    return is_dir, is_file


def _collect_files_blocking(
    dir: str,
    file_pattern: re.Pattern,
    skip_node_modules: bool = True,
    ignore_matcher: IgnoreMatcher | None = None,
    root_dir: str | None = None,
) -> list[str]:
    files: list[str] = []
    if not os.path.exists(dir):
        return files

    root = root_dir if root_dir is not None else dir
    ig = ignore_matcher if ignore_matcher is not None else IgnoreMatcher()
    add_ignore_rules_blocking(ig, dir, root)

    try:
        entries = sorted(os.scandir(dir), key=lambda entry: entry.name)
    except OSError:
        return files

    for entry in entries:
        if entry.name.startswith("."):
            continue
        if skip_node_modules and entry.name == "node_modules":
            continue

        full_path = os.path.join(dir, entry.name)
        kind = _stat_kind_blocking(full_path)
        if kind is None:
            continue
        is_dir, is_file = kind

        rel_path = os.path.relpath(full_path, root)
        ignore_path = f"{rel_path}/" if is_dir else rel_path
        if ig.ignores(ignore_path):
            continue

        if is_dir:
            files.extend(_collect_files_blocking(full_path, file_pattern, skip_node_modules, ig, root))
        elif is_file and file_pattern.search(entry.name):
            files.append(full_path)

    return files


def _collect_skill_entries_blocking(
    dir: str,
    mode: str,  # "pi" | "agents"
    ignore_matcher: IgnoreMatcher | None = None,
    root_dir: str | None = None,
) -> list[str]:
    entries: list[str] = []
    if not os.path.exists(dir):
        return entries

    root = root_dir if root_dir is not None else dir
    ig = ignore_matcher if ignore_matcher is not None else IgnoreMatcher()
    add_ignore_rules_blocking(ig, dir, root)

    try:
        dir_entries = sorted(os.scandir(dir), key=lambda entry: entry.name)
    except OSError:
        return entries

    for entry in dir_entries:
        if entry.name != "SKILL.md":
            continue

        full_path = os.path.join(dir, entry.name)
        kind = _stat_kind_blocking(full_path)
        if kind is None:
            continue
        _is_dir, is_file = kind

        rel_path = os.path.relpath(full_path, root)
        if is_file and not ig.ignores(rel_path):
            entries.append(full_path)
            return entries

    for entry in dir_entries:
        if entry.name.startswith("."):
            continue
        if entry.name == "node_modules":
            continue

        full_path = os.path.join(dir, entry.name)
        kind = _stat_kind_blocking(full_path)
        if kind is None:
            continue
        is_dir, is_file = kind

        rel_path = os.path.relpath(full_path, root)
        should_include_markdown_file = (
            is_file
            and entry.name.endswith(".md")
            and not ig.ignores(rel_path)
            and ((mode == "pi" and dir == root) or (mode == "agents" and dir != root))
        )
        if should_include_markdown_file:
            entries.append(full_path)
            continue

        if not is_dir:
            continue
        if ig.ignores(f"{rel_path}/"):
            continue

        entries.extend(_collect_skill_entries_blocking(full_path, mode, ig, root))

    return entries


def _collect_flat_entries_blocking(dir: str, suffix: str) -> list[str]:
    entries: list[str] = []
    if not os.path.exists(dir):
        return entries

    ig = IgnoreMatcher()
    add_ignore_rules_blocking(ig, dir, dir)

    try:
        dir_entries = sorted(os.scandir(dir), key=lambda entry: entry.name)
    except OSError:
        return entries

    for entry in dir_entries:
        if entry.name.startswith("."):
            continue
        if entry.name == "node_modules":
            continue

        full_path = os.path.join(dir, entry.name)
        kind = _stat_kind_blocking(full_path)
        if kind is None:
            continue
        _is_dir, is_file = kind

        rel_path = os.path.relpath(full_path, dir)
        if ig.ignores(rel_path):
            continue

        if is_file and entry.name.endswith(suffix):
            entries.append(full_path)

    return entries


def _collect_auto_extension_entries_blocking(dir: str) -> list[str]:
    """Auto-discovery of extension entry files (pi's collectAutoExtensionEntries)."""
    entries: list[str] = []
    if not os.path.exists(dir):
        return entries

    # A directory that declares its own entry points is one extension, not a
    # folder of them.
    root_entries = resolve_extension_entries_blocking(dir)
    if root_entries:
        return root_entries

    ig = IgnoreMatcher()
    add_ignore_rules_blocking(ig, dir, dir)

    try:
        dir_entries = sorted(os.scandir(dir), key=lambda entry: entry.name)
    except OSError:
        return entries

    for entry in dir_entries:
        if entry.name.startswith("."):
            continue
        if entry.name == "node_modules":
            continue

        full_path = os.path.join(dir, entry.name)
        kind = _stat_kind_blocking(full_path)
        if kind is None:
            continue
        is_dir, is_file = kind

        rel_path = os.path.relpath(full_path, dir)
        ignore_path = f"{rel_path}/" if is_dir else rel_path
        if ig.ignores(ignore_path):
            continue

        if is_file and is_extension_file(entry.name):
            entries.append(full_path)
        elif is_dir:
            resolved_entries = resolve_extension_entries_blocking(full_path)
            if resolved_entries:
                entries.extend(resolved_entries)

    return entries


def _collect_resource_files_blocking(dir: str, resource_type: str) -> list[str]:
    if resource_type == "skills":
        return _collect_skill_entries_blocking(dir, "pi")
    if resource_type == "extensions":
        return _collect_auto_extension_entries_blocking(dir)
    return _collect_files_blocking(dir, _FILE_PATTERNS[resource_type])


def _find_git_repo_root_blocking(start_dir: str) -> str | None:
    dir = os.path.abspath(start_dir)
    while True:
        if os.path.exists(os.path.join(dir, ".git")):
            return dir
        parent = os.path.dirname(dir)
        if parent == dir:
            return None
        dir = parent


def collect_ancestor_agents_skill_dirs_blocking(start_dir: str) -> list[str]:
    skill_dirs: list[str] = []
    resolved_start_dir = os.path.abspath(start_dir)
    git_repo_root = _find_git_repo_root_blocking(resolved_start_dir)

    dir = resolved_start_dir
    while True:
        skill_dirs.append(os.path.join(dir, ".agents", "skills"))
        if git_repo_root and dir == git_repo_root:
            break
        parent = os.path.dirname(dir)
        if parent == dir:
            break
        dir = parent

    return skill_dirs


class DefaultPackageManager:
    """Resource and package-source resolver (see the module docstring for what
    the git-only decision drops)."""

    def __init__(
        self,
        *,
        cwd: str,
        agent_dir: str,
        settings_manager: SettingsManager,
        builtin_extensions: list[str] | None = None,
    ):
        self._cwd = resolve_path(cwd)
        self._agent_dir = resolve_path(agent_dir)
        self._settings_manager = settings_manager
        # Names of built-in extensions, resolved as `builtin:<name>` extension resources.
        self._builtin_extensions = list(builtin_extensions or [])
        self._progress_callback = None

    # -- progress ----------------------------------------------------------------

    def set_progress_callback(self, callback) -> None:
        self._progress_callback = callback

    def _emit_progress(self, event: ProgressEvent) -> None:
        if self._progress_callback is not None:
            self._progress_callback(event)

    async def _with_progress(self, action: str, source: str, message: str, operation) -> None:
        self._emit_progress(ProgressEvent(type="start", action=action, source=source, message=message))
        try:
            await operation()
        except Exception as error:
            self._emit_progress(ProgressEvent(type="error", action=action, source=source, message=str(error)))
            raise
        self._emit_progress(ProgressEvent(type="complete", action=action, source=source))

    # -- source parsing ----------------------------------------------------------

    def parse_source(self, source: str) -> LocalSource | GitSource:
        """pi returns an npm|git|local union; here `npm:` is refused by name so
        a stale pi config fails loudly instead of resolving to nothing."""
        if source.startswith("npm:"):
            raise UnsupportedSourceError(
                f"npm package sources are not supported: {source}. "
                "Use a git source (git:… or an https:// URL) or a local path."
            )

        if is_local_path(source):
            return LocalSource(path=source)

        parsed = parse_git_url(source)
        if parsed is not None:
            return GitSource(repo=parsed["repo"], host=parsed["host"], path=parsed["path"], ref=parsed.get("ref"))

        return LocalSource(path=source)

    def _get_package_source_string(self, package: Any) -> str:
        return package if isinstance(package, str) else package["source"]

    def _get_package_filter(self, package: Any) -> dict | None:
        return None if isinstance(package, str) else package

    def _get_package_identity(self, source: str, scope: str | None = None) -> str:
        parsed = self.parse_source(source)
        if isinstance(parsed, GitSource):
            # host/path, so ssh and https forms of one repo are one package.
            return f"git:{parsed.host}/{parsed.path}"
        if scope:
            return f"local:{get_path_comparison_key(self._resolve_path_from_base(parsed.path, self._get_base_dir_for_scope(scope)))}"
        return f"local:{get_path_comparison_key(self._resolve_resource_path(parsed.path))}"

    def _resolve_resource_path(self, path: str) -> str:
        return resolve_path(path, self._cwd, home_dir=_get_home_dir(), trim=True)

    def _resolve_path_from_base(self, input: str, base_dir: str) -> str:
        return resolve_path(input, base_dir, home_dir=_get_home_dir(), trim=True)

    # -- scopes and managed paths -------------------------------------------------

    def _assert_project_trusted_for_scope(self, scope: str) -> None:
        if scope == "project" and not self._settings_manager.is_project_trusted():
            raise Exception("Project is not trusted; refusing to access project package storage")

    def _get_base_dir_for_scope(self, scope: str) -> str:
        if scope == "project":
            self._assert_project_trusted_for_scope(scope)
            return os.path.join(self._cwd, CONFIG_DIR_NAME)
        if scope == "user":
            return self._agent_dir
        return self._cwd

    def _resolve_managed_path(self, root: str, *parts: str) -> str:
        resolved_root = os.path.abspath(root)
        resolved_path = os.path.abspath(os.path.join(resolved_root, *parts))
        if resolved_path != resolved_root and not resolved_path.startswith(f"{resolved_root}{os.sep}"):
            raise Exception(f"Refusing to use path outside package install root: {resolved_path}")
        return resolved_path

    async def _get_temporary_dir(self, prefix: str, suffix: str | None = None, ref: str | None = None) -> str:
        root = self._resolve_managed_path(await get_extension_temp_folder(self._agent_dir), prefix)
        digest = hashlib.sha256(f"{prefix}-{suffix or ''}{f'@{ref}' if ref else ''}".encode()).hexdigest()[:8]
        return self._resolve_managed_path(root, digest, suffix or "")

    def _get_git_install_root(self, scope: str) -> str | None:
        if scope == "temporary":
            return None
        if scope == "project":
            self._assert_project_trusted_for_scope(scope)
            return os.path.join(self._cwd, CONFIG_DIR_NAME, "git")
        return os.path.join(self._agent_dir, "git")

    async def _get_git_install_path(self, source: GitSource, scope: str) -> str:
        if scope == "temporary":
            # Include the ref in the hash so each pinned ref gets its own checkout.
            return await self._get_temporary_dir(f"git-{source.host}", source.path, source.ref)
        install_root = self._get_git_install_root(scope)
        if not install_root:
            raise Exception("Missing git install root")
        return self._resolve_managed_path(install_root, source.host, source.path)

    async def get_installed_path(self, source: str, scope: str) -> str | None:
        parsed = self.parse_source(source)
        if isinstance(parsed, GitSource):
            return await self._get_git_install_path(parsed, scope)
        return None

    # -- git ---------------------------------------------------------------------

    @staticmethod
    def _ensure_git_ignore_blocking(git_root: str) -> None:
        os.makedirs(git_root, exist_ok=True)
        ignore_path = os.path.join(git_root, ".gitignore")
        if not os.path.exists(ignore_path):
            with open(ignore_path, "w", encoding="utf-8") as handle:
                handle.write("*\n")

    async def _run_command(
        self,
        command: str,
        args: list[str],
        *,
        cwd: str | None = None,
        timeout_ms: int | None = None,
        env: Mapping[str, str] | None = None,
    ) -> str:
        result = await exec_command(command, args, cwd or self._cwd, timeout=timeout_ms, env=env)
        # No cancel token is passed, so a kill without truncation is the timeout. Test it before the
        # code: the timeout's SIGTERM reads as code 143 (128 + the signal number), which would report
        # the timeout as an ordinary failure.
        if result.killed and not result.truncated:
            raise Exception(f"{command} {' '.join(args)} timed out after {timeout_ms}ms")
        if result.code != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise Exception(f"{command} {' '.join(args)} failed: {detail}")
        return result.stdout

    @staticmethod
    def _get_git_update_marker_path(target_dir: str) -> str:
        # Marks an update whose `git clean` has not succeeded yet, so the next update retries it.
        return os.path.join(os.path.dirname(target_dir), f".{os.path.basename(target_dir)}.pidrei-update-incomplete")

    async def _clean_git_checkout(self, target_dir: str, marker_path: str) -> None:
        """pi's cleanAndInstallGitDependencies without its dependency install (module docstring)."""
        # Clean untracked files (extensions should be pristine).
        try:
            await self._run_command("git", ["clean", "-fdx"], cwd=target_dir)
        except Exception as error:
            self._emit_progress(
                ProgressEvent(
                    type="progress",
                    action="update",
                    source=target_dir,
                    message=(
                        f"Could not remove all untracked files in {target_dir} ({error}). Files may be in use by "
                        "another pidrei session; close it and run the update again."
                    ),
                )
            )
            return
        await fs.Path(marker_path).unlink(missing_ok=True)

    async def _ensure_git_ref(self, target_dir: str, fetch_args: list[str], ref: str) -> None:
        # Fetch only the ref we will reset to, avoiding unrelated branch/tag noise.
        await self._run_command("git", fetch_args, cwd=target_dir)

        local_head = await self._run_command(
            "git", ["rev-parse", "HEAD"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS
        )
        commit_ref = f"{ref}^{{commit}}"
        target_head = await self._run_command(
            "git", ["rev-parse", commit_ref], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS
        )
        marker_path = self._get_git_update_marker_path(target_dir)
        if local_head.strip() == target_head.strip():
            # pi also repairs missing npm dependencies here; git packages install none (module docstring).
            if await fs.Path(marker_path).exists():
                await self._clean_git_checkout(target_dir, marker_path)
            return

        await fs.Path(marker_path).write_text("", encoding="utf-8")
        await self._run_command("git", ["reset", "--hard", commit_ref], cwd=target_dir)
        await self._clean_git_checkout(target_dir, marker_path)

    async def _get_local_git_update_target(self, target_dir: str) -> tuple[list[str], str]:
        """The fetch and the ref to reset to when the source pins no ref: the
        checkout's `origin` upstream branch, else the remote's default branch.

        pi also returns the target's head, which no caller reads. The reads
        stay: an upstream that does not resolve falls back to `origin/HEAD`,
        and an `origin/HEAD` that does not resolve fails the update.
        """
        try:
            upstream = await self._run_command(
                "git", ["rev-parse", "--abbrev-ref", "@{upstream}"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS
            )
            trimmed_upstream = upstream.strip()
            if not trimmed_upstream.startswith("origin/"):
                raise Exception(f"Unsupported upstream remote: {trimmed_upstream}")
            branch = trimmed_upstream[len("origin/") :]
            if not branch:
                raise Exception("Missing upstream branch name")
            await self._run_command("git", ["rev-parse", "@{upstream}"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS)
            return (
                ["fetch", "--prune", "--no-tags", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"],
                "@{upstream}",
            )
        except Exception:
            pass

        try:
            await self._run_command("git", ["remote", "set-head", "origin", "-a"], cwd=target_dir)
        except Exception:
            pass
        await self._run_command("git", ["rev-parse", "origin/HEAD"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS)
        try:
            origin_head_ref = await self._run_command(
                "git", ["symbolic-ref", "refs/remotes/origin/HEAD"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS
            )
        except Exception:
            origin_head_ref = ""
        branch = origin_head_ref.strip().removeprefix("refs/remotes/origin/")
        if branch:
            return (
                ["fetch", "--prune", "--no-tags", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}"],
                "origin/HEAD",
            )
        return ["fetch", "--prune", "--no-tags", "origin", "+HEAD:refs/remotes/origin/HEAD"], "origin/HEAD"

    async def _install_git(self, source: GitSource, scope: str) -> None:
        target_dir = await self._get_git_install_path(source, scope)
        if await fs.Path(target_dir).exists():
            # Reconcile an existing checkout rather than re-cloning.
            if source.ref:
                await self._ensure_git_ref(target_dir, ["fetch", "origin", source.ref], "FETCH_HEAD")
                return
            fetch_args, ref = await self._get_local_git_update_target(target_dir)
            await self._ensure_git_ref(target_dir, fetch_args, ref)
            return

        git_root = self._get_git_install_root(scope)
        if git_root:
            await tonio.spawn_blocking(self._ensure_git_ignore_blocking, git_root)
        await fs.Path(os.path.dirname(target_dir)).mkdir(parents=True, exist_ok=True)
        await fs.Path(self._get_git_update_marker_path(target_dir)).unlink(missing_ok=True)

        try:
            await self._run_command("git", ["clone", source.repo, target_dir])
            if source.ref:
                await self._run_command("git", ["checkout", source.ref], cwd=target_dir)
        except Exception:
            await tonio.spawn_blocking(shutil.rmtree, target_dir, ignore_errors=True)
            await tonio.spawn_blocking(self._prune_empty_git_parents_blocking, target_dir, git_root)
            raise

    async def _update_git(self, source: GitSource, scope: str) -> None:
        target_dir = await self._get_git_install_path(source, scope)
        if not await fs.Path(target_dir).exists():
            await self._install_git(source, scope)
            return
        if source.ref:
            await self._ensure_git_ref(target_dir, ["fetch", "origin", source.ref], "FETCH_HEAD")
            return
        fetch_args, ref = await self._get_local_git_update_target(target_dir)
        await self._ensure_git_ref(target_dir, fetch_args, ref)

    async def _refresh_temporary_git_source(self, source: GitSource, source_str: str, installed_path: str) -> None:
        if is_offline_mode_enabled():
            return
        try:
            # A ref can name a moving branch, so refresh refs too. Skip the network call only when the
            # ref is a commit hash that is already checked out.
            if source.ref and _COMMIT_HASH_REF.fullmatch(source.ref):
                head = await self._run_command(
                    "git", ["rev-parse", "HEAD"], cwd=installed_path, timeout_ms=NETWORK_TIMEOUT_MS
                )
                if head.strip().lower().startswith(source.ref.lower()):
                    return
            await self._with_progress(
                "pull", source_str, f"Refreshing {source_str}...", lambda: self._update_git(source, "temporary")
            )
        except Exception:
            pass  # Keep the cached temporary checkout if the refresh fails.

    async def _install_parsed_source(self, parsed: LocalSource | GitSource, scope: str) -> None:
        if isinstance(parsed, GitSource):
            await self._install_git(parsed, scope)

    async def _remove_git(self, source: GitSource, scope: str) -> None:
        target_dir = await self._get_git_install_path(source, scope)
        await tonio.spawn_blocking(shutil.rmtree, target_dir, ignore_errors=True)
        await fs.Path(self._get_git_update_marker_path(target_dir)).unlink(missing_ok=True)
        await tonio.spawn_blocking(
            self._prune_empty_git_parents_blocking, target_dir, self._get_git_install_root(scope)
        )

    @staticmethod
    def _prune_empty_git_parents_blocking(target_dir: str, install_root: str | None) -> None:
        if not install_root:
            return
        resolved_root = os.path.abspath(install_root)
        current = os.path.dirname(target_dir)
        while current.startswith(resolved_root) and current != resolved_root:
            if not os.path.exists(current):
                current = os.path.dirname(current)
                continue
            if os.listdir(current):
                break
            try:
                shutil.rmtree(current, ignore_errors=True)
            except OSError:
                break
            current = os.path.dirname(current)

    # -- install / remove / update ------------------------------------------------

    async def install(self, source: str, *, local: bool = False) -> None:
        parsed = self.parse_source(source)
        scope = "project" if local else "user"
        self._assert_project_trusted_for_scope(scope)

        async def run() -> None:
            if isinstance(parsed, GitSource):
                await self._install_git(parsed, scope)
                return
            resolved = self._resolve_resource_path(parsed.path)
            if not await fs.Path(resolved).exists():
                raise Exception(f"Path does not exist: {resolved}")

        await self._with_progress("install", source, f"Installing {source}...", run)

    async def install_and_persist(self, source: str, *, local: bool = False) -> None:
        await self.install(source, local=local)
        self.add_source_to_settings(source, local=local)

    async def remove(self, source: str, *, local: bool = False) -> None:
        parsed = self.parse_source(source)
        scope = "project" if local else "user"
        self._assert_project_trusted_for_scope(scope)

        async def run() -> None:
            if isinstance(parsed, GitSource):
                await self._remove_git(parsed, scope)

        await self._with_progress("remove", source, f"Removing {source}...", run)

    async def remove_and_persist(self, source: str, *, local: bool = False) -> bool:
        await self.remove(source, local=local)
        return self.remove_source_from_settings(source, local=local)

    async def _get_git_upstream_ref(self, target_dir: str) -> str | None:
        try:
            upstream = await self._run_command(
                "git", ["rev-parse", "--abbrev-ref", "@{upstream}"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS
            )
        except Exception:
            return None
        trimmed = upstream.strip()
        if not trimmed.startswith("origin/"):
            return None
        branch = trimmed[len("origin/") :]
        return f"refs/heads/{branch}" if branch else None

    async def _get_remote_git_head(self, target_dir: str) -> str:
        upstream_ref = await self._get_git_upstream_ref(target_dir)
        if upstream_ref:
            output = await self._run_command(
                "git",
                ["ls-remote", "origin", upstream_ref],
                cwd=target_dir,
                timeout_ms=NETWORK_TIMEOUT_MS,
                env=_get_non_interactive_git_env(),
            )
            match = re.search(r"^([0-9a-f]{40})\s+", output, re.MULTILINE)
            if match:
                return match.group(1)

        output = await self._run_command(
            "git",
            ["ls-remote", "origin", "HEAD"],
            cwd=target_dir,
            timeout_ms=NETWORK_TIMEOUT_MS,
            env=_get_non_interactive_git_env(),
        )
        match = re.search(r"^([0-9a-f]{40})\s+HEAD$", output, re.MULTILINE)
        if not match:
            raise Exception("Failed to determine remote HEAD")
        return match.group(1)

    async def _git_has_available_update(self, installed_path: str) -> bool:
        if is_offline_mode_enabled():
            return False
        try:
            local_head = (
                await self._run_command("git", ["rev-parse", "HEAD"], cwd=installed_path, timeout_ms=NETWORK_TIMEOUT_MS)
            ).strip()
            return local_head != (await self._get_remote_git_head(installed_path)).strip()
        except Exception:
            return False

    async def check_for_available_updates(self) -> list[PackageUpdate]:
        """Configured git packages whose remote has moved.

        Every check is a network round-trip, so they run concurrently and any
        failure is swallowed into "no update" — this feeds a startup notice, and
        a flaky remote must not delay or break a session.
        """
        if is_offline_mode_enabled():
            return []

        global_settings = self._settings_manager.get_global_settings()
        project_settings = self._settings_manager.get_project_settings()
        all_packages: list[tuple[Any, str]] = [
            *[(package, "project") for package in (project_settings.get("packages") or [])],
            *[(package, "user") for package in (global_settings.get("packages") or [])],
        ]

        package_sources = self._dedupe_packages(all_packages)
        candidates: list[tuple[GitSource, str, str, str]] = []
        for package, scope in package_sources:
            # A filtering delta over a user package loads from the user install, which is checked as the user's.
            if scope == "temporary" or self._find_autoload_delta_base(package, scope, package_sources):
                continue
            source = self._get_package_source_string(package)
            parsed = self.parse_source(source)
            # A pinned ref is a checkout target, not a moving branch.
            if not isinstance(parsed, GitSource) or parsed.pinned:
                continue
            candidates.append((parsed, scope, source, await self._get_git_install_path(parsed, scope)))

        if not candidates:
            return []

        async def check_one(candidate: tuple[GitSource, str, str, str]) -> PackageUpdate | None:
            parsed, scope, source, installed_path = candidate
            if not await fs.Path(installed_path).exists():
                return None
            if not await self._git_has_available_update(installed_path):
                return None
            return PackageUpdate(
                source=source,
                display_name=f"{parsed.host}/{parsed.path}",
                scope=scope,
                type="git",
            )

        results = await tonio.map(check_one, candidates)
        return [update for update in results if update is not None]

    async def update(self, source: str | None = None) -> None:
        """Update configured git packages. Sources with a pinned ref are
        checkout targets, so they are re-reconciled rather than skipped.
        Failed updates are raised as one exception group."""
        global_settings = self._settings_manager.get_global_settings()
        project_settings = self._settings_manager.get_project_settings()
        user_sources: list[tuple[Any, str]] = [(package, "user") for package in (global_settings.get("packages") or [])]
        identity = self._get_package_identity(source) if source is not None else None
        # A configured package that has nothing to update (a local path) is still a match.
        matched = False
        targets: list[tuple[GitSource, str, str]] = []
        for package, scope in [
            *user_sources,
            *[(package, "project") for package in (project_settings.get("packages") or [])],
        ]:
            package_source = self._get_package_source_string(package)
            if identity is not None and self._get_package_identity(package_source, scope) != identity:
                continue
            matched = True
            # A filtering delta over a user package loads from the user install, which is updated above.
            if self._find_autoload_delta_base(package, scope, user_sources):
                continue
            parsed = self.parse_source(package_source)
            if isinstance(parsed, GitSource):
                targets.append((parsed, scope, package_source))

        if source is not None and not matched:
            raise Exception(f"No matching package found for {source}")

        # After the no-match check, not before: pi validates the requested
        # source and only then skips the network work, so `update <unknown>`
        # reports the bad source offline too.
        if is_offline_mode_enabled():
            return

        # pi updates up to four at once (its `runWithConcurrency`). A failed
        # update does not stop the others; the failures are raised together.
        # Each update returns its (from, to) commits when they differ; pi pushes
        # them onto a shared list and re-sorts it into configured order, while
        # `tonio.map` already returns the results in `targets` order.
        @tonio.mark.max_concurrency(GIT_UPDATE_CONCURRENCY)
        async def update_one(target: tuple[GitSource, str, str]) -> tuple[str | None, str | None] | None:
            parsed, scope, source_str = target
            changed: tuple[str | None, str | None] | None = None

            async def run() -> None:
                nonlocal changed
                target_dir = await self._get_git_install_path(parsed, scope)
                from_head = await self._get_git_head(target_dir)
                await self._update_git(parsed, scope)
                to_head = await self._get_git_head(target_dir)
                if from_head != to_head:
                    changed = (from_head, to_head)

            await self._with_progress("update", source_str, f"Updating {source_str}...", run)
            return changed

        if not targets:
            return
        results = await tonio.map(update_one, targets)

        # Report each changed package, e.g. "git:github.com/user/repo abc1234 -> def5678".
        for (_parsed, scope, source_str), changed in zip(targets, results, strict=True):
            if changed is None:
                continue
            from_head, to_head = changed
            scope_label = " (project)" if scope == "project" else ""
            self._emit_progress(
                ProgressEvent(
                    type="result",
                    action="update",
                    source=source_str,
                    message=f"{source_str}{scope_label} {_format_git_head(from_head)} -> {_format_git_head(to_head)}",
                )
            )

    async def _get_git_head(self, target_dir: str) -> str | None:
        if not await fs.Path(target_dir).exists():
            return None
        try:
            head = await self._run_command("git", ["rev-parse", "HEAD"], cwd=target_dir, timeout_ms=NETWORK_TIMEOUT_MS)
        except Exception:
            return None
        return head.strip() or None

    # -- settings -----------------------------------------------------------------

    def _source_match_key_for_input(self, source: str) -> str:
        parsed = self.parse_source(source)
        if isinstance(parsed, GitSource):
            return f"git:{parsed.host}/{parsed.path}"
        return f"local:{get_path_comparison_key(self._resolve_resource_path(parsed.path))}"

    def _source_match_key_for_settings(self, source: str, scope: str) -> str:
        parsed = self.parse_source(source)
        if isinstance(parsed, GitSource):
            return f"git:{parsed.host}/{parsed.path}"
        return f"local:{get_path_comparison_key(self._resolve_path_from_base(parsed.path, self._get_base_dir_for_scope(scope)))}"

    def _package_sources_match(self, existing: Any, input_source: str, scope: str) -> bool:
        left = self._source_match_key_for_settings(self._get_package_source_string(existing), scope)
        return left == self._source_match_key_for_input(input_source)

    def _normalize_package_source_for_settings(self, source: str, scope: str) -> str:
        """Local sources are stored relative to their scope's settings base."""
        parsed = self.parse_source(source)
        if not isinstance(parsed, LocalSource):
            return source
        base_dir = self._get_base_dir_for_scope(scope)
        return os.path.relpath(self._resolve_resource_path(parsed.path), base_dir) or "."

    def _set_packages(self, packages: list[Any], scope: str) -> None:
        if scope == "project":
            self._settings_manager.set_project_packages(packages)
        else:
            self._settings_manager.set_packages(packages)

    def _current_packages(self, scope: str) -> list[Any]:
        settings = (
            self._settings_manager.get_project_settings()
            if scope == "project"
            else self._settings_manager.get_global_settings()
        )
        return list(settings.get("packages") or [])

    def add_source_to_settings(self, source: str, *, local: bool = False) -> bool:
        scope = "project" if local else "user"
        current_packages = self._current_packages(scope)
        normalized = self._normalize_package_source_for_settings(source, scope)

        for index, existing in enumerate(current_packages):
            if not self._package_sources_match(existing, source, scope):
                continue
            if self._get_package_source_string(existing) == normalized:
                return False
            next_packages = list(current_packages)
            # Replacing a ref must not drop the entry's resource filters.
            next_packages[index] = normalized if isinstance(existing, str) else {**existing, "source": normalized}
            self._set_packages(next_packages, scope)
            return True

        self._set_packages([*current_packages, normalized], scope)
        return True

    def remove_source_from_settings(self, source: str, *, local: bool = False) -> bool:
        scope = "project" if local else "user"
        current_packages = self._current_packages(scope)
        next_packages = [
            existing for existing in current_packages if not self._package_sources_match(existing, source, scope)
        ]
        if len(next_packages) == len(current_packages):
            return False
        self._set_packages(next_packages, scope)
        return True

    async def list_configured_packages(self) -> list[ConfiguredPackage]:
        async def configured(scope: str, package: Any) -> ConfiguredPackage:
            source = self._get_package_source_string(package)
            installed = await self.get_installed_path(source, scope)
            return ConfiguredPackage(
                source=source,
                scope=scope,
                installed_path=installed if installed and await fs.Path(installed).exists() else None,
            )

        return await gather(
            *(
                configured(scope, package)
                for scope, settings in (
                    ("user", self._settings_manager.get_global_settings()),
                    ("project", self._settings_manager.get_project_settings()),
                )
                for package in settings.get("packages") or []
            )
        )

    def _collect_files_from_paths_blocking(self, paths: list[str], resource_type: str) -> list[str]:
        files: list[str] = []
        for path in paths:
            if not os.path.exists(path):
                continue
            try:
                if os.path.isfile(path):
                    files.append(path)
                elif os.path.isdir(path):
                    files.extend(_collect_resource_files_blocking(path, resource_type))
            except OSError:
                pass
        return files

    def _add_resource(
        self,
        target: dict[str, tuple[PathMetadata, bool]],
        path: str,
        metadata: PathMetadata,
        enabled: bool,
    ) -> None:
        if not path:
            return
        if path not in target:
            target[path] = (metadata, enabled)

    def _resolve_local_entries_blocking(
        self,
        entries: list[str],
        resource_type: str,
        target: dict[str, tuple[PathMetadata, bool]],
        metadata: PathMetadata,
        base_dir: str,
    ) -> None:
        if not entries:
            return

        # Collect all files from plain entries (non-pattern entries)
        plain, patterns = _split_patterns(entries)
        resolved_plain = [self._resolve_path_from_base(path, base_dir) for path in plain]
        all_files = self._collect_files_from_paths_blocking(resolved_plain, resource_type)

        # Determine which files are enabled based on patterns
        enabled_paths = apply_patterns(all_files, patterns, base_dir)

        for file in all_files:
            self._add_resource(target, file, metadata, file in enabled_paths)

    def _add_auto_discovered_resources_blocking(
        self,
        accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]],
        global_settings: dict,
        project_settings: dict,
        global_base_dir: str,
        project_base_dir: str,
    ) -> None:
        user_metadata = PathMetadata(source="auto", scope="user", origin="top-level", base_dir=global_base_dir)
        project_metadata = PathMetadata(source="auto", scope="project", origin="top-level", base_dir=project_base_dir)

        user_overrides = {
            resource_type: list(global_settings.get(resource_type) or []) for resource_type in RESOURCE_TYPES
        }
        project_overrides = {
            resource_type: list(project_settings.get(resource_type) or []) for resource_type in RESOURCE_TYPES
        }

        user_dirs = {resource_type: os.path.join(global_base_dir, resource_type) for resource_type in RESOURCE_TYPES}
        project_dirs = {
            resource_type: os.path.join(project_base_dir, resource_type) for resource_type in RESOURCE_TYPES
        }
        user_agents_skills_dir = os.path.join(_get_home_dir(), ".agents", "skills")
        project_trusted = self._settings_manager.is_project_trusted()
        project_agents_skill_dirs = (
            [
                dir
                for dir in collect_ancestor_agents_skill_dirs_blocking(self._cwd)
                if not paths_equal(dir, user_agents_skills_dir)
            ]
            if project_trusted
            else []
        )

        def add_resources(
            resource_type: str,
            paths: list[str],
            metadata: PathMetadata,
            overrides: list[str],
            base_dir: str,
        ) -> None:
            target = accumulator[resource_type]
            for path in paths:
                enabled = is_enabled_by_overrides(path, overrides, base_dir)
                self._add_resource(target, path, metadata, enabled)

        if project_trusted:
            add_resources(
                "extensions",
                _collect_auto_extension_entries_blocking(project_dirs["extensions"]),
                project_metadata,
                project_overrides["extensions"],
                project_base_dir,
            )
            add_resources(
                "skills",
                _collect_skill_entries_blocking(project_dirs["skills"], "pi"),
                project_metadata,
                project_overrides["skills"],
                project_base_dir,
            )

        # Project skills from .agents/ (each with its own baseDir)
        for agents_skills_dir in project_agents_skill_dirs:
            agents_base_dir = os.path.dirname(agents_skills_dir)  # the .agents directory
            agents_metadata = PathMetadata(source="auto", scope="project", origin="top-level", base_dir=agents_base_dir)
            add_resources(
                "skills",
                _collect_skill_entries_blocking(agents_skills_dir, "agents"),
                agents_metadata,
                project_overrides["skills"],
                agents_base_dir,
            )

        if project_trusted:
            add_resources(
                "prompts",
                _collect_flat_entries_blocking(project_dirs["prompts"], ".md"),
                project_metadata,
                project_overrides["prompts"],
                project_base_dir,
            )
            add_resources(
                "themes",
                _collect_flat_entries_blocking(project_dirs["themes"], ".json"),
                project_metadata,
                project_overrides["themes"],
                project_base_dir,
            )

        add_resources(
            "extensions",
            _collect_auto_extension_entries_blocking(user_dirs["extensions"]),
            user_metadata,
            user_overrides["extensions"],
            global_base_dir,
        )
        add_resources(
            "skills",
            _collect_skill_entries_blocking(user_dirs["skills"], "pi"),
            user_metadata,
            user_overrides["skills"],
            global_base_dir,
        )

        # User skills from ~/.agents/ (with its own baseDir)
        user_agents_base_dir = os.path.dirname(user_agents_skills_dir)
        user_agents_metadata = PathMetadata(
            source="auto", scope="user", origin="top-level", base_dir=user_agents_base_dir
        )
        add_resources(
            "skills",
            _collect_skill_entries_blocking(user_agents_skills_dir, "agents"),
            user_agents_metadata,
            user_overrides["skills"],
            user_agents_base_dir,
        )

        add_resources(
            "prompts",
            _collect_flat_entries_blocking(user_dirs["prompts"], ".md"),
            user_metadata,
            user_overrides["prompts"],
            global_base_dir,
        )
        add_resources(
            "themes",
            _collect_flat_entries_blocking(user_dirs["themes"], ".json"),
            user_metadata,
            user_overrides["themes"],
            global_base_dir,
        )

    def _to_resolved_paths_blocking(
        self, accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]]
    ) -> ResolvedPaths:
        def map_to_resolved(entries: dict[str, tuple[PathMetadata, bool]]) -> list[ResolvedResource]:
            resolved = [
                ResolvedResource(path=path, enabled=enabled, metadata=metadata)
                for path, (metadata, enabled) in entries.items()
            ]
            resolved.sort(key=lambda entry: _resource_precedence_rank(entry.metadata))

            seen: set[str] = set()
            deduped: list[ResolvedResource] = []
            for entry in resolved:
                path_key = get_resource_path_key_blocking(entry.path)
                if path_key in seen:
                    continue
                seen.add(path_key)
                deduped.append(entry)
            return deduped

        return ResolvedPaths(
            extensions=map_to_resolved(accumulator["extensions"]),
            skills=map_to_resolved(accumulator["skills"]),
            prompts=map_to_resolved(accumulator["prompts"]),
            themes=map_to_resolved(accumulator["themes"]),
        )

    def _create_accumulator(self) -> dict[str, dict[str, tuple[PathMetadata, bool]]]:
        return {resource_type: {} for resource_type in RESOURCE_TYPES}

    # -- package resources -------------------------------------------------------

    def _collect_files_from_manifest_entries_blocking(
        self, entries: list[str], root: str, resource_type: str
    ) -> list[str]:
        source_entries = [entry for entry in entries if not _is_override_pattern(entry)]
        resolved: list[str] = []
        for entry in source_entries:
            if not _has_glob_pattern(entry):
                resolved.append(os.path.abspath(os.path.join(root, entry)))
                continue
            resolved.extend(_expand_package_glob_blocking(entry, root))
        return self._collect_files_from_paths_blocking(resolved, resource_type)

    def _collect_manifest_files_blocking(self, package_root: str, resource_type: str) -> list[str]:
        manifest = read_pidrei_manifest_blocking(os.path.join(package_root, "pyproject.toml"))
        entries = (manifest or {}).get(resource_type)
        if entries:
            all_files = self._collect_files_from_manifest_entries_blocking(entries, package_root, resource_type)
            manifest_patterns = _get_override_patterns(entries)
            if manifest_patterns:
                enabled = apply_patterns(all_files, manifest_patterns, package_root)
                return [file for file in all_files if file in enabled]
            return all_files

        convention_dir = os.path.join(package_root, resource_type)
        if not os.path.exists(convention_dir):
            return []
        return _collect_resource_files_blocking(convention_dir, resource_type)

    def _add_manifest_entries_blocking(
        self,
        entries: list[str] | None,
        root: str,
        resource_type: str,
        target: dict[str, tuple[PathMetadata, bool]],
        metadata: PathMetadata,
    ) -> None:
        if not entries:
            return
        all_files = self._collect_files_from_manifest_entries_blocking(entries, root, resource_type)
        enabled_paths = apply_patterns(all_files, _get_override_patterns(entries), root)
        for file in all_files:
            if file in enabled_paths:
                self._add_resource(target, file, metadata, True)

    def _collect_default_resources_blocking(
        self,
        package_root: str,
        resource_type: str,
        target: dict[str, tuple[PathMetadata, bool]],
        metadata: PathMetadata,
    ) -> None:
        manifest = read_pidrei_manifest_blocking(os.path.join(package_root, "pyproject.toml"))
        entries = (manifest or {}).get(resource_type)
        if entries:
            self._add_manifest_entries_blocking(entries, package_root, resource_type, target, metadata)
            return
        directory = os.path.join(package_root, resource_type)
        if os.path.exists(directory):
            for file in _collect_resource_files_blocking(directory, resource_type):
                self._add_resource(target, file, metadata, True)

    def _apply_package_filter_blocking(
        self,
        package_root: str,
        user_patterns: list[str],
        resource_type: str,
        target: dict[str, tuple[PathMetadata, bool]],
        metadata: PathMetadata,
    ) -> None:
        all_files = self._collect_manifest_files_blocking(package_root, resource_type)
        if not user_patterns:
            # An explicitly empty list disables every resource of this type.
            for file in all_files:
                self._add_resource(target, file, metadata, False)
            return

        enabled_by_user = apply_patterns(all_files, user_patterns, package_root)
        for file in all_files:
            self._add_resource(target, file, metadata, file in enabled_by_user)

    def _apply_package_delta_filter_blocking(
        self,
        package_root: str,
        user_patterns: list[str],
        resource_type: str,
        target: dict[str, tuple[PathMetadata, bool]],
        metadata: PathMetadata,
    ) -> None:
        if not user_patterns:
            return
        all_files = self._collect_manifest_files_blocking(package_root, resource_type)
        for file_path, enabled in apply_autoload_disabled_patterns(all_files, user_patterns, package_root).items():
            self._add_resource(target, file_path, metadata, enabled)

    def _collect_package_resources_blocking(
        self,
        package_root: str,
        accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]],
        filter: dict | None,
        metadata: PathMetadata,
    ) -> bool:
        if filter is not None:
            for resource_type in RESOURCE_TYPES:
                patterns = filter.get(resource_type)
                target = accumulator[resource_type]
                if filter.get("autoload") is False:
                    self._apply_package_delta_filter_blocking(
                        package_root, patterns or [], resource_type, target, metadata
                    )
                elif patterns is not None:
                    self._apply_package_filter_blocking(package_root, patterns, resource_type, target, metadata)
                else:
                    self._collect_default_resources_blocking(package_root, resource_type, target, metadata)
            return True

        manifest = read_pidrei_manifest_blocking(os.path.join(package_root, "pyproject.toml"))
        # Only declared resource lists replace auto-discovery (pi's
        # `hasManifestResourceFields`): an empty `[tool.pidrei]`, or one whose
        # resource fields are all malformed, still discovers by convention.
        if manifest is not None and any(manifest.get(resource_type) is not None for resource_type in RESOURCE_TYPES):
            for resource_type in RESOURCE_TYPES:
                self._add_manifest_entries_blocking(
                    manifest.get(resource_type), package_root, resource_type, accumulator[resource_type], metadata
                )
            return True

        has_any_dir = False
        for resource_type in RESOURCE_TYPES:
            directory = os.path.join(package_root, resource_type)
            if os.path.exists(directory):
                for file in _collect_resource_files_blocking(directory, resource_type):
                    self._add_resource(accumulator[resource_type], file, metadata, True)
                has_any_dir = True
        return has_any_dir

    def _resolve_local_extension_source_blocking(
        self,
        source: LocalSource,
        accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]],
        filter: dict | None,
        metadata: PathMetadata,
        base_dir: str,
    ) -> None:
        resolved = self._resolve_path_from_base(source.path, base_dir)
        if not os.path.exists(resolved):
            return
        try:
            if os.path.isfile(resolved):
                metadata.base_dir = os.path.dirname(resolved)
                self._add_resource(accumulator["extensions"], resolved, metadata, True)
                return
            if os.path.isdir(resolved):
                metadata.base_dir = resolved
                if not self._collect_package_resources_blocking(resolved, accumulator, filter, metadata):
                    self._add_resource(accumulator["extensions"], resolved, metadata, True)
        except OSError:
            return

    # -- package sources ---------------------------------------------------------

    def _dedupe_packages(self, packages: list[tuple[Any, str]]) -> list[tuple[Any, str]]:
        result: list[tuple[Any, str]] = []
        seen: dict[str, int] = {}
        for package, scope in packages:
            identity = self._get_package_identity(self._get_package_source_string(package), scope)
            index = seen.get(identity)
            if index is None:
                seen[identity] = len(result)
                result.append((package, scope))
                continue
            existing_package, existing_scope = result[index]
            if existing_scope == "project" and scope == "user":
                # A project delta entry layers over the global package, so both stay.
                if isinstance(existing_package, dict) and existing_package.get("autoload") is False:
                    result.append((package, scope))
            elif scope == "project":
                result[index] = (package, scope)
        return result

    def _find_autoload_delta_base(
        self, package: Any, scope: str, sources: list[tuple[Any, str]]
    ) -> tuple[str, str] | None:
        if scope != "project" or not isinstance(package, dict) or package.get("autoload") is not False:
            return None
        identity = self._get_package_identity(package["source"], scope)
        for entry_package, entry_scope in sources:
            if entry_scope != "user":
                continue
            if self._get_package_identity(self._get_package_source_string(entry_package), "user") == identity:
                return self._get_package_source_string(entry_package), "user"
        return None

    async def _resolve_package_sources(
        self,
        sources: list[tuple[Any, str]],
        accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]],
        on_missing=None,
    ) -> list[PackageInstallFailure]:
        install_failures: list[PackageInstallFailure] = []
        for package, scope in sources:
            source_str = self._get_package_source_string(package)
            filter = self._get_package_filter(package)
            delta_base = self._find_autoload_delta_base(package, scope, sources)
            resolved_source = delta_base[0] if delta_base else source_str
            resolved_scope = delta_base[1] if delta_base else scope
            parsed = self.parse_source(resolved_source)
            metadata = PathMetadata(source=source_str, scope=scope, origin="package")

            if isinstance(parsed, LocalSource):
                base_dir = self._get_base_dir_for_scope(resolved_scope)
                await tonio.spawn_blocking(
                    self._resolve_local_extension_source_blocking, parsed, accumulator, filter, metadata, base_dir
                )
                continue

            async def install_missing(parsed=parsed, resolved_source=resolved_source, scope=resolved_scope) -> bool:
                if is_offline_mode_enabled():
                    return False
                if on_missing is not None:
                    action = await on_missing(resolved_source)
                    if action == "skip":
                        return False
                    if action == "error":
                        raise Exception(f"Missing source: {resolved_source}")
                # A source that cannot be installed (no network, missing repository, failing clone) must
                # not abort startup. Skip its resources, like offline mode does, and report the failure.
                try:
                    await self._install_parsed_source(parsed, scope)
                except Exception as error:
                    install_failures.append(
                        PackageInstallFailure(source=resolved_source, scope=scope, message=str(error))
                    )
                    return False
                return True

            installed_path = await self._get_git_install_path(parsed, resolved_scope)
            if not await fs.Path(installed_path).exists():
                if not await install_missing():
                    continue
            elif resolved_scope == "temporary" and not is_offline_mode_enabled():
                await self._refresh_temporary_git_source(parsed, resolved_source, installed_path)
            metadata.base_dir = installed_path
            await tonio.spawn_blocking(
                self._collect_package_resources_blocking, installed_path, accumulator, filter, metadata
            )
        return install_failures

    async def resolve(self, on_missing=None) -> ResolvedPaths:
        accumulator = self._create_accumulator()
        global_settings = self._settings_manager.get_global_settings()
        project_settings = self._settings_manager.get_project_settings()

        # Project first, so cwd resources win collisions.
        all_packages: list[tuple[Any, str]] = [
            *[(package, "project") for package in (project_settings.get("packages") or [])],
            *[(package, "user") for package in (global_settings.get("packages") or [])],
        ]
        install_failures = await self._resolve_package_sources(
            self._dedupe_packages(all_packages), accumulator, on_missing
        )

        # Everything after the package sources is synchronous filesystem work
        # over the one accumulator, in a fixed order (local entries, then
        # auto-discovery, then canonicalization); one pool hop instead of ~10.
        resolved = await tonio.spawn_blocking(
            self._resolve_local_and_discovered_blocking, accumulator, global_settings, project_settings
        )
        resolved.install_failures = install_failures
        return resolved

    def _resolve_local_and_discovered_blocking(
        self,
        accumulator: dict[str, dict[str, tuple[PathMetadata, bool]]],
        global_settings: dict,
        project_settings: dict,
    ) -> ResolvedPaths:
        global_base_dir = self._agent_dir
        project_base_dir = os.path.join(self._cwd, CONFIG_DIR_NAME)

        for resource_type in RESOURCE_TYPES:
            target = accumulator[resource_type]
            global_entries = list(global_settings.get(resource_type) or [])
            project_entries = list(project_settings.get(resource_type) or [])
            self._resolve_local_entries_blocking(
                project_entries,
                resource_type,
                target,
                PathMetadata(source="local", scope="project", origin="top-level"),
                project_base_dir,
            )
            self._resolve_local_entries_blocking(
                global_entries,
                resource_type,
                target,
                PathMetadata(source="local", scope="user", origin="top-level"),
                global_base_dir,
            )

        self._add_auto_discovered_resources_blocking(
            accumulator, global_settings, project_settings, global_base_dir, project_base_dir
        )

        # Built-in extensions are enabled unless the user `extensions` setting excludes them, for
        # example with `-builtin:mcp`. A matching `+`, `-`, or `!` entry in the project setting
        # overrides that.
        for name in self._builtin_extensions:
            path = f"{BUILTIN_PATH_PREFIX}{name}"
            project_enabled = apply_autoload_disabled_patterns(
                [path], _get_override_patterns(list(project_settings.get("extensions") or [])), project_base_dir
            ).get(path)
            self._add_resource(
                accumulator["extensions"],
                path,
                PathMetadata(
                    source="builtin", scope="user" if project_enabled is None else "project", origin="top-level"
                ),
                project_enabled
                if project_enabled is not None
                else is_enabled_by_overrides(path, list(global_settings.get("extensions") or []), global_base_dir),
            )

        return self._to_resolved_paths_blocking(accumulator)

    async def resolve_extension_sources(
        self, sources: list[str], *, local: bool = False, temporary: bool = False
    ) -> ResolvedPaths:
        """Resolve CLI-passed sources through the same path as configured
        packages, so a `--extension` pointing at a package directory picks up
        its skills and themes too."""
        accumulator = self._create_accumulator()
        scope = "temporary" if temporary else ("project" if local else "user")
        # `-e builtin:<name>` loads a built-in extension; the resource loader reports unknown names.
        for source in sources:
            if source.startswith(BUILTIN_PATH_PREFIX):
                self._add_resource(
                    accumulator["extensions"],
                    source,
                    PathMetadata(source="builtin", scope=scope, origin="top-level"),
                    True,
                )
        package_sources = [(source, scope) for source in sources if not source.startswith(BUILTIN_PATH_PREFIX)]
        install_failures = await self._resolve_package_sources(package_sources, accumulator)
        resolved = await tonio.spawn_blocking(self._to_resolved_paths_blocking, accumulator)
        resolved.install_failures = install_failures
        return resolved
