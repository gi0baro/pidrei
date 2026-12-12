"""Mirror of pi codemode src/names.ts.

How code mode names tools: the identifiers scripts use, and how the names
scripts write match tool names.
"""

import keyword
import re
from collections.abc import Iterable, Sequence
from typing import Protocol


_VALID_FIRST = re.compile(r"[A-Za-z_]")
_VALID_REST = re.compile(r"[A-Za-z0-9_]")


def to_codemode_identifier(name: str) -> str:
    """The identifier a script uses for a tool: characters that are not valid in
    a Python identifier become `_`, and a keyword gets a trailing `_`.
    `mcp__docs__search` stays as is, `my-tool` becomes `my_tool`, `class`
    becomes `class_`."""
    identifier = ""
    for char in name:
        valid = _VALID_FIRST if identifier == "" else _VALID_REST
        identifier += char if valid.fullmatch(char) else "_"
    if identifier == "":
        return "_"
    return f"{identifier}_" if keyword.iskeyword(identifier) else identifier


def is_identifier(name: str) -> bool:
    """Whether `name` can be written as is in a script: a plain identifier that
    is not a keyword."""
    return name.isidentifier() and name.isascii() and not keyword.iskeyword(name)


def comparable_name(name: str) -> str:
    """A name as code mode compares the names scripts write: lowercase, without
    punctuation. `Delete-File`, `delete_file` and `deleteFile` compare equal.
    The sandbox's host compares members the same way."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


class _Named(Protocol):
    @property
    def name(self) -> str: ...


def find_tool_named[T: _Named](tools: Iterable[T], name: str) -> T | None:
    """The tool `name` names among `tools`: the one of that exact name, else the
    only one equal to it as a `comparable_name`."""
    tools = list(tools)
    exact = next((tool for tool in tools if tool.name == name), None)
    if exact is not None:
        return exact
    wanted = comparable_name(name)
    close = [tool for tool in tools if comparable_name(tool.name) == wanted]
    return close[0] if len(close) == 1 else None


def pending_namespace_of(name: str, namespaces: Sequence[str]) -> str | None:
    """The pending namespace a call's name is under: the longest of
    `namespaces` that `name` starts with, followed by `__`. The sandbox calls a
    pending namespace's tool by that namespace's name and the rest as the
    script wrote it."""
    found: str | None = None
    for namespace in namespaces:
        if name.startswith(f"{namespace}__") and len(namespace) > (len(found) if found is not None else -1):
            found = namespace
    return found
