"""Mirror of pi coding-agent src/modes/interactive/components/tool-execution.ts."""

import json
from collections.abc import Sequence
from dataclasses import replace

from pidrei_tui import (
    Box,
    Container,
    Image,
    MouseRegion,
    Spacer,
    Text,
    TuiMouseEvent,
    TuiMouseEventResult,
    get_capabilities,
)

from ..theme import theme
from .keybinding_hints import key_hint, key_text


FALLBACK_PREVIEW_LINES = 10


def _block_type(block) -> str | None:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def _block_get(block, key: str):
    if isinstance(block, dict):
        return block.get(key)
    snake = {"mimeType": "mime_type"}.get(key, key)
    return getattr(block, snake, None)


class ToolExecutionComponent(Container):
    """Options: ``{"showImages"?, "imageWidthCells"?}``.

    ``tool_definition`` is what this component needs from a tool: how to draw
    it. It neither executes tools nor reads their parameter schemas, so a
    `ToolDefinition` and a bare `ToolRenderers` pair are equally acceptable;
    callers merge the built-in renderers in (`with_built_in_renderers`) so
    the component never reaches into the tool registry itself.
    """

    def __init__(self, tool_name: str, tool_call_id: str, args, options, tool_definition, ui, cwd: str) -> None:
        super().__init__()
        options = options or {}
        self._tool_name = tool_name
        self._tool_call_id = tool_call_id
        self._args = args
        self._tool_definition = tool_definition
        show_images = options.get("showImages")
        self._show_images = show_images if show_images is not None else True
        image_width_cells = options.get("imageWidthCells")
        self._image_width_cells = image_width_cells if image_width_cells is not None else 60
        output_pad = options.get("outputPad")
        self._output_pad = output_pad if output_pad is not None else 1
        self._ui = ui
        self._cwd = cwd

        self._self_render_height = 0
        # Self-rendered output as (content lines it was built from, lines), so an unchanged tool returns the
        # same list.
        self._self_lines: tuple[Sequence[str], Sequence[str]] | None = None
        self._call_renderer_component = None
        self._result_renderer_component = None
        self._renderer_state: dict = {}
        self._image_components: list = []
        # Inputs of `_image_components`, so `_update_display` can reuse images
        # and keep their converted PNG data (and Kitty image ids).
        self._image_sources: list[tuple[str, str, int]] = []
        self._image_spacers: list = []
        self._expanded = False
        self._is_partial = True
        self._execution_started = False
        self._args_complete = False
        # `update_args()` ran since the last display update; the next render applies it.
        self._args_pending = False
        self._result = None
        self._hide_component = False

        self.add_child(Spacer(1))

        # Always create all shell variants. content_box is used for default
        # renderer-based composition. self_render_container is used when the
        # tool renders its own framing. content_text is reserved for generic
        # fallback rendering when no tool definition exists.
        self._content_box = Box(1, 1, lambda text: theme.bg("toolPendingBg", text))
        self._content_text = Text("", 1, 1, lambda text: theme.bg("toolPendingBg", text))
        self._content_text_region = self._create_result_region(self._content_text)
        self._self_render_container = Container()

        if self._has_renderer_definition():
            self.add_child(self._self_render_container if self._get_render_shell() == "self" else self._content_box)
        else:
            self.add_child(self._content_text_region)

        self._update_display()

    def _get_call_renderer(self):
        return self._tool_definition.render_call if self._tool_definition is not None else None

    def _get_result_renderer(self):
        return self._tool_definition.render_result if self._tool_definition is not None else None

    def _has_renderer_definition(self) -> bool:
        return self._tool_definition is not None

    def _get_render_shell(self) -> str:
        return (self._tool_definition.render_shell if self._tool_definition is not None else None) or "default"

    def _get_render_context(self, last_component) -> dict:
        def invalidate() -> None:
            # Renderers call this from their own tasks (the bash renderer's
            # elapsed-time interval): the rebuild is UI state.
            with self._ui.state_lock:
                self.invalidate()
                self._ui.request_render()

        return {
            "args": self._args,
            "toolCallId": self._tool_call_id,
            "invalidate": invalidate,
            "lastComponent": last_component,
            "state": self._renderer_state,
            "cwd": self._cwd,
            "executionStarted": self._execution_started,
            "argsComplete": self._args_complete,
            "isPartial": self._is_partial,
            "expanded": self._expanded,
            "showImages": self._show_images,
            "isError": bool(self._result["isError"]) if self._result else False,
            "durationMs": None if self._is_partial or not self._result else self._result.get("durationMs"),
            "outputPad": self._output_pad,
            # The host's keybinding hints (pi's KeybindingHints).
            "keyText": key_text,
            "keyHint": key_hint,
        }

    def _create_call_fallback(self):
        # lazy: core <-> modes import cycle (see modes/__init__.py)
        from ....core.tools.render_utils import format_tool_call_with_args

        return Text(format_tool_call_with_args(self._tool_name, self._args, theme, self._expanded), 0, 0)

    def _create_result_fallback(self):
        output = self._get_text_output()
        if not output:
            return None

        lines = output.split("\n")
        display_lines = lines if self._expanded else lines[:FALLBACK_PREVIEW_LINES]
        remaining = len(lines) - len(display_lines)
        text = "\n".join(theme.fg("toolOutput", line) for line in display_lines)
        if remaining > 0:
            text += (
                f"{theme.fg('muted', f'\n... ({remaining} more lines,')} "
                f"{key_hint('app.tools.expand', 'to expand')}{theme.fg('muted', ')')}"
            )
        return Text(text, 0, 0)

    def _create_result_region(self, component) -> MouseRegion:
        def on_mouse(event: TuiMouseEvent):
            if not self._result or event.type != "click" or event.button != "left":
                return None
            self.set_expanded(not self._expanded)
            return TuiMouseEventResult(handled=True)

        return MouseRegion(component, on_mouse)

    def update_args(self, args) -> None:
        """Show new partial arguments.

        Applied at the next render, so a call streaming many argument deltas
        between two frames runs its renderer once per frame, not once per
        delta (#9265). Both run under the UI state lock.
        """
        self._args = args
        self._args_pending = True
        self._ui.request_render()

    def mark_execution_started(self) -> None:
        self._execution_started = True
        self._update_display()
        self._ui.request_render()

    def set_args_complete(self) -> None:
        self._args_complete = True
        self._update_display()
        self._ui.request_render()

    def update_result(self, result: dict, is_partial: bool = False) -> None:
        """``result`` is ``{"content": [...], "details"?, "isError", "durationMs"?}``; ``durationMs`` is
        the execution time of a final result."""
        self._result = result
        self._is_partial = is_partial
        self._update_display()

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self._update_display()

    def set_output_pad(self, output_pad: int) -> None:
        self._output_pad = output_pad
        self._update_display()

    def set_show_images(self, show: bool) -> None:
        self._show_images = show
        self._update_display()

    def set_image_width_cells(self, width: float) -> None:
        self._image_width_cells = max(1, int(width))
        self._update_display()

    def invalidate(self) -> None:
        super().invalidate()
        self._update_display()

    def render(self, width: int) -> Sequence[str]:
        if self._args_pending:
            self._update_display()
        if self._hide_component:
            self._self_lines = None
            return []

        if self._has_renderer_definition() and self._get_render_shell() == "self":
            content_lines = self._self_render_container.render(width)
            self._self_render_height = len(content_lines)
            if not content_lines and not self._image_components:
                self._self_lines = None
                return []
            self_lines = self._self_lines
            if not self._image_components and self_lines is not None and self_lines[0] is content_lines:
                return self_lines[1]

            lines: list = []
            if content_lines:
                lines.append("")
                lines.extend(content_lines)
            for spacer, image_component in zip(self._image_spacers, self._image_components, strict=False):
                lines.extend(spacer.render(width))
                lines.extend(image_component.render(width))
            # Image lines depend on the image components, not on content_lines, so they are not kept.
            self._self_lines = None if self._image_components else (content_lines, lines)
            return lines

        return super().render(width)

    def handle_mouse(self, event: TuiMouseEvent):
        if not self._has_renderer_definition() or self._get_render_shell() != "self":
            return super().handle_mouse(event)
        if event.y <= 0 or event.y > self._self_render_height:
            return None
        return self._self_render_container.handle_mouse(replace(event, y=event.y - 1, height=self._self_render_height))

    def _update_display(self) -> None:
        self._args_pending = False
        if self._is_partial:
            bg_fn = lambda text: theme.bg("toolPendingBg", text)
        elif self._result and self._result["isError"]:
            bg_fn = lambda text: theme.bg("toolErrorBg", text)
        else:
            bg_fn = lambda text: theme.bg("toolSuccessBg", text)

        has_content = False
        self._hide_component = False
        if self._has_renderer_definition():
            render_container = self._self_render_container if self._get_render_shell() == "self" else self._content_box
            if isinstance(render_container, Box):
                render_container.set_bg_fn(bg_fn)
                render_container.set_padding_x(self._output_pad)
            # Rebuilt per `tool_execution_update` while the render loop reads
            # the container: build locally, publish once with `set_children`.
            children: list = []

            call_renderer = self._get_call_renderer()
            if call_renderer is None:
                children.append(self._create_result_region(self._create_call_fallback()))
                has_content = True
            else:
                try:
                    component = call_renderer(
                        self._args, theme, self._get_render_context(self._call_renderer_component)
                    )
                    self._call_renderer_component = component
                    children.append(self._create_result_region(component))
                    has_content = True
                except Exception:
                    self._call_renderer_component = None
                    children.append(self._create_result_region(self._create_call_fallback()))
                    has_content = True

            if self._result:
                result_renderer = self._get_result_renderer()
                if result_renderer is None:
                    component = self._create_result_fallback()
                    if component is not None:
                        children.append(self._create_result_region(component))
                        has_content = True
                else:
                    try:
                        component = result_renderer(
                            {"content": self._result["content"], "details": self._result.get("details")},
                            {"expanded": self._expanded, "isPartial": self._is_partial},
                            theme,
                            self._get_render_context(self._result_renderer_component),
                        )
                        self._result_renderer_component = component
                        children.append(self._create_result_region(component))
                        has_content = True
                    except Exception:
                        self._result_renderer_component = None
                        component = self._create_result_fallback()
                        if component is not None:
                            children.append(self._create_result_region(component))
                            has_content = True
            render_container.set_children(children)
        else:
            self._content_text.set_custom_bg_fn(bg_fn)
            self._content_text.set_padding_x(self._output_pad)
            self._content_text.set_text(self._format_tool_execution())
            has_content = True

        previous_images = self._image_components
        previous_sources = self._image_sources
        for img in self._image_components:
            self.remove_child(img)
        self._image_components = []
        self._image_sources = []
        for spacer in self._image_spacers:
            self.remove_child(spacer)
        self._image_spacers = []

        if self._result:
            image_blocks = [c for c in self._result["content"] if _block_type(c) == "image"]
            caps = get_capabilities()
            for img in image_blocks:
                if caps["images"] and self._show_images and _block_get(img, "data") and _block_get(img, "mimeType"):
                    spacer = Spacer(1)
                    self.add_child(spacer)
                    self._image_spacers.append(spacer)
                    source = (_block_get(img, "data"), _block_get(img, "mimeType"), self._image_width_cells)
                    index = len(self._image_components)
                    image_component = (
                        previous_images[index]
                        if index < len(previous_sources) and previous_sources[index] == source
                        else Image(
                            self._ui,
                            source[0],
                            source[1],
                            {"fallbackColor": lambda s: theme.fg("toolOutput", s)},
                            {"maxWidthCells": source[2]},
                        )
                    )
                    self._image_components.append(image_component)
                    self._image_sources.append(source)
                    self.add_child(image_component)

        if self._has_renderer_definition() and not has_content and not self._image_components:
            self._hide_component = True

    def _get_text_output(self) -> str:
        # lazy: core <-> modes import cycle (see modes/__init__.py)
        from ....core.tools.render_utils import get_text_output

        return get_text_output(self._result, self._show_images)

    def _format_tool_execution(self) -> str:

        text = theme.fg("toolTitle", theme.bold(self._tool_name))
        content = json.dumps(self._args, indent=2)
        if content:
            text += f"\n\n{content}"
        output = self._get_text_output()
        if output:
            text += f"\n{output}"
        return text
