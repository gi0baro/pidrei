"""Mirror of pi coding-agent src/modes/interactive/components/assistant-message.ts."""

from collections.abc import Sequence

from pidrei_tui import Container, Markdown, MouseRegion, Spacer, Text, TuiMouseEventResult

from ..theme import get_markdown_theme, theme
from .markdown_transform import create_markdown_transform


OSC133_ZONE_START = "\x1b]133;A\x07"
OSC133_ZONE_END = "\x1b]133;B\x07"
OSC133_ZONE_FINAL = "\x1b]133;C\x07"


class AssistantMessageComponent(Container):
    """Component that renders a complete assistant message."""

    def __init__(
        self,
        message=None,
        hide_thinking_block: bool = False,
        markdown_theme: dict | None = None,
        hidden_thinking_label: str = "Thinking...",
        output_pad: int = 1,
        markdown_transformers=(),
        message_id: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        super().__init__()

        self._hide_thinking_block = hide_thinking_block
        self._markdown_theme = markdown_theme if markdown_theme is not None else get_markdown_theme()
        self._hidden_thinking_label = hidden_thinking_label
        self._output_pad = output_pad
        self._markdown_transformers = markdown_transformers
        self._message_id = message_id
        self._timestamp = timestamp
        self._last_message = None
        self._has_tool_calls = False
        self._is_streaming = False
        self._thinking_visibility_overrides: dict[int, bool] = {}
        # The Markdown children of the last build, in order, each with the
        # settings it was built for (pi's MarkdownSlot). The next update reuses
        # a slot at the same position whose settings still match via
        # `set_text`, so a streamed answer keeps the blocks it already
        # rendered, also once the stream ends: the transform reads the
        # streaming state per render. pi keys a slot on its kind and clears
        # the slots when the padding changes; the padding, theme and
        # transformers are part of the key here.
        self._markdown_slots: list[tuple[tuple, Markdown]] = []
        # The last render's (container output, the copy with OSC 133 zone markers).
        self._zone_lines: tuple[Sequence[str], list[str]] | None = None

        # Container for text/thinking content
        self._content_container = Container()
        self.add_child(self._content_container)

        if message is not None:
            self.update_content(message)

    def invalidate(self) -> None:
        super().invalidate()
        if self._last_message is not None:
            self.update_content(self._last_message)

    def set_hide_thinking_block(self, hide: bool) -> None:
        self._hide_thinking_block = hide
        self._thinking_visibility_overrides.clear()
        if self._last_message is not None:
            self.update_content(self._last_message)

    def set_hidden_thinking_label(self, label: str) -> None:
        self._hidden_thinking_label = label
        if self._last_message is not None:
            self.update_content(self._last_message)

    def set_output_pad(self, padding: int) -> None:
        self._output_pad = padding
        if self._last_message is not None:
            self.update_content(self._last_message)

    def render(self, width: int) -> Sequence[str]:
        lines = super().render(width)
        if self._has_tool_calls or not lines:
            return lines

        # Container output is shared across frames; copy it once per change instead of mutating it.
        zone_lines = self._zone_lines
        if zone_lines is None or zone_lines[0] is not lines:
            zoned = [*lines]
            zoned[0] = OSC133_ZONE_START + zoned[0]
            zoned[-1] = OSC133_ZONE_END + OSC133_ZONE_FINAL + zoned[-1]
            zone_lines = self._zone_lines = (lines, zoned)
        return zone_lines[1]

    def update_content(self, message, is_streaming: bool | None = None) -> None:
        # pi defaults the parameter to `this.isStreaming`; None means "keep".
        self._last_message = message
        if is_streaming is not None:
            self._is_streaming = is_streaming

        # Rebuilt per `message_update` while the render loop reads the
        # container on another thread: build locally, publish once at the end.
        children: list = []
        slots = self._markdown_slots
        new_slots: list[tuple[tuple, Markdown]] = []

        def markdown(text: str, kind: str, default_text_style: dict | None) -> Markdown:
            key = (kind, self._output_pad, id(self._markdown_theme), self._markdown_transformers)
            index = len(new_slots)
            if index < len(slots) and slots[index][0] == key:
                component = slots[index][1]
                component.set_text(text)
            else:
                component = Markdown(
                    text,
                    self._output_pad,
                    0,
                    self._markdown_theme,
                    default_text_style,
                    {
                        "transform": create_markdown_transform(
                            kind,
                            lambda: self._is_streaming,
                            self._markdown_transformers,
                            self._message_id,
                            self._timestamp,
                        )
                    },
                )
            # Only a streaming message's Markdown keeps its lexed blocks for the next update; the final update drops them.
            component.set_streaming(self._is_streaming)
            new_slots.append((key, component))
            return component

        # Spacers are added lazily, right before the next visible content block. This puts a blank
        # line before the first visible block and after each visible thinking run that is followed
        # by more visible content, while hidden thinking runs without a label contribute nothing.
        needs_spacer = True

        def add_visible_child(child) -> None:
            nonlocal needs_spacer
            if needs_spacer:
                children.append(Spacer(1))
                needs_spacer = False
            children.append(child)

        # Render content in order
        thinking_run_index = 0
        i = 0
        while i < len(message.content):
            content = message.content[i]
            if content.type == "text" and content.text.strip():
                # Assistant text messages with no background - trim the text.
                # paddingY=0 avoids extra spacing before tool executions.
                add_visible_child(markdown(content.text.strip(), "assistant", None))
            elif content.type == "thinking":
                thinking_blocks: list = []
                while i < len(message.content):
                    thinking_content = message.content[i]
                    if thinking_content.type != "thinking":
                        break
                    thinking = thinking_content.thinking.strip()
                    if thinking:
                        thinking_blocks.append(thinking)
                    i += 1
                i -= 1

                if not thinking_blocks:
                    i += 1
                    continue

                run_index = thinking_run_index
                thinking_run_index += 1
                hidden = self._thinking_visibility_overrides.get(run_index, self._hide_thinking_block)
                # A hidden run with an empty label renders nothing, including no spacing.
                if hidden and not self._hidden_thinking_label.strip():
                    i += 1
                    continue
                if hidden:
                    # Show one static label for each run of thinking blocks when hidden.
                    thinking_component = Text(
                        theme.italic(theme.fg("thinkingText", self._hidden_thinking_label)),
                        self._output_pad,
                        0,
                    )
                else:
                    # Render each run of thinking blocks as one Markdown section.
                    thinking_component = markdown(
                        "\n\n".join(thinking_blocks),
                        "assistant-thinking",
                        {"color": lambda text: theme.fg("thinkingText", text), "italic": True},
                    )

                def toggle_thinking(event, run_index=run_index, hidden=hidden):
                    if event.type != "click" or event.button != "left":
                        return None
                    self._thinking_visibility_overrides[run_index] = not hidden
                    if self._last_message is not None:
                        self.update_content(self._last_message)
                    return TuiMouseEventResult(handled=True)

                add_visible_child(MouseRegion(thinking_component, toggle_thinking))
                # Add spacing only when another visible assistant content block follows.
                # This avoids a superfluous blank line before separately-rendered tool execution blocks.
                needs_spacer = True
            i += 1

        # Check if incomplete/failed - show after partial content.
        # For aborted/error tool calls, tool execution components show the
        # error. Length stops can happen before a tool call is complete, so
        # surface them here too.
        has_tool_calls = any(c.type == "toolCall" for c in message.content)
        self._has_tool_calls = has_tool_calls
        if message.stop_reason == "length":
            children.append(Spacer(1))
            children.append(Text(theme.fg("error", "Response was truncated before completion."), self._output_pad, 0))
        elif not has_tool_calls:
            if message.stop_reason == "aborted":
                if message.error_message and message.error_message != "Request was aborted":
                    abort_message = message.error_message
                else:
                    abort_message = "Operation aborted"
                children.append(Spacer(1))
                children.append(Text(theme.fg("error", abort_message), self._output_pad, 0))
            elif message.stop_reason == "error":
                error_msg = message.error_message or "Unknown error"
                children.append(Spacer(1))
                children.append(Text(theme.fg("error", f"Error: {error_msg}"), self._output_pad, 0))

        self._markdown_slots = new_slots
        self._content_container.set_children(children)
