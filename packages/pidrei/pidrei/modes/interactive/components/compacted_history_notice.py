"""Mirror of pi coding-agent src/modes/interactive/components/compacted-history-notice.ts."""

from pidrei_tui import Box, Spacer

from ..theme import theme
from .themed_text import ThemedText


class CompactedHistoryNoticeComponent(Box):
    """Box at the top of a chat redrawn after a live compaction, saying the earlier messages
    are gone. Styled like the compaction summary it points to, so the two read as a pair.
    """

    def __init__(self, tokens_before: int, output_pad: int = 1) -> None:
        super().__init__(output_pad, 1, lambda t: theme.bg("customMessageBg", t))
        # JS toLocaleString() thousands separators
        tokens = f"{tokens_before:,}"
        self.add_child(
            ThemedText(lambda: theme.fg("customMessageLabel", "\x1b[1m[earlier messages compacted]\x1b[22m"), 0, 0)
        )
        self.add_child(Spacer(1))
        self.add_child(
            ThemedText(
                lambda: (
                    theme.fg(
                        "customMessageText",
                        f"Messages before this point ({tokens} tokens) were compacted into the summary below. ",
                    )
                    + theme.fg("dim", "/tree shows the full history.")
                ),
                0,
                0,
            )
        )

    def set_output_pad(self, output_pad: int) -> None:
        self.set_padding_x(output_pad)
