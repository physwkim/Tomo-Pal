"""Text from outside the code, an op's message, an error or a path, shown as
it is. Qt reads text that might be rich text as rich, where "<b" bolds what
follows and "<=" hides it: a label shows such text as plain text, or, one
that also bolds or colors, escaped by `esc`."""

from __future__ import annotations

import html

from silx.gui import qt


def esc(text: object) -> str:
    """`text` within rich text, shown as it is."""
    return html.escape(str(text), quote=False).replace("\n", "<br>")


def as_is(text: str) -> str:
    """`text` for what reads text as rich when it might be, a tool tip or a
    message box, shown as it is."""
    return f"<p style='white-space:pre-wrap'>{esc(text)}</p>" if qt.Qt.mightBeRichText(text) else text
