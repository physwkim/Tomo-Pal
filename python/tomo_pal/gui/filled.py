"""Parameter fields filled from what is shown, a user's edit left alone."""

from __future__ import annotations

from typing import Any

from silx.gui import qt


def _access(w: qt.QWidget):
    if isinstance(w, qt.QAbstractButton):
        return w.isChecked, w.setChecked
    if isinstance(w, qt.QComboBox):
        return w.currentText, w.setCurrentText
    if isinstance(w, qt.QAbstractSpinBox):
        return w.value, w.setValue
    return w.text, w.setText


class Filled:
    """What each of `fields` was last filled with, at first what it was made
    with: a field that differs was edited since."""

    def __init__(self, *fields: qt.QWidget):
        self._fields = fields
        self.settle()

    def settle(self) -> None:
        """The fields as they are count as filled: their edits were run with."""
        self._last = {w: _access(w)[0]() for w in self._fields}

    def put(self, w: qt.QWidget, value: Any) -> None:
        """Fill `w` with `value`, unless it was edited since its last fill."""
        get, set_ = _access(w)
        if get() == self._last[w]:
            set_(value)
            self._last[w] = get()  # as the field holds it: a spin box rounds

    def reset(self, w: qt.QWidget, value: Any) -> None:
        """Fill `w` with `value`, edited or not: what it held was of what is
        no longer shown."""
        get, set_ = _access(w)
        set_(value)
        self._last[w] = get()
