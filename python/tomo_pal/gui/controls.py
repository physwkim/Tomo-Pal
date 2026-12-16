"""The window's controls as an agent names and works them: what a tab's
panel, its page and its dialogs offer the user now, each set or pressed as
the user's hand does it, so the slots a click or an edit runs run.

A control's name is what the user reads on it, or before it in its row,
without the value it shows: a button's text, the label just before a field
(a form row's label for the row's first field), the text around a spin
box's number, its tooltip, else its kind. A label, button or box whose text
also says a value names itself by its accessible name. Names met twice in a
scope, hidden controls counted, carry their section, `section: name`. Qt
thread only."""

from __future__ import annotations

from typing import Any, Callable

from silx.gui import qt
from silx.gui.plot import PlotWidget

from tomo_pal import TomoPalError
from tomo_pal.gui import prompts
from tomo_pal.gui.viewer import Viewer

WINDOW = "Window"  # the scope of what is no tab's: the menus, the workflow, the jobs


def _shown(text: str, fmt: qt.Qt.TextFormat = qt.Qt.AutoText) -> str:
    """What the user reads of `text` shown in format `fmt`: rich text as Qt
    draws it, which Qt reads `text` as in AutoText when it might be."""
    if fmt == qt.Qt.RichText or (fmt == qt.Qt.AutoText and qt.Qt.mightBeRichText(text)):
        doc = qt.QTextDocument()
        doc.setHtml(text)
        text = doc.toPlainText()
    return text.strip()


def _kind(w: qt.QObject) -> str | None:
    if isinstance(w, qt.QAction):
        return "action"
    if isinstance(w, qt.QTableWidget):
        return "table"
    if isinstance(w, qt.QAbstractButton):
        return "check" if w.isCheckable() else "button"
    if isinstance(w, qt.QComboBox):
        return "choice"
    if isinstance(w, qt.QTabWidget):
        return "pages"
    if isinstance(w, (qt.QSpinBox, qt.QDoubleSpinBox)):
        return "number"
    if isinstance(w, qt.QSlider):
        return "slider"
    if isinstance(w, qt.QLineEdit):
        return "text"
    if isinstance(w, qt.QPlainTextEdit) and not w.isReadOnly():
        return "lines"
    return None


def _qts(p: qt.QWidget) -> bool:
    """Whether `p` is a part Qt makes of the widget holding it, named qt_: a
    dock's float and close buttons, a scroll bar's box, a tab bar. Not a
    scroll area's viewport or a tab widget's stack: they hold the user's."""
    on = p.parentWidget()
    holds = (isinstance(on, qt.QAbstractScrollArea) and on.viewport() is p) or (
        isinstance(on, qt.QTabWidget) and isinstance(p, qt.QStackedWidget)
    )
    return p.objectName().startswith("qt_") and not holds


def _ours(w: qt.QWidget, root: qt.QWidget, others: set[qt.QWidget]) -> bool | None:
    """Whether `w` under `root` is a control of the scope shown to its user,
    False for one hidden, itself or by what holds it; None for none of the
    scope's: a part of another widget (a spin box's edit, a table's cell
    editor), of a viewer or a graph, which have their own tools, of another
    scope, or of a dialog closed or a page not shown."""
    p, shown = w, True
    while p is not root:
        held = p is not w
        if p is None or p in others or _qts(p):
            return None
        if isinstance(p, (Viewer, PlotWidget)) or type(p).__module__.startswith("napari"):
            return None
        if held and isinstance(p, (qt.QAbstractSpinBox, qt.QComboBox, qt.QAbstractItemView)):
            return None
        if p.isHidden():
            if p.isWindow() or isinstance(p.parentWidget(), qt.QStackedWidget):
                return None
            shown = False
        p = p.parentWidget()
    return shown


def _said(w: qt.QWidget) -> str:
    """The name label, button, box or window `w` goes by: its accessible
    name where its text also says a value, else its text."""
    if w.accessibleName():
        return w.accessibleName()
    if isinstance(w, qt.QGroupBox):
        return w.title().strip()
    if w.isWindow():
        return w.windowTitle()
    return _shown(w.text(), w.textFormat()) if isinstance(w, qt.QLabel) else w.text().strip()


def _section(w: qt.QWidget, root: qt.QWidget) -> str:
    """The titled box or dialog `w` is in."""
    p = w.parentWidget()
    while p is not None and p is not root:
        if (isinstance(p, qt.QGroupBox) and p.title()) or p.isWindow():
            return _said(p)
        p = p.parentWidget()
    return ""


def _item(layout: qt.QLayout, x: qt.QWidget | qt.QLayout) -> tuple[qt.QLayout, int] | None:
    """The layout, `layout` or one in it, that holds `x`, and its place there."""
    for i in range(layout.count()):
        it = layout.itemAt(i)
        if x in (it.widget(), it.layout()):
            return layout, i
        if it.layout() is not None and (found := _item(it.layout(), x)) is not None:
            return found
    return None


def _label(x: qt.QWidget | qt.QLayout) -> str:
    """What the label just before field `x`, a widget or a row of them,
    says: a form row's label, or one before it in a row; a row's first
    field takes the row's."""
    on = x.parentWidget()
    held = None if on is None or on.layout() is None else _item(on.layout(), x)
    if held is None:
        # A widget's own row: that widget's label.
        return _label(on) if isinstance(x, qt.QLayout) and on is not None and on.layout() is x else ""
    layout, i = held
    if isinstance(layout, qt.QFormLayout):
        label = layout.labelForField(x)
        return _said(label) if isinstance(label, qt.QLabel) else ""
    if not isinstance(layout, qt.QHBoxLayout):
        return ""
    if i == 0:
        return _label(layout)
    before = layout.itemAt(i - 1).widget()
    return _said(before) if isinstance(before, qt.QLabel) else ""


def _name(w: qt.QWidget) -> str:
    """What the user reads on control `w` or before it, without its value."""
    if isinstance(w, qt.QAbstractButton) and _said(w):
        return _said(w)
    around = " ".join((w.prefix() + w.suffix()).split()) if isinstance(w, (qt.QSpinBox, qt.QDoubleSpinBox)) else ""
    return w.accessibleName() or _label(w) or around or _shown(w.toolTip()) or _kind(w)


class Scope:
    """Tab `name`'s controls, or the window's own (`WINDOW`)."""

    def __init__(self, win, name: str):
        self.win, self.name = win, name
        # They end the window, and with it what an agent's calls reach.
        # What only the user presses, and why.
        ends = "ends the window your calls reach"
        self.users = {win.actionQuit: ends, win.actionOpen: ends}
        self.users[win.pushButtonConfirm] = "makes the agent's decisions the user's"
        roots = {n: [t, t.controls] for n, t in win.tabs.items()}
        if name == WINDOW:
            self.roots = [win]
            others = {r for rs in roots.values() for r in rs}
        elif name in roots:
            if not win.show_tab(name):
                raise TomoPalError(f"tab {name} is hidden: the project offers none of its ops")
            self.roots, others = roots[name], set()
        else:
            raise TomoPalError(f"no tab {name}; tabs: {', '.join(win.tabs)}, and {WINDOW} for what is no tab's")
        found: list[tuple[qt.QObject, qt.QWidget, bool]] = []  # a control, its root, whether it is shown
        kept: dict[qt.QObject, str] = {}  # a widget, to the name its owner keeps it under
        self.says: dict[str, str] = {}
        for root in self.roots:
            ours = {w: on for w in root.findChildren(qt.QWidget) if (on := _ours(w, root, others)) is not None}
            mine = [w for w, on in ours.items() if on]
            for owner in [root, *(w for w in mine if w.isWindow())]:
                kept.update({v: k.strip("_") for k, v in vars(owner).items() if isinstance(v, qt.QObject)})
            # The window's own pages are its tabs: gui_show_tab's.
            found += [(w, root, on) for w, on in ours.items() if _kind(w) is not None and w is not win.tabWidget]
            for w in mine:
                if isinstance(w, qt.QLabel) and w in kept and (said := _shown(w.text(), w.textFormat())):
                    self.says[kept[w]] = said
        if name == WINDOW:
            for menu in win.menuBar().findChildren(qt.QMenu):
                found += [(a, win, True) for a in menu.actions() if a.text() and a.menu() is None]
        named = []
        for w, root, on in found:
            if isinstance(w, qt.QAction):
                named.append([w.text().replace("&", ""), "menu", w, on])
            else:
                named.append([_name(w), _section(w, root), w, on])
        # A name met twice, shown or not, carries its section: what the
        # workflow or a state shows does not rename another control.
        names = [n[0] for n in named]
        for n in named:
            if names.count(n[0]) > 1 and n[1]:
                n[0] = f"{n[1]}: {n[0]}"
        self.controls: dict[str, qt.QObject] = {}
        self.sections: dict[str, str] = {}
        taken: set[str] = set()
        for own, section, w, on in named:
            name_, i = own, 2
            while name_ in taken:
                name_, i = f"{own} #{i}", i + 1
            taken.add(name_)
            if on:
                self.controls[name_], self.sections[name_] = w, section

    def get(self, control: str, *kinds: str) -> qt.QObject:
        w = self.controls.get(control)
        if w is None:
            raise TomoPalError(f"{self.name} has no control {control}; controls: {', '.join(self.controls)}")
        if _kind(w) not in kinds:
            raise TomoPalError(f"{self.name}'s {control} is a {_kind(w)}, not a {' or '.join(kinds)}")
        if not w.isEnabled():
            raise TomoPalError(f"{self.name}'s {control} is disabled")
        return w

    def state(self) -> dict[str, Any]:
        """Every control with its kind, value and section, what the scope's
        labels say, the status bar's line, and the ops running."""
        out = []
        for name, w in self.controls.items():
            c: dict[str, Any] = {"name": name, "kind": _kind(w), **_value(w)}
            if self.sections[name]:
                c["section"] = self.sections[name]
            if not w.isEnabled():
                c["enabled"] = False
            if w.toolTip():
                c["tip"] = _shown(w.toolTip())
            out.append(c)
        return {
            "scope": self.name,
            "controls": out,
            "says": self.says,
            "status": self.win.statusBar().currentMessage(),
            "running": self.win.runner.running(),
        }


def _value(w: qt.QObject) -> dict[str, Any]:
    kind = _kind(w)
    if kind == "check":
        return {"value": w.isChecked()}
    if kind == "choice":
        return {"value": w.currentText(), "choices": [w.itemText(i) for i in range(w.count())]}
    if kind == "pages":
        return {"value": w.tabText(w.currentIndex()), "choices": [w.tabText(i) for i in range(w.count())]}
    if kind in ("number", "slider"):
        return {"value": w.value(), "range": [w.minimum(), w.maximum()]}
    if kind == "text":
        empty = {"empty": w.placeholderText()} if w.placeholderText() else {}
        return {"value": w.text(), **empty}
    if kind == "lines":
        return {"value": w.toPlainText()}
    if kind == "table":
        return {"rows": w.rowCount(), "columns": _columns(w)}
    return {}


def _answered(scope: Scope, what: str, answers: list[Any], work: Callable[[], None]) -> list[dict[str, Any]]:
    """`work` done, the questions it asks its user taking `answers` in turn:
    what it asked. Refused after it once a question went unanswered."""
    with prompts.answering(answers, scope.win.project) as asked:
        work()
    for a in asked:
        if "declined" in a:
            raise TomoPalError(
                f"{what} asked \"{a['question']}\" for {a['wants']}; {a['declined']}, so it was declined as its "
                "Cancel or No does: call again with `answers`"
            )
    return asked


def set_(scope: Scope, control: str, value: Any, answers: list[Any]) -> list[dict[str, Any]]:
    """Control `control` set to `value` as its user sets it: text typed and
    entered, a number or a slider set within its range, a choice picked from
    its list, a box checked or cleared. What it asked."""
    w = scope.get(control, "text", "lines", "number", "slider", "choice", "pages", "check")
    return _answered(scope, f"{scope.name}'s {control}", answers, lambda: _set(w, f"{scope.name}'s {control}", value))


def _set(w: qt.QWidget, what: str, value: Any) -> None:
    kind = _kind(w)
    if kind == "check":
        if not isinstance(value, bool):
            raise TomoPalError(f"{what} takes true or false, not {value!r}")
        if value != w.isChecked():
            if not value and (w.autoExclusive() or (w.group() is not None and w.group().exclusive())):
                raise TomoPalError(f"{what} is one of a group: set another of it")
            w.click()
    elif kind in ("number", "slider"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TomoPalError(f"{what} takes a number, not {value!r}")
        if not w.minimum() <= value <= w.maximum():
            raise TomoPalError(f"{what} takes {w.minimum()} to {w.maximum()}, not {value}")
        w.setValue(value if isinstance(w, qt.QDoubleSpinBox) else int(value))
    elif kind == "choice":
        i = w.findText(str(value))
        if i < 0 and not w.isEditable():
            choices = ", ".join(w.itemText(i) for i in range(w.count()))
            raise TomoPalError(f"{what} has no choice {value}; choices: {choices}")
        if i < 0:
            w.setEditText(str(value))
        else:
            w.setCurrentIndex(i)
            w.activated.emit(i)
    elif kind == "pages":
        titles = [w.tabText(i) for i in range(w.count())]
        if value not in titles:
            raise TomoPalError(f"{what} has no page {value}; pages: {', '.join(titles)}")
        w.setCurrentIndex(titles.index(value))
    elif kind == "lines":
        w.setPlainText(str(value))
    else:
        w.setText(str(value))
        w.returnPressed.emit()
        w.editingFinished.emit()


def press(scope: Scope, control: str, answers: list[Any]) -> list[dict[str, Any]]:
    """Button or menu action `control` pressed, the questions it asks taking
    `answers` in turn: what it asked."""
    w = scope.get(control, "button", "action")
    if w in scope.users:
        raise TomoPalError(f"{control} {scope.users[w]}: it is its user's to press")
    return _answered(scope, f"{scope.name}'s {control}", answers, w.trigger if isinstance(w, qt.QAction) else w.click)


def _columns(t: qt.QTableWidget) -> list[str]:
    """The shown columns' headers."""
    heads = (t.horizontalHeaderItem(c) for c in range(t.columnCount()) if not t.isColumnHidden(c))
    return [h.text() if h is not None else "" for h in heads]


def _column(t: qt.QTableWidget, what: str, column: str) -> int:
    for c in range(t.columnCount()):
        h = t.horizontalHeaderItem(c)
        if h is not None and h.text() == column and not t.isColumnHidden(c):
            return c
    raise TomoPalError(f"{what} has no column {column}; columns: {', '.join(_columns(t))}")


def _row(t: qt.QTableWidget, what: str, row: Any) -> int:
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < t.rowCount():
        raise TomoPalError(f"{what} has rows 0 to {t.rowCount() - 1}, not {row!r}")
    return row


def table(
    scope: Scope,
    control: str,
    select: list[int] | None = None,
    check: list[int] | None = None,
    cell: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _answered(scope, f"{scope.name}'s {control}", [], lambda: out.update(_table(scope, control, select, check, cell)))
    return out


def _table(
    scope: Scope, control: str, select: list[int] | None, check: list[int] | None, cell: dict[str, Any] | None
) -> dict[str, Any]:
    """Table `control`: the rows `select` selected in place of those that
    were, the rows `check` checked and the rest cleared, `cell` {row, column,
    text} typed into, each where the table lets its user; then its columns,
    rows, and the rows selected and checked."""
    t = scope.get(control, "table")
    what = f"{scope.name}'s {control}"
    if cell is not None:
        if set(cell) != {"row", "column", "text"}:
            raise TomoPalError("cell takes {row, column, text}")
        item = t.item(_row(t, what, cell["row"]), _column(t, what, cell["column"]))
        typed = t.editTriggers() != qt.QAbstractItemView.NoEditTriggers
        if item is None or not typed or not item.flags() & qt.Qt.ItemIsEditable:
            raise TomoPalError(f"{what}: row {cell['row']}'s {cell['column']} is not typed into")
        item.setText(str(cell["text"]))
    firsts = ((r, t.item(r, 0)) for r in range(t.rowCount()))
    boxes = [r for r, item in firsts if item is not None and item.flags() & qt.Qt.ItemIsUserCheckable]
    if check is not None:
        rows = {_row(t, what, r) for r in check}
        if not rows <= set(boxes):
            raise TomoPalError(f"{what}: rows {sorted(rows - set(boxes))} have no check box")
        for r in boxes:
            t.item(r, 0).setCheckState(qt.Qt.Checked if r in rows else qt.Qt.Unchecked)
    if select is not None:
        rows = [_row(t, what, r) for r in select]
        if t.selectionMode() == qt.QAbstractItemView.NoSelection and rows:
            raise TomoPalError(f"{what} selects no rows")
        if t.selectionMode() == qt.QAbstractItemView.SingleSelection and len(rows) > 1:
            raise TomoPalError(f"{what} selects one row at a time")
        model, sel = t.selectionModel(), qt.QItemSelection()
        for r in rows:
            sel.select(t.model().index(r, 0), t.model().index(r, t.columnCount() - 1))
        model.select(sel, qt.QItemSelectionModel.ClearAndSelect)
    cols = [c for c in range(t.columnCount()) if not t.isColumnHidden(c)]
    texts = [["" if t.item(r, c) is None else t.item(r, c).text() for c in cols] for r in range(t.rowCount())]
    out: dict[str, Any] = {
        "columns": _columns(t),
        "rows": texts,
        "selected": sorted({i.row() for i in t.selectedIndexes()}),
    }
    if boxes:
        out["checked"] = [r for r in boxes if t.item(r, 0).checkState() == qt.Qt.Checked]
    return out
