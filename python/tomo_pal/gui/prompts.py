"""What the window asks its user in a dialog: a file to open or save, a yes
or no. Every such question is asked here, so a press an agent makes
(`answering`) answers it and no dialog waits on a screen the agent cannot
see. Qt thread only."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from silx.gui import qt

from tomo_pal import TomoPalError
from tomo_pal.project import Project, is_under

# The press being answered: its answers left, what it asked, and the
# project whose work directory a path it answers is named from.
_answers: list[Any] | None = None
_asked: list[dict[str, Any]] = []
_project: Project | None = None


@contextmanager
def answering(answers: list[Any], project: Project) -> Iterator[list[dict[str, Any]]]:
    """Within it each question takes the next of `answers` and no dialog
    opens; one with no answer, or one of another kind, is declined as its
    Cancel or No does. Yields what was asked, each {question, wants, answer},
    with `declined` saying why; refused once left if an answer is unused."""
    global _answers, _asked, _project
    if _answers is not None:
        raise TomoPalError("another press is being answered")
    _answers, _asked, _project = list(answers), [], project
    try:
        yield _asked
        left = _answers
    finally:
        _answers = _project = None
    if left:
        raise TomoPalError(f"{len(left)} of the answers were not asked for: {left}")


def by_agent() -> bool:
    """Whether an agent's press is being answered: what it starts is the
    agent's call, not the user's."""
    return _answers is not None


def _take(question: str, wants: str, fits: type | tuple[type, ...]) -> tuple[bool, Any]:
    """(whether an agent's press is being answered, its answer or None)."""
    if _answers is None:
        return False, None
    said: dict[str, Any] = {"question": question, "wants": wants, "answer": None}
    _asked.append(said)
    if not _answers:
        said["declined"] = "no answer was passed"
    elif not isinstance(_answers[0], fits) or (wants == "paths" and not all(isinstance(p, str) for p in _answers[0])):
        said["declined"] = f"the answer {_answers.pop(0)!r} is not {wants}"
    else:
        said["answer"] = _answers.pop(0)
    return True, said["answer"]


def open_file(parent: qt.QWidget, title: str, start: str, filter: str) -> str:
    """The file picked to open, "" for none."""
    remote, path = _take(title, "a path", str)
    return (path or "") if remote else qt.QFileDialog.getOpenFileName(parent, title, start, filter)[0]


def open_files(parent: qt.QWidget, title: str, start: str, filter: str) -> list[str]:
    remote, paths = _take(title, "paths", list)
    return (paths or []) if remote else qt.QFileDialog.getOpenFileNames(parent, title, start, filter)[0]


def save_file(parent: qt.QWidget, title: str, start: str, filter: str, suffix: str = "") -> str:
    """The file to save to, picked and given `suffix` where its name does
    not end with it; "" for none. One that exists is replaced on its user's
    yes, which the dialog asks of the name picked alone; an agent's is a new
    file in the work directory, where an op writes."""
    remote, path = _take(title, "a path", str)
    if not remote:
        path = qt.QFileDialog.getSaveFileName(parent, title, start, filter)[0]
    if not path:
        return ""
    if remote:
        path = str((_project.work_dir / path).resolve())
    final = path if path.lower().endswith(suffix) else path + suffix
    if remote:
        wd, raw = _project.work_dir, _project.raw_root
        if os.path.exists(final):
            why = f"{final} exists, and an agent saves only to a new file"
        elif not is_under(Path(final), wd):
            why = f"{final} is outside the work directory {wd}"
        elif is_under(Path(final), raw):
            why = f"{final} is under the raw root {raw}"
        else:
            return final
        _asked[-1].update(answer=None, declined=why)
        return ""
    if final != path and os.path.exists(final) and not confirm(parent, f"{final} exists. Replace it?"):
        return ""
    return final


def confirm(parent: qt.QWidget, question: str) -> bool:
    remote, yes = _take(question, "true or false", bool)
    if remote:
        return bool(yes)
    return qt.QMessageBox.question(parent, "Tomo-Pal", question) == qt.QMessageBox.Yes
