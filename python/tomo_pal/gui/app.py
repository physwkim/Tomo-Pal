"""`tomo-pal-gui [--project project.toml]`: the GUI on one project, its CUDA
on the project's interactive GPU."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from tomo_pal import TomoPalError, artifacts, dispatch, jobs, launch, remote

if TYPE_CHECKING:
    from tomo_pal.gui.runner import Runner


def _relaunch(path: str | os.PathLike[str]) -> NoReturn:
    """This GUI again on project `path`, pinned to that project's GPU."""
    env = {k: v for k, v in os.environ.items() if k != launch.ENV}
    launch.handover([sys.executable, "-m", "tomo_pal.gui", "--project", str(path)], env)


def _reopen(path: Path, runner: Runner) -> NoReturn:
    """This GUI again on project `path`, once the calls `runner` was shut
    down under have ended; past `jobs.CANCEL_GRACE_S`, those left are
    logged abandoned, as the process ends under them."""
    if not runner.wait(jobs.CANCEL_GRACE_S):
        dispatch.abandon("cancelled", "the GUI went on to another project")
        artifacts.discard()
    _relaunch(path)


def _qt():
    """silx's qt, on the binding napari's qtpy also takes: the one the
    environment pins."""
    os.environ.setdefault("QT_API", "pyside6")
    import PySide6.QtCore  # noqa: F401
    from silx.gui import qt

    return qt


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # pythonw, as a shortcut starts it, has no stderr to say it on.
        if sys.stderr is None:
            qt = _qt()
            from tomo_pal.gui.text import as_is

            qt.QApplication.instance() or qt.QApplication(sys.argv[:1])
            qt.QMessageBox.critical(None, "Tomo-Pal", as_is(f"{self.format_usage()}{self.prog}: error: {message}"))
            sys.exit(2)
        super().error(message)


def _choose():
    """A project opened or created by hand; None when cancelled."""
    from silx.gui import qt

    from tomo_pal.gui import prompts
    from tomo_pal.gui.workflow import NewProjectDialog

    while True:
        box = qt.QMessageBox(qt.QMessageBox.Question, "Tomo-Pal", "Open a project or create one?")
        opened = box.addButton("Open…", qt.QMessageBox.AcceptRole)
        created = box.addButton("Create…", qt.QMessageBox.AcceptRole)
        box.addButton(qt.QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() is opened:
            path, _ = qt.QFileDialog.getOpenFileName(None, "Open project", "", "project.toml")
            if path and prompts.project_reads(None, path):
                return path
        elif box.clickedButton() is created:
            dialog = NewProjectDialog()
            if dialog.exec() == qt.QDialog.Accepted and prompts.project_reads(None, str(dialog.project.path)):
                return dialog.project.path
        else:
            return None


def _asking(path: str) -> remote.Server | None:
    """Project `path`'s socket while the GUI asks its user to create the
    project: an agent's command is refused, told why. The question is no
    agent press's, and only a press carries answers (`prompts.answering`)."""
    where = Path(path).resolve()

    def refuse(cmd: str, args: dict[str, Any]) -> NoReturn:
        raise TomoPalError(
            f"the GUI on {where} waits in its New project dialog for its user to create the project: "
            "create it with project_open, and the GUI opens on it"
        )

    try:
        return remote.Server(where, refuse)
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = _Parser(prog="tomo-pal-gui")
    ap.add_argument("--project", help="project.toml, asked for when missing; created when it does not exist")
    a = ap.parse_args(argv)
    try:
        project = launch.open_or_pin(a.project)
    except (TomoPalError, OSError, ValueError) as e:
        ap.error(f"cannot read project {a.project}: {dispatch.message(e)}")
    qt = _qt()

    from tomo_pal.gui.window import MainWindow
    from tomo_pal.gui.workflow import NewProjectDialog
    from tomo_pal.ops import load_all

    app = qt.QApplication.instance() or qt.QApplication(sys.argv[:1])
    app.setApplicationName("Tomo-Pal")
    if a.project is None:
        path = _choose()
        if path is not None:
            # Again with --project, so the chosen project's GPU is pinned.
            _relaunch(path)
        return 1
    if project is None:
        asking = _asking(a.project)
        try:
            dialog = NewProjectDialog(a.project)
            accepted = dialog.exec() == qt.QDialog.Accepted
        finally:
            if asking is not None:
                asking.close()
        if not accepted:
            return 1
        project = dialog.project
    load_all()
    win = MainWindow(project)
    reopened: list[Path] = []
    win.reopen.connect(reopened.append)
    runner = win.runner
    win.show()
    rc = app.exec()
    if reopened:
        _reopen(reopened[0], runner)
    return rc


if __name__ == "__main__":
    sys.exit(main())
