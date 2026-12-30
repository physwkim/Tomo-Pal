"""`tomo-pal-mcp`: every registry op as an MCP tool over stdio, with job
control, the project and op log as resources and the alignment guide.

Op tools pass their arguments through untouched: the dispatcher validates
them, so an invalid call is refused and logged like any other caller's.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import anyio.from_thread
import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp_types import CallToolResult, ContentBlock, ImageContent, TextContent
from pydantic import ConfigDict, Field

from tomo_pal import TomoPalError, dispatch, jobs, launch, remote
from tomo_pal.artifacts import load_h5
from tomo_pal.mcp import figures
from tomo_pal.ops import REGISTRY, load_all
from tomo_pal.ops.registry import Op
from tomo_pal.project import Kind, Project

WAIT_MAX_S = 45.0  # one job_wait call, under Codex's default 60 s tool timeout
PROGRESS_EVERY_S = 0.2
LOG_LINES = 200  # of lamino://log

INSTRUCTIONS = """\
Laminography reconstruction of PLS-II BL7C scans on tomoxide. Every analysis
op is a tool; a job op returns a job_id to follow with job_wait and
job_result. Read lamino://guide/alignment before aligning a mount group.
With a GUI open on the project, the gui_ tools show its user what you mean:
a tab, a group, scan or volume, a viewer's zoom, a graph's range; and work
the window as its user does: gui_controls lists a tab's buttons, fields and
tables, gui_set, gui_press and gui_table work them, gui_click and gui_layers
a viewer, gui_graph_click and gui_graph_marker a graph, and gui_screenshot
shows you the window."""


class Session:
    """The project the tools act on: the one the server started with, or the
    one `project_open` opened since."""

    def __init__(self, project: Project | None):
        self.project = project

    def need(self, error: type[Exception] = ToolError) -> Project:
        if self.project is None:
            raise error("no project is open: call project_open")
        return self.project


@contextmanager
def _errors() -> Iterator[None]:
    """A refusal or invalid params reach the agent with their text, and so
    does a crash, as the op log records it: the server is local."""
    try:
        yield
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(dispatch.message(e)) from e


class _Raw(ArgModelBase):
    model_config = ConfigDict(extra="allow")

    def model_dump_one_level(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class _Progress:
    """An op's progress calls, from its worker thread, as MCP progress
    notifications: throttled, and rising only, as MCP requires."""

    def __init__(self, ctx: Context):
        self.ctx, self.last, self.at = ctx, -1.0, 0.0

    def __call__(self, frac: float, msg: str) -> None:
        now = time.monotonic()
        if frac <= self.last or (frac < 1.0 and now - self.at < PROGRESS_EVERY_S):
            return
        self.last, self.at = frac, now
        anyio.from_thread.run(self.ctx.report_progress, frac, 1.0, msg)


Figure = tuple[dict[str, str], bytes]  # ({path, caption}, PNG)


def _figure(project: Project, name: str, op: str, result: dict[str, Any], arrays: figures.Arrays) -> Figure | None:
    """Op `op`'s figure, saved by `figures.save` as `name` so a decision can
    cite what was seen; None for an op without one."""
    fig = figures.render(op, result, arrays)
    if fig is None:
        return None
    png, caption = fig
    return {"path": figures.save(project.work_dir, name, png), "caption": caption}, png


def _reply(result: dict[str, Any], figure: Figure | None) -> CallToolResult:
    """`result`, with its figure's path and caption as `figure`, as the
    structured content and as its text alike: a client may show either
    one."""
    image: list[ContentBlock] = []
    if figure is not None:
        meta, png = figure
        result = {**result, "figure": meta}
        image.append(ImageContent(type="image", data=base64.b64encode(png).decode(), mime_type="image/png"))
    text = TextContent(type="text", text=json.dumps(result))
    return CallToolResult(content=[text, *image], structured_content=result)


def _last_run_s(project: Project, op: str) -> float | None:
    """How long op `op`'s last successful run took, by the op log."""
    for e in reversed(dispatch.log_entries(project)):
        if e.get("op") == op and e.get("status") == "ok":
            return e.get("elapsed_s")
    return None


def _submit(project: Project, op: Op, args: dict[str, Any]) -> dict[str, Any]:
    # Read first: once the job is submitted, nothing may fail the reply.
    last = _last_run_s(project, op.name)
    st = jobs.submit(project, op.name, args, "mcp")
    return {"job_id": st.id, "status": st.status, "pool": st.pool, "last_run_s": last}


def _run(project: Project, op: Op, args: dict[str, Any], progress: _Progress) -> list[Any]:
    r = dispatch.run(op.name, args, project=project, caller="mcp", progress=progress)
    result = r.model_dump(mode="json")
    name = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{op.name}.png"
    return [result, _figure(project, name, op.name, result, r.arrays)]


def _job_figure(project: Project, st: jobs.JobState) -> Figure | None:
    path = figures.source(st.op, st.result)
    if path is None:
        return None
    _, arrays = load_h5(path)
    return _figure(project, f"{st.id}.png", st.op, st.result, arrays)


def op_tool(session: Session, op: Op) -> Tool:
    """Registry op `op` as a tool named with `_` for `.`."""

    async def call(ctx: Context, **args: Any) -> CallToolResult:
        project = session.need()
        with _errors():
            if op.cost == "job":
                return _reply(await anyio.to_thread.run_sync(_submit, project, op, args), None)
            result, fig = await anyio.to_thread.run_sync(_run, project, op, args, _Progress(ctx))
            return _reply(result, fig)

    doc = inspect.cleandoc(op.doc or op.name)
    if op.cost == "job":
        doc += (
            "\n\nRuns as a job: returns {job_id, status, pool, last_run_s} at once (pool: the GPUs a GPU "
            "job may take, of which job_status's gpus are those it took once it starts; last_run_s: how long its "
            "last successful run took). Follow it with job_wait, then job_result."
        )
    if figures.has(op.name):
        doc += (
            "\n\nReturns an image of the result as well; `figure` gives its caption and its path under the "
            "work directory, to cite as scan_decide or group_decide evidence."
        )
    return Tool(
        fn=call,
        name=op.name.replace(".", "_"),
        description=doc,
        parameters=op.params.model_json_schema(),
        fn_metadata=FuncMetadata(arg_model=_Raw),
        is_async=True,
        context_kwarg="ctx",
    )


def _info(project: Project) -> dict[str, Any]:
    data = project.reload()
    return {
        "path": str(project.path),
        "work_dir": str(project.work_dir),
        "gpus": dispatch.allowed_gpus(project),
        **data.model_dump(mode="json"),
    }


def build(project: Project | None) -> MCPServer:
    """The server, its tools acting on `project` until `project_open`."""
    session = Session(project)
    server = MCPServer(
        "tomo-pal",
        instructions=INSTRUCTIONS,
        tools=[op_tool(session, op) for op in REGISTRY.values()],
    )

    @server.tool()
    def project_open(
        path: str, raw_root: str | None = None, kind: Kind | None = None, xanes: bool | None = None
    ) -> dict[str, Any]:
        """Open project.toml `path` for every tool from now on, or create it
        when it does not exist with raw data root `raw_root`, geometry `kind`
        (tomo: the axis perpendicular to the beam; lamino: a tilted axis) and
        `xanes` (whether its scans form energy series), the workflow the GUI's
        New project dialog asks for: no metadata tells the geometry. Each
        given for a project that exists must be its own; project_workflow
        changes kind and xanes. Returns project_info. A GPU op runs on the
        first of the project's GPUs here (project_info's gpus) free, waiting
        for one."""
        with _errors():
            p = Path(path)
            if p.exists():
                # Before the open writes it: a call refused leaves the file as it was.
                seen = Project(p)
                if raw_root is not None and Path(raw_root).resolve() != seen.raw_root.resolve():
                    raise ToolError(f"{seen.path} exists with raw root {seen.raw_root}, not {raw_root}")
                for name, given, own in (
                    ("kind", kind, seen.data.geometry.kind),
                    ("xanes", xanes, seen.data.energy is not None),
                ):
                    if given is not None and given != own:
                        said = f"{name} {str(own).lower()}, not {str(given).lower()}"
                        raise ToolError(f"{seen.path} exists with {said}: project_workflow changes it")
                opened = Project.open(p)
            elif raw_root is None or kind is None or xanes is None:
                raise ToolError(f"{p} does not exist: pass raw_root, kind and xanes to create it")
            else:
                opened = Project.create(p, raw_root, kind, xanes)
            session.project = opened
            return _info(opened)

    @server.tool()
    def project_info() -> dict[str, Any]:
        """The open project as it is on disk now: its path, work directory,
        GPUs, the tilt and roll with their decisions (geometry), groups with
        their sample band's, scans with their center's, the reconstruction recipe, and the GPUs this server's
        GPU ops and jobs may take (gpus: the project's [gpu] cards, every GPU when unset, that its CUDA shows
        it)."""
        with _errors():
            return _info(session.need())

    @server.tool()
    def job_list(active_only: bool = False) -> list[dict[str, Any]]:
        """The project's jobs, oldest first, without their results."""
        with _errors():
            states = jobs.list_(session.need())
            return [s.model_dump(mode="json", exclude={"result"}) for s in states if s.active or not active_only]

    @server.tool()
    def job_status(job_id: str) -> dict[str, Any]:
        """Job `job_id`'s state: status, progress, message, error, result."""
        with _errors():
            return jobs.get(session.need(), job_id).model_dump(mode="json")

    @server.tool()
    async def job_wait(
        job_id: str, ctx: Context, timeout_s: Annotated[float, Field(ge=0, le=WAIT_MAX_S)] = 30.0
    ) -> dict[str, Any]:
        """Job `job_id`'s state once it ends or `timeout_s` passes, sending its
        progress meanwhile. Call again while it is queued or running."""
        project = session.need()
        deadline = time.monotonic() + timeout_s
        last = -1.0
        with _errors():
            while True:
                st = await anyio.to_thread.run_sync(jobs.get, project, job_id)
                if st.progress > last:
                    last = st.progress
                    await ctx.report_progress(st.progress, 1.0, st.message)
                if not st.active or time.monotonic() >= deadline:
                    return st.model_dump(mode="json")
                await anyio.sleep(0.25)

    @server.tool()
    def job_cancel(job_id: str) -> dict[str, Any]:
        """Cancel queued or running job `job_id`: its op stops at its next
        progress call, or the job exits 10 s later."""
        with _errors():
            return jobs.cancel(session.need(), job_id).model_dump(mode="json")

    @server.tool()
    async def job_result(job_id: str) -> CallToolResult:
        """Finished job `job_id`'s result, with the image of an op judged by
        eye: `figure` gives its caption and its path to cite."""
        project = session.need()
        with _errors():
            st = await anyio.to_thread.run_sync(jobs.get, project, job_id)
            if st.status != "done":
                raise ToolError(f"job {job_id} is {st.status}" + (f": {st.error}" if st.error else ""))
            fig = await anyio.to_thread.run_sync(_job_figure, project, st) if figures.has(st.op) else None
            return _reply(st.result, fig)

    def gui(cmd: str, args: dict[str, Any]) -> Any:
        with _errors():
            return remote.call(session.need().path, cmd, args)

    @server.tool()
    async def gui_state() -> dict[str, Any]:
        """The GUI open on the project: the tab shown, the group, scan and
        volume in view, and each tab's viewers and graphs. Every gui_ tool
        fails when no GUI is open on the project."""
        return await anyio.to_thread.run_sync(gui, "state", {})

    @server.tool()
    async def gui_show_tab(tab: str) -> dict[str, Any]:
        """Show GUI tab `tab`. Returns gui_state."""
        return await anyio.to_thread.run_sync(gui, "show_tab", {"tab": tab})

    @server.tool()
    async def gui_select(kind: Literal["group", "scan", "volume", "artifact"], value: str) -> dict[str, Any]:
        """Select item `value` of kind `kind` in the GUI's project tree, as
        the user's click does: a group (by name), a scan (by tag), a volume
        or an artifact (by path in the work directory). A volume opens the
        Volume tab, an artifact the tab of the job that wrote it. Returns
        gui_state."""
        return await anyio.to_thread.run_sync(gui, "select", {"kind": kind, "value": value})

    @server.tool()
    async def gui_view(
        tab: str,
        viewer: str,
        zoom: float | None = None,
        center: list[float] | None = None,
        angles: tuple[float, float, float] | None = None,
        fit: bool = False,
        mode: str | None = None,
        display: int | None = None,
        grid: bool | None = None,
        order: list[int] | None = None,
    ) -> dict[str, Any]:
        """Set the camera of viewer `viewer` of GUI tab `tab`: fit the data to
        it first when `fit`, then set zoom (screen pixels per data pixel),
        center ([y, x], or [z, y, x] in 3D, in data pixels) and the 3D view's
        angles (degrees). Before that, what the viewer's own buttons set:
        `mode`, what a left drag does (zoom: a box zoom, in 3D a turn; pan),
        `display` 2 or 3, `grid` for its layers side by side, and `order`,
        its axes' (the last two are the image's rows and columns). Returns
        the camera and these; refused while the viewer shows nothing."""
        args = {"tab": tab, "viewer": viewer, "zoom": zoom, "center": center, "angles": angles, "fit": fit}
        args |= {"mode": mode, "display": display, "grid": grid, "order": order}
        return await anyio.to_thread.run_sync(gui, "view", args)

    @server.tool()
    async def gui_graph(
        tab: str,
        graph: str,
        x: tuple[float, float] | None = None,
        y: tuple[float, float] | None = None,
        reset: bool = False,
        x_log: bool | None = None,
        y_log: bool | None = None,
        grid: bool | None = None,
    ) -> dict[str, Any]:
        """Zoom graph `graph` of GUI tab `tab`: autoscale it first when
        `reset`, then set the x and y axis ranges [lo, hi]. Before that, what
        its toolbar sets: a logarithmic x or y axis and the grid. Returns the
        ranges and these; refused while the graph shows nothing."""
        args = {"tab": tab, "graph": graph, "x": x, "y": y, "reset": reset}
        args |= {"x_log": x_log, "y_log": y_log, "grid": grid}
        return await anyio.to_thread.run_sync(gui, "graph", args)

    @server.tool()
    async def gui_controls(scope: str) -> dict[str, Any]:
        """What GUI tab `scope` offers its user now, the tab shown first: each
        control's name, kind (button, check, choice, pages, number, slider, text,
        lines, table, action), value and the section it is in, what the
        tab's labels say, the status bar's line and the ops running. Scope
        `Window` is what is no tab's: the menus, the workflow switches, the
        jobs table and the dialogs open. A name is what the user reads on
        the control or just before it, without the value it shows; names met
        twice carry their section."""
        return await anyio.to_thread.run_sync(gui, "controls", {"scope": scope})

    @server.tool()
    async def gui_set(scope: str, control: str, value: Any, answers: list[Any] | None = None) -> dict[str, Any]:
        """Set control `control` of GUI scope `scope` as its user does: text
        typed and entered, a number or slider within its range, a choice
        from its list, a page of its pages, a check true or false. `answers` as in gui_press.
        Returns gui_controls and what it asked."""
        args = {"scope": scope, "control": control, "value": value, "answers": answers}
        return await anyio.to_thread.run_sync(gui, "set", args)

    @server.tool()
    async def gui_press(scope: str, control: str, answers: list[Any] | None = None) -> dict[str, Any]:
        """Press button or menu action `control` of GUI scope `scope`. The
        questions it would ask its user in a dialog take `answers` in turn
        and no dialog opens: a path for a file to open or save, a list of
        paths for files, true or false for a yes or no. A question with no
        answer is declined as its Cancel does and the call fails naming it.
        An op the press starts runs on after the call: see `running` and
        `status`, and the jobs with job_list. Returns gui_controls and what
        it asked."""
        return await anyio.to_thread.run_sync(gui, "press", {"scope": scope, "control": control, "answers": answers})

    @server.tool()
    async def gui_table(
        scope: str,
        table: str,
        select: list[int] | None = None,
        check: list[int] | None = None,
        cell: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Table `table` of GUI scope `scope`: select rows `select` in place
        of those selected, check rows `check` and clear the rest, type
        `cell` {row, column, text} (column by its header), each where the
        table lets its user. Returns its columns, rows, and the rows
        selected and checked; rows count from 0 in the order shown."""
        args = {"scope": scope, "table": table, "select": select, "check": check, "cell": cell}
        return await anyio.to_thread.run_sync(gui, "table", args)

    @server.tool()
    async def gui_layers(
        tab: str,
        viewer: str,
        step: list[int] | None = None,
        layer: str | None = None,
        visible: bool | None = None,
        contrast_limits: tuple[float, float] | None = None,
        rectangles: list[tuple[float, float, float, float]] | None = None,
        opacity: float | None = None,
        gamma: float | None = None,
        colormap: str | None = None,
    ) -> dict[str, Any]:
        """Viewer `viewer` of GUI tab `tab`: its sliders set to `step` (one
        step, from 0, for each axis not drawn: a slice, an angle, a
        candidate), then layer `layer` shown or hidden, an image's contrast
        limits, opacity (0 to 1), gamma and colormap set as its layer
        controls do, or a shapes layer's rectangles replaced by `rectangles`, each
        [y0, x0, y1, x1] in data pixels (Preview's ROI: the signal first,
        the background second). Returns the sliders' steps and counts and
        each layer's name, visibility, shape, contrast limits or
        rectangles."""
        args = {"tab": tab, "viewer": viewer, "step": step, "layer": layer, "visible": visible,
                "contrast_limits": contrast_limits, "rectangles": rectangles, "opacity": opacity,
                "gamma": gamma, "colormap": colormap}  # fmt: skip
        return await anyio.to_thread.run_sync(gui, "layers", args)

    @server.tool()
    async def gui_click(
        tab: str,
        viewer: str,
        at: tuple[float, float],
        to: tuple[float, float] | None = None,
        double: bool = False,
        button: Literal["left", "right", "middle"] = "left",
    ) -> dict[str, Any]:
        """Click viewer `viewer` of GUI tab `tab` at data pixel `at` [y, x] as
        its user's mouse does, or drag from `at` to `to`: a click picks a
        sweep's tile (Align) or draws the spectrum there (Chemistry), a
        double click sets a volume's planes, a left drag zooms to its box.
        Refused in 3D and where `at` is outside what the viewer shows.
        Returns gui_layers."""
        args = {"tab": tab, "viewer": viewer, "at": at, "to": to, "double": double, "button": button}
        return await anyio.to_thread.run_sync(gui, "click", args)

    @server.tool()
    async def gui_graph_click(tab: str, graph: str, x: float, y: float | None = None) -> dict[str, Any]:
        """Click graph `graph` of GUI tab `tab` at data (x, y) as its user
        does, at mid height without `y`: on Align's graph it picks the
        candidate nearest x. Refused outside what the graph shows. Returns
        the graph's markers."""
        return await anyio.to_thread.run_sync(gui, "graph_click", {"tab": tab, "graph": graph, "x": x, "y": y})

    @server.tool()
    async def gui_graph_marker(
        tab: str, graph: str, marker: str | None = None, x: float | None = None
    ) -> dict[str, Any]:
        """The markers of graph `graph` of GUI tab `tab`, each with its name,
        x and whether it is dragged; with `marker` and `x`, that draggable
        marker dragged to x first, as its user does (Volume's z0 and z1,
        Chemistry's range and split)."""
        args = {"tab": tab, "graph": graph, "marker": marker, "x": x}
        return await anyio.to_thread.run_sync(gui, "graph_marker", args)

    @server.tool()
    async def gui_screenshot(window: str | None = None, name: str | None = None) -> CallToolResult:
        """The GUI's main window as its user sees it now, as an image; or its
        open dialog titled `window` (the reply's `windows` lists them). With
        `name` (a .png file name) it is also kept under artifacts/figures,
        an existing file left as it is, and `figure` is its path."""
        with _errors():
            if name is not None and (Path(name).name != name or not name.endswith(".png")):
                raise ToolError(f"name is a .png file name, not {name}")
            shot = await anyio.to_thread.run_sync(gui, "screenshot", {"window": window})
            data = shot.pop("png")
            if name is None:
                image = ImageContent(type="image", data=data, mime_type="image/png")
                text = TextContent(type="text", text=json.dumps(shot))
                return CallToolResult(content=[text, image], structured_content=shot)
            png = base64.b64decode(data)
            path = figures.save(session.need().work_dir, name, png)
            return _reply(shot, ({"path": path, "caption": window or "the GUI window"}, png))

    @server.resource("lamino://project", name="project", description="project.toml", mime_type="application/toml")
    def project_toml() -> str:
        return session.need(ResourceError).path.read_text(encoding="utf-8")

    @server.resource(
        "lamino://log", name="log", description=f"The last {LOG_LINES} op calls", mime_type="application/jsonl"
    )
    def op_log() -> str:
        return "".join(dispatch.log_lines(session.need(ResourceError))[-LOG_LINES:])

    @server.resource(
        "lamino://guide/alignment",
        name="alignment guide",
        description="Finding a mount's center, tilt and sample band, and the methods that failed",
        mime_type="text/markdown",
    )
    def guide() -> str:
        return files("tomo_pal.mcp").joinpath("alignment.md").read_text(encoding="utf-8")

    @server.prompt()
    def align_mount(group: str) -> str:
        """Find the center of each of mount group `group`'s scans and the
        group's sample band, and the project's tilt if it is undecided."""
        return f"""\
Align mount group {group} of the open project. Read lamino://guide/alignment
first and do not retry the methods it lists as failed validation.

1. project_info: the group's scans and what is decided; the tilt is the
   project's (geometry), one for every group. Take a full-turn scan
   (raw_range_check).
2. align_rings on it. Look at the image: closed rings or open arcs? Arcs mean
   the scan was misaligned at acquisition: report that and stop.
3. align_center_sweep from the rings center. railed: move or widen the grid;
   flat: the slices hold no sample, fix the band; ambiguous: run
   align_center_compare on the winner and rivals and judge by eye (round
   particles, not dashes in a swirl).
4. scan_decide center_px for that scan, citing the figure it was read from.
   Every other scan of the group has its own center, found on its own
   frames the same way (a full turn without rings: align_center_halves): one
   mount's scans do not share one, the energies of a series least of all.
5. If the project's tilt is undecided: align_tilt_scan at that center;
   geometry_decide tilt_deg by eye on the slices, not by the focus values.
6. Read the band (recon_preview, or volume_focus_by_z on a volume) and
   group_decide z_band.

Report each decision with the figure it cites, and what a person should
confirm."""

    @server.prompt()
    def reconstruct_group(group: str) -> str:
        """Reconstruct and export every scan of mount group `group`."""
        return f"""\
Reconstruct every scan of mount group {group} of the open project.

1. project_info: each scan needs its own center_px decided, the group its
   z_band, and the project tilt_deg; if one is missing, align it first (prompt align_mount).
2. recon_preview of one scan: check the slice and planes before the runs.
3. recon_run for each scan; follow each job with job_wait and job_result.
4. For each final volume: export_window, export_tiff16 of the band,
   export_mip, and export_bin for the 3D view.

Report the files written and anything that looked wrong."""

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tomo-pal-mcp")
    ap.add_argument(
        "--project",
        help="project.toml the tools act on, once project_open creates it if it does not exist",
    )
    a = ap.parse_args(argv)
    try:
        project = launch.existing(a.project)
    except (TomoPalError, OSError, ValueError) as e:
        ap.error(f"cannot read project {a.project}: {dispatch.message(e)}")
    load_all()
    build(project).run("stdio")
