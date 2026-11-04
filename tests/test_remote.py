"""The GUI's socket without the GUI: which GUI serves a project, and what a
call gets back."""

import socket

import numpy as np
import pytest

from lamino_pal import LaminoPalError, remote
from lamino_pal.artifacts import load_h5
from lamino_pal.calls import calls_dir
from lamino_pal.ops.raw import MeanResult


def test_one_gui_serves_a_project_until_it_closes(tmp_path):
    p = tmp_path / "project.toml"
    with pytest.raises(remote.NoGui, match="no Lamino-Pal GUI is open on"):
        remote.call(p, "state")
    first = remote.Server(p, lambda cmd, args: ["first", cmd, args])
    second = remote.Server(p, lambda cmd, args: ["second", cmd, args])
    assert first.serving and not second.serving
    assert remote.call(p, "show_tab", {"tab": "Align"}) == ["first", "show_tab", {"tab": "Align"}]
    first.close()
    with pytest.raises(remote.NoGui):
        remote.call(p, "state")
    third = remote.Server(p, lambda cmd, args: "third")
    try:
        assert third.serving and remote.call(p, "state") == "third"
    finally:
        third.close()


# A Windows GUI serves a named pipe, which goes with its process.
@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix sockets")
def test_a_dead_guis_socket_is_taken_over(tmp_path):
    p = tmp_path / "project.toml"
    sock, _ = remote._paths(p)
    # Bound and never removed, as a GUI that died leaves it.
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock))
    s.close()
    with pytest.raises(remote.NoGui):
        remote.call(p, "state")
    server = remote.Server(p, lambda cmd, args: cmd)
    try:
        assert remote.call(p, "state") == "state"
    finally:
        server.close()
    assert not sock.exists()


def test_a_commands_error_reaches_the_caller(tmp_path):
    p = tmp_path / "project.toml"

    def handle(cmd, args):
        if cmd == "refuse":
            raise LaminoPalError("no tab Foo")
        return {}[cmd]

    server = remote.Server(p, handle)
    try:
        with pytest.raises(LaminoPalError, match="^no tab Foo$"):
            remote.call(p, "refuse")
        with pytest.raises(LaminoPalError, match="^KeyError: 'other'$"):
            remote.call(p, "other")
    finally:
        server.close()


def test_a_result_reaches_the_gui_with_its_arrays_and_leaves_no_file(project):
    r = MeanResult(n=2, shape=(2, 3), window=(0.0, 5.0)).with_arrays(mean=np.arange(6.0).reshape(2, 3))
    remote.show(project, "raw.mean_projection", {"tag": "s"}, r)
    seen = []

    def handle(cmd, args):
        seen.append((cmd, args, load_h5(args["arrays"])[1]))
        if len(seen) == 2:
            raise LaminoPalError("drawing failed")
        return True

    server = remote.Server(project.path, handle)
    try:
        remote.show(project, "raw.mean_projection", {"tag": "s"}, r)
        # The call stands whatever the GUI made of it.
        remote.show(project, "raw.mean_projection", {"tag": "s"}, r)
    finally:
        server.close()
    (cmd, args, arrays), _ = seen
    assert cmd == "show" and args.pop("arrays")
    assert args == {"op": "raw.mean_projection", "params": {"tag": "s"}, "result": r.model_dump(mode="json")}
    np.testing.assert_array_equal(arrays["mean"], r.arrays["mean"])
    assert list(calls_dir(project).iterdir()) == []
