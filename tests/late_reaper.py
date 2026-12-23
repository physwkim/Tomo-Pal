"""Two tests for test_jobs.py to run, in this order, in a pytest of their
own: the first returns with its job's reaper held, and the second patches
what the reaper calls, then lets it go."""

import sys
import threading

import jobops

from tomo_pal import jobs
from tomo_pal.ops import REGISTRY

reapers, entered, release = [], threading.Event(), threading.Event()


def test_a_job_whose_reaper_is_held(project, monkeypatch):
    for o in jobops.OPS:
        monkeypatch.setitem(REGISTRY, o.name, o)
    monkeypatch.setattr(jobs, "COMMAND", [sys.executable, "-c", "raise SystemExit(1)"])
    reap = jobs._reap

    def held(proc, path):
        reapers.append(threading.current_thread())
        entered.set()
        release.wait(2)
        reap(proc, path)

    monkeypatch.setattr(jobs, "_reap", held)
    jobs.submit(project, "test.steps", {"n": 1}, "cli")
    assert entered.wait(10)


def test_the_next_test_is_not_called_by_it(monkeypatch):
    assert reapers and not any(t.is_alive() for t in reapers)
    opened = []
    monkeypatch.setattr(jobs, "Project", opened.append)
    release.set()
    for t in reapers:
        t.join(10)
    assert opened == []
