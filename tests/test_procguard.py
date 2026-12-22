"""Pool workers end when the process that started them dies without shutting the pool down (a native crash)."""
import os
import subprocess
import sys
import textwrap
import time


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_workers_end_with_their_parent(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(textwrap.dedent("""
        import concurrent.futures as cf, multiprocessing, os, sys
        from sealed_lab.procguard import watch_parent

        if __name__ == "__main__":
            ex = cf.ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"), initializer=watch_parent)
            pids = sorted({f.result() for f in [ex.submit(os.getpid) for _ in range(6)]})
            print(" ".join(map(str, pids)), flush=True)
            os._exit(3)                       # die like a native crash: no pool shutdown
    """), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=120)
    pids = [int(p) for p in out.stdout.split()]
    assert out.returncode == 3 and pids, out.stderr
    deadline = time.time() + 20
    while time.time() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.5)
    assert not any(_alive(p) for p in pids)


def test_helpers_start_with_one_thread_and_the_environment_comes_back(monkeypatch):
    from sealed_lab import procguard as G

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "5")
    monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
    with G.helper_env():
        assert os.environ["OPENBLAS_NUM_THREADS"] == os.environ["POLARS_MAX_THREADS"] == "1"
        with G.helper_env(polars=3):
            assert os.environ["POLARS_MAX_THREADS"] == "3" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"                      # (the first one is still open)
        env = G.plain_env()                                                    # a calculation started meanwhile keeps its threads
        assert env["OPENBLAS_NUM_THREADS"] == "5" and "POLARS_MAX_THREADS" not in env
    assert os.environ["OPENBLAS_NUM_THREADS"] == "5" and "POLARS_MAX_THREADS" not in os.environ


def test_a_pool_that_stopped_working_is_noticed(monkeypatch):
    from sealed_lab import procguard as G

    class Ex:
        _processes = {1: None, 2: None}

    used = [0.0]
    monkeypatch.setattr(G, "cpu_seconds", lambda pids: used[0])
    w = G.PoolWatch(Ex(), every=0.0, looks=3)
    for _ in range(10):                                   # busy helpers
        used[0] += 1.0
        assert not w.stalled()
    assert [w.stalled() for _ in range(3)] == [False, False, True]
    monkeypatch.setattr(G, "cpu_seconds", lambda pids: None)
    assert not G.PoolWatch(Ex(), every=0.0, looks=0).stalled()                # cannot tell: never stops the work


def test_cpu_seconds_of_this_process():
    from sealed_lab import procguard as G

    a = G.cpu_seconds([os.getpid()])
    t = time.time()
    while time.time() - t < 0.4:
        sum(range(1000))
    b = G.cpu_seconds([os.getpid()])
    assert a is None or b - a > 0.1


def test_a_deck_build_goes_on_when_its_helpers_stop_answering(monkeypatch):
    """The helpers never answer: their tasks are done in the app's own process, and the pool is stopped."""
    import concurrent.futures as cf

    from sealed_lab.deck import families as F

    class Ex:
        _processes: dict = {}

        def submit(self, fn, *a):
            return cf.Future()                             # never finished

    stopped = []
    monkeypatch.setattr(F, "PoolWatch", lambda ex: type("W", (), {"stalled": lambda self: True})())
    monkeypatch.setattr(F, "shutdown_pool", lambda kill=False: stopped.append(kill))
    monkeypatch.setattr(F, "run_task", lambda st, task, cancel=None: [task])
    r = F._Runner.__new__(F._Runner)
    r.st, r.cancel, r.ex, r.job, r._held = None, None, Ex(), {}, False
    seen = []
    assert r.map([("a",), ("b",), ("c",)], lambda d, n: seen.append((d, n))) == [[("a",)], [("b",)], [("c",)]]
    assert stopped == [True]


def test_a_fit_ends_with_a_reason_when_its_helpers_stop_answering(monkeypatch):
    import pytest

    from sealed_lab.model import glm

    monkeypatch.setattr(glm, "PoolWatch", lambda ex: type("W", (), {"stalled": lambda self: True})())
    with pytest.raises(RuntimeError, match="stopped responding"):
        list(glm.run_parallel(time.sleep, [30, 30], n_jobs=2))
