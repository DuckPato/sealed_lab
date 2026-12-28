"""Worker processes end with the process that started them.

A pool worker normally ends when its executor shuts down, but if the app dies (a native crash, the task manager) its workers
stayed alive, each holding a few hundred MB, and every later crash added more. `watch_parent` (a pool `initializer`) starts a
thread in the worker that waits on the parent process and ends the worker when it is gone.

`helper_env` starts workers with one thread per math library: OpenBLAS reserves memory for every core in every process, so 12 helpers of
the deck builder held 9 GB (781 MB each; 74 MB this way) without ever using those threads.  `PoolWatch` notices a pool that has stopped
working (seen once with the memory of the PC used up: its helpers idle, its tasks never answered), so that nothing waits forever.
"""
from __future__ import annotations

import multiprocessing
import os
import threading
import time
from contextlib import contextmanager

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "NUMEXPR_NUM_THREADS")
STALLED = "The helper processes stopped responding (the computer may be out of memory). Close other programs and try again."


class Stalled(RuntimeError):
    """The helper processes stopped (`STALLED`): the computer's state, not the data, is the reason."""

    def __init__(self, msg: str = STALLED):
        super().__init__(msg)


_ENV_LOCK = threading.Lock()
_ENV: dict = {"depth": 0, "saved": {}}


def _wait_and_exit(parent) -> None:
    parent.join()
    os._exit(1)


def process_alive(pid: int) -> bool:
    """Whether process `pid` is still running (True when it cannot be told)."""
    try:
        if os.name == "nt":
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00100000, False, int(pid))          # SYNCHRONIZE
            if not h:
                return False
            try:
                return k32.WaitForSingleObject(h, 0) == 0x102         # WAIT_TIMEOUT: not signalled = alive
            finally:
                k32.CloseHandle(h)
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:  # noqa: BLE001 - never cancel a calculation over a failed probe
        return True


def watch_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=_wait_and_exit, args=(parent,), name="watch-parent", daemon=True).start()


@contextmanager
def helper_env(polars: int = 1):
    """Processes started inside get one thread per math library (`polars`: threads for Polars).  This process is not affected: its libraries
    read the variables when they were loaded.  May overlap between threads; the last one out puts the variables back."""
    with _ENV_LOCK:
        if _ENV["depth"] == 0:
            _ENV["saved"] = {k: os.environ.get(k) for k in THREAD_VARS}
        _ENV["depth"] += 1
        for k in THREAD_VARS:
            os.environ[k] = "1"
        os.environ["POLARS_MAX_THREADS"] = str(max(1, int(polars)))
    try:
        yield
    finally:
        with _ENV_LOCK:
            _ENV["depth"] -= 1
            if _ENV["depth"] == 0:
                for k, v in _ENV["saved"].items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


def plain_env() -> dict[str, str]:
    """The environment for a process that does its own heavy work (a calculation), also while `helper_env` is open somewhere."""
    with _ENV_LOCK:
        env = dict(os.environ)
        if _ENV["depth"]:
            for k, v in _ENV["saved"].items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env


def cpu_seconds(pids) -> float | None:
    """Processor time used so far by the living processes among `pids`; None when it cannot be read."""
    total = 0.0
    try:
        if os.name == "nt":
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = ctypes.c_void_p
            t = [ctypes.c_ulonglong() for _ in range(4)]
            for pid in pids:
                h = k32.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
                if not h:
                    continue
                try:
                    if k32.GetProcessTimes(ctypes.c_void_p(h), *[ctypes.byref(x) for x in t]):
                        total += (t[2].value + t[3].value) / 1e7
                finally:
                    k32.CloseHandle(ctypes.c_void_p(h))
            return total
        tick = os.sysconf("SC_CLK_TCK")
        for pid in pids:
            try:
                with open(f"/proc/{int(pid)}/stat", encoding="utf-8", errors="replace") as fh:
                    f = fh.read().rsplit(")", 1)[1].split()
            except FileNotFoundError:
                if not os.path.isdir("/proc/self"):
                    return None
                continue
            total += (int(f[11]) + int(f[12])) / tick
        return total
    except Exception:  # noqa: BLE001 - a failed probe never stops the work
        return None


class PoolWatch:
    """`stalled()` is True once the helpers of a pool with waiting tasks used no processor time in `looks` looks in a row, `every` seconds
    apart (looks are counted, not the clock: the time a computer sleeps does not count)."""

    def __init__(self, ex, every: float = 5.0, looks: int = 12):
        self.ex, self.every, self.looks = ex, every, looks
        self._next = time.monotonic() + every
        self._cpu: float | None = None
        self._still = 0

    def stalled(self) -> bool:
        now = time.monotonic()
        if now < self._next:
            return False
        self._next = now + self.every
        cpu = cpu_seconds(list(getattr(self.ex, "_processes", None) or {}))
        if cpu is None:
            return False
        if self._cpu is not None and abs(cpu - self._cpu) < 0.05:
            self._still += 1
        else:
            self._still = 0
        self._cpu = cpu
        return self._still >= self.looks

    def stop(self) -> None:
        """End the helpers (a stopped pool would otherwise be waited for when it is shut down)."""
        for p in list((getattr(self.ex, "_processes", None) or {}).values()):
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass
