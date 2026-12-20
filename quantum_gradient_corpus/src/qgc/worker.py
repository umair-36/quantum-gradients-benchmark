"""Persistent local evaluator. The parent owns a wall-clock deadline per case."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time


MEMORY_LIMIT = 1536 * 1024 * 1024
MESSAGE_LIMIT = 64 * 1024


def _memory_limit():
    if os.name != "nt":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
        return
    from ctypes import wintypes as wt
    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
            ("limit_flags", wt.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_process_limit", wt.DWORD),
            ("affinity", ctypes.c_size_t), ("priority_class", wt.DWORD), ("scheduling_class", wt.DWORD),
        ]
    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits), ("io_counters", ctypes.c_ulonglong * 6),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t),
        ]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.basic.limit_flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_memory = MEMORY_LIMIT
    if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise OSError(ctypes.get_last_error(), "could not configure worker limit")
    if not kernel.AssignProcessToJobObject(job, wt.HANDLE(-1)):
        raise OSError(ctypes.get_last_error(), "could not apply worker limit")
    # This raw kernel handle lives for the lifetime of this process.


def _guard(event, args):
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.startfile"):
        raise PermissionError("network and external execution disabled in evaluator")
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.path.basename(os.fsdecode(args[0])).casefold()
        if name == ".env" or name.startswith(".env."):
            raise PermissionError("credential file disabled in evaluator")


def _emit(message):
    print(json.dumps(message, allow_nan=False, separators=(",",":")), flush=True)


def _serve():
    _memory_limit()
    sys.addaudithook(_guard)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pennylane
    from qgc.engine import check_case
    _emit({"ready": True, "pennylane": pennylane.__version__})
    for line in sys.stdin:
        if len(line) > MESSAGE_LIMIT:
            _emit({"error_type":"OversizedRequest"})
            continue
        try:
            request = json.loads(line)
            result = check_case(request["source"],request["candidate"],request["assignment"])
            _emit(result)
        except Exception as exc:
            _emit({"error_type": type(exc).__name__})


def _read_lines(stream, inbox):
    try:
        for line in stream:
            inbox.put(json.loads(line))
    except (ValueError, OSError):
        pass
    finally:
        inbox.put(None)


class CaseWorker:
    def __init__(self, timeout=30):
        self.timeout = timeout
        self.process = None
        self.scratch = None

    def _start(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="qgc-evaluator-")
        scratch = self.scratch.name
        env = {k:os.environ[k] for k in ("SystemRoot","WINDIR","SystemDrive","PATH","PATHEXT") if k in os.environ}
        env.update(HOME=scratch, USERPROFILE=scratch, APPDATA=scratch, LOCALAPPDATA=scratch,
                   TMP=scratch, TEMP=scratch, TMPDIR=scratch, MPLCONFIGDIR=scratch, MPLBACKEND="Agg",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        self.inbox = queue.Queue()
        self.process = subprocess.Popen([sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve())],
            cwd=scratch, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=_read_lines, args=(self.process.stdout,self.inbox), daemon=True).start()
        try:
            hello = self.inbox.get(timeout=60)
        except queue.Empty:
            hello = None
        if not hello or not hello.get("ready"):
            self.close()
            raise RuntimeError("isolated evaluator failed to initialize: "+str(hello.get("error_type") if hello else "worker exited"))

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            for pipe in (self.process.stdin,self.process.stdout):
                pipe.close()
            self.process = None
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None

    def check(self, source, candidate, assignment):
        request = json.dumps(dict(source=source,candidate=candidate,assignment=assignment),
                             allow_nan=False, separators=(",",":")) + "\n"
        if len(request) > MESSAGE_LIMIT:
            raise ValueError("request exceeds circuit limit")
        if self.process is None:
            self._start()
        start = time.perf_counter()
        try:
            self.process.stdin.write(request)
            self.process.stdin.flush()
            result = self.inbox.get(timeout=self.timeout)
            if result and "label" in result:
                return result
            reason = result.get("error_type","WorkerExit") if result else "WorkerExit"
        except queue.Empty:
            reason = "CaseTimeout"
        except OSError:
            reason = "WorkerExit"
        self.close()
        return dict(label="execution_error", error_type=reason, expected_value=None, expected_gradient=None,
                    observed_value=None, observed_gradient=None, forward_status="unchecked", derivative_status="unchecked",
                    support_status="unchecked", confirmation_status="unchecked", runtime_seconds=time.perf_counter()-start)


if __name__ == "__main__":
    try:
        _serve()
    except Exception as exc:
        _emit({"ready":False, "error_type":type(exc).__name__, "errno":getattr(exc,"errno",None)})
