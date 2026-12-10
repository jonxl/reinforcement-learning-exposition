"""Native Windows OS services used by the existing benchmark orchestration.

Imported only on Windows. Learning code, random streams and data formats do not
depend on this module. Private resident memory is a conservative admission credit:
shared pages are never credited more than once across worker processes.
"""
import ctypes
from ctypes import wintypes
import errno


def lock_exclusive(stream):
    """Nonblocking exclusive byte lock; released when the file is closed."""
    import msvcrt
    position = stream.tell()
    try:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise BlockingIOError('Another process owns the comparison lock') from exc
        raise
    finally:
        stream.seek(position)


def available_memory():
    import psutil
    memory = psutil.virtual_memory()
    return memory.available, memory.total


def resident_bytes(pid):
    import psutil
    try:
        return psutil.Process(pid).memory_info().rss
    except psutil.Error:
        return 0


def descendant_pids(pid):
    import psutil
    try:
        return {pid, *(p.pid for p in psutil.Process(pid).children(recursive=True))}
    except psutil.Error:
        return {pid}


def private_tree_memory(pid):
    import psutil
    total = 0
    for child in descendant_pids(pid):
        try:
            total += psutil.Process(child).memory_full_info().uss
        except psutil.Error:
            pass  # Missing measurements retain the uncredited reservation.
    return total


def worker_job():
    """Keep this handle alive until worker exit; the OS then kills descendants.

    A Job Object handles normal exit, crashes and forced cancellation alike.
    Failure is explicit rather than leaving compiler children running unnoticed.
    Linux workers retain their existing process-group lifecycle instead.
    """
    class BasicLimits(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                    ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t),
                    ('max_working_set', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
                    ('scheduling', wintypes.DWORD)]

    class Counters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in
                    ('reads', 'writes', 'other', 'read_bytes', 'write_bytes', 'other_bytes')]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('basic', BasicLimits), ('io', Counters),
                    ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
                    ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.SetInformationJobObject.restype = wintypes.BOOL
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.AssignProcessToJobObject.restype = wintypes.BOOL
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not api.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not api.AssignProcessToJobObject(handle, api.GetCurrentProcess())):
        error = ctypes.get_last_error()
        api.CloseHandle(handle)
        raise ctypes.WinError(error)
    return handle  # Deliberately OS-owned until process exit, not closed early.
