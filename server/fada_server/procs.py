"""Stopping a process that the server started, with its children, always by its process number (never by name)"""
import os
import signal

try:
    import psutil
except ImportError:   # pragma: no cover - psutil is in requirements.txt
    psutil = None


def stop_tree(pid, force=False, ctime=None):
    """Asks the process started as `pid` (and everything it started) to stop"""
    if os.name == "posix":
        try:
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
        except OSError:
            pass
        return
    if psutil is None:
        return
    try:
        root = psutil.Process(pid)
        if ctime and abs(root.create_time() - ctime) >= 2:   # the number now belongs to another program
            return
        tree = root.children(recursive=True) + [root]
    except psutil.Error:
        return
    for p in tree:
        try:
            p.kill() if force else p.terminate()
        except psutil.Error:
            pass
