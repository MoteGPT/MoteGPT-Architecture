"""Nonblocking, OS-released advisory locks for isolated Nexus runs."""
import os
from pathlib import Path


def acquire(path):
    path=Path(path)
    if path.resolve()!=path:
        raise ValueError("Unsafe lock path")
    lock=open(path,"a+b")
    try:
        if os.name=="nt":
            import msvcrt
            if lock.tell()==0:
                lock.write(b"0");lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        return lock
    except OSError as exc:
        lock.close()
        raise RuntimeError("Another process owns this run or preparation lock") from exc
    except BaseException:
        lock.close()
        raise


def open_run(path,resume):
    """Retry clean pre-checkpoint failures; preserve any real or partial snapshot."""
    path.mkdir(parents=True,exist_ok=True)
    lock=acquire(path/"training.lock")
    try:
        latest=(path/"latest.json").is_file()
        if resume and not latest:
            raise ValueError("No resumable checkpoint")
        if not resume and latest:
            raise ValueError("Run already has a checkpoint; choose --resume or another run")
        if not resume and any(path.glob("adapter-*")):
            raise ValueError("Run has partial adapter artifacts; refusing overwrite")
        return lock
    except BaseException:
        lock.close()
        raise
