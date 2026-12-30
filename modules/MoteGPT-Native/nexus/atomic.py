"""Unique same-directory temporary files, fsync, atomic replace and immutable digest."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import torch


def _install(path,writer):
    path=Path(path).absolute()
    if path.parent.resolve()!=path.parent or path.is_symlink():
        raise ValueError("Unsafe atomic output path")
    fd,name=tempfile.mkstemp(prefix=path.name+".",suffix=".pending",dir=path.parent)
    temp=Path(name)
    if temp.parent!=path.parent:
        os.close(fd)
        raise ValueError("Unexpected temporary path")
    try:
        with os.fdopen(fd,"wb") as file:
            writer(file)
            file.flush()
            os.fsync(file.fileno())
        with temp.open("rb") as file:
            digest=hashlib.file_digest(file,"sha256").hexdigest()
        for attempt in range(3):
            try:
                os.replace(temp,path)
                break
            except PermissionError:
                if attempt==2:
                    raise
                time.sleep(.15)
        if os.name!="nt":
            d=os.open(path.parent,os.O_RDONLY)
            try: os.fsync(d)
            finally: os.close(d)
        return digest
    finally:
        if temp.exists():
            temp.unlink()


def torch_state(path,state):
    return _install(path,lambda file:torch.save(state,file))


def json_state(path,state):
    payload=json.dumps(state,indent=2,allow_nan=False).encode("utf-8")
    return _install(path,lambda file:file.write(payload))
