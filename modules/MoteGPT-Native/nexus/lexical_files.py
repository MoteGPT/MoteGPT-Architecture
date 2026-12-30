"""Bounded explicit file reads only. Never list/scan directories or write a file.
The handle-opening approach follows the separately reviewed Morning PatchGuard.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import unicodedata

WINDOWS=os.name=="nt"
REPARSE=0x400
DEVICE=re.compile(r"(?i)(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]|CONIN\$|CONOUT\$)(?:[.]|$)")


def safe_leaf(s):
    return (type(s) is str and s not in ("",".","..") and not s.endswith(("."," ")) and not DEVICE.match(s)
            and not any(unicodedata.category(c).startswith("C") or c in "\u2028\u2029" or c in '<>:"/\\|?*' for c in s))


def relative_parts(path):
    if type(path) is not str or len(path)>512:
        raise ValueError("Selected path must be a bounded relative string")
    parts=path.split("/")
    if not 1<=len(parts)<=16 or not all(safe_leaf(x) for x in parts):
        raise ValueError("Absolute/ambiguous/traversing selected path; use relative '/' components")
    return tuple(parts)


def absolute(raw):
    if type(raw) is str and not raw.strip():raise ValueError("Explicit nonempty source root required")
    p=Path(raw)
    if ".." in p.parts:
        raise ValueError("Traversal in explicit root")
    if WINDOWS and ((p.drive and not re.fullmatch(r"[A-Za-z]:",p.drive)) or
                    ((p.drive or p.root) and not p.is_absolute())):
        raise ValueError("Only ordinary local Windows drive paths")
    p=p.absolute()
    if WINDOWS and not re.fullmatch(r"[A-Za-z]:",p.drive):
        raise ValueError("Only ordinary local Windows drive paths")
    if not all(safe_leaf(x) for x in p.parts[1:]):
        raise ValueError("Unsafe explicit root path component")
    return p


def ordinary_windows_attributes(attributes,*,directory):
    return not attributes&REPARSE and bool(attributes&0x10)==directory


if WINDOWS:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    ker=ctypes.WinDLL("kernel32",use_last_error=True)
    create=ker.CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                     wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    close=ker.CloseHandle
    close.argtypes=[wintypes.HANDLE];close.restype=wintypes.BOOL
    attrs=ker.GetFileInformationByHandleEx
    attrs.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
    attrs.restype=wintypes.BOOL
    filetype=ker.GetFileType
    filetype.argtypes=[wintypes.HANDLE];filetype.restype=wintypes.DWORD

    class AttributeTag(ctypes.Structure):
        _fields_=[("FileAttributes",wintypes.DWORD),("ReparseTag",wintypes.DWORD)]

    def win_open(path,directory):
        # Read-only sharing: retain opened ancestors without write/delete sharing.
        h=create(str(path),0x81 if directory else 0x80000000,1,None,3,0x02200000,None)
        if h is None or h==ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_last_error(),f"Cannot safely open selected path {path.name!r}")
        try:
            a=AttributeTag()
            if not attrs(h,9,ctypes.byref(a),ctypes.sizeof(a)):
                raise OSError(ctypes.get_last_error(),"Cannot inspect opened selected handle")
            if filetype(h)!=1 or not ordinary_windows_attributes(a.FileAttributes,directory=directory):
                raise ValueError("Source path contains a reparse point or non-disk/wrong path type")
            return h
        except BaseException:
            close(h)
            raise


@dataclass(frozen=True)
class SafeDir:
    path:Path
    handle:int

    @contextmanager
    def child(self,name):
        if not safe_leaf(name):
            raise ValueError("Unsafe selected path component")
        p=self.path/name
        if WINDOWS:
            h=win_open(p,True)
            try:yield SafeDir(p,h)
            finally:close(h)
        else:
            h=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=self.handle)
            try:yield SafeDir(p,h)
            finally:os.close(h)

    def read(self,name,max_bytes):
        if not safe_leaf(name):raise ValueError("Unsafe selected source filename")
        if WINDOWS:
            h=win_open(self.path/name,False)
            try:fd=msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY)
            except BaseException:close(h);raise
        else:
            initial=os.stat(name,dir_fd=self.handle,follow_symlinks=False)
            if not stat.S_ISREG(initial.st_mode) or initial.st_nlink!=1:
                raise ValueError("Selected source must be a regular, nonlinked file")
            fd=os.open(name,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW,dir_fd=self.handle)
        try:
            a=os.fstat(fd)
            if not WINDOWS and (initial.st_dev,initial.st_ino,initial.st_size,initial.st_mtime_ns,initial.st_ctime_ns)!=(
                    a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns):
                raise ValueError("Selected path changed while opening")
            if (not stat.S_ISREG(a.st_mode) or a.st_nlink!=1 or getattr(a,"st_file_attributes",0)&REPARSE
                    or not 0<=a.st_size<=max_bytes):
                raise ValueError("Selected source file type/link/size rejected")
            with os.fdopen(fd,"rb",closefd=False) as f:data=f.read(max_bytes+1)
            b=os.fstat(fd)
            if (len(data)>max_bytes or len(data)!=a.st_size or a.st_size!=b.st_size
                    or a.st_mtime_ns!=b.st_mtime_ns or a.st_ctime_ns!=b.st_ctime_ns):
                raise ValueError("Selected source changed while reading or exceeded bounds")
            return data,(a.st_dev,a.st_ino)
        finally:os.close(fd)


@contextmanager
def directory(root):
    p=absolute(root)
    anchor=Path(p.anchor)
    if WINDOWS:h=win_open(anchor,True)
    else:
        if not all(hasattr(os,n) for n in ("O_DIRECTORY","O_NOFOLLOW")):
            raise ValueError("OS lacks required no-follow path traversal")
        h=os.open(anchor,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        d=SafeDir(anchor,h)
        with ExitStack() as stack:
            for part in p.parts[1:]:d=stack.enter_context(d.child(part))
            yield d
    finally:
        if WINDOWS:close(h)
        else:os.close(h)


def read_explicit(root,paths,*,max_files,max_file_bytes,max_total_bytes):
    """No os.listdir, glob, traversal, or inferred paths. Each selected file read once."""
    if not (type(max_files) is int and 1<=max_files<=16 and
            type(max_file_bytes) is int and 1<=max_file_bytes<=512*1024 and
            type(max_total_bytes) is int and 1<=max_total_bytes<=2*1024**2):
        raise ValueError("File-selection bounds exceed hard safe limits")
    if type(paths) not in (list,tuple) or not 1<=len(paths)<=max_files:
        raise ValueError("Select an explicit bounded nonempty file list")
    parts=[relative_parts(p) for p in paths]
    if len({p.casefold() for p in paths})!=len(paths):
        raise ValueError("Duplicate/case-fold colliding selected path")
    data=[];seen=set();total=0
    with directory(root) as d:
        for path,components in sorted(zip(paths,parts)):
            parent=d
            with ExitStack() as stack:
                for part in components[:-1]:
                    parent=stack.enter_context(parent.child(part))
                blob,identity=parent.read(components[-1],min(max_file_bytes,max_total_bytes-total))
            if identity in seen:
                raise ValueError("Two selected paths identify the same physical file")
            seen.add(identity);total+=len(blob);data.append((path,blob))
    return tuple(data)
