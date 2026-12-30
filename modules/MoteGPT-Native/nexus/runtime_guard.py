"""Read-only explicit reuse of a known original Windows virtual environment.

This is an operational identity/layout check for a trusted installed Python,
not a sandbox for hostile .pth/startup hooks, binary packages, or concurrent
edits. Never relocates, installs, activates, or writes to the original env.
"""
import importlib.machinery
import importlib.metadata
import os
from pathlib import Path
import re
import stat
import sys


VERSIONS={"torch":"2.11.0+cu128","tokenizers":"0.23.3","psutil":"7.2.2","numpy":"2.4.6"}
REPARSE=0x400


def ordinary(path,*,directory):
    p=Path(path)
    if not p.is_absolute() or p.resolve()!=p or any(x in (".","..") for x in p.parts):
        raise ValueError(f"External runtime path must be absolute, canonical and nonlinked: {p}")
    # lstat every existing component; Windows junctions/reparse points can
    # survive simpler is_symlink checks. A file hardlink is not accepted.
    chain=[*reversed(p.parents),p]
    for child in chain:
        info=child.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&REPARSE:
            raise ValueError(f"External runtime linked/reparse component: {child}")
        is_dir=directory or child!=p
        if (is_dir and not stat.S_ISDIR(info.st_mode)) or (not is_dir and (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1)):
            raise ValueError(f"External runtime path type/ownership differs: {child}")
    return p


def cfg_read(path):
    path=ordinary(path,directory=False)
    info=path.stat()
    if not 0<info.st_size<=16384:raise ValueError("Invalid pyvenv.cfg size")
    with path.open("rb") as f:
        opened=os.fstat(f.fileno())
        if (opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns)!=(info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns):
            raise ValueError("pyvenv.cfg changed before read")
        raw=f.read(16385)
        if len(raw)!=info.st_size or os.fstat(f.fileno()).st_mtime_ns!=opened.st_mtime_ns:
            raise ValueError("pyvenv.cfg changed during read")
    out={}
    for line in raw.decode("utf-8-sig",errors="strict").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):continue
        key,sep,value=line.partition("=");key=key.strip().lower();value=value.strip()
        if not sep or not key or key in out or not value:raise ValueError("Malformed/duplicate pyvenv.cfg field")
        out[key]=value
    return out


def _spec(name,paths,find_spec):
    result=find_spec(name,paths)
    if result is None:raise ValueError(f"Missing verified runtime module: {name}")
    return result


def package_origin(name,paths,site,find_spec):
    expected=ordinary(site/name/"__init__.py",directory=False)
    spec=_spec(name,paths,find_spec)
    if not spec.origin or Path(spec.origin).absolute()!=expected:
        raise ValueError(f"Runtime package {name} is shadowed/outside selected .win")
    locations=list(spec.submodule_search_locations or ())
    if [Path(s).absolute() for s in locations]!=[expected.parent]:
        raise ValueError(f"Runtime package {name} has unexpected search paths")
    return str(expected)


def imported_origin(module,expected):
    if Path(getattr(module,"__file__","")).absolute()!=Path(expected):
        raise ValueError(f"Imported package {getattr(module,'__name__','?')} differs from verified origin")


def validate(experiment,original,*,system=sys,cwd=None,find_spec=None,distribution=None):
    """Strict external `.win` identity; no imports of model/runtime packages.

    Test hooks inject an artificial Windows interpreter/layout only. The real
    CLI uses immutable defaults and actual sys/cwd/package metadata.
    """
    if system.platform!="win32":raise ValueError("Explicit external runtime is Windows-only")
    experiment=ordinary(experiment,directory=True);original=ordinary(original,directory=True)
    if original==experiment or original.parent!=experiment.parent:
        raise ValueError("External runtime must be a distinctly selected original sibling project")
    if os.name=="nt" and (not re.fullmatch(r"[A-Za-z]:",original.drive) or original.drive!=experiment.drive):
        raise ValueError("External runtime must be on the same local Windows drive")
    if Path(cwd if cwd is not None else Path.cwd()).absolute()!=experiment:
        raise ValueError("Working directory must be the verified experimental root")
    env=ordinary(original/".win",directory=True)
    scripts=ordinary(env/"Scripts",directory=True)
    executable=ordinary(scripts/"python.exe",directory=False)
    site=ordinary(env/"Lib"/"site-packages",directory=True)
    if (Path(system.executable).absolute()!=executable or Path(system.prefix).absolute()!=env or
        Path(system.exec_prefix).absolute()!=env):
        raise ValueError("Actual executable/prefix are not the explicitly selected original .win")
    if tuple(system.version_info[:2])!=(3,11) or system.maxsize<2**32:
        raise ValueError("External runtime requires the pinned Windows Python 3.11 x64")
    if not (system.flags.dont_write_bytecode and system.flags.ignore_environment and system.flags.no_user_site and system.flags.utf8_mode):
        raise ValueError("External runtime requires -E -s -B -X utf8")
    cache=Path(system.pycache_prefix) if system.pycache_prefix else None
    if cache is None or not cache.is_absolute() or cache==experiment or not cache.is_relative_to(experiment) or cache.exists() or cache.is_symlink() or cache.resolve()!=cache:
        raise ValueError("External runtime requires a nonexistent isolated experiment-local pycache_prefix")
    ordinary(cache.parent,directory=True)
    cfg=cfg_read(env/"pyvenv.cfg")
    if cfg.get("include-system-site-packages","").lower()!="false":
        raise ValueError("External runtime may not expose system site-packages")
    home=ordinary(Path(cfg.get("home","")),directory=True)
    if (Path(system.base_prefix).absolute()!=home or Path(system.base_exec_prefix).absolute()!=home or
        home.is_relative_to(original) or home.is_relative_to(experiment)):
        raise ValueError("Base interpreter does not match pyvenv.cfg home")
    base_executable=ordinary(home/"python.exe",directory=False)
    if Path(system._base_executable).absolute()!=base_executable:
        raise ValueError("Actual base executable differs from pyvenv.cfg")
    if "version" in cfg and not re.fullmatch(r"3\.11(?:\.[0-9]+)?",cfg["version"]):
        raise ValueError("pyvenv.cfg Python version differs from supported 3.11")
    # Typical Windows venv: root, python311.zip, DLLs, Lib, base root,
    # selected venv and package-owned .pth directories. Never accept another
    # project root, user/site directory, arbitrary PYTHONPATH or base site.
    if not system.path or Path(system.path[0] or experiment).absolute()!=experiment:
        raise ValueError("Experimental root must be the first module search path")
    paths=[]
    stdlib={home,home/"python311.zip",home/"DLLs",home/"Lib"}
    for entry in system.path:
        if not isinstance(entry,str):raise ValueError("Unexpected interpreter search path type")
        p=Path(entry or experiment)
        if not p.is_absolute() or p.resolve()!=p:
            raise ValueError("Noncanonical interpreter search path")
        if p==experiment or p in stdlib or p.is_relative_to(env):
            if p.exists():ordinary(p,directory=p.is_dir())
            elif p!=home/"python311.zip" and not p.is_relative_to(env):
                raise ValueError(f"Missing standard module directory {p}")
            paths.append(str(p));continue
        raise ValueError(f"Unexpected interpreter search path outside approved roots: {p}")
    if str(site) not in paths:raise ValueError("Selected .win site-packages is not on actual search path")
    find_spec=find_spec or importlib.machinery.PathFinder.find_spec
    distribution=distribution or importlib.metadata.distribution
    origins={}
    for name,version in VERSIONS.items():
        origins[name]=package_origin(name,paths,site,find_spec)
        if name in getattr(system,"modules",{}):imported_origin(system.modules[name],origins[name])
        dist=distribution(name)
        if dist.version!=version or Path(dist.locate_file("")).absolute()!=site:
            raise ValueError(f"External runtime {name} distribution must match pinned {version} in selected .win")
    # The v2 namespace must not silently resolve to a regular venv package.
    for name in ("nexus","nexus_state","v25","v2","checkpoint_contract","model","kernels100"):
        spec=_spec(name,paths,find_spec)
        if name=="v2":
            if spec.origin is not None or [Path(s).absolute() for s in spec.submodule_search_locations or ()]!=[experiment/"v2"]:
                raise ValueError("Reviewed v2 namespace is shadowed")
        else:
            expected=experiment/(name+".py" if name in ("checkpoint_contract","model","kernels100") else name+"/__init__.py")
            if not spec.origin or Path(spec.origin).absolute()!=expected:
                raise ValueError(f"Reviewed source module {name} is shadowed")
            if name in getattr(system,"modules",{}):imported_origin(system.modules[name],expected)
            if name in ("nexus","nexus_state","v25") and [Path(x).absolute() for x in spec.submodule_search_locations or ()]!=[expected.parent]:
                raise ValueError(f"Unexpected reviewed source package paths: {name}")
    return {"runtime_mode":"external-original-win","runtime_root":str(original),"interpreter":str(executable),
            "site_packages":str(site),"package_origins":origins,"pinned_package_versions":dict(VERSIONS),
            "base_interpreter":str(base_executable),"working_directory":str(experiment),
            "launcher_interpreter_matches":True,"scope":"trusted existing runtime identity/import layout; no package installation or runtime relocation"}
