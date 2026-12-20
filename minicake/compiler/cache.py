"""Linux H200 local binary cache. Never store live data, runtime plans, profiles or validation status."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import perf_counter
from .api import lower

FLAGS = ("-O3","-std=c++17","-gencode=arch=compute_90a,code=sm_90a",
         "--shared","-Xcompiler=-fPIC","-Xptxas=-v")
ABI = "minicake.sm90a.2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(args, cwd=None):
    p = subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed ({p.returncode})\n{p.stdout[-4000:]}")
    return p.stdout


@lru_cache(1)
def identity():
    result = {}
    for name in ("nvcc","ptxas","cuobjdump","g++"):
        path = Path(shutil.which(name) or name).resolve(strict=True)
        result[name] = [str(path), path.stat().st_mtime_ns, run([str(path),"--version"]).strip()]
    root = Path(result["nvcc"][0]).parents[1]
    for rel in ("include/cuda.h","include/cuda_runtime.h","include/cub/version.cuh","lib64/libcudart_static.a"):
        f = root / rel
        if f.exists():
            result[rel] = digest(f.read_bytes())
    result["env"] = {k:os.getenv(k) for k in ("CPATH","CPLUS_INCLUDE_PATH","LIBRARY_PATH",
                         "NVCC_PREPEND_FLAGS","NVCC_APPEND_FLAGS","NVCC_CCBIN")}
    return result


def resources(log,sass):
    words = re.findall(r'/\* 0x([0-9a-fA-F]{16}) \*/',sass)
    if not words:
        raise RuntimeError("cuobjdump produced no instruction encodings")
    def peak(pattern):
        return max(map(int,re.findall(pattern,log)),default=0)
    ops = re.findall(r'/\*[0-9a-fA-F]+\*/\s+(?:@!?P\w+\s+)?([A-Z0-9_]+)',sass)
    return dict(reg=peak(r"Used (\d+) registers"), spill=peak(r"(\d+) bytes spill stores")+
                peak(r"(\d+) bytes spill loads"), words=len(words),
                static_shared=peak(r"(\d+) bytes smem"),stack=peak(r"(\d+) bytes stack frame"),
                warnings=sorted(set(re.findall(r"C75\d\d",log))),
                sass_sha256=digest("".join(words).encode()), instructions=len(ops),
                opcodes={k:ops.count(k) for k in sorted(set(ops))})


@dataclass(frozen=True)
class Artifact:
    module: object
    path: Path
    key: str
    hit: bool
    seconds: float
    stats: dict
    build_s: float=0.
    sass_s: float=0.


class Cache:
    def __init__(self,root=".cache/minicake",track="default"):
        if not re.fullmatch("[A-Za-z0-9_-]+",track):
            raise ValueError("invalid cache namespace")
        self.root = Path(root).resolve()/track

    def compile(self,p,**kw):
        return self.build(lower(p,**kw))

    def build(self,m):
        import fcntl
        start = perf_counter()
        spec = dict(source=m.digest, kind=m.kind, abi=ABI, flags=list(FLAGS),
                    libs=list(m.libs), toolchain=identity())
        key = digest(json.dumps(spec,sort_keys=True).encode())
        self.root.mkdir(parents=True,exist_ok=True)
        folder = self.root/key
        dest = folder/"kernel.so"
        with (self.root/(key+".lock")).open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                meta = json.loads((folder/"metadata.json").read_text())
                if (meta["spec"] == spec and digest(dest.read_bytes())==meta["checksum"]
                        and digest((folder/"kernel.cu").read_bytes())==m.digest):
                    return Artifact(m,dest,key,True,perf_counter()-start,meta["stats"])
            except (OSError,KeyError,ValueError,TypeError):
                pass
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                tmp = Path(tmp)
                (tmp/"kernel.cu").write_text(m.source)
                t = perf_counter()
                log = run(["nvcc",*FLAGS,"kernel.cu",*["-l"+s for s in m.libs],"-o","kernel.so"],tmp)
                elapsed = perf_counter()-t
                t = perf_counter()
                stats = resources(log,run(["cuobjdump","--dump-sass","kernel.so"],tmp))
                sass_time = perf_counter()-t
                (tmp/"nvcc.log").write_text(log)
                meta = dict(spec=spec,checksum=digest((tmp/"kernel.so").read_bytes()),stats=stats)
                (tmp/"metadata.json").write_text(json.dumps(meta,indent=2))
                folder.mkdir(exist_ok=True)
                for name in ("kernel.cu","nvcc.log","kernel.so","metadata.json"):
                    os.replace(tmp/name,folder/name)
            return Artifact(m,dest,key,False,perf_counter()-start,stats,elapsed,sass_time)
