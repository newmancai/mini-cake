"""CUPTI kernel activities in ns, separate wall-clock diagnostics. No event fallback."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
import torch


class Row(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64),
                ("stream", ct.c_uint32), ("id", ct.c_uint32), ("name", ct.c_char * 192)]


def build():
    src = Path(__file__).with_name("cake_cupti.cu")
    packages = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    cuda = packages / "nvidia/cu13"
    lib = cuda / "lib/libcupti.so.13"
    stamp = hashlib.sha256(src.read_bytes() + str(lib).encode()).hexdigest()[:16]
    out = Path(".cache/cupti") / (stamp + ".so")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=sm_90a", "--shared",
                        "-Xcompiler=-fPIC", "-I"+str(cuda / "include"), str(src), "-L"+str(lib.parent), "-l:libcupti.so.13",
                        "-Xlinker=-rpath", "-Xlinker="+str(lib.parent), "-o", str(out)], check=True)
    return ct.CDLL(str(out.resolve()))


def ok(rc):
    if rc:
        raise RuntimeError(f"CUPTI measurement error {rc}")


class Activity:
    def __init__(self):
        self.lib = lib = build()
        lib.mc_evict.argtypes = [ct.c_void_p, ct.c_uint, ct.c_void_p]
        lib.mc_read.argtypes = [ct.POINTER(Row), ct.c_int]
        self.version = lib.mc_version()
        assert self.version > 0
        self.records = (Row * 4096)()
        size = torch.cuda.get_device_properties(0).L2_cache_size * 4
        self.buffer = torch.randint(0, 256, (size,), device="cuda", dtype=torch.uint8)
        self.names = {}
        self.active = False
        self.flush_l2()
        torch.cuda.synchronize()

    def flush_l2(self):
        ok(self.lib.mc_evict(self.buffer.data_ptr(), self.buffer.numel(), torch.cuda.current_stream().cuda_stream))

    def __enter__(self):
        assert not self.active
        torch.cuda.synchronize()
        ok(self.lib.mc_start())
        self.active = True
        return self

    def __exit__(self, kind, value, tb):
        torch.cuda.synchronize()
        ok(self.lib.mc_stop())
        self.active = False

    def drain(self):
        torch.cuda.synchronize()
        count = self.lib.mc_read(None, 0)
        if count < 0:
            ok(count)

    def measure(self, fn, *, count=16, warm=10, kernels=None):
        assert self.active
        for _ in range(warm):
            fn()
        self.drain()
        synced = []
        for _ in range(count):
            self.flush_l2()
            torch.cuda.synchronize()
            t = perf_counter_ns()
            fn()
            torch.cuda.synchronize()
            synced.append(perf_counter_ns() - t)
        n = self.lib.mc_read(self.records, len(self.records))
        if n <= 0:
            raise RuntimeError(f"CUPTI returned {n} records")
        batches, streams = [], set()
        for i in range(n):
            row = self.records[i]
            streams.add(row.stream)
            if b"mc_evict_l2" in row.name:
                batches.append([])
            elif batches:
                label = row.name.decode(errors="replace")
                tag = self.names.setdefault(label, len(self.names))
                batches[-1].append([tag, row.start, row.end])
            else:
                raise RuntimeError("Unexpected pre-eviction record")
        assert len(streams) == 1 and len(batches) == count, (len(batches), streams)
        assert all(batches) and len({len(b) for b in batches}) == 1, [len(b) for b in batches]
        if kernels is not None:
            assert len(batches[0]) == kernels, (len(batches[0]), kernels, self.names)
        for seq in batches:
            origin = seq[0][1]
            for rec in seq:
                rec[1] -= origin
                rec[2] -= origin
        return dict(activities=batches, sync_ns=synced,
                    span_ns=[max(t[2] for t in seq) for seq in batches])


if __name__ == "__main__":
    from .cake_common import preflight
    print(preflight())
    v = torch.ones(4096, device="cuda")
    with Activity() as timer:
        a = timer.measure(lambda: v.add_(1), kernels=1)
        b = timer.measure(lambda: v.add_(1).mul_(2), kernels=2)
        print("CUPTI", timer.version, "eviction bytes", timer.buffer.numel())
        print("one", a["span_ns"], "pair", b["span_ns"])
    with timer:
        c = timer.measure(lambda: v.add_(1), kernels=1)
    print("PASS concurrent kernel activity and separate eviction", len(c["span_ns"]))
