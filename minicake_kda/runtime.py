"""One read-only state input, two owned output tensors, current CUDA stream."""
import ctypes as ct
from dataclasses import asdict
from minicake import Cache
from minicake.errors import require
from .schedule import lower


class Kernel:
    def __init__(self, schedule, cache=None):
        self.artifact = (cache or Cache(track="kda")).build(lower(schedule))
        self.library = ct.CDLL(str(self.artifact.path))
        self.fn = self.library.launch
        self.fn.argtypes = [ct.c_void_p]*8 + [ct.c_int]*5 + [ct.c_void_p]
        self.fn.restype = ct.c_int
        self.devices = set()

    def describe(self):
        a = self.artifact
        return dict(schedule=asdict(a.module.program), key=a.key, hit=a.hit,
                    plan=a.module.plan, compile_s=a.build_s, analysis_s=a.sass_s,
                    stats=a.stats, source=a.module.digest)

    def __call__(self, query, key, value, g, beta, initial_state=None):
        import torch
        q = query
        require(not torch.is_grad_enabled(), "KDA_INFERENCE", "grad", "use inference_mode")
        require(q.is_cuda and q.ndim == 4 and q.shape[-1] == 128,
                "KDA_SHAPE", "query", "expected CUDA [B,T,H,128]")
        b, t, h, d = q.shape
        require(0 < b <= 64 and 0 < t <= 64 and 0 < h <= 128, "KDA_DOMAIN", "B,T,H",
                "short recurrence only", "unsupported")
        dev = q.device
        if dev not in self.devices:
            gpu = torch.cuda.get_device_properties(dev)
            require("H200" in gpu.name and (gpu.major, gpu.minor, gpu.multi_processor_count) == (9, 0, 132),
                    "KDA_DEVICE", "target", "expected H200 with 132 SMs", "unsupported")
            self.devices.add(dev)
        for name, x, shape, types in (
            ("q",q,q.shape,(torch.bfloat16,)), ("k",key,q.shape,(torch.bfloat16,)),
            ("v",value,q.shape,(torch.bfloat16,)), ("g",g,q.shape,(torch.float32,)),
            ("beta",beta,q.shape[:3],(torch.bfloat16, torch.float32)),
            ("state",initial_state,(b,h,d,d),(torch.float32,)),
        ):
            if name == "state" and x is None:
                continue
            require(x.device == dev and x.shape == shape and x.dtype in types
                    and x.layout == torch.strided and not x.is_neg(),
                    "KDA_INPUT", name, f"expected ordinary tensor on {dev}, {shape}, {types}")
        with torch.cuda.device(dev):
            s = initial_state.contiguous() if initial_state is not None else None
            if s is not None and s.data_ptr()%16:
                s = s.clone()
            out = torch.empty(q.shape, device=dev, dtype=q.dtype)
            state = torch.empty((b,h,d,d), device=dev, dtype=torch.float32)
            packed = (3*t*h*d,3*h*d,d,1)
            values = (q,key,value)
            pack = 3 if all(x.stride()==packed for x in values) else 1
            if pack==1:
                values=tuple(x.contiguous() for x in values)
            args = (*values,g.contiguous(),beta.contiguous(),s,out,state)
            stream = torch.cuda.current_stream(dev)
            status = self.fn(*(x.data_ptr() if x is not None else None for x in args),
                             b,t,h,pack,int(beta.dtype==torch.bfloat16),stream.cuda_stream)
            if status:
                raise RuntimeError(f"KDA launch status {status}")
            return out, state
