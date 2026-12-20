"""Checked PyTorch boundary. Every returned function is bound to the given buffers."""
import ctypes as ct
from functools import lru_cache
import torch
from ..ops.assign.schedule import bind, normalize, verify_binding


def validate(x, c, sq, out):
    ts=(x,c,sq,out)
    if not all(isinstance(t,torch.Tensor) and t.layout==torch.strided for t in ts):
        raise TypeError("expected four strided tensors")
    if x.ndim!=3 or c.ndim!=3:
        raise ValueError("expected B,N,D and B,K,D")
    b,n,d=x.shape
    k=c.shape[1]
    if min(b,n,d,k)<=0 or c.shape!=(b,k,d) or sq.shape!=(b,k) or out.shape!=(b,n):
        raise ValueError("inconsistent or empty shapes")
    if tuple(t.dtype for t in ts)!=(torch.bfloat16,torch.bfloat16,torch.float32,torch.int32):
        raise TypeError("expected bf16, bf16, f32, i32")
    if not x.is_cuda or any(t.device!=x.device for t in ts):
        raise ValueError("tensors must share a CUDA device")
    if not all(t.is_contiguous() for t in ts):
        raise ValueError("non-contiguous buffers require explicit repacking")
    if torch.cuda.current_device()!=x.device.index:
        raise ValueError("select the tensors' CUDA device first")
    ptr=tuple(t.data_ptr() for t in ts)
    end=out.data_ptr()+out.numel()*4
    if any(p<end and p+t.numel()*t.element_size()>ptr[3] for p,t in zip(ptr,ts[:3])):
        raise ValueError("output overlaps an input")
    return (b,n,k,d),ptr


class Prepared:
    """Own references to keep storage alive. Do not resize or rebind prepared tensors."""
    def __init__(self,ts,shape,route,invoke):
        self.tensors,self.shape,self.route,self._invoke=ts,shape,route,invoke
        self.stream=torch.cuda.current_stream()

    def __call__(self):
        stream=torch.cuda.current_stream()
        if stream!=self.stream or stream.device!=self.tensors[0].device:
            raise RuntimeError("use the prepared device and stream")
        self._invoke(stream.cuda_stream)
        return self.tensors[-1]


class Assign:
    def __init__(self,artifact):
        p=artifact.module.program
        self.schedule=normalize(p).schedule
        self.dims=(p.shape[-1],)
        self.fn=ct.CDLL(str(artifact.path)).mc_assign
        self.fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*4+[ct.c_void_p,ct.c_int,ct.c_int]
        self.fn.restype=ct.c_int
        self.initialized=set()

    @lru_cache(maxsize=512)
    def plan(self,shape):
        return verify_binding(bind(self.schedule,shape))

    def prepare(self,x,c,sq,out,*,mode="auto",allow_fallback=False):
        """No implicit copies. Only explicit unsupported-native cases may use FlashLib."""
        shape,ptr=validate(x,c,sq,out)
        if mode not in ("auto","aligned","guarded"):
            raise ValueError(mode)
        b,n,k,d=shape
        unsupported=(d not in self.dims or torch.cuda.get_device_capability(x.device)!=(9,0)
                     or (ptr[0]|ptr[1])%16 or ptr[2]%8)
        ts=(x,c,sq,out)
        if unsupported:
            if mode!="auto" or not allow_fallback:
                raise ValueError("native path requires SM90a, supported D and aligned pointers")
            if b>65535 or max(n,k)>2**31-128:
                raise ValueError("invalid fallback grid")
            from flashlib.primitives.kmeans.triton.assign import euclid_assign_triton
            return Prepared(ts,shape,"fallback/flashlib",lambda _:euclid_assign_triton(x,c,out=out,c_sq=sq))
        plan=self.plan(shape)
        if mode=="aligned" and (plan["tail_n"] or plan["tail_k"]):
            raise ValueError("aligned route requires N,K multiples of 128")
        route=plan["route"] if mode!="guarded" else f"d{d}/nk"
        key=(x.device.index,route)
        code={"auto":-1,"aligned":0,"guarded":1}[mode]
        launch=self.fn
        args=ptr+shape
        if key not in self.initialized:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare this route before CUDA graph capture")
            rc=launch(*args,None,code,1)
            if rc:
                raise RuntimeError(f"cudaFuncSetAttribute failed {rc}")
            self.initialized.add(key)
        def invoke(stream):
            rc=launch(*args,stream,code,0)
            if rc:
                raise RuntimeError(f"launch failed {rc}")
        return Prepared(ts,shape,route,invoke)

    def __call__(self,x,c,*,out=None,c_sq=None,allow_fallback=False):
        if out is None:
            out=torch.empty(x.shape[:2],device=x.device,dtype=torch.int32)
        if c_sq is None:
            c_sq=c.float().square().sum(-1)
        return self.prepare(x,c,c_sq,out,allow_fallback=allow_fallback)()


class SplitRuntime:
    def __init__(self,artifact):
        program = normalize(artifact.module.program)
        self.schedule,self.dim = program.schedule,program.shape[3]
        self.f=ct.CDLL(str(artifact.path)).mc_split
        self.f.argtypes=[ct.c_void_p]*5+[ct.c_int]*4+[ct.c_size_t,ct.c_void_p,ct.c_int]
        self.f.restype=ct.c_int

    def prepare(self,x,c,sq,out,parts):
        shape,ptr=validate(x,c,sq,out)
        if torch.cuda.get_device_capability(x.device)!=(9,0) or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare outside graph capture on SM90a")
        if (ptr[0]|ptr[1])%16 or ptr[2]%8: raise ValueError("unaligned split inputs")
        if shape[-1]!=self.dim or parts==1:
            raise ValueError("split dimension or part count mismatch")
        plan=verify_binding(bind(self.schedule,shape,parts))
        space=torch.empty(plan["bytes"],device=x.device,dtype=torch.uint8)
        args=(*ptr,space.data_ptr(),*shape[:3],parts,plan["bytes"])
        f=self.f
        code=f(*args,None,1)
        if code: raise RuntimeError("prepare failed "+str(code))
        def invoke(stream):
            rc=f(*args,stream,0)
            if rc: raise RuntimeError("split launch failed "+str(rc))
        # Workspace belongs to this prepared call. Concurrent streams need separate preparations.
        return Prepared((x,c,sq,space,out),shape,"split"+str(parts)+"/"+plan['route'],invoke)


class Native:
    def __init__(self,artifact):
        self.program=artifact.module.program
        self.fn=ct.CDLL(str(artifact.path)).launch
        self.fn.argtypes=[ct.c_void_p]*5
        self.fn.restype=None

    def prepare(self,x,c,sq,out):
        shape,ptr=validate(x,c,sq,out)
        if shape!=self.program.shape or (ptr[0]|ptr[1])%16 or ptr[2]%8:
            raise ValueError("bad shape or alignment for fixed Assign")
        if torch.cuda.get_device_capability(x.device)!=(9,0):
            raise ValueError("SM90a only")
        f=self.fn
        return Prepared((x,c,sq,out),shape,"core/"+self.program.transfer,lambda stream:f(*ptr,stream))


class Tiled:
    """A single device entry per width bucket. Own tensor maps per prepared call."""
    def __init__(self,artifact):
        p = normalize(artifact.module.program)
        self.schedule,self.dim = p.schedule,artifact.module.plan["storage_d"]
        self.f = ct.CDLL(str(artifact.path)).mc_tma_assign
        self.f.argtypes = [ct.c_void_p]*5+[ct.c_int]*5+[ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_int]
        self.f.restype = ct.c_int

    def prepare(self,x,c,sq,out,parts=1):
        shape,ptr = validate(x,c,sq,out)
        if torch.cuda.get_device_capability(x.device)!=(9,0) or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare outside graph capture on SM90a")
        plan = verify_binding(bind(self.schedule,shape,parts))
        if plan["storage_d"]!=self.dim or (ptr[0]|ptr[1])%16:
            raise ValueError("invalid width bucket or alignment")
        size = plan["workspace"]
        work = torch.empty(size,device=x.device,dtype=torch.uint8) if size else None
        maps = ct.create_string_buffer(256+63)
        aligned = (ct.addressof(maps)+63)&~63
        args = (*ptr,work.data_ptr() if size else None,*shape,parts,size,aligned)
        f = self.f
        rc = f(*args,None,1)
        if rc:
            raise RuntimeError(f"prepare tensor maps failed {rc}")

        def invoke(stream):
            rc = f(*args,stream,0)
            if rc:
                raise RuntimeError(f"launch failed {rc}")

        route = f"tma{self.dim}/p{parts}/"+plan["route"]
        result = Prepared((x,c,sq,work,out),shape,route,invoke)
        result.maps = maps
        return result
