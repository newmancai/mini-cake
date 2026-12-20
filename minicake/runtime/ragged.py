"""Bind host-side topology to a checked device artifact on the current stream."""
import ctypes as ct
from itertools import accumulate
import torch
from ..ops import argmax
from ..errors import require
from .assign import Prepared


def tensor(t, dtype, shape, align=4):
    if not (isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == dtype and
            t.shape == shape and t.is_contiguous() and t.data_ptr()%align == 0 and
            t.device.index == torch.cuda.current_device()):
        raise ValueError(f"expected contiguous aligned CUDA {dtype} of shape {shape}")
    if torch.cuda.get_device_capability(t.device)!=(9,0):
        raise ValueError("SM90a only")


def mapping(s, lengths):
    offsets = list(accumulate(lengths,initial=0))
    rows = list(range(len(lengths)))
    if s.order:
        rows.sort(key=lambda i: lengths[i] if s.order==1 else (lengths[i]+1).bit_length(),reverse=True)
    short, tasks, owners, merged = [], [], [], []
    for r in rows:
        n = lengths[r]
        if not s.cut or n <= s.cut:
            if s.order or s.cut:
                short.append(r)
            continue
        a, b = offsets[r:r+2]
        if not s.chunk or n<=s.chunk:
            tasks.append((r,a,b,-1))
        else:
            for j in range(a,b,s.chunk):
                tasks.append((r,j,min(j+s.chunk,b),len(owners)))
                owners.append(len(merged))
            merged.append(r)
    return offsets, short, tasks, owners, merged


P,I = ct.c_void_p,ct.c_int


class View(ct.Structure):
    _fields_ = list(zip("offset x y shortIds small task large temp owners partials merged merges".split(),
                        (P,P,P,P,I,P,I,P,P,I,P,I)))


def bind_argmax(art, x, *, lengths, limit):
    p = art.module.program
    lengths = tuple(lengths)
    plan = argmax.trace_shape(p, lengths, limit)
    tensor(x,torch.float32,(plan["values"],),16)
    if not torch.isfinite(x).all().item():
        raise ValueError("segmented ArgMax accepts finite values only")
    arrays = mapping(p.schedule,lengths)
    offsets, short, tasks, owners, merged = [
        torch.tensor(v,device=x.device,dtype=torch.int32) if v else None for v in arrays]
    y = torch.empty((len(lengths),2),dtype=torch.int32,device=x.device)
    temp = y.new_empty((plan["partials"],2))
    extras = short,tasks,temp,owners,merged
    require(sum(t.nbytes for t in extras if t is not None)==plan["workspace"],"LAYOUT","argmax","mapping size")
    ptr = lambda t:t.data_ptr() if t is not None else None
    view = View(ptr(offsets),ptr(x),ptr(y),ptr(short),plan["short"],ptr(tasks),plan["tasks"],
                ptr(temp),ptr(owners),plan["partials"],ptr(merged),plan["merges"])
    fn = ct.CDLL(str(art.path)).run04
    fn.argtypes = [View,P]
    fn.restype = None
    result = (y[:,0],y.view(torch.float32)[:,1])
    op = Prepared((x,offsets,*extras,y,result),lengths,"argmax",lambda st:fn(view,st))
    op.plan = plan
    return op


def bind_csr(art, idx, w, x):
    p, plan = art.module.program, art.module.plan
    m,n,e = plan["rows"], p.columns, plan["values"]
    tensor(idx,torch.int32,(e,))
    tensor(w,torch.bfloat16,(e,),2)
    tensor(x,torch.bfloat16,(n,128),16)
    if e and ((idx<0)|(idx>=n)).any().item():
        raise ValueError("CSR column out of range")
    # Hold a private snapshot. The topology cannot diverge from the packed table.
    idx = idx.clone()
    offsets = torch.tensor(list(accumulate(p.lengths,initial=0)),dtype=torch.int32,device=x.device)
    y = torch.empty((m,128),dtype=torch.float32,device=x.device)
    space = torch.empty(plan["workspace"],device=x.device,dtype=torch.uint8)
    lib = ct.CDLL(str(art.path))
    if plan["prepare"]:
        prep = lib.mc_prepare
        prep.argtypes = [P,P,P,I,I,I,P]
        prep.restype = None
        prep(offsets.data_ptr(),idx.data_ptr(),space.data_ptr(),m,n,e,torch.cuda.current_stream().cuda_stream)
    fn = lib.mc_launch
    fn.argtypes = [P]*5+[I,I,I,P,P]
    fn.restype = None
    args = (offsets.data_ptr(),idx.data_ptr(),w.data_ptr(),x.data_ptr(),y.data_ptr(),m,n,e,space.data_ptr())
    op = Prepared((x,idx,w,offsets,space,y),(m,n,e),"csr/"+p.mode,lambda st:fn(*args,st))
    op.plan = plan
    return op
