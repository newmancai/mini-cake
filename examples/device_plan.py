"""Explicit fixed plan for known cold-L2, GPU-span-oriented workloads.

This is an optional policy built from the frozen 2026.12.20.4 price tables.
It performs no measurement, training or implicit cache-state detection.
"""
from dataclasses import dataclass

import torch
from minicake_family.rank import domain


@dataclass(frozen=True)
class DevicePlan:
    mode: str
    code: str
    shape: tuple
    operation: object

    def __call__(self,x,c,*,c_sq,out):
        """Same device, shape and calling thread. Addresses are checked and rebound."""
        return self.operation(x,c,c_sq=c_sq,out=out)


def device_mode(shape,sm,name):
    if (sm,name)!=(132,"NVIDIA H200"):
        raise ValueError("the device policy needs a 132-SM H200")
    if not domain(shape,sm,name):
        return "fallback"
    return "cold" if shape[2]<=128 else "graph"


def bind_device(api,x,c,c_sq,out):
    """Bind once outside capture. Use the graph price as a proxy only above the cold table's bound."""
    if x.ndim!=3 or c.ndim!=3:
        raise ValueError("expected three-dimensional X and C")
    shape=(x.size(0),x.size(1),c.size(1),x.size(2))
    if not x.is_cuda or x.device.index!=torch.cuda.current_device():
        raise ValueError("expected X on the active CUDA device")
    props=torch.cuda.get_device_properties(x.device)
    mode=device_mode(shape,props.multi_processor_count,props.name)
    code=api.plan(shape,"live" if mode=="fallback" else mode).code
    return DevicePlan(mode,code,shape,api.fixed(x,c,c_sq,out,code))
