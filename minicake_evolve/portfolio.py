"""Expose the additional one-tile program with the same ABI and tensor contracts."""
import ctypes as ct

import torch
from minicake.errors import require
from minicake.runtime.assign import Prepared
from minicake.runtime.portfolio import FixedLaunch,inputs
from minicake_host.kmeans import KMeansAssign
from .single import Single,SingleTile,verify,lower


class Portfolio(KMeansAssign):
    def __init__(self,session,**kw):
        super().__init__(session,**kw)
        self._single={}

    def _entry(self,device,shape):
        require(torch.cuda.get_device_capability(device)==(9,0),"TARGET","single","requires SM90a")
        p=Single(SingleTile(),shape)
        verify(p)
        if device not in self._single:
            art=self.session.cache.build(lower(p))
            fn=ct.CDLL(str(art.path)).mc_single
            fn.argtypes=[ct.c_void_p]*5+[ct.c_int]*5+[ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_int]
            fn.restype=ct.c_int
            self._single[device]=fn
        return self._single[device]

    def _link(self,key,ptr,code):
        if code!="one/1":
            return super()._link(key,ptr,code)
        device,q=key
        return FixedLaunch(key,1,0,self._entry(device,q),self._scratch,True)

    def fixed_prepare(self,x,c,c_sq,out,code):
        if code!="one/1":
            return super().fixed_prepare(x,c,c_sq,out,code)
        (device,q),ptr=inputs(x,c,c_sq,out)
        fn=self._entry(device,q)
        maps=ct.create_string_buffer(319)
        args=(*ptr,None,*q,1,0,(ct.addressof(maps)+63)&~63)
        rc=fn(*args,None,1)
        if rc:
            raise RuntimeError(f"single tile prepare failed {rc}")
        def call(stream):
            err=fn(*args,stream,0)
            if err:
                raise RuntimeError(f"single tile launch failed {err}")
        result=Prepared((x,c,c_sq,out),q,code,call)
        result.maps=maps
        return result
