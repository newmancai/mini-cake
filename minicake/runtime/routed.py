"""One prepared or dynamic API. Routing uses only input dimensions and device properties."""
import torch
from .portfolio import Portfolio,inputs
from ..ops.assign import router


class Routed(Portfolio):
    def _decision(self,shape,mode):
        props=torch.cuda.get_device_properties(torch.cuda.current_device())
        return router.plan(shape,props.multi_processor_count,props.name,
                           min(self._limit,self.session.limit),mode)

    def plan(self,shape,mode="graph"):
        return self._decision(tuple(shape),mode)

    def prepare(self,x,c,c_sq,out):
        (device,q),_=inputs(x,c,c_sq,out)
        return self.session.prepare(self.plan(q).program,x,c,c_sq,out)

    def current(self,device,shape):
        """Inspect a warmed dynamic route without re-running the selector."""
        return self._plans[(device,tuple(shape))][0]

    def __call__(self,x,c,*,c_sq,out):
        key,ptr=inputs(x,c,c_sq,out)
        cached=self._plans.get(key)
        if cached is None:
            decision=self._decision(key[1],"live")
            launch=self._link(key,ptr,decision.code)
            self._plans[key]=(decision.code,launch)
            if len(self._plans)>self._size:
                self._plans.popitem(last=False)
        else:
            self._plans.move_to_end(key)
            _,launch=cached
        launch.launch(key,ptr)
        return out
