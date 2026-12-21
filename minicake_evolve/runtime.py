"""An opt-in entry point. No model fitting or benchmarking in a call."""
import torch
from minicake.errors import Finding
from .portfolio import Portfolio
from .pricing import choose


class CalibratedAssign(Portfolio):
    def __init__(self,session,*,enable_single=True,**kw):
        if type(enable_single) is not bool:
            raise TypeError("enable_single must be a bool")
        super().__init__(session,**kw)
        self._enable_single=enable_single

    def _decision(self,shape,mode):
        props=torch.cuda.get_device_properties(torch.cuda.current_device())
        try:
            return choose(shape,props.multi_processor_count,props.name,mode=mode,measured=True,
                          budget=min(self._limit,self.session.limit),enable_single=self._enable_single)
        except Finding as exc:
            if exc.code!="UNCALIBRATED" or mode=="cold":
                raise
        return super()._decision(shape,mode)
