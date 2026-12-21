"""Instance-local inference adapter for pinned Transformers GLM-5.3-Flash builds."""
from collections import Counter
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
from types import FunctionType, MethodType
import torch
from .mixing import Normalize, Mixing, mix
from .runtime import Kernel
from .schedule import Schedule

MODES=('hf','fla','kda','mix','fla_mix','both')


class Adapter:
    """Use separately owned inference models, never reconfigure a shared active request."""
    def __init__(self, model, run_dir='.'):
        self.model=model
        root=Path(run_dir)
        self.counts=Counter()
        self.capture=False
        self.samples=[]
        self.busy=False
        self.mode='hf'
        self.kernel=None
        self.norm=None
        self.rejections=[]
        try:
            plan=json.loads((root/'kda.json').read_text())
            self.kernel=Kernel(Schedule(**plan['selected']))
            winner=plan['measurements'][0]
            a=plan['kernels'][winner['selected']]
            if (self.kernel.artifact.module.digest!=a['source'] or self.kernel.artifact.key!=a['key']
                or self.kernel.artifact.stats['sass_sha256']!=a['stats']['sass_sha256']
                or a['schedule']!=plan['selected'] or plan['torch']!=torch.__version__):
                raise ValueError('KDA artifact binding changed')
        except (OSError,KeyError,ValueError,RuntimeError,IndexError) as ex:
            self.kernel=None
            self.rejections.append(str(ex))
        try:
            plan=json.loads((root/'mix.json').read_text())
            chosen=plan['rows'][0]['match']
            a=next(x for x in plan['artifacts'] if x['schedule']==chosen)
            position=plan['artifacts'].index(a)
            self.norm=Normalize(Mixing(**chosen))
            if (self.norm.artifact.module.digest!=a['source'] or self.norm.artifact.key!=a['key']
                or self.norm.artifact.stats['sass_sha256']!=a['stats']['sass_sha256']
                or any(r['err'][position]!=0 for r in plan['rows'])):
                raise ValueError('mixing artifact binding or accuracy changed')
        except (OSError,KeyError,ValueError,RuntimeError,StopIteration,IndexError) as ex:
            self.norm=None
            self.rejections.append(str(ex))

    def recurrent(self, query, key, value, g, beta, initial_state, output_final_state,
                  use_qk_l2norm_in_kernel=False, **kw):
        from .glm import hf
        args=(query,key,value,g,beta,initial_state)
        supported=(query.shape==(1,1,64,128) and query.dtype==key.dtype==value.dtype==torch.bfloat16
            and g.dtype==torch.float32 and beta.dtype in (torch.bfloat16,torch.float32)
            and initial_state is not None and initial_state.dtype==torch.float32
            and initial_state.shape==(1,64,128,128) and initial_state.is_contiguous()
            and g.shape==query.shape and beta.shape==query.shape[:-1]
            and use_qk_l2norm_in_kernel and output_final_state and not torch.is_grad_enabled()
            and not any(v is not None for k,v in kw.items() if k not in ('input_ids','use_cache')))
        if self.capture and len(self.samples)<34:
            self.samples.append((tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args),
                                 sorted(kw),supported))
        if supported and self.mode in ('both','kda') and self.kernel is not None:
            self.counts['cake_kda']+=1
            return self.kernel(*args)
        if supported and self.mode in ('fla','fla_mix'):
            from fla.ops.kda import fused_recurrent_kda
            self.counts['fla_kda']+=1
            return fused_recurrent_kda(query,key,value,g,beta,initial_state=initial_state,
                                       output_final_state=True,use_qk_l2norm_in_kernel=True)
        self.counts['reference_kda']+=1
        return hf.recurrent_kimi_delta_attention(query,key,value,g=g,beta=beta,
            initial_state=initial_state,output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,**kw)

    def mixing(self, module, original):
        def forward(x):
            if (self.norm is not None and x.is_cuda and x.dtype==torch.bfloat16
                and x.ndim==4 and x.shape[0]==1 and 0<x.shape[1]<=192 and x.shape[2:]==(4,4096)
                and module.hc_mult==4 and module.hc_eps==1e-6 and module.hc_sinkhorn_iters==20
                and not torch.is_grad_enabled()):
                self.counts['cake_mix']+=1
                return mix(module,x,self.norm)
            self.counts['reference_mix']+=1
            return original(x)
        return forward

    @contextmanager
    def use(self,mode,capture=False):
        import transformers
        from .glm import hf
        if self.busy or mode not in MODES or self.model.training:
            raise RuntimeError("choose one inference backend at request boundary")
        if transformers.__version__!='5.27.1' and mode!='hf':
            raise RuntimeError("adapter only validated for Transformers 5.27.1")
        self.busy=True
        self.counts.clear()
        self.samples.clear()
        self.capture=capture
        saved=[]
        self.mode=mode
        def install(mod,fn):
            saved.append((mod,mod.__dict__.get('forward')))
            mod.forward=fn
        try:
            if mode in ('fla','kda','both','fla_mix') or capture:
                # Private function namespace for this instance. No global monkeypatch.
                fn=inspect.unwrap(hf.Glm5NextTextLinearAttention.forward)
                if 'recurrent_kimi_delta_attention' not in fn.__code__.co_names:
                    raise RuntimeError('changed recurrence call')
                scope=dict(fn.__globals__,recurrent_kimi_delta_attention=self.recurrent)
                local=FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
                local.__kwdefaults__=fn.__kwdefaults__
                for layer in self.model.layers:
                    target=layer.self_attn
                    if type(target) is hf.Glm5NextTextLinearAttention:
                        install(target,MethodType(local,target))
            if mode in ('mix','both','fla_mix'):
                for layer in self.model.layers:
                    for sub in (layer.attn_hc,layer.ffn_hc):
                        install(sub,self.mixing(sub,sub.forward))
            yield self
        finally:
            for sub,old in reversed(saved):
                if old is None:
                    del sub.forward
                else:
                    sub.forward=old
            self.mode='hf'
            self.busy=False
            self.capture=False
