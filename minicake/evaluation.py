"""An evaluator owns one trajectory. The driver supplies proposals and an independent oracle."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from . import lower, Finding
from .analysis.cost import compare
from .analysis.lengths import Workload, analyze
from .analysis.profile import decide


class Evaluator:
    def __init__(self, session, log, *, warm=5, repeats=10, windows=5, collect=None):
        if min(warm,repeats,windows)<1:
            raise ValueError("positive measurement counts required")
        self.log=Path(log)
        self.log.parent.mkdir(exist_ok=True,parents=True)
        self.log.touch(exist_ok=False)
        self.session=session
        self.warm,self.repeats,self.windows=warm,repeats,windows
        self.collect=collect
        self.seen=set()
        self.records=[]

    def trial(self,p,inputs,oracle,*,lengths=None,case="default",tokens=None,reuse=1,
              allow_repeat=False,terminal=False,proposal=None):
        """case must identify the dataset. Oracle raises on mismatch. No model usage is inferred."""
        import torch
        start=perf_counter()
        r=dict(id=len(self.records)+1,case=case,tokens=tokens,proposal=proposal,status="pending",compile=0,
               duplicate=0,pre_reject=0,cache_hit=0,gpu_calls=0,profile_s=0.,reuse=reuse)
        try:
            stage="check"
            m=lower(p,lengths=lengths,limit=self.session.limit)
            if m.kind=="argmax" and lengths is None:
                raise Finding("SHAPE","lengths","missing lengths")
            r.update(kind=m.kind,source=m.digest,lower_s=perf_counter()-start)
            spec=json.dumps([case,asdict(p),lengths],sort_keys=True)
            key=hashlib.sha256(spec.encode()).hexdigest()
            r.update(candidate=key,duplicate=int(key in self.seen))
            if r["duplicate"] and not allow_repeat:
                r["status"]="duplicate"
            else:
                stage="compile"
                art=self.session.cache.build(m)
                r.update(key=art.key,cache_hit=int(art.hit),compile=int(not art.hit),cache_s=art.seconds,
                         nvcc_s=art.build_s,sass_s=art.sass_s,stats=art.stats)
                if m.kind in ("argmax","csr"):
                    w=Workload(tuple(lengths) if m.kind=="argmax" else p.lengths)
                    r.update(summary=w.summary,feedback=analyze(w,p if m.kind=="argmax" else None,observed=art.stats))
                stage="prepare"
                t=perf_counter()
                engine=self.session.load(art)
                r["load_s"]=perf_counter()-t
                torch.cuda.synchronize()
                t=perf_counter()
                fn=self.session.bind(engine,p,*inputs,lengths=lengths)
                torch.cuda.synchronize()
                r["setup_us"]=(perf_counter()-t)*1e6
                stage="verify"
                def call():
                    r["gpu_calls"]+=1
                    return fn()
                if oracle(call()) is False:
                    raise AssertionError("oracle rejected result")
                stage="timing"
                for _ in range(self.warm): call()
                samples=[]
                for _ in range(self.windows):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(self.repeats): call()
                    b.record()
                    b.synchronize()
                    samples.append(1e3*a.elapsed_time(b)/self.repeats)
                r.update(status="ok",device_us=median(samples),windows_us=samples)
                if "launches" in m.plan:
                    r["kernels"]=r["gpu_calls"]*m.plan["launches"]+int(m.plan.get("prepare",False))
                r.update(compare({case:(r["device_us"],r["setup_us"])},reuse=reuse)[case])
                self.seen.add(key)
        except Finding as e:
            r.update(status=e.status,pre_reject=int(stage=="check"),error=e.dump())
        except (AssertionError,ValueError,TypeError,RuntimeError) as e:
            r.update(status="failed",error=str(e),stage=stage)
            if stage=="compile": r["compile"]=1
        r["profile"]=decision=decide(self.records,r,terminal)
        if self.collect is not None and decision["mode"]!="off":
            t=perf_counter()
            try:
                target=(self.records+[r])[decision["target"]-1]
                r["collected"]=self.collect(decision["mode"],target)
            except Exception as e:
                r["profile_error"]=str(e)
            r["profile_s"]=perf_counter()-t
        r["wall_s"]=perf_counter()-start
        self.records.append(r)
        with self.log.open("a",encoding="utf-8") as f:
            f.write(json.dumps(r,allow_nan=False)+"\n")
        return r
