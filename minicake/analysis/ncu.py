"""Optional Nsight Compute collector. Use an authorized environment and a fixed benchmark command."""
import collections
import csv
import re
import subprocess
from pathlib import Path
from time import perf_counter

metrics='sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct,smsp__warp_issue_stalled_no_instruction_per_warp_active.pct'.split(',')
def call(*args):
    p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=80)
    if p.returncode: raise RuntimeError(p.stdout[-1000:]+' exit '+str(p.returncode))
    return p.stdout
def num(x):
    try:return float(x.replace(',',''))
    except ValueError:return None
def parse(rep,full=True):
    def read(*args):
        out=call('ncu','-i',rep,'--csv','--print-units','base',*args)
        return [r for r in csv.reader(out.splitlines()) if r and len(r)>1]
    raw=read('--page','raw')
    v=dict(zip(raw[0],raw[-1]))
    vals={m:num(v.get(m,'')) for m in metrics}
    if not full:
        return dict(kernel=v['Kernel Name'],grid=v['Grid Size'],block=v['Block Size'],metrics=vals)
    source=read('--page','source','--print-source','sass')
    hdr=next(i for i,row in enumerate(source) if row[0]=='Address')
    pcs=[];ops=collections.Counter();st=collections.Counter()
    for row in source[hdr+1:]:
        if not row[0].startswith('0x'):continue
        d=dict(zip(source[hdr],row))
        ni={k.split()[0][6:]:int(num(w) or 0) for k,w in d.items() if '(Not Issued)' in k and k.startswith('stall_')}
        op=re.sub(r'^@\S+\s+','',row[1].strip()).split()[0].split('.')[0]
        cnt=int(num(row[3]) or 0)
        st.update(ni); ops[op]+=cnt
        pcs.append((cnt,row[0],row[1].strip(),max(ni,key=ni.get,default=""),max(ni.values(),default=0)))
    s=sum(ops.values())
    return dict(kernel=v['Kernel Name'],grid=v['Grid Size'],block=v['Block Size'],metrics=vals,ni=s,by_op=ops.most_common(10),stalls=st.most_common(),hot=sorted(pcs,reverse=True)[:8])

class Collector:
    """Pass a callable that resolves each selected trial into the argv of a trusted replay."""
    def __init__(self,directory,command,*,skip=0):
        self.root=Path(directory)
        self.root.mkdir(parents=True,exist_ok=True)
        self.command=command
        self.skip=skip

    def __call__(self,mode,record):
        if mode not in ("metrics","full"):
            raise ValueError("expected metrics or full")
        path=self.root / f'{record["id"]}-{mode}'
        tail=list(self.command(record))
        if not tail:
            raise ValueError("missing replay command")
        cmd=["ncu","--config-file","off","--clock-control","none","--cache-control","none",
             "--launch-skip",str(self.skip),"--launch-count","1","-o",str(path)]
        if mode=="full": cmd+=["--section","SourceCounters"]
        start=perf_counter()
        call(*cmd,"--metrics",",".join(metrics),*tail)
        capture_s=perf_counter()-start
        start=perf_counter()
        result=parse(str(path)+".ncu-rep",mode=="full")
        if None in result["metrics"].values():
            raise RuntimeError("missing hardware counters")
        return dict(**result,capture_s=capture_s,parse_s=perf_counter()-start)
