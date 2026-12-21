"""Summarize CUDA kernel time. Overlapping intervals are not critical-path time."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import re
import sys


def read_trace(path):
    reader=gzip.open if path.suffix==".gz" else open
    with reader(path,"rt") as f:
        payload=json.load(f)
    totals=defaultdict(list)
    for ev in payload['traceEvents']:
        if ev.get('cat')=='kernel' and ev.get('ph')=='X':
            totals[ev['name']].append(ev['dur'])
    if not totals:
        raise ValueError("no CUDA kernels in trace")
    kernels=sorted((dict(name=k,count=len(v),us=sum(v)) for k,v in totals.items()),
                   key=lambda x:-x["us"])
    return dict(total_us=sum(x["us"] for x in kernels),kernels=kernels)


def main(tag):
    assert tag.isalnum()
    paths=sorted(p for p in Path("trace_"+tag).rglob("*") if p.name.endswith((".json.gz",".json")))
    print([p.name for p in paths])
    out=[]
    for path in paths:
        row=read_trace(path)
        out.append(row)
        print(path.name,len(row['kernels']),round(row['total_us']))
    assert len(out)==4
    Path(tag+"profile.json").write_text(json.dumps(out,allow_nan=False))
    rank=out[0]
    for i,k in enumerate(rank["kernels"]):
        if i<14 or re.search("mhc|mc_sgl|kda|fused_moe",k["name"],re.I):
            print(f"{k['count']:4} {k['us']/k['count']:8.2f} {100*k['us']/rank['total_us']:5.2f}% {k['name'][:107]}")


if __name__=="__main__":
    main(sys.argv[1])
