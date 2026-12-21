"""Verify the exact controls and proposed H200 routes before enabling experiments."""
from pathlib import Path
from statistics import median
import json
import sys
from minicake.errors import require
from .adapter import routes
from .post import Post, lower

NATIVE=dict(BLOCK_SIZE_M=64,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128,GROUP_SIZE_M=32,
            num_warps=4,num_stages=3)
MOE_FILE="configs/triton_3_9_0/E=289,N=512,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json"


def check_moe(small,large):
    out={}
    for data in (small,large):
        require(data["stock"]==NATIVE,"MOE_DEFAULT","config","changed H200 baseline")
        for tok,record in data["audit"].items():
            if not record["accepted"]:
                continue
            n=int(tok)
            fit=data["fit"][str(record["bucket"])]
            i=record["selected"]
            require(0<n<=4096 and n not in out and 0<i<len(data["configs"])
                    and i==fit["selected"] and fit["rows"][i]["different"]==0,
                    "MOE_FIT",tok,"fit did not qualify")
            a,b=record["rows"]
            require(a["different"]==b["different"]==0 and len(a["us"])==len(b["us"])==15
                    and median(a["us"])>1.04*median(b["us"])>0,
                    "MOE_AUDIT",tok,"independent check failed")
            p=data["configs"][i]
            # Local conservative restriction. Two-warp probes failed bitwise comparisons.
            require(p.keys()==NATIVE.keys() and all(type(v) is int for v in p.values())
                    and p["num_warps"]==4 and p["num_stages"] in (3,4)
                    and p["BLOCK_SIZE_M"] in (16,32,64) and p["BLOCK_SIZE_N"] in (64,128)
                    and p["BLOCK_SIZE_K"]==128 and p["GROUP_SIZE_M"] in (1,16),
                    "MOE_TILE",tok,"unqualified tile")
            out[n]=p
    table={int(k):v for k,v in large["table"].items()}
    # SGLang loads the nearest entry. Every untested size must stay on stock settings.
    for n in range(1,8193):
        near=min(table,key=lambda k:abs(n-k))
        require(table[near]==out.get(n,NATIVE),"MOE_GUARD",str(n),"unqualified route")
    return out


def validate(root):
    def read(name):
        return json.loads((root/(name+'.json')).read_text(encoding='utf8'))
    post=read('wide')
    for a in post['artifacts']:
        require(lower(Post(**a['schedule'])).digest==a['source'],
                "POST_SOURCE","wide","lowered source differs")
    active=list(routes(post))
    require(active,"POST_EMPTY","wide","no qualified route")
    small,large=read('moe'),read('moelarge')
    picked=check_moe(small,large)
    print("post",sorted(n for n,*_ in active))
    print("moe",sorted(picked))
    return large['table']


if __name__=='__main__':
    base=Path(sys.argv[1])
    table=validate(base)
    if len(sys.argv)>2:
        path=Path(sys.argv[2])/MOE_FILE
        if path.exists():
            require(json.loads(path.read_text())==table,"MOE_MISMATCH","table","different config")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x') as f:
                json.dump(table,f,indent=2)
        print("validated",path)
