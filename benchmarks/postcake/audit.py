"""Aggregate three input P50s by median within shape, then geometric mean across shapes."""
import json, csv, sys
from pathlib import Path
from statistics import median, geometric_mean as gm
from itertools import product
if not __debug__: raise RuntimeError("Run without -O")
data=Path(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!="--csv" else Path(__file__).resolve().parents[2]/"data/postcake"

def read(n):return json.loads((data/(n+'.json')).read_bytes())

def report(tag):
    doc=read(tag)
    rs=doc["records"]
    assert len(rs)==24
    assert doc["info"]["flashinfer"]=="0.7.6.post1"
    keys=['cake','stock','genericroute','routevalid' if tag=='hold_main' else 'exported','routevalidearly']
    for r in rs:
        assert set(r['us'])==set(keys)
        assert r['k']==512
        for k in keys:
            v=r["us"][k]
            assert len(v)==24 and min(v)>0 and median(v)==r["p50"][k]
            assert r['bits'][k]==[True,True]
            assert all(r['checks'][k][x][2]<=1 for x in ('out','lse'))
            assert len(r['names'][k])==1 and 'ht4' in r['names'][k][0]
    shapes=[]
    for t,h in product([897,1920,3713,5888],[64,128]):
        tests=[r for r in rs if r["t"]==t and r["h"]==h]
        assert {r['seed'] for r in tests}=={19763,25117,33641}
        v={k:median(x["p50"][k] for x in tests) for k in keys}
        shapes.append(dict(t=t,h=h,**v))
        print(t,h,*[round(v[k],3) for k in keys],*[round(100*(v['cake']/v[k]-1),2) for k in keys[2:]])
    print(tag,'mean gain % vs cake [H64,H128,total], vs stock, wins /24, minimum & maximum %')
    for k in keys[1:]:
        vals=[100*(gm(s['cake']/s[k] for s in shapes if not h or h==s['h'])-1) for h in (64,128,0)]
        rel=100*(gm(s['stock']/s[k] for s in shapes)-1)
        wins=sum(r["p50"]['cake']>r["p50"][k] for r in rs)
        gains=[100*(s['cake']/s[k]-1) for s in shapes]
        print(k,*[round(v,4) for v in [*vals,rel,wins,min(gains),max(gains)]])
    if '--csv' in sys.argv:
        with (data/(tag+'.csv')).open('w',newline='') as out:
            fields=list(shapes[0])
            writer=csv.DictWriter(out,fields)
            writer.writeheader()
            writer.writerows(shapes)
    return shapes

main=report('hold_main')
print('Extra gain early',100*(gm(s['routevalid']/s['routevalidearly'] for s in main)-1))
if (data/'hold_export.json').exists():
    report('hold_export')
    stress=read('stress')
    assert len(stress)==16 and all(r["bit_equal"] and r["repeat"]==2 for r in stress)
    assert {(r['h'],r['k'],r['case']) for r in stress}==set(product((64,128),(128,512),('base','holes','var','sink')))
    for l in (data/'seal.txt').read_text().splitlines():
        sha,path=l.split()
        assert read(Path(path).stem)['binary']==sha
    print('16 stress checks and sealed binary hashes OK')
