"""Repeatable audit of matched local SGLang timing trials and separate GPU traces."""
from pathlib import Path
from statistics import median
from collections import Counter
import json
import re
import sys

FIELDS=("ttft_ms","tpot_ms","wall_ms","tok_s","start_span_ms")
LABELS=("stock","opt","back","tune")
ROOT=Path(__file__).resolve().parents[1]/"data/sglang"


def read(stem):
    return json.loads((ROOT/(stem+'.json')).read_text(encoding='utf8'))


def metrics(rows):
    return {name:median(x[name] for x in rows) for name in FIELDS}


def outputs(rows):
    return [Counter(tuple(r['requests'][i]['ids']) for r in rows)
            for i in range(len(rows[0]['requests']))]


def aggregate(tag,ref):
    trials=[read(tag),read(tag+'2')]
    res={}
    assert all(t['server']==ref['server'] and t['output_tokens']==48 and
               list(t['bench'])==list(ref['bench']) for t in trials)
    for key in ref['bench']:
        c,n=map(int,key.split('x'))
        a,b=[t['bench'][key] for t in trials]
        assert len(a)==len(b)==9
        rows=a+b
        assert all(len(r["requests"])==c and r["prompt_sha256"]==ref['bench'][key][0]['prompt_sha256']
                   and all(len(y['ids'])==48 and y['cached']==0 for y in r["requests"]) for r in rows)
        assert all(abs(r['tok_s']*r['wall_ms']-c*48*1000)<1e-5 for r in rows)
        native=outputs(ref['bench'][key]+read('stock2')['bench'][key])
        seq=outputs(rows)
        novel=sum(count for x,y in zip(native,seq) for ids,count in y.items() if ids not in x)
        res[key]=dict(median=metrics(rows),batches=[metrics(a),metrics(b)],
                      spans={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in FIELDS},
                      variants=[len(x) for x in seq],unseen_requests=novel,requests=c*len(rows))
    check_equal=all(t['checks']==ref['checks'] for t in trials)
    same_ids=all([x['ids'] for x in t['checks']]==[x['ids'] for x in ref['checks']] for t in trials)
    return dict(checks_identical=check_equal,check_tokens_identical=same_ids,bench=res)


def profile(name):
    ranks=read(name+'profile')
    assert len(ranks)==4
    result={}
    for key,pattern in (("native","^mhc_post_tilelang"),("post","^mc_sgl_post"),
                         ("fused_boundary","^mhc_fused_post_pre"),("pre","^mhc_pre_big"),
                         ("moe","^fused_moe_kernel$"), ("kda","kda_decode_fusion_many_heads")):
        group=[]
        for r in ranks:
            ks=[k for k in r['kernels'] if re.search(pattern,k['name'])]
            t=sum(k['us'] for k in ks)
            n=sum(k['count'] for k in ks)
            group.append(dict(count=n,us=t,share_pct=100*t/r["total_us"]))
        result[key]=dict(rank_counts=[g['count'] for g in group],
                         mean_share_pct=sum(g['share_pct'] for g in group)/len(group),
                         median_us=median(g['us'] for g in group))
    return result


def main(labels):
    ref=read('stock')
    out={}
    for tag in labels:
        assert tag in (*LABELS,"combo")
        r=aggregate(tag,ref)
        out[tag]=r
        print(tag,'checks + scores',r['checks_identical'],'tokens',r['check_tokens_identical'])
        for case,measure in r['bench'].items():
            print(case,*(round(measure['median'][f],4) for f in FIELDS[:4]),
                  'unseen',measure['unseen_requests'])
        if tag!='stock':
            for mode in ('','long'):
                p=profile(tag+mode)
                r['profile'+mode]=p
                print(mode,[(k,v["rank_counts"][0],round(v["mean_share_pct"],2))
                            for k,v in p.items()])
    if labels==list(LABELS):
        (ROOT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main(sys.argv[1:] or list(LABELS))
