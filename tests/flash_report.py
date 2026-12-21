"""Offline timing and numerical consistency checks. Does not load weights or execute binaries."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median,mean
from minicake_kda import candidates,lower
from minicake_kda.schedule import shortlist
from minicake_kda.mixing import Mixing,lower_mix

ROOT=Path('data/flash')


def read(folder,f):
    return json.loads((folder/(f+'.json')).read_bytes())


def micro(folder):
    k=read(folder,'kda')
    assert k['node']==folder.name and len(k['tests'])==7 and len(k['kernels'])==12
    assert len(k['device_names'])==1 and 'recur' in next(iter(k['device_names']))
    schedules=candidates()
    for sched,obj in zip(schedules,k['kernels']):
        assert asdict(sched)==obj['schedule'] and lower(sched).digest==obj['source']
        assert obj['stats']['instructions']>0 and len(obj['stats']['sass_sha256'])==64
    for case in k['tests']:
        assert len(case['checks'])==12
        for x in case['checks']+[k['graph']]:
            assert 0<=x['out']['nrms']<0.003 and 0<=x['state']['nrms']<1e-5
    assert len(k['measurements'])==5
    for perf in k['measurements']:
        b,t,h=perf['shape']
        assert perf['top']==[schedules.index(p) for p in shortlist(schedules,b*h,t)]
        assert len(perf['ns'])==12 and all(len(v)==39 and min(v)>0 for v in perf['ns'])
        assert len(perf['order'])==3 and all(sorted(o)==list(range(12)) for o in perf['order'])
        assert perf['median_us']==[median(v)/1000 for v in perf['ns']]
        assert perf['selected']==min(perf['top'],key=perf['median_us'].__getitem__)
        assert perf['oracle']==perf['median_us'].index(min(perf['median_us']))
    p=k['measurements'][0]
    win=k['kernels'][p['selected']]
    assert win['schedule']==k['selected'] and win['stats']['spill']==0
    mix=read(folder,'mix')
    assert len(mix['artifacts'])==10 and len(mix['rows'])==8
    for a in mix['artifacts']:
        assert a['source']==lower_mix(Mixing(**a['schedule'])).digest
    z=mix['artifacts'][-1]
    assert all(r['match']==z['schedule'] and r['err'][-1]==r['err'][1]==0
               and min(r['eager_graph_us'],r['cake_graph_us'],r['thread_graph_us'])>0 for r in mix['rows'])
    extra=read(folder,'inductor')['rows']
    assert [r['n'] for r in extra]==[1,16,64] and all(r['cake_max']==0 for r in extra)
    print(folder.name,'kda_us',p['median_us'][p['selected']],'vs_best',min(p['median_us']),
          'mHC',[(r['n'],round(r['inductor_us']/r['cake_us'],3)) for r in extra])
    return win['key'],z['key']


def validate(report,keys,size):
    assert report['done'] and report['model']['layers']==size
    assert (report['kda'],report['mhc'])==keys
    layers=34 if size==45 else 4
    assert len(report['checks'])==2 and len(report['pairs'])==6
    traces=report['checks']+report['pairs']+[report['demo']]
    consistent=True
    for item in traces:
        ref=item['hf']
        assert len(ref['chosen'])==len(ref['ms']) and all(v>0 for v in ref['ms'])
        for name in ('mix','fla','kda','both'):
            if name not in item:continue
            v=item[name]
            assert len(v['chosen'])==len(v['ms']) and all(m>0 for m in v['ms'])
            assert sum(v['ms'])==v['total_ms']
            if name in ('mix','both'):
                assert v['counts']['cake_mix']==size*2*len(v['ms'])
            if name in ('fla','kda','both'):
                assert v['counts']['fla_kda' if name=='fla' else 'cake_kda']==layers*(len(v['ms'])-1)
            same=ref['logits_sha256']==v['logits_sha256']
            if 'argmax_same' in v:
                assert v['argmax_same']==sum(x==y for x,y in zip(v['chosen'],ref['chosen']))
            if same:
                assert ref['chosen']==v['chosen']
            if name=='mix':
                consistent=consistent and same
    for i,row in enumerate(report['pairs']):
        assert list(row)==(['hf','mix'] if i%2==0 else ['mix','hf'])
        for v in row.values():
            assert len(v['ms'])==7 and mean(v['ms'][1:])==v['decode_mean_ms']
            consistent &= v['exact']
    for key,record in report['medians'].items():
        def costs(name):
            return [p[name]['ms'][0] if key=='prefill_ms' else p[name][key] for p in report['pairs']]
        costs0,costs1=costs('hf'),costs('mix')
        ratios=[a/b for a,b in zip(costs0,costs1)]
        assert record==dict(hf=median(costs0),mix=median(costs1),speedup=median(ratios),
                            wins=sum(s>1 for s in ratios),min=min(ratios),max=max(ratios))
    agg=report['medians']
    assert report['eligible']==(size==45 and consistent and agg['total_ms']['speedup']>1.03 and
        agg['total_ms']['wins']>=5 and agg['decode_mean_ms']['speedup']>1.03)
    r=report['replay']
    assert len(r['comparisons'])==layers
    for f in ('cake','fla'):
        assert len(r['cold_ns'][f])==128 and min(r['cold_ns'][f])>0
        assert all(v[f]['out']['nrms']<0.003 and v[f]['state']['nrms']<0.00001 for v in r['comparisons'])
    print('layers',size,'eligible',report['eligible'],'matches',consistent,'total',agg['total_ms'],
          'decode',agg['decode_mean_ms'],'CUPTI us',{f:median(x)/1000 for f,x in r['cold_ns'].items()})


def main():
    if not __debug__:
        raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('--micro',action='store_true')
    args=p.parse_args()
    keys={n:micro(ROOT/n) for n in ['runA','runB']}
    root=ROOT/'runA'
    validate(read(root,'prefix-check'),keys['runA'],5)
    if args.micro:return
    model=read(root,'model')
    validate(model,keys['runA'],45)
    print('PASS')


if __name__=='__main__':
    main()
