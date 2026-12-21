"""Sequential six-GPU HF text inference. Offline single-process evaluation."""
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter
import hashlib
import subprocess
import torch
from minicake_kda.glm import TextModel
from minicake_kda.adapter import Adapter
from .flash_replay import replay


CHECKS=("请只用中文回答，中国的首都是哪里？","Write just the integer for twelve times seven.")
SPEED="Continue the following list of odd numbers with no explanation: 1, 3, 5, 7,"
DEMO="请只输出结果，17 加 25 等于多少？"
STOP=(154820,154827,154829)


def clocks(model):
    for i in range(model.ndev):
        torch.cuda.synchronize(i)


def trace(m,a,mode,ids,n,forced=None,capture=False,demo=False):
    with a.use(mode,capture=capture):
        hist=[]
        picked=[]
        latency=[]
        past=None
        buf=ids
        clocks(m)
        for i in range(n):
            t=perf_counter()
            scores,past=m.step(buf,past)
            decision=scores.argmax(-1).item()
            latency.append(1000*(perf_counter()-t))
            hist.append(scores)
            picked.append(decision)
            if demo and decision in STOP:
                break
            buf=[forced[i] if forced is not None else decision]
        stats=dict(chosen=picked,counts=dict(a.counts),ms=latency,total_ms=sum(latency),
                   decode_mean_ms=statistics.mean(latency[1:]) if len(latency)>1 else None)
        all_logits=torch.cat(hist).float().cpu()
        assert torch.isfinite(all_logits).all() and all_logits.shape==(len(latency),154880)
        stats['logits_sha256']=hashlib.sha256(all_logits.numpy().tobytes()).hexdigest()
        if mode in ('mix','both','fla_mix'):
            assert a.counts['cake_mix']==m.size*2*len(latency)
        if mode in ('kda','both','fla','fla_mix'):
            name='fla_kda' if mode.startswith('fla') else 'cake_kda'
            assert a.counts[name]==(len(latency)-1)*(34 if m.size==45 else 4)
        return stats,all_logits


def delta(x,y):
    return dict(exact=torch.equal(x,y),argmax_same=int((x.argmax(1)==y.argmax(1)).sum()),
                absmax=(x-y).abs().amax(1).tolist(),
                relative_rms=((x-y).square().mean(1)/y.square().mean(1)).sqrt().tolist())


def run_summary(pairs):
    data={}
    for label in ('total_ms','decode_mean_ms','prefill_ms'):
        def value(r):
            return r['ms'][0] if label=='prefill_ms' else r[label]
        ratios=[value(pair['hf'])/value(pair['mix']) for pair in pairs]
        data[label]=dict(hf=statistics.median([value(p['hf']) for p in pairs]),
                         mix=statistics.median([value(p['mix']) for p in pairs]),
                         speedup=statistics.median(ratios),wins=sum(x>1 for x in ratios),
                         min=min(ratios),max=max(ratios))
    return data


def specs():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    return [v.split(', ') for v in rows.strip().splitlines()
            if v.split(',')[0] in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]


@torch.inference_mode()
def run(layers):
    gpus=specs()
    if not all(int(r[2])<128 and int(r[3])==0 for r in gpus):
        raise RuntimeError(f"devices not idle {gpus}")
    assert __debug__ and layers in (5,45)
    path=Path("model.json" if layers==45 else "prefix-check.json")
    if path.exists():
        raise FileExistsError(path)
    m=TextModel(os.environ['MC_WEIGHTS'],layers=layers)
    a=Adapter(m.model)
    assert not a.rejections, a.rejections
    stats=dict(gpus=gpus,model=m.summary,checks=[],pairs=[],versions={k:version(k) for k in
               ('torch','triton','transformers','fla-core','safetensors','tokenizers')},
               cuda=torch.version.cuda,env=os.environ['CUDA_VISIBLE_DEVICES'],
               kda=a.kernel.artifact.key,mhc=a.norm.artifact.key)
    def save():
        path.with_suffix('.tmp').write_text(json.dumps(stats,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf-8')
        path.with_suffix('.tmp').replace(path)
    save()
    for prompt in CHECKS:
        ids=m.encode(prompt)
        before,reference=trace(m,a,'hf',ids,8)
        pack=dict(prompt=prompt,length=len(ids),hf=before)
        for mode in ('mix','fla','kda','both'):
            trial,other=trace(m,a,mode,ids,8,before['chosen'])
            trial.update(delta(other,reference))
            pack[mode]=trial
            print('correctness',mode,trial['exact'],trial['argmax_same'],max(trial['absmax']),
                  trial['counts'],flush=True)
        stats['checks'].append(pack)
        save()
    ids=m.encode(SPEED)
    warm,ref=trace(m,a,'hf',ids,7)
    assert ref.shape[0]==7
    trace(m,a,'mix',ids,7,warm['chosen'])
    stats['speed_prompt']=SPEED
    stats['tokens_in']=len(ids)
    for i in range(6):
        pair={}
        for mode in (('hf','mix') if i%2==0 else ('mix','hf')):
            now,scores=trace(m,a,mode,ids,7,warm['chosen'])
            now.update(delta(scores,ref))
            pair[mode]=now
        stats['pairs'].append(pair)
        print('pair',i,[(n,round(o['total_ms'],2),round(o['decode_mean_ms'],2),o['exact'])
                        for n,o in pair.items()],flush=True)
        save()
    summary=run_summary(stats['pairs'])
    stats['medians']=summary
    for stage in summary:
        print(stage,summary[stage],flush=True)
    same=(all(p['mix']['logits_sha256']==p['hf']['logits_sha256'] for p in stats['checks'])
          and all(v['exact'] and v['logits_sha256']==warm['logits_sha256']
                  for p in stats['pairs'] for v in p.values()))
    ok=(same and summary['total_ms']['speedup']>1.03 and summary['total_ms']['wins']>=5
        and summary['decode_mean_ms']['speedup']>1.03)
    stats['eligible']=ok and layers==45
    demo={}
    for mode in ('hf','mix'):
        sample,logits=trace(m,a,mode,m.encode(DEMO),12,demo=True)
        demo[mode]=sample
        if layers==45:
            sample['reply']=m.tokenizer.decode(sample['chosen'],skip_special_tokens=True)
            print('demo',mode,repr(sample['reply']),flush=True)
    stats['demo']=dict(prompt=DEMO,**demo)
    stats['eligible'] &= demo['hf']['logits_sha256']==demo['mix']['logits_sha256']
    save()
    with torch.cuda.device(0):
        trace(m,a,'hf',m.encode(CHECKS[0]),2,capture=True)
        assert len(a.samples)==(34 if layers==45 else 4)
        stats['replay']=replay(a.samples,a.kernel)
    stats['end']=specs()
    stats['done']=True
    save()
    print("DONE",layers,"eligible",stats['eligible'],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
