"""Local-only SGLang native HTTP test. Synthetic prompts only, no API credentials."""
import argparse
import hashlib
import http.client
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from statistics import median
from threading import Barrier
from time import perf_counter
from tokenizers import Tokenizer

PORT=int(os.environ.get('SG_PORT','31953'))
CASE=[(1,29),(1,512),(1,3072),(8,512)]
NOUT=48
KEYS=('version','tp_size','dp_size','context_length','quantization','dtype',
      'kv_cache_dtype','moe_runner_backend','attention_backend','dsa_prefill_backend',
      'dsa_decode_backend','max_running_requests','chunked_prefill_size',
      'cuda_graph_max_bs_decode','linear_attn_backend','disable_cuda_graph',
      'disable_radix_cache','enable_deterministic_inference','max_total_tokens',
      'stream_interval','stream_output','served_model_name','disable_multimodal')


def send(path,obj=None):
    con=http.client.HTTPConnection('127.0.0.1',PORT,timeout=240)
    headers={'Content-Type':'application/json'}
    key=os.environ.get('SGLANG_ADMIN_API_KEY')
    if key and path.split('?')[0] in ('start_profile','stop_profile','flush_cache'):
        headers['Authorization']='Bearer '+key
    try:
        con.request('GET' if obj is None else 'POST','/'+path,
                    None if obj is None else json.dumps(obj),headers)
        res=con.getresponse()
        data=res.read()
        if res.status!=200:
            raise RuntimeError((res.status,data[:500]))
        return data
    finally:
        con.close()


def encode(text):
    return tokenizer.encode(text,add_special_tokens=False).ids


def prompt(n,i):
    prefix=encode('[gMASK]<sop><|user|>Note '+str(i)+'.')
    suffix=encode(' Write the numbers from one to one hundred in order.<|assistant|><think></think>')
    m=n-len(prefix)-len(suffix)
    assert m>=0,(n,m)
    return prefix+(encode(' Test data for the request. ')*m)[:m]+suffix


def flush():
    send('flush_cache?timeout=10',{})


def generate(ids,k,barrier):
    obj=dict(input_ids=ids,stream=True,
             sampling_params=dict(temperature=0,max_new_tokens=k,ignore_eos=True))
    body=json.dumps(obj)
    con=http.client.HTTPConnection('127.0.0.1',PORT,timeout=240)
    con.connect()
    barrier.wait(timeout=15)
    t0=perf_counter()
    try:
        con.request('POST','/generate',body,{'Content-Type':'application/json'})
        res=con.getresponse()
        if res.status!=200:
            raise RuntimeError((res.status,res.read()[:500]))
        first=None
        frames=[]
        for raw in res:
            if not raw.startswith(b'data:'):
                continue
            t=perf_counter()
            data=raw[5:].strip()
            if data==b'[DONE]':
                break
            frame=json.loads(data)
            meta=frame['meta_info']
            count=meta['completion_tokens']
            if not count:
                continue
            frames.append(frame)
            if first is None:
                first=t
                assert count==1,('first frame',count)
            if count==k:
                end=t
                break
        assert frames and count==k and meta['prompt_tokens']==len(ids),meta
        assert meta.get('cached_tokens',0)==0,meta.get('cached_tokens')
        outs=frame.get('output_ids',[])
        if len(outs)!=k:
            outs=[i for f in frames for i in f['output_ids']]
        assert len(outs)==k,len(outs)
        return dict(t0=t0,end=end,ttft_ms=(first-t0)*1000,tpot_ms=(end-first)*1000/(k-1),
                    latency_ms=(end-t0)*1000,ids=outs,cached=meta.get('cached_tokens'))
    finally:
        con.close()


def batch(c,n,k=NOUT):
    ids=[prompt(n,i) for i in range(c)]
    flush()
    gate=Barrier(c)
    with ThreadPoolExecutor(c) as pool:
        jobs=[pool.submit(generate,seq,k,gate) for seq in ids]
        results=[j.result() for j in jobs]
    t0=min(x['t0'] for x in results)
    dt=max(x['end'] for x in results)-t0
    skew=max(x['t0'] for x in results)-t0
    for x in results:
        x.pop('t0')
        x.pop('end')
    return dict(requests=results,prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                start_span_ms=skew*1000,wall_ms=dt*1000,tok_s=k*c/dt,
                ttft_ms=median(x['ttft_ms'] for x in results),
                tpot_ms=median(x['tpot_ms'] for x in results))


def check():
    answers=[]
    for q in ('What is 7 times 8? Only give the number.',
              '中国的首都是哪座城市？只写城市名。',
              'Write a one-line Python function to square a number.'):
        flush()
        seq=encode('[gMASK]<sop><|user|>'+q+'<|assistant|><think></think>')
        data=json.loads(send('generate',dict(input_ids=seq,return_logprob=True,logprob_start_len=-1,
                   sampling_params=dict(temperature=0,max_new_tokens=32))))
        meta=data['meta_info']
        answers.append(dict(q=q,text=data['text'],ids=data['output_ids'],
                            scores=meta.get('output_token_logprobs',[])))
        print('check',q,data['text'][:100])
    return answers


def run(label,reps):
    info=json.loads(send('server_info'))
    out=dict(server={k:info[k] for k in KEYS if k in info},output_tokens=NOUT,checks=check(),
             bench={f'{c}x{n}':[] for c,n in CASE},warmups=[])
    print(out['server'])
    for c,n in CASE:
        out['warmups'].append(batch(c,n))
        print('warm',c,n)
    rng=Random(537)
    for i in range(reps):
        for c,n in rng.sample(CASE,len(CASE)):
            r=batch(c,n)
            out['bench'][f'{c}x{n}'].append(r)
            print(i,c,n,*(round(r[x],3) for x in ('ttft_ms','tpot_ms','tok_s')))
        Path(label+'.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False))
    print('DONE')


def profile(tag,c,n,k):
    batch(c,n,k)
    flush()
    path=Path('trace_'+tag).resolve()
    path.mkdir(exist_ok=False)
    print(send('start_profile',dict(output_dir=str(path),activities=['GPU'],record_shapes=False,
               with_stack=False,profile_by_stage=False,profile_prefix=tag)))
    try:
        result=batch(c,n,k)
    finally:
        print(send('stop_profile',{}))
    print('profiled',c,n,k,result['wall_ms'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--reps',type=int,default=9)
    ap.add_argument('--profile',nargs=3,type=int)
    ap.add_argument('--check-input',action='store_true')
    args=ap.parse_args()
    tokenizer=Tokenizer.from_file(str(Path(os.environ['W'])/'tokenizer.json'))
    assert args.tag.isalnum()
    if args.check_input:
        print([len(prompt(n,0)) for c,n in CASE])
        print(tokenizer.decode(prompt(29,0),skip_special_tokens=False))
    elif args.profile:
        profile(args.tag,*args.profile)
    else:
        run(args.tag,args.reps)
