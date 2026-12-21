"""Private single-request text runner. No server or external network access."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import os
import sys

STOP={154820,154827,154829}


def approved(root, adapter, versions):
    """Only the whole-model validation can enable the mixing optimization."""
    try:
        report=json.loads((Path(root)/"model.json").read_bytes())
        return (report['done'] is True and report['eligible'] is True
                and report['model']['layers']==45 and report['model']['devices']==6
                and report['mhc']==adapter.norm.artifact.key
                and report['versions']==versions
                and len(report['pairs'])==6 and len(report['checks'])==2
                and all(p['hf']['logits_sha256']==p['mix']['logits_sha256']
                        for p in report['checks']+report['pairs']+[report['demo']])
                and report['medians']['total_ms']['speedup']>1.03
                and report['medians']['decode_mean_ms']['speedup']>1.03
                and report['medians']['total_ms']['wins']>=5)
    except (ValueError,AttributeError,KeyError,TypeError,OSError):
        return False


def generate(model, adapter, prompt, limit, mode):
    import torch
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4096:
        raise ValueError("expected a short nonempty user prompt")
    if type(limit) is not int or not 1<=limit<=64:
        raise ValueError("expected 1..64 generated tokens")
    if mode not in ('hf','mix'):
        raise ValueError("unreleased mode")
    ids=model.encode(prompt)
    generated=[]
    times=[]
    state=None
    with torch.inference_mode(),adapter.use(mode):
        for i in range(limit):
            start=perf_counter()
            logits,state=model.step(ids if not i else [generated[-1]],state)
            token=logits.argmax(-1).item()
            times.append((perf_counter()-start)*1000)
            generated.append(token)
            if token in STOP:
                break
        counts=dict(adapter.counts)
    return dict(output=model.tokenizer.decode(generated,skip_special_tokens=True),
                backend=mode,input_tokens=len(ids),output_tokens=len(generated),
                stop='eos' if generated[-1] in STOP else 'length',
                forward_ms=times,executed=counts)


def main():
    from importlib.metadata import version
    from .adapter import Adapter
    from .glm import TextModel
    import torch
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.environ.get('MC_WEIGHTS'))
    ap.add_argument('--results',type=Path,default=Path('.'))
    ap.add_argument('--max-new-tokens',type=int,default=32)
    ap.add_argument('--backend',choices=('auto','hf'),default='auto')
    ap.add_argument('--prompt',help="otherwise read one request per line from stdin")
    opt=ap.parse_args()
    if not opt.weights:
        ap.error("set --weights or MC_WEIGHTS")
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr), torch.inference_mode():
        model=TextModel(opt.weights)
        adapter=Adapter(model.model,opt.results)
        versions={k:version(k) for k in
                  ('torch','triton','transformers','fla-core','safetensors','tokenizers')}
        use=opt.backend=='auto' and approved(opt.results,adapter,versions)
        print('text backend', 'mix' if use else 'hf', adapter.rejections,file=sys.stderr)
    prompts=[opt.prompt] if opt.prompt is not None else sys.stdin
    for prompt in prompts:
        try:
            res=generate(model,adapter,prompt.rstrip('\r\n'),opt.max_new_tokens,'mix' if use else 'hf')
        except ValueError as exc:
            res={'error':str(exc)}
        print(json.dumps(res,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
