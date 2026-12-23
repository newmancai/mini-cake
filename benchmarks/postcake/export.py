"""Write a new FlashInfer translation unit, changing only the HT4 single-cache fast path."""
from pathlib import Path
import argparse, hashlib
from .build import PIN,source

def export(src,dest,h):
    name=f'cake_sparse_mla_dsv4_nvfp4_prefill_h{h}.cu'
    raw=(src/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN[h]
    text=raw.decode()
    orig=text.split('namespace prefill_ht4 {')[1].split('}  // namespace prefill_ht4')[0]
    updated=source(src,h,'genericroute').split('Modification mode genericroute.\n')[1].split('\nextern "C" int launch(')[0]
    assert updated.count('auto off')==12 and text.count(orig)==1
    comment='\n// Mini Cake modification: split payload and scale pointers across the two half-warps before gathering.\n'
    new=text.replace(orig,comment+updated)
    with (dest/name).open('xb') as f:
        f.write(new.encode())
    print(name,hashlib.sha256(new.encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    a.dest.mkdir(exist_ok=False,parents=True)
    for h in PIN: export(a.source,a.dest,h)
