"""Isolated text-only GLM-5.3-Flash loader. No import from the model directory."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.glm5_next import modeling_glm5_next as hf

KEY = 'model.language_model.'
INDEX = 'model.safetensors.index.json'
PINS = {'config.json': 'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f',
        INDEX: '3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05'}


def dequant(raw, scale):
    m,n=raw.shape
    if m%128 or n%128 or scale.shape!=(m//128,n//128) or raw.dtype!=torch.float8_e4m3fn:
        raise ValueError(f"expected regular FP8 block matrix, got {raw.shape}, {scale.shape}")
    a=raw.view(m//128,128,n//128,128)
    return (a.float()*scale[:,None,:,None].float()).reshape(m,n).to(torch.bfloat16)


class Reader:
    def __init__(self, root):
        self.root=Path(root)
        for f,want in PINS.items():
            if hashlib.sha256((self.root/f).read_bytes()).hexdigest()!=want:
                raise ValueError(f"unexpected GLM checkpoint layout in {f}")
        self.index=json.loads((self.root/INDEX).read_bytes())['weight_map']
        self.fds={}
        self.used=set()
        self.quantized=0

    def get(self, name, device):
        part=self.index[name]
        if part not in self.fds:
            self.fds[part]=safe_open(str(self.root/part),framework="pt",device="cpu")
        self.used.add(name)
        return self.fds[part].get_tensor(name).to(device)

    def weight(self,name,device):
        data=self.get(name,device)
        if data.dtype==torch.float8_e4m3fn:
            self.quantized+=1
            data=dequant(data,self.get(name+"_scale_inv",device))
        if data.dtype not in (torch.float32,torch.bfloat16):
            raise ValueError(f"unsupported source dtype at {name}")
        return data

    def layer(self, layer, i, device):
        zone=KEY+f'layers.{i}.'
        weights={}
        for name,target in layer.state_dict().items():
            if name.startswith('mlp.experts.'):
                out=torch.empty(target.shape,dtype=torch.bfloat16,device=device)
                parts=['down'] if name.endswith('down_proj') else ['gate','up']
                for expert in range(target.size(0)):
                    prefix=zone+f'mlp.experts.{expert}.'
                    for dst,what in zip(out[expert].chunk(len(parts),dim=0),parts):
                        src=self.weight(prefix+what+'_proj.weight',device)
                        if src.shape!=dst.shape:
                            raise ValueError(name)
                        dst.copy_(src)
                weights[name]=out
            elif name=='self_attn.conv1d.weight':
                weights[name]=torch.cat([self.weight(zone+f'self_attn.{k}_conv1d.weight',device)
                                         for k in 'qkv']).float()
            else:
                src=name.replace('self_attn.forget_gate.','self_attn.')
                for label in ('attn','ffn'):
                    src=src.replace(label+'_hc.','hc_'+label+'_')
                data=self.weight(zone+src,device)
                weights[name]=data.float() if name=='mlp.gate.weight' else data
        layer.load_state_dict(weights,strict=True,assign=True)
        missing=[name for name in self.index if name.startswith(zone) and name not in self.used]
        if missing:
            raise RuntimeError(f'unused layer tensor {missing[:2]}')


def transfer(dev):
    def move(x):
        if torch.is_tensor(x):
            return x.to(dev,non_blocking=True)
        if isinstance(x,dict):
            return {k:move(v) for k,v in x.items()}
        return x
    def hook(layer,args,kw):
        return tuple(move(x) for x in args),{k:move(v) if k!='cache' else v for k,v in kw.items()}
    return hook


class TextModel:
    """One process, one active request. Place whole layers sequentially, never shard state."""
    def __init__(self, directory, *, layers=45):
        from tokenizers import Tokenizer
        if layers not in (5,10,45):
            raise ValueError("use an explicit test prefix or the entire text model")
        ndev=6 if layers==45 else (2 if layers==5 and torch.cuda.device_count()==2 else 1)
        if torch.cuda.device_count()!=ndev:
            raise RuntimeError(f"expected {ndev} individually visible devices")
        for i in range(ndev):
            props=torch.cuda.get_device_properties(i)
            if "H200" not in props.name or props.multi_processor_count!=132:
                raise RuntimeError('unvalidated GPU')
            if torch.cuda.mem_get_info(i)[0] < (113 if layers!=5 else 45)*2**30:
                raise RuntimeError('insufficient available GPU memory')
        began=perf_counter()
        reader=Reader(directory)
        cfg=hf.Glm5NextConfig.from_pretrained(directory,local_files_only=True).text_config
        if (cfg.num_hidden_layers,cfg.num_local_experts,cfg.hidden_size,cfg.linear_num_heads,
            cfg.linear_head_dim,cfg.hc_mult,cfg.hc_sinkhorn_iters,cfg.hc_eps)!=(45,288,4096,64,128,4,20,1e-6):
            raise RuntimeError("incompatible Flash config")
        cfg._attn_implementation='eager'
        cfg._experts_implementation='eager'
        with torch.device('meta'):
            model=hf.Glm5NextTextModel(cfg)
        model.layers=model.layers[:layers]
        self.size=layers
        self.ndev=ndev
        model.embed_tokens.load_state_dict({'weight':reader.weight(KEY+'embed_tokens.weight','cuda:0')},assign=True)
        for i,layer in enumerate(model.layers):
            dev=(int(i>=3) if layers==5 and ndev==2 else max(0,(i-3)//7))
            with torch.cuda.device(dev):
                reader.layer(layer,i,f'cuda:{dev}')
                if dev:
                    layer.register_forward_pre_hook(transfer(torch.device('cuda',dev)),with_kwargs=True)
                torch.cuda.synchronize()
                print('loaded',i,dev,round(torch.cuda.memory_allocated(dev)/2**30,2),round(perf_counter()-began,2),flush=True)
        end=f'cuda:{ndev-1}'
        model.norm.load_state_dict({'weight':reader.weight(KEY+'norm.weight',end)},assign=True)
        self.head=reader.weight('lm_head.weight',end)
        self.model=model.eval()
        self.model.requires_grad_(False)
        if any(w.is_meta for w in list(model.parameters())+list(model.buffers())):
            raise RuntimeError("uninitialized weights")
        self.tokenizer=Tokenizer.from_file(str(Path(directory)/'tokenizer.json'))
        self.summary=dict(layers=layers, devices=ndev,quantized_matrices=reader.quantized,
                          shards=len(reader.fds),input_tensors=len(reader.used),
                          numel=sum(x.numel() for x in model.parameters())+self.head.numel(),
                          memory_gib=[torch.cuda.memory_allocated(i)/2**30 for i in range(ndev)],
                          load_s=perf_counter()-began)
        print('LOADED',self.summary,flush=True)

    def encode(self,prompt):
        ids=self.tokenizer.encode('[gMASK]<sop><|user|>'+prompt+'<|assistant|><think></think>',
                                  add_special_tokens=False).ids
        if not 4<=len(ids)<=192:
            raise ValueError('only short prompts in this smoke deployment')
        return ids

    def step(self,ids,cache=None):
        x=torch.tensor([ids],device='cuda:0')
        out=self.model(input_ids=x,cache=cache,use_cache=True)
        logits=F.linear(out.last_hidden_state[:,-1],self.head).float()
        return logits,out.cache
