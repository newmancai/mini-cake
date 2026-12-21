#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export ROOT="$PWD"
export W="${MC_WEIGHTS:?set MC_WEIGHTS to the local checkpoint directory}"

export VIRTUAL_ENV=$ROOT/.venv
export PATH=$VIRTUAL_ENV/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export CPATH="${CPATH:-/usr/include/python3.12:/usr/include}"
export TORCH_CUDA_ARCH_LIST=9.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MAX_JOBS=6
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export SGLANG_JIT_NUM_THREADS=4
export SG_PORT=${SG_PORT:-31953}
export SGLANG_ENABLE_JIT_DEEPGEMM=1
if [[ -n "${MC_SGL_POST:-}" ]]; then
  test -r "$MC_SGL_POST"
  export PYTHONPATH="$ROOT/sgl_hook:$ROOT"
fi
python - <<'PY'
import os,socket,subprocess
ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert len(set(ids))==len(ids)==4
for x in ids:
 r=subprocess.check_output(['nvidia-smi','-i',x,'--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 print(x,r)
 assert 'H200' in r[0] and int(r[1])<128 and int(r[2])==0
with socket.socket() as s:s.bind(('127.0.0.1',int(os.environ['SG_PORT'])))
PY
exec python -m sglang.launch_server --model-path "$W" --served-model-name glm-5.3-flash \
  --host 127.0.0.1 --port "$SG_PORT" --tp-size 4 --context-length 8192 \
  --max-running-requests 16 --max-total-tokens 65536 --mem-fraction-static 0.82 \
  --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 16 \
  --disable-multimodal --kv-cache-dtype bfloat16 --dsa-prefill-backend tilelang --dsa-decode-backend tilelang "$@"
