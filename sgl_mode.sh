#!/bin/bash
# Local-only, single TP4 instance. Do not inherit experimental routing by accident.
set -euo pipefail
cd "$(dirname "$0")"
export ROOT="$PWD"
unset MC_SGL_POST SGLANG_MOE_CONFIG_DIR PYTHONPATH
mode=${1:-native}
case "$mode" in
    native) ;;
    post|moe|both)
        config=${MC_PLANS:-$ROOT}
        "$ROOT/.venv/bin/python" -B -m minicake_sgl.validate "$config" "$ROOT/moe_multi"
        if [[ "$mode" == post || "$mode" == both ]]; then
            export MC_SGL_POST="$config/wide.json"
        fi
        if [[ "$mode" == moe || "$mode" == both ]]; then
            export SGLANG_MOE_CONFIG_DIR="$ROOT/moe_multi"
        fi ;;
    *) echo "usage: bash sgl_mode.sh [native|post|moe|both]" >&2; exit 2 ;;
esac
exec bash "$ROOT/sgl_serve.sh"
