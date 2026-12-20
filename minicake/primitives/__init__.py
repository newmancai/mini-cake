"""Canonical CUDA fragments. Embed at lowering time so source IDs include all dependencies."""
from pathlib import Path

def _read(name):
    return Path(__file__).with_name(name).read_text(encoding='utf8').rstrip()

LOAD_ROW = _read('load_row.cuh')
BOUND = _read('bound.cuh')
