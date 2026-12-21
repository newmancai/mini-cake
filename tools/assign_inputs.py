"""Stamp a new Assign study. Never replace an existing experiment."""
import hashlib
import json
from pathlib import Path


def main():
    files = sorted(p for folder in ("minicake", "minicake_evolve", "minicake_host",
                                    "minicake_family", "tests", "fixtures")
                   for p in Path(folder).rglob("*")
                   if p.is_file() and p.suffix in (".py", ".cu", ".in", ".json", ".h", ".cuh"))
    if not Path("fixtures/cake124.json").is_file() or not Path("tests/mc2_run.py").is_file():
        raise SystemExit("Run from a clean Mini Cake source checkout")
    data = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for group, stem in (("eq1","eq"), ("mc1","mc"), ("mc2","mc2")):
        filename = stem+"-inputs.json"
        targets = [Path(filename), Path("evidence")/group/filename]
        for target in targets:
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("x",encoding="utf8",newline="\n") as f:
                json.dump(data, f, sort_keys=True,indent=1)
    print("Pinned",len(data),"files")


if __name__=="__main__":
    main()
