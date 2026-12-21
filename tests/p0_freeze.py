"""Freeze both devices' calibration before starting any search or confirmation."""

from pathlib import Path
import argparse
import json
from minicake_evolve import p0

ROOT = Path("evidence/p0")
NODES = ("runA", "runB")


def load(n, stage):
    return json.loads((ROOT / n / (stage + ".json")).read_bytes())


def freeze():
    calibration = []
    for n in NODES:
        run = load(n, "fit")
        assert (
            run["node"].split(".")[0] == n
            and run["stage"] == "fit"
            and run["builds"] == 20
        )
        assert run["device"] == "NVIDIA H200" and run["sm"] == 132
        calibration.append({k: v["us"] for k, v in run["rows"].items()})
    model = p0.fit(calibration)
    order = {}
    prediction = {}
    for m in p0.MODES:
        result = p0.rank(model, m)
        order[m] = [r.code for _, r, _ in result]
        prediction[m] = {r.code: time for time, r, _ in result}
    return dict(
        model=model, model_sha=p0.digest(model), order=order, prediction=prediction
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    opts = ap.parse_args()
    result = freeze()
    ref = ROOT / "frozen.json"
    if opts.write:
        with ref.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    assert json.loads(ref.read_bytes()) == result
    print("verified", p0.digest(result))
    for m in p0.MODES:
        print(
            m,
            [
                (k, round(result["prediction"][m][k], 2))
                for k in result["order"][m][: p0.TOP]
            ],
        )
