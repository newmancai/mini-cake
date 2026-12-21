"""Small, synthetic coverage set. Historical inputs are reserved for explicit replay."""
import json
from pathlib import Path
from minicake import core
from minicake.ops import assign, centroid, argmax, csr
from minicake.ops.assign.split import Split
from minicake.ops.centroid import ordered

FIX = Path(__file__).resolve().parents[1] / "fixtures"
ANCHORS = ("B06","H08","O04")
SHAPE = (2,513,137,128)
LENGTHS = (0,1,5,31,32,33,65,257,513,1027,4097,8195,0)
DENSE = (0,1,5,24,32,65,337,1024)*34


def cases():
    result = {k:core.migrate(json.loads((FIX/"ir"/(k+".json")).read_text())) for k in ANCHORS}
    result.update(partition1=core.structural(1),partition3=core.structural(3),tma=core.tma_schedule(),
                  tail64=assign.Program((1,259,137,64)),tail128=assign.Program(SHAPE),
                  split4=Split(assign.Program((1,515,513,128)),4),
                  split8=Split(assign.Program((1,257,1025,128)),8),
                  input=centroid.bind(SHAPE,centroid.Schedule("input",4,4)),
                  bucket=centroid.bind(SHAPE,centroid.Schedule("bucket",16,2,preload=4)),
                  sorted=centroid.bind(SHAPE,centroid.Schedule("sorted",8,4,preload=4)),
                  stable=ordered.stable(SHAPE),csr=csr.Program(DENSE,1024),
                  csr_packed=csr.Program(DENSE,1024,"packed"),
                  short=argmax.bind(argmax.Schedule(32,128,4,4,0,0,0,0,0)),
                  chunk=argmax.bind(argmax.Schedule(8,128,4,2,64,128,256,1,1)),
                  other=argmax.bind(argmax.Schedule(8,128,4,2,512,128,512,2,1)))
    return result


def context(p):
    return dict(lengths=LENGTHS) if isinstance(p,argmax.Program) else {}
