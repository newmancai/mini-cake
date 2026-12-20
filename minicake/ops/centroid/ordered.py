"""Stable owner lowering. Reuse the verified base and select the sort representation by key width."""
from dataclasses import dataclass
from string import Template
from pathlib import Path
from ...errors import require
from ..assign.ir import check_shape
from .ir import Update, bind, verify, Schedule
from .lower import common

HERE=Path(__file__).parent
WIDTHS=(4,8,16)
def ordered(shape,warps=4):
    return bind(shape,Schedule("sorted",0,warps,"owner"))


@dataclass(frozen=True)
class OrderedPlan:
    workspace:int
    route:str
    slots:int
    grid:tuple


@dataclass(frozen=True)
class SplitRuns:
    root:Update
    width:int=16
    slot:str="sorted_id_plus_tile"
    merge:str="increasing_tile"
    empty:str="zero_edges"
    stages:tuple=("stable_sort","clear_edges","pack","fold","mean_shift","reduce_max")

    def verify(self,limit=None):
        target=verify(self.root)
        b,n,k,d=target.shape
        require(self.root.schedule.merge=="owner" and self.root.rules.order=="fixed",
                "DETERMINISM","root","requires ordered owner reduction")
        r=self.width
        require(type(r) is int and r in WIDTHS,"TILE","width","4, 8 or 16")
        require(self.slot=="sorted_id_plus_tile","DISJOINT","slot","monotone tile and key")
        require(self.merge=="increasing_tile","ORDER","merge","one writer per dimension")
        require(self.empty=="zero_edges","EMPTY","empty","empty clusters must have a zero length")
        require(self.stages==SplitRuns.stages,"FLOW","stages","missing grouping or reduction barrier")
        tiles=(n+r-1)//r
        slots=tiles+k-1
        require(slots<2**31,"SLOTS","stride","32-bit slot stride")
        need=12*b*n+8*b*k+4*b*slots*d
        require(limit is None or type(limit) is int and need<=limit,"WORKSPACE","limit","slot arena too small")
        g=target.groups
        return OrderedPlan(need,f'ordered/r{r}/w{self.root.schedule.warps}/d{d}',slots,((tiles+g-1)//g,b,1))



@dataclass(frozen=True)
class PackedKey:
    shape: tuple
    row_bits:int
    end_bit:int
    stable:bool=True
    reuse:str="input_keys_then_order"

    @classmethod
    def make(cls,shape):
        b,n,k,d=check_shape(shape)
        shift=(n-1).bit_length()
        return cls(shape,shift,shift+max(1,(b*k-1).bit_length()))

    def verify(self):
        b,n,k,d=check_shape(self.shape)
        require(self.stable is True and self.reuse=="input_keys_then_order","ORDER","stable","key order before fold")
        require(type(self.row_bits) is int and type(self.end_bit) is int and
                0<=self.row_bits<31 and self.row_bits<self.end_bit<=32,"WIDTH","packed","fields must fit in u32")
        require(n<=1<<self.row_bits and b*k<=1<<(self.end_bit-self.row_bits),
                "KEY","packed","row bits or joint batch-cluster key too narrow")
        require(b*n<=2**31-1024 and b*k<=2**31-1024,"OFFSET","packed","item bounds")
        return self.row_bits,self.end_bit



def stable(shape):
    b,n,k,d = shape
    return SplitRuns(ordered(shape,2),8 if n<=8192 or d<=64 else 16)


def use_radix(shape):
    key = PackedKey.make(shape)
    if key.end_bit > 32 or key.row_bits >= 31:
        return False
    key.verify()
    return True


def emit(p):
    p.verify()
    d = p.root.shape[-1]
    case = f"case {d}: if(width=={p.width}) return exact<{d},{p.width}>(a,order,edges,slots,warps,st); break;"
    src = common() + Template((HERE/'ordered.cu.in').read_text()).substitute(cases=case)
    if use_radix(p.root.shape):
        src += (HERE/'radix.cu').read_text()
    return src
