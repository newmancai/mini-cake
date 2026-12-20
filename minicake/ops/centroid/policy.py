"""Route on workload, never on sample ID, tensor address or a held-out measurement."""
from .ir import Schedule
from ..assign.ir import check_shape

def choose(shape):
    b,n,k,d=check_shape(shape)
    # No prefix launch for tiny grids, sparse key reuse or unsupported scan sizes.
    useful=b*n*d >= 4*(1<<20) and (n>=8*k or b*n*d>=8*(1<<20))
    if k<=16384 and useful:
        return Schedule("bucket",16,2,preload=4)
    if n<16384 or n<8*k:
        return Schedule("input",4,4)
    return Schedule("input",8,4)

def sorted_control(shape):
    b,n,k,d=check_shape(shape)
    return Schedule("sorted",8 if b*n<32768 else 16,4,preload=4)
