"""Hardware-explicit segmented centroid reduction and Lloyd composition."""
from .ir import Update, Schedule, Rules, LloydPlan, bind, verify, verify_loop, Violation
from .lower import emit

__all__ = ["Update","Schedule","Rules","LloydPlan","bind","verify","verify_loop","Violation","emit"]
