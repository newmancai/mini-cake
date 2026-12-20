"""Drop the arbitrary 4096 upper bound. Admission depends on the actual work in tiles."""
def choose(shape, sm, name, budget):
    """Return the number of slices, or 1 to defer to the original checked kernel."""
    b,n,k,d = shape
    if sm != 132 or "H200" not in name or d != 128:
        return 1
    grid, tiles = b*((n+127)//128), (k+127)//128
    if grid <= 33 and tiles >= 8:
        p = 8
    elif (grid <= 66 and tiles >= 4) or (grid <= 99 and tiles >= 12):
        p = 4
    else:
        return 1
    return p if b*n*p*8 <= budget else 1
