"""Partial source front end for archived kernels. Does not parse arbitrary CUDA.
Extract recognized commitments, then apply operand, async group and fragment rules.
No filenames, performance results or labels are visible to inspect_source().
"""
import re
from .ir import Finding, require
from .contracts import Operand, Rotation, check_swizzle

def product(expr):
    parts=expr.strip('()').split('*')
    if len(parts)>3 or not all(x.isdigit() and len(x)<=7 for x in parts):
        raise ValueError('not constant')
    v=1
    for x in parts:v*=int(x)
    return v

def check_fragments(x4,row,chunk):
    # ldmatrix.x4 emits registers in the order of four 8x8 tiles.
    # A pair of .m16n8k16 B operands consumes (row0,k0),(row0,k8),(row8,k0),(row8,k8).
    for lane in range(32 if x4 else 16):
        expect=(lane%8+8*(lane//16),(lane//8)%2)
        got=(row(lane),chunk(lane))
        require(got==expect, "FRAGMENT", f"B/lane[{lane}]", f'FRAGMENT B lane={lane} row/chunk={got} expected={expect}')

def inspect_source(code):
    source=re.sub(r'//[^\n]*|/\*.*?\*/','',code,flags=re.S)
    s=re.sub(r'\s+','',source)
    evidence=[]
    def record(family,token,**values):
        line=next((i for i,l in enumerate(code.splitlines(),1) if token in re.sub(r'\s+','',l)),None)
        ev=dict(contract=family,line=line,expression=token,values=values)
        evidence.append(ev)
        return ev
    try:
        # BF16 pointer arithmetic. The descriptor is formed *after* adding the offset.
        m=re.search(r'intoff=\(i>>2\)\*(\(?[0-9*]+\)?\+?)\+?\(i&3\)\*(\d+);',s)
        wg=re.search(r'dot128\(d,mem\+\(tid>>7\)\*(\(?[0-9*]+\)?),',s)
        if m and wg and 'desc(x+off)' in s and 'row=(j>>3)&127' in s and 'h=j>>10' in s:
            half=2*product(m[1].rstrip('+'));step=2*int(m[2]);pitch=2*product(wg[1])
            record('bf16_pointer',m[0],half=half,step=step,wg=pitch,wg_expression=wg[0])
            Operand(128,128,pitch,half,step,1024).check('x')
            Operand(128,128,0,half,step,1024).check('c')
        # 64-row shared slabs loaded by 128 threads. Descriptor offsets count 16-byte units.
        m=re.search(r'intoff=\(i>>2\)\*(\d+)\+(?:(\d+)\*)?\(i&3\);',s)
        if m and '8192*h+16*' in s and '"l"(a+off),"l"(b+off)' in s and 'm64n64k16' in s:
            step=16*int(m[2] or 1)
            record('descriptor_units',m[0],step=step,half=int(m[1])*16)
            Operand(64,64,0,int(m[1])*16,step,1024).check('x')
        # Two separately packed 64-row X tiles.
        wg=re.search(r'desc\(x\+\(threadIdx.x>>7\)\*(\d+)\)',s)
        m=re.search(r'intoff=\(i/4\)\*(\d+)\+\(i%4\)\*(\d+);',s)
        if wg and m and 'load64(x+16384,' in s and 'load64(x,' in s:
            record('partitioned_x',wg[0],wg=int(wg[1]),slab=64)
            Operand(128,64,int(wg[1]),int(m[1])*16,int(m[2])*16,1024).check('x')
        # SW128 encodes a 128-byte row in each K half, not one 256-byte row.
        stride=re.search(r'(\d+)ull<<32',s)
        pitch=re.search(r'return\(row\*(\d+)\+',s)
        if stride and pitch and 'sm+offset(r,q)' in s and '1ull<<62' in s:
            record('swizzle_stride',pitch[0],row=int(pitch[1])*16,stride=int(stride[1])*16)
            check_swizzle(int(pitch[1])*16, int(stride[1])*16, "shared")
        # Shared vs separate K-half displacements in asymmetric m64n64 WGMMA.
        m=re.search(r'constexprintoffs=\(k/4\)\*(\d+)\+(\d+)\*\(k%4\);',s)
        n=re.search(r'm64n(64|128)k16',s)
        sep=re.search(r'"l"\(b\+\(k/4\)\*(\d+)\+(\d+)\*\(k%4\)\)',s)
        if m and n and 'r+(j%4)*32' in s and ('"l"(b+offs)' in s or sep):
            rows=int(n[1])
            if rows==128 or 'r+(j%2)*32' in s:
                h,step=(int((sep or m)[j])*16 for j in [1,2])
                record('asymmetric_c',m[0],rows=rows,half=h,inner=step,separate=bool(sep))
                Operand(rows,rows,0,h,step,1024).check('c')
        # Cooperative HMMA ring: a writer may reach next iteration's prefetch before
        # a peer has finished reading. A cp.async.wait is not an inter-warp barrier.
        m=re.search(r'uint4s\[(\d+)\]\[512\]',s)
        if m and 'intbuf=(k>>5)' in s and 'stage(sm+8192*' in s and '8192*buf+' in s and 'ldmatrix.sync' in s:
            depth=int(m[1])
            start=s.index('for(intk=0;k<1024;k+=32)') if 'for(intk=0;k<1024;k+=32)' in s else -1
            pre=s.index('stage(sm+8192*');read=s.index('8192*buf+')
            if 0<=start<pre<read and ('(buf^1)' in s or '((buf+1)%3)' in s):
                release='__syncthreads()' in s[read:] or '__syncthreads()' in s[start:pre]
                record('ring_lifetime',m[0],slots=depth,release=release)
                ring=Rotation(depth);ring.write(0);ring.commit()
                for i in range(3):
                    ring.write(i+1);ring.commit();ring.wait(1);ring.sync()
                    ring.read(i);ring.drain()
                    if release:ring.sync()
        # Count the actual cp.async groups reaching the first overlapped iteration.
        # First issue consumes tile 0, the next issue must have tile 1 published.
        if 'descriptor(B+((tile+1)&3)*16384)' in s and 'transfer<64>(B+32768' in s:
            a=s.index('transfer<64>(B,c)');b=s.index('descriptor(B+((tile+1)&3)*16384)')
            prefix=s[a:b]
            waits=re.findall(r'cp.async.wait_group(\d+);',prefix)
            if len(waits)==2 and prefix.count('cp.async.commit_group;')==3 and prefix.count('__syncthreads()')==2:
                record('cp_group_visibility','descriptor(B+((tile+1)&3)*16384)',groups=3,waits=waits)
                ring=Rotation(4)
                for j in range(3):ring.write(j);ring.commit()
                for j,w in enumerate(waits):ring.wait(int(w));ring.sync();ring.read(j)
        if 'm16n8k16.row.col' in s and 'tile_addr(cb,' in s:
            if 'col+16*j+(lane&15),2*k+(lane>>4)' in s and 'b[j/2]+(j&1)*2' in s:
                record('ldmatrix_B','col+16*j+(lane&15),2*k+(lane>>4)',width=4)
                check_fragments(True,lambda l:l&15,lambda l:l>>4)
            elif 'col+16*j+(lane&7)+((lane>>4)*8),2*k+((lane>>3)&1)' in s:
                record('ldmatrix_B','col+16*j+(lane&7)+((lane>>4)*8)',width=4)
                check_fragments(True,lambda l:(l&7)+8*(l>>4),lambda l:(l>>3)&1)
            elif 'ldm2(tile_addr(cb,col+8*j+(lane&7),2*k+((lane>>3)&1))' in s:
                record('ldmatrix_B','ldm2(tile_addr(cb,col+8*j+(lane&7)',width=2)
                check_fragments(False,lambda l:l&7,lambda l:(l>>3)&1)
    except Finding as ex:
        return dict(status='reject',reason=str(ex),finding=ex.dump(),evidence=evidence)
    return dict(status='checked' if evidence else 'unsupported',evidence=evidence)
