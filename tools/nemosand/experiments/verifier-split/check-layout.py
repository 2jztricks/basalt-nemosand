"""Check index coverage in the short-window, single-head recurrent experiment."""
import itertools
from collections import Counter
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
def cover(items, n):
    counts=Counter(items)
    assert len(counts)==n and min(counts)==0 and max(counts)==n-1 and max(counts.values())==1
def channel(head,t):
    if t<128:return head*128+t
    if t<512:return 3072+head*384+t-128
    return 12288+head*192+t-512
def main():
    H,C,L=24,16896,18432
    cover((channel(h,t) for h,t in itertools.product(range(H),range(704))),C)
    cover((h*8192+v*128+x+d*4096+32*i for h,v,x,d,i in
           itertools.product(range(H),range(32),range(32),range(2),range(4))),H*8192)
    # Four-block variant replicates Q/K computation. Only the first block writes them.
    cover((h*8192+(s*16+v)*128+x+i*32 for h,s,v,x,i in
           itertools.product(range(H),range(4),range(16),range(32),range(4))),H*8192)
    cover((12288+h*192+(t//16)*64+16*s+t%16-12288 for h,s,t in
           itertools.product(range(H),range(4),range(48))),H*192)
    cover((h*64+16*s+v for h,s,v in itertools.product(range(H),range(4),range(16))),1536)
    for r in range(4):
        assert [j+r-3 for j in range(4)]==[r-3,r-2,r-1,r]
    count=0
    for rows in range(1,5):
        cover((96*r+(H+h*3+j-1 if j else h) for h,r,j in
               itertools.product(range(H),range(rows),range(4))),96*rows)
        cover((1536*v+h*64+x+32*j for h,v,x,j in
               itertools.product(range(H),range(rows),range(32),range(2))),1536*rows)
        for n in range(1536,4609,128):
            cut=L-n
            # The helper returns part of V and the whole gate, in a compact physical row.
            ix=[channel(h,t)-cut for h,t in itertools.product(range(H),range(512,704)) if channel(h,t)>=cut]
            ix.extend(C+64*h+t-cut for h,t in itertools.product(range(H),range(64)))
            cover((n*r+i for r in range(rows) for i in ix),n*rows)
            assert all(t<cut for t in (3071,12287))
            count+=1
    print(count,'projection shapes and all tape, state, coefficient and output indices covered')
if __name__=='__main__':main()
