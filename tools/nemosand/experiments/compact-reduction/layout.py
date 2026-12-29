"""Cross-check physical CUDA lane mapping, loads and deterministic FP32 reductions."""
import numpy as np
rng=np.random.default_rng(864)
def check(W):
    a=rng.standard_normal((97,W,32,4),dtype='float32')
    original=np.full((97,128,W+1),np.nan,dtype='float32')
    compact=np.full((97,W*64),np.nan,dtype='float32')
    for w in range(W):
        for lane in range(32):
            for q in range(4):
                col=2*(lane%4)+q%2
                row=8*(q//2)+lane//4
                original[:,16*col+row,w]=a[:,w,lane,q]
                if col<4:
                    index=64*w+16*col+row
                    assert np.isnan(compact[:,index]).all()
                    compact[:,index]=a[:,w,lane,q]
    def fold(x):
        if W==16:x=x[:,:,:8]+x[:,:,8:]
        x=x[:,:,:4]+x[:,:,4:]
        x=x[:,:,:2]+x[:,:,2:]
        return x[:,:,0]+x[:,:,1]
    assert np.isfinite(compact).all()
    for rows in range(1,5):
        e=original[:,:16*rows,:W]
        r=compact[:,np.arange(16*rows)[:,None]+64*np.arange(W)]
        assert e.tobytes()==r.tobytes() and fold(e).tobytes()==fold(r).tobytes()
        wrong=compact[:,np.arange(16*rows)[:,None]+63*np.arange(W)]
        assert fold(e).tobytes()!=fold(wrong).tobytes()
for W in (8,16):check(W)
print('PASS both warp counts, all widths 1..4 and bad-stride control')
