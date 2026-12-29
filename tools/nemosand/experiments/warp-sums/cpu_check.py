"""Model the per-lane indexing and exact addition tree. Excludes arithmetic upstream of the epilogue."""
import numpy as np
rng=np.random.default_rng(763311)
def tree(x):
    for d in (8,4,2,1):x=x[...,:d]+x[...,d:2*d]
    return x[...,0]
for R in [4,8]:
    for c in range(1,5):
        S=64+R
        x=rng.standard_normal((1024,64,16),dtype=np.float32)*np.exp2(rng.integers(-80,80,(1024,64,16)).astype(np.float32))
        x[0,:,:]=np.float32(-0.)
        x[1,:,::2]=np.float32(-0.)
        ref=tree(x[:,:16*c,:])
        buf=np.zeros((len(x),16*S),dtype=np.float32)
        for wp in range(16):buf[:,wp*S:wp*S+64]=x[:,:,wp]
        out=np.full_like(ref,np.nan)
        for wp in range(16):
            if wp*R>=16*c:continue
            base=wp*R
            lane=np.arange(32)
            ix=base+lane%R+(lane//R)*S
            assert len(set(ix%32))==32
            assert ix.min()>=0 and ix.max()+(8 if R==4 else 12)*S<16*S
            z=buf[:,ix]+buf[:,ix+8*S]
            if R==8:z=z+(buf[:,ix+4*S]+buf[:,ix+12*S])
            for sh in [16,8,4]:
                if sh>=R:z=z[:,:sh]+z[:,sh:2*sh]
            out[:,base:base+R]=z
        assert np.array_equal(ref.view(np.uint32),out.view(np.uint32))
        print('rows per warp',R,'window',c,'checked',ref.size,'mismatches 0')
