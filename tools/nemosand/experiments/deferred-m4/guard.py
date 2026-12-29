"""Check the bit guards and zero-update cases on the CPU. Requires NumPy."""
import numpy as np
if not __debug__:raise RuntimeError('Assertions must be enabled')
# The device refuses to elide value reads for any unexpected finite range.
bits=np.arange(65536,dtype=np.uint16)
assert np.array_equal(((bits>>8)&0x7c)!=0x7c,np.isfinite(bits.view(np.float16)))
assert 6144*(2**96)*65504 < 2**125
def eligible(u,x,f):
    v=u.view(np.uint32)
    return (np.all(v!=0x80000000) and np.all((v&0x7fffffff)<0x7f800000) and
            np.all((x.view(np.uint32)&0x7fffffff)<=0x6f800000) and np.all(f==0))
rng=np.random.default_rng(10853)
for w in range(1,5):
    u=rng.normal(size=(w,3072)).astype('f')
    x=rng.normal(size=(w,6144)).astype('f')
    values=rng.normal(size=u.shape).astype('f')
    f=np.zeros((w,1),dtype='f')
    u[0,:3]=np.array([0,1,0x80000001],dtype=np.uint32).view('f')
    assert eligible(u,x,f)
    assert (u+f*values).tobytes()==u.tobytes()
    for i in range(w):
        f[i]=np.float32(0.001)
        assert not eligible(u,x,f)
        f[i]=0
    # The detector also needs the bit guard. Negative zero plus positive zero changes sign.
    u[0,0]=np.float32(-0.)
    values[0,0]=1
    assert not eligible(u,x,f) and (u+f*values).tobytes()!=u.tobytes()
    for bad in [np.inf,-np.inf,np.nan]:
        u[0,0]=bad
        assert not eligible(u,x,f)
    u[0,0]=0
    x[-1,-1]=np.float32(2**96)
    assert eligible(u,x,f)
    for bad in [np.nextafter(np.float32(2**96),np.float32(np.inf)),np.inf,np.nan]:
        x[-1,-1]=bad
        assert not eligible(u,x,f)
print('CPU guards passed for all half encodings, widths 1 to 4, signed zero, range and nonfinite cases')
