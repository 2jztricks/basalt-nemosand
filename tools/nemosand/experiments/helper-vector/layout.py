from pathlib import Path
import numpy as np
x=np.random.default_rng(59).integers(0,256,(4608,24,132),dtype=np.uint8)
raw=x.reshape(-1,2,8,24,132)
sc=raw[...,:4].transpose(0,3,4,2,1).copy()
def encode(old):
 order=(0,3,5,2,1,4,6) if old else (0,3,2,5,1,4,6)
 data=raw[...,4:].reshape(-1,2,8,96,2,4,4).transpose(*order).copy()
 return np.concatenate([data.reshape(288,-1),sc.reshape(288,-1)],axis=1).ravel()
def check(vec):
 # Decode by physical CUDA lane. Compare with the original kernel's g,t coordinates.
 tile=vec.reshape(288,-1)
 assert len(vec)==x.size
 for lane in range(32):
  g,t=lane>>2,lane&3
  for side in range(2):
   j=g+side*8
   for u in range(96):
    assert np.array_equal(tile[:,49152+16*u+2*g+side],x[j::16,u//4,u%4])
    for i in [0,1]:
     head=4+32*(u%4)+4*t+16*i
     off=512*u+16*lane+side*8+4*i
     assert np.array_equal(tile[:,off:off+4],x[j::16,u//4,head:head+4])
try:check(encode(True))
except AssertionError:print('Rejected transposed lanes')
else:raise AssertionError
check(encode(False))
print('All',x.size,'bytes match by lane for 4608 helper rows')
