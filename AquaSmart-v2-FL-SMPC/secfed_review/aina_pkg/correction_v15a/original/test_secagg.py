import numpy as np, time
from secagg import *
rng=np.random.default_rng(0); K=6; d=40
v={i:list(rng.normal(0,100,d)) for i in range(K)}
t=time.time(); st={}; r=secure_sum(v,stats=st); print('full: max err',np.max(np.abs(np.array(r)-sum(np.array(x) for x in v.values()))),'bound',K/(2*1e10),'time %.2fs'%(time.time()-t),'bytes',st['bytes'])
st={}; r=secure_sum(v,drop=(2,),stats=st); exp=sum(np.array(x) for i,x in v.items() if i!=2); print('dropout: max err',np.max(np.abs(np.array(r)-exp)),'bound',(K-1)/(2*1e10))
# single masked upload looks uniform
ups=[]
for s in range(30):
    st={}; secure_sum({i:[0.0]*d for i in range(4)},stats=st); ups+= [int.from_bytes(m[4+8*t:12+8*t],'little')/PI for m in st['view'][4:8] for t in range(d)]
print('masked upload of zeros: mean %.3f (0.5 expected), min %.3f max %.3f'%(np.mean(ups),min(ups),max(ups)))
# forgery: tamper roster signature
s=Site(0); s2=Site(1); rnd=b'x'*8
a0=s.announce(rnd); a1=bytearray(s2.announce(rnd)); a1[10]^=1
try: s.receive_roster(rnd,a0+bytes(a1),{0:s.vk,1:s2.vk},4,10**10); print('forgery NOT detected')
except InvalidSignature: print('tampered announcement rejected')
# quantizer rejects out-of-bound
try: secure_sum({0:[1e9],1:[0.0]},M=1e6); print('no reject')
except ValueError as e: print('out-of-bound rejected:',e)
