"""A minimal reader for NOAA "mtiasi" BUFR files (IASI level 1C, 616 channels).

Only the message layout used in those files (NC021241, compressed) is supported.
You do not need to understand this file to follow the tutorial.
"""
import numpy as np


def sections(m):
    o=8; L1=int.from_bytes(m[o:o+3],'big'); f=m[o+7]; s1=m[o:o+L1]; o+=L1
    if f&128: o+=int.from_bytes(m[o:o+3],'big')
    L3=int.from_bytes(m[o:o+3],'big'); s3=m[o:o+L3]; o+=L3
    L4=int.from_bytes(m[o:o+3],'big'); return s1,s3,m[o+4:o+L4]
def messages(b):
    i=0
    while (i:=b.find(b'BUFR',i))>=0:
        L=int.from_bytes(b[i+4:i+7],'big')
        if i+L>len(b) : break
        if b[i+L-4:i+L]==b'7777': yield b[i:i+L]; i+=L
        else: i+=4

class Bits:
    def __init__(s,d): s.d=d; s.p=0
    def g(s,w):
        if w==0: return 0
        a=s.p>>3; e=(s.p+w+7)>>3; v=int.from_bytes(s.d[a:e],'big')>>(e*8-s.p-w); s.p+=w; return v&((1<<w)-1)
    def el(s,w,n):
        r0=s.g(w); k=s.g(6)
        if k==0: return np.full(n,np.nan if r0==(1<<w)-1 and w>1 else r0,float)
        big=s.g(k*n); m=(1<<k)-1
        x=np.array([(big>>(k*(n-1-i)))&m for i in range(n)],float); x[x==m]=np.nan
        return r0+x
HEAD=[('said',0,0,10),('g',0,0,16),('siid',0,0,11),('sclf',0,0,9),('year',0,0,12),('mon',0,0,4),('day',0,0,6),('hour',0,0,5),('minute',0,0,6),('sec',3,0,16),
('lat',5,-9000000,25),('lon',5,-18000000,26),('vza',2,-9000,15),('vaz',2,0,16),('sza',2,-9000,15),('saz',2,0,16),('fov',0,0,8),('orb',0,0,24),('line',0,0,13),('mjf',0,0,8),('selv',-2,-400,15),
('qflag',0,0,2),('q1',0,0,7),('q2',0,0,7),('q3',0,0,7),('q4',0,0,7),('q5',0,0,24)]
def decode(m, keep=None):
    s1,s3,d=sections(m); n=int.from_bytes(s3[4:6],'big'); b=Bits(d); h={}
    for nm,sc,ref,w in HEAD: h[nm]=(b.el(w,n)+ref)/10.0**sc
    if keep is not None and not keep(h).any(): return None
    band=[]
    for _ in range(10): band.append([b.el(w,n)[0] for w in (14,14,6)])
    nc=int(b.el(16,n)[0]); ch=np.zeros(nc,int); R=np.zeros((nc,n))
    for i in range(nc): ch[i]=b.el(14,n)[0]; R[i]=b.el(16,n)
    b.el(11,n);b.el(7,n); A=[]
    for _ in range(7):
        b.el(24,n);b.el(24,n); c=[b.el(7,n)]
        for _ in range(6):
            cn=b.el(6,n); s=b.el(6,n); v=b.el(31,n); s2=b.el(6,n); v2=b.el(31,n)
            c+= [v*10.0**-s, v2*10.0**-s2]
        A.append(c)
    scale=np.zeros(nc)
    for a,z,s in band:
        if a==a: scale[(ch>=a)&(ch<=z)]=s
    h['ch']=ch; h['rad']=(R*10.0**-scale[:,None]).T; h['avhrr']=np.moveaxis(np.array(A),2,0); h['bits_left']=len(d)*8-b.p
    return h
