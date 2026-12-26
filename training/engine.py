import ctypes as ct,numpy as np,shutil,os,tempfile
class Eng:
    def __init__(s,net,so=os.path.join(os.path.dirname(os.path.abspath(__file__)),'hex.so')):
        f=tempfile.mktemp('.so'); shutil.copy(so,f); L=s.L=ct.CDLL(f); os.remove(f)
        for n in('weights','outp','statp'): getattr(L,n).restype=ct.POINTER(ct.c_float)
        for n in('inb','rb'): getattr(L,n).restype=ct.POINTER(ct.c_uint8)
        L.outv.restype=ct.c_float; L.value.restype=ct.c_float; L.cfg.argtypes=[ct.c_float,ct.c_float,ct.c_int,ct.c_uint32]; L.fin.argtypes=[ct.c_int,ct.c_float]; L.fin.restype=None; L.pvp.restype=ct.POINTER(ct.c_uint16)
        w=(np.fromfile(net,'f2') if isinstance(net,str) else net).astype('f4'); ct.memmove(L.weights(),w.ctypes.data,w.nbytes); assert L.loadnet()==len(w),(L.loadnet(),len(w))
    def raw(s,b):  # canonical board -> logits, win chance
        n=b.shape[0]; b=np.ascontiguousarray(b,'u1'); ct.memmove(s.L.inb(),b.ctypes.data,n*n); s.L.net(n)
        return np.ctypeslib.as_array(s.L.outp(),(n*n,)).copy(),s.L.outv()
    def search(s,B,side,k,cp=1.3,fpu=.25,keep=48,seed=0):  # absolute board q*n+r
        n=B.shape[0]; b=np.ascontiguousarray(B,'u1'); ct.memmove(s.L.rb(),b.ctypes.data,n*n); s.L.cfg(cp,fpu,keep,seed); s.L.setpos(n,side); s.L.run(k)
        m=s.L.stats(); return np.ctypeslib.as_array(s.L.statp(),(m*5,)).reshape(m,5).copy(),s.L.value()
def best(st):
    sc=np.where(st[:,4]>0,1e9+st[:,1],np.where(st[:,4]<0,-1e6+st[:,1],st[:,1]+st[:,3])); return int(st[sc.argmax(),0])
