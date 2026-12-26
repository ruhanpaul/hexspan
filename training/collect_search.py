# round two: positions from the student's own searches in swap-rule games, corrected by the teacher
import sys,os
import numpy as np, time, openvino as ov, json, engine
secs=float(sys.argv[1]); tag=sys.argv[2]; seed=int(sys.argv[3]); net=sys.argv[4]; rng=np.random.default_rng(seed)
c=ov.Core(); M={k:os.environ.get('TEACHER_OUT','teacher')+f'/t{k}.xml' for k in(11,7,8,9,10,12,13,14,16)}; W={11:.55,14:.14,10:.06,12:.07,13:.06,9:.04,8:.04,16:.02,7:.02}
Cc={n:c.compile_model(M[n],'CPU',{'INFERENCE_NUM_THREADS':1,'ENABLE_CPU_PINNING':False}) for n in M}; E=engine.Eng(net); L=E.L; ct=engine.ct
OP={int(k):np.array(v) for k,v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../engine/openings.json'))).items()}
def ev(b):
    n=b.shape[1]; s=np.zeros((len(b),n,n,22),'f4'); s[...,0]=1; s[...,1]=b==1; s[...,2]=b==2
    o=Cc[n]({'spatial':s,'global':np.zeros((len(b),19),'f4')}); v=o['value']; v=np.exp(v-v.max(1,keepdims=True)); v/=v.sum(1,keepdims=True)
    p=o['policy'].copy(); p[b.reshape(len(b),-1)>0]=-1e9; p=np.exp(p-p.max(1,keepdims=True)); return p/p.sum(1,keepdims=True),v[:,0]+.5*v[:,2]
out={n:([],[],[]) for n in M}; Qd={n:[] for n in M}; t0=last=time.time(); k=0; err=[]; games=0
def flush(n):
    global k
    b=np.array(Qd[n][:16]); Qd[n]=Qd[n][16:]; p,v=ev(b)
    for i in range(len(b)): out[n][0].append(b[i]); out[n][1].append(p[i].astype('f2')); out[n][2].append(v[i])
    k+=len(b)
def save():
    for n in M:
        if out[n][0]: np.savez(f'data/d_{tag}_{n}.npz',b=np.array(out[n][0]),p=np.array(out[n][1]),v=np.array(out[n][2],'f4'))
while time.time()-t0<secs:
    n=int(rng.choice(list(W),p=list(W.values()))); B=np.zeros((n,n),'u1'); w=np.exp(-((OP[n]-.5)/.17)**2)+3e-3; s=1; B.flat[rng.choice(n*n,p=w/w.sum())]=1; games+=1
    T=rng.choice([.3,.6,1.]); inb=np.ctypeslib.as_array(L.inb(),(n*n,)); ply=0
    while True:
        ply+=1; b=np.ascontiguousarray(B); ct.memmove(L.rb(),b.ctypes.data,n*n); L.cfg(1.3,.25,48,int(rng.integers(1,2**31))); L.setpos(n,s); d=0; sims=48; tk=set(rng.choice(np.arange(1,sims),4,replace=False).tolist())
        while d<sims:
            r=L.sel()
            if r<0: break
            if r:
                if d in tk or d==0: Qd[n].append(inb.reshape(n,n).copy().astype('i1'))
                L.net(n); L.fin(L.leaf(),L.outv())
            d+=1
        while len(Qd[n])>=16: flush(n)
        m=L.stats(); st=np.ctypeslib.as_array(L.statp(),(m*5,)).reshape(m,5)
        if (st[:,4]>0).any() or L.status() or time.time()-t0>secs or ply>n*n*.7: break
        if rng.random()<.04: a=int(rng.choice(np.flatnonzero(B.ravel()==0)))
        else: q=(st[:,1]+.01).astype(float)**(1/T); a=int(st[rng.choice(m,p=q/q.sum()),0])
        B.flat[a]=s+1; s^=1
    if time.time()-last>300: save(); last=time.time(); print(k,round(k/(time.time()-t0),1),'games',games,flush=True)
save(); print('done',k,'games',games,flush=True)
