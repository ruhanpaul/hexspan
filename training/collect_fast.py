# many different swap-rule games played fast by the student; only a few positions of each are labelled
import sys,os
import numpy as np, time, json, openvino as ov, engine
secs=float(sys.argv[1]); tag=sys.argv[2]; rng=np.random.default_rng(int(sys.argv[3])); E=engine.Eng(sys.argv[4])
c=ov.Core(); M={k:os.environ.get('TEACHER_OUT','teacher')+f'/t{k}.xml' for k in(11,7,8,9,10,12,13,14,16)}; W={11:.55,14:.14,10:.06,12:.07,13:.06,9:.04,8:.04,16:.02,7:.02}
Cc={n:c.compile_model(M[n],'CPU',{'INFERENCE_NUM_THREADS':1,'ENABLE_CPU_PINNING':False}) for n in M}; OP={int(k):np.array(v) for k,v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../engine/openings.json'))).items()}
def ev(b):
    n=b.shape[1]; s=np.zeros((len(b),n,n,22),'f4'); s[...,0]=1; s[...,1]=b==1; s[...,2]=b==2
    o=Cc[n]({'spatial':s,'global':np.zeros((len(b),19),'f4')}); v=o['value']; v=np.exp(v-v.max(1,keepdims=True)); v/=v.sum(1,keepdims=True)
    p=o['policy'].copy(); p[b.reshape(len(b),-1)>0]=-1e9; p=np.exp(p-p.max(1,keepdims=True)); return p/p.sum(1,keepdims=True),v[:,0]+.5*v[:,2]
flip=lambda x: np.where(x==1,2,np.where(x==2,1,0)).T.astype('i1')
def won(b):
    n=len(b); st=[(r,0) for r in range(n) if b[r,0]==2]; seen=set(st)
    while st:
        r,q=st.pop()
        if q==n-1: return True
        for d,e in((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)):
            x,y=r+d,q+e
            if 0<=x<n and 0<=y<n and b[x,y]==2 and (x,y) not in seen: seen.add((x,y)); st.append((x,y))
    return False
out={n:([],[],[]) for n in M}; Q={n:[] for n in M}; t0=last=time.time(); k=games=0; se=0.;ce=0
def save():
    for n in M:
        if out[n][0]: np.savez(f'data/d_{tag}_{n}.npz',b=np.array(out[n][0]),p=np.array(out[n][1]),v=np.array(out[n][2],'f4'))
while time.time()-t0<secs:
    n=int(rng.choice(list(W),p=list(W.values()))); x=np.zeros((n,n),'i1'); w=np.exp(-((OP[n]-.5)/.17)**2)+2e-3; x.flat[rng.choice(n*n,p=w/w.sum())]=1; x=flip(x); games+=1
    T=rng.choice([.5,.8,1.1]); nxt=int(rng.integers(0,4)); ply=0; dec=0
    while True:
        l,v=E.raw(x); l[x.ravel()>0]=-1e9
        if ply==nxt:
            Q[n].append((x.copy(),v)); nxt+=int(rng.integers(3,7))
        e=np.exp((l-l.max())/T).astype(float); e[x.ravel()>0]=0
        if rng.random()<.04: e=(x.ravel()==0)*1.
        x.flat[rng.choice(n*n,p=e/e.sum())]=1; x=flip(x); ply+=1; dec=dec+1 if min(v,1-v)<.02 else 0
        if (ply>n and won(x)) or (dec>6 and rng.random()<.25) or ply>n*n-2: break
    while len(Q[n])>=16:
        q=Q[n][:16]; Q[n]=Q[n][16:]; b=np.array([a for a,_ in q]); p,v=ev(b); se+=abs(v-np.array([y for _,y in q])).sum(); ce+=16
        for i in range(16): out[n][0].append(b[i]); out[n][1].append(p[i].astype('f2')); out[n][2].append(v[i])
        k+=16
    if time.time()-last>300: save(); last=time.time(); print(k,round(k/(time.time()-t0),1),'games',games,'student value error',round(se/ce,3),flush=True); se=ce=0
save(); print('done',k,'games',games,flush=True)
