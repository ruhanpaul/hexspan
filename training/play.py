# head-to-head matches from balanced (swap-rule) openings; each opening is played from both sides
import sys,json,numpy as np,time,math,os
from multiprocessing import Pool
from engine import Eng,best
OP=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../engine/openings.json')))
_e={}
def mv(cfg,B,s,rng):
    if cfg['net'] not in _e:_e[cfg['net']]=Eng(cfg['net'])
    e=_e[cfg['net']]; n=len(B); free=np.flatnonzero(B.ravel()==0)
    if rng.random()<cfg.get('r',0): return int(rng.choice(free))
    st,_=e.search(B,s,cfg['v'],cp=cfg.get('cp',1.3),fpu=cfg.get('fpu',.25),keep=cfg.get('keep',48),seed=int(rng.integers(1,2**31)))
    T=cfg.get('T',0)
    if T<1.5 and (st[:,4]>0).any(): return int(st[st[:,4]>0][0,0])
    if not T: return best(st)
    w=(st[:,1] if cfg['v']>1 else st[:,3]).astype(float)**(1/T)*np.where(st[:,4]<0,.01,1); return int(st[rng.choice(len(st),p=w/w.sum()),0])
def game(a):
    A,Bc,n,o,af,seed=a; rng=np.random.default_rng(seed); import engine as eng; B=np.zeros((n,n),'u1'); B.flat[o]=1; s=1; k=1
    pl=[A,Bc] if af else [Bc,A]; e=None
    while True:
        m=mv(pl[s],B,s,rng); B.flat[m]=s+1; k+=1; e=_e[pl[s]['net']]; ct=eng.ct; b=np.ascontiguousarray(B); ct.memmove(e.L.rb(),b.ctypes.data,n*n); e.L.setpos(n,s)
        if e.L.chain(s) or (k%4==0 and e.L.sure(s) and pl[s]['v']>50): return (s==0)==af
        s^=1
def match(A,B,games=100,n=11,tol=.33,seed=1,pool=None):
    p=np.array(OP[str(n)]); c=np.flatnonzero(abs(p-.5)<=tol); rng=np.random.default_rng(seed)
    J=[]; 
    for i in range(games//2):
        o=int(rng.choice(c)); J+=[(A,B,n,o,True,int(rng.integers(2**31))),(A,B,n,o,False,int(rng.integers(2**31)))]
    r=pool.map(game,J,chunksize=2) if pool else [game(j) for j in J]
    w=np.mean(r); q=min(max(w,.5/games),1-.5/games); return w,-400*math.log10(1/q-1),1.96*math.sqrt(max(w*(1-w),.01)/games)
