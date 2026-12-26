"""Plays the new network against the live one. Exit 0 only if the new one is clearly better."""
import sys,json,time,os
from multiprocessing import Pool
from play import match
if __name__=='__main__':
    new,old=sys.argv[1:3]; k=float(os.environ.get('GATE_SCALE','1')); ok=True; R=[]
    with Pool(os.cpu_count()) as p:
        # (board, positions read per move, games, score needed). Quick games give precision, slower ones guard real strength.
        for n,v,g,need in((11,1,1000,.525),(14,1,300,.47),(9,1,200,.45),(11,80,160,.50)):
            g=max(4,int(g*k)//2*2); w,e,c=match(dict(net=new,v=v,T=.15 if v==1 else 0),dict(net=old,v=v,T=.15 if v==1 else 0),g,n=n,pool=p,seed=int(time.time())%10**6)
            R.append(dict(board=n,reads=v,games=g,score=round(w,3))); print(R[-1],flush=True)
            if w<need: ok=False; break
    json.dump(dict(accepted=ok,matches=R),open('gate.json','w')); print('ACCEPTED' if ok else 'REJECTED'); sys.exit(0 if ok else 1)
