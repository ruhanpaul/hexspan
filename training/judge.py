"""Step 3: the candidates play each other, then the best one must beat the live network before it replaces it."""
import sys,json,time,os,glob,shutil,datetime
from multiprocessing import Pool
from play import match
LIVE='../engine/net.bin'; k=float(os.environ.get('GATE_SCALE','1')); seed=int(time.time())%10**6
def meet(p,a,b,n,v,g):
    g=max(4,int(g*k)//2*2); T=.15 if v==1 else 0; w,_,_=match(dict(net=a,v=v,T=T),dict(net=b,v=v,T=T),g,n=n,pool=p,seed=seed+n*1000+v)
    r=dict(board=n,reads=v,games=g,score=round(float(w),3)); print(os.path.basename(a),'against',os.path.basename(b),r,flush=True); return r
if __name__=='__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__))); C=sorted(glob.glob('cand_*.bin')); assert C,'no candidate network'
    with Pool(os.cpu_count()) as p:
        best=C[0]
        for c in C[1:]:
            a=[meet(p,c,best,11,1,1000),meet(p,c,best,14,1,400),meet(p,c,best,11,80,200)]
            if .4*a[0]['score']+.2*a[1]['score']+.4*a[2]['score']>.5: best=c
        # (board, positions read per move, games, score needed). Quick games give precision, slower ones guard real strength.
        ok=True; R=[]
        for n,v,g,need in((11,1,2000,.52),(14,1,600,.48),(9,1,400,.46),(11,80,400,.51),(14,80,120,.45)):
            R.append(meet(p,best,LIVE,n,v,g))
            if R[-1]['score']<need: ok=False; break
    if k<1: ok=False   # a short trial never changes the site
    if ok: shutil.copy(best,LIVE)
    f='history.json'; h=json.load(open(f)) if os.path.exists(f) else []
    h.append(dict(accepted=ok,candidate=best[5:-4],matches=R,date=datetime.date.today().isoformat())); json.dump(h,open(f,'w'),indent=1)
    if os.environ.get('GITHUB_OUTPUT'): open(os.environ['GITHUB_OUTPUT'],'a').write('accepted=%s\n'%('yes' if ok else 'no'))
    print('ACCEPTED' if ok else 'REJECTED')
