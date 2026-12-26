# trains the network on teacher-labelled positions; reads and writes the same net.bin the site uses
import torch,torch.nn as nn,torch.nn.functional as F,numpy as np,glob,time,sys,os,math
torch.set_num_threads(int(os.environ.get('TH',str(os.cpu_count()))))
C=64;NB=8
MASK=torch.tensor([[0,1,1],[1,1,1],[1,1,0.]])  # neighbours (-1,0)(-1,1)(0,-1)(0,1)(1,-1)(1,0)
class HC(nn.Module):
    def __init__(s,i,o):
        super().__init__(); s.w=nn.Parameter(torch.randn(o,i,3,3)*math.sqrt(2/(7*i))*MASK); s.bn=nn.BatchNorm2d(o); s.register_buffer('m',MASK)
    def forward(s,x): return s.bn(F.conv2d(x,s.w*s.m,padding=1))
class Blk(nn.Module):
    def __init__(s,gp):
        super().__init__(); s.a=HC(C,C); s.b=HC(C,C); nn.init.constant_(s.b.bn.weight,.2); s.g=nn.Linear(2*C,C) if gp else None
        if gp: nn.init.zeros_(s.g.weight);nn.init.zeros_(s.g.bias)
    def forward(s,x):
        y=F.relu(s.a(x))
        if s.g is not None: y=y+s.g(torch.cat([y.mean((2,3)),y.amax((2,3))],1))[:,:,None,None]
        return F.relu(x+s.b(y))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.i=nn.Conv2d(2,C,5,bias=False); s.ib=nn.BatchNorm2d(C); s.t=nn.ModuleList([Blk(k%3==2) for k in range(NB)])
        s.p1=nn.Conv2d(C,32,1); s.p2=nn.Conv2d(32,1,1); s.v1=nn.Conv2d(C,32,1); s.v2=nn.Linear(64,64); s.v3=nn.Linear(64,1)
    def forward(s,x):   # x: N,2,n+4,n+4 with border stones already in place
        x=F.relu(s.ib(s.i(x)))
        for b in s.t:x=b(x)
        p=s.p2(F.relu(s.p1(x))).flatten(1); v=F.relu(s.v1(x)); v=torch.cat([v.mean((2,3)),v.amax((2,3))],1)
        return p,s.v3(F.relu(s.v2(v)))[:,0]
def planes(b):  # b: N,n,n int8 (1 mover, joins rows; 2 other, joins columns)
    N,n,_=b.shape; x=torch.zeros(N,2,n+4,n+4); x[:,0,2:-2,2:-2]=(b==1).float(); x[:,1,2:-2,2:-2]=(b==2).float()
    x[:,0,:2,2:-2]=1; x[:,0,-2:,2:-2]=1; x[:,1,2:-2,:2]=1; x[:,1,2:-2,-2:]=1
    return x
def load(pats):
    D={}
    for f in sorted(sum([glob.glob(p) for p in pats],[])):
        z=np.load(f); n=z['b'].shape[1]; D.setdefault(n,[]).append((z['b'],z['p'],z['v']))
    return {n:[np.concatenate([d[i] for d in L]) for i in range(3)] for n,L in D.items()}
def loss(net,b,p,v):
    x=planes(b).contiguous(memory_format=torch.channels_last); lo,vv=net(x); lo=lo.masked_fill(b.flatten(1)>0,-1e4)
    H=-(p*torch.log(p.clamp_min(1e-9))).sum(1); lp=-(p*F.log_softmax(lo,1).clamp_min(-50)).sum(1)-H
    bv=v.clamp(1e-3,1-1e-3); hv=-(bv*bv.log()+(1-bv)*(1-bv).log()); lv=F.binary_cross_entropy_with_logits(vv,v,reduction='none')-hv
    return lp.mean(),lv.mean(),(lo.argmax(1)==p.argmax(1)).float().mean(),(torch.sigmoid(vv)-v).abs().mean()
TAPS=[(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1)]
def read_bin(net,path):  # net.bin holds weights with the averages already folded in, so the averages start neutral
    w=torch.from_numpy(np.fromfile(path,'f2').astype('f4')); p=0
    def take(*sh):
        nonlocal p; k=int(np.prod(sh)); t=w[p:p+k].reshape(sh).clone(); p+=k; return t
    def neutral(bn,b):
        bn.weight.data.fill_(1); bn.bias.data.copy_(b); bn.running_mean.zero_(); bn.running_var.fill_(1-bn.eps)
    net.i.weight.data.copy_(take(5,5,2,C).permute(3,2,0,1)); neutral(net.ib,take(C))
    for t in net.t:
        for h in(t.a,t.b):
            x=take(C//16,7,C,16).permute(1,0,3,2).reshape(7,C,C); h.w.data.zero_()
            for k,(y,z) in enumerate(TAPS): h.w.data[:,:,y,z]=x[k]
            neutral(h.bn,take(C))
    for t in net.t:
        if t.g is not None: t.g.weight.data.copy_(take(2*C,C).T); t.g.bias.data.copy_(take(C))
    for l,sh in((net.p1,(32,C)),(net.p2,(1,32)),(net.v1,(32,C)),(net.v2,(64,64)),(net.v3,(1,64))):
        l.weight.data.copy_(take(*sh).reshape(l.weight.shape)); l.bias.data.copy_(take(sh[0]))
    assert p==len(w),(p,len(w))
def write_bin(sd,path):
    out=[]; g=lambda k:sd[k].float().numpy()
    def bn(k): v=np.sqrt(g(k+'.running_var')+1e-5); s=g(k+'.weight')/v; return s,g(k+'.bias')-g(k+'.running_mean')*s
    s,b=bn('ib'); out+=[(g('i.weight')*s[:,None,None,None]).transpose(2,3,1,0),b]
    for k in range(NB):
        for h in 'ab':
            s,b=bn(f't.{k}.{h}.bn'); w=g(f't.{k}.{h}.w')*s[:,None,None,None]
            out+=[np.stack([w[:,:,y,x] for y,x in TAPS]).reshape(7,C//16,16,C).transpose(1,0,3,2),b]
    for k in range(2,NB,3): out+=[g(f't.{k}.g.weight').T,g(f't.{k}.g.bias')]
    for k in('p1','p2','v1','v2','v3'): w=g(k+'.weight'); out+=[w.reshape(w.shape[0],-1),g(k+'.bias')]
    np.concatenate([a.astype('f4').ravel() for a in out]).astype('f2').tofile(path)
if __name__=='__main__':
    secs=float(sys.argv[1]); out=sys.argv[2]; init=sys.argv[3]; lr0=float(sys.argv[4]); pats=sys.argv[5:]
    net=Net(); 
    read_bin(net,init)
    net=net.to(memory_format=torch.channels_last); ema={k:v.clone() for k,v in net.state_dict().items()}
    dec=[p for p in net.parameters() if p.ndim>1]; nod=[p for p in net.parameters() if p.ndim<=1]
    opt=torch.optim.AdamW([{'params':dec,'weight_decay':1e-4*100},{'params':nod,'weight_decay':0}],lr=lr0); D=load(pats); rng=np.random.default_rng(int(time.time()))
    val={}
    for n in D:
        k=len(D[n][0]); cut=k-min(1500,k//20); val[n]=[a[cut:] for a in D[n]]; D[n]=[a[:cut] for a in D[n]]
    sz=np.array([len(D[n][0]) for n in D],float); ns=list(D); print({n:len(D[n][0]) for n in D},flush=True)
    def get(A,i,aug=True):
        b=torch.from_numpy(A[0][i].copy()); p=torch.from_numpy(A[1][i].astype('f4')).view_as(b).float(); v=torch.from_numpy(A[2][i].copy())
        if aug:
            f=torch.rand(len(b))<.5; b[f]=b[f].flip(1,2); p[f]=p[f].flip(1,2)
        p=p.flatten(1); return b,p/p.sum(1,keepdim=True).clamp_min(1e-9),v
    net.eval(); ema={k:v.clone() for k,v in net.state_dict().items()}
    def check(tag):
        with torch.no_grad():
            for n in val:
                if len(val[n][0])<100: continue
                r=np.mean([[x.item() for x in loss(net,*get([a[j:j+250] for a in val[n]],slice(None),False))] for j in range(0,len(val[n][0]),250)],0); print(tag,n,'policy %.4f value %.4f same move %.3f win-chance error %.4f'%tuple(r),flush=True)
    check('before')
    t0=time.time(); st=0; acc=np.zeros(4); BS=256; last=t0
    while True:
        f=(time.time()-t0)/secs
        if f>=1: break
        lr=lr0*min(1,(st+1)/300)*(.5+.5*math.cos(math.pi*f))+1e-5
        for g in opt.param_groups: g['lr']=lr
        n=ns[rng.choice(len(ns),p=sz/sz.sum())]; i=rng.integers(0,len(D[n][0]),BS); a=loss(net,*get(D[n],i)); L=a[0]+1.5*a[1]
        opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(),2.); opt.step(); st+=1
        with torch.no_grad():
            d=min(.999,st/(st+20.))
            for k,v in net.state_dict().items():
                if v.dtype.is_floating_point: ema[k].mul_(d).add_(v,alpha=1-d)
                else: ema[k].copy_(v)
        acc=acc*.98+.02*np.array([x.item() for x in a])
        if time.time()-last>120: print(st,round(st*BS/(time.time()-t0)),'pos/s',(acc/(1-.98**st)).round(4),flush=True); last=time.time()
    write_bin(ema,out); net.load_state_dict(ema); net.eval()
    check('after')
