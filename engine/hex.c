// Hexspan engine: small neural network + PUCT tree search + virtual-connection win prover.
// Same file builds natively (for training matches) and to WebAssembly (for the page).
#include <stdint.h>
#ifdef __wasm__
#define EX(n) __attribute__((export_name(#n))) n
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
static float sqrtf_(float x){return __builtin_sqrtf(x);}
#else
#define EX(n) n
#include <math.h>
#define sqrtf_ sqrtf
#endif
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;
#define C 64
#define NB 8
#define MN 19
#define PW (MN+2)
void *memset(void*,int,__SIZE_TYPE__); void *memcpy(void*,const void*,__SIZE_TYPE__);
#ifdef __wasm__
void *memset(void*d,int v,__SIZE_TYPE__ n){u8*p=d;while(n--)*p++=v;return d;}
void *memcpy(void*d,const void*s,__SIZE_TYPE__ n){u8*p=d;const u8*q=s;while(n--)*p++=*q++;return d;}
#endif
static float expf_(float x){ // good to ~1e-6 relative
  if(x<-60)return 0; if(x>60)x=60; float t=x*1.44269504f; int k=(int)(t<0?t-.5f:t+.5f); float f=(t-k)*.693147181f;
  float r=1+f*(1+f*(.5f+f*(.166666667f+f*(.0416666667f+f*(.00833333333f+f*.00138888889f)))));
  union{int i;float f;}u; u.i=(k+127)<<23; return r*u.f;}
static float logf_(float x){union{float f;int i;}u={x}; int e=((u.i>>23)&255)-127; u.i=(u.i&0x7fffff)|0x3f800000; float m=u.f; if(m>1.41421356f){m*=.5f;e++;}
  float y=(m-1)/(m+1),z=y*y; return 2*y*(1+z*(.333333333f+z*(.2f+z*(.142857143f+z*.111111111f))))+e*.693147181f;}

/* ---------------- network ---------------- */
// weight stream (float32, already folded): see export.py
#define NW 600000
static float W[NW] __attribute__((aligned(64)));
static float K5[25][2][C],K5b[C];
static float CW[2*NB][C/16][7][C][16] __attribute__((aligned(64))),CB[2*NB][C];
static float GW[NB][2*C][C],GB[NB][C];
static float P1[32][C],P1b[32],P2[32],P2b,V1[32][C],V1b[32],V2[64][64],V2b[64],V3[64],V3b;
static float F0[PW*PW][C] __attribute__((aligned(64))),F1[PW*PW][C] __attribute__((aligned(64))),F2[PW*PW][C] __attribute__((aligned(64)));
static const int DR[7]={-1,-1,0,0,0,1,1},DC[7]={0,1,-1,0,1,-1,0};
float* EX(weights)(void){return W;}
int EX(loadnet)(void){
  float*p=W;
#define T(a) {memcpy(a,p,sizeof(a));p+=sizeof(a)/4;}
  T(K5)T(K5b) for(int i=0;i<2*NB;i++){T(CW[i])T(CB[i])} for(int b=2;b<NB;b+=3){T(GW[b])T(GB[b])}
  T(P1)T(P1b)T(P2) P2b=*p++; T(V1)T(V1b)T(V2)T(V2b)T(V3) V3b=*p++;
  return p-W;}
static void conv(int n,float (*in)[C],float (*out)[C],int L){
  int S=n+2,off[7]; for(int t=0;t<7;t++)off[t]=DR[t]*S+DC[t];
  for(int r=1;r<=n;r++)for(int c=1;c<=n;c+=2){
    int a=r*S+c,two=c+1<=n,b=two?a+1:a;
    for(int o=0;o<C/16;o++){ const float*w=&CW[L][o][0][0][0];
#ifdef __wasm_simd128__
      v128_t x[4],y[4]; for(int i=0;i<4;i++)x[i]=y[i]=wasm_v128_load(CB[L]+o*16+i*4);
#ifdef RELAXED
#define MA(A,B,Z) A=wasm_f32x4_relaxed_madd(B,Z,A)
#else
#define MA(A,B,Z) A=wasm_f32x4_add(A,wasm_f32x4_mul(B,Z))
#endif
      for(int t=0;t<7;t++){const float*ia=in[a+off[t]],*ib=in[b+off[t]];
        for(int i=0;i<C;i++,w+=16){v128_t p=wasm_v128_load32_splat(ia+i),q=wasm_v128_load32_splat(ib+i),w0=wasm_v128_load(w),w1=wasm_v128_load(w+4),w2=wasm_v128_load(w+8),w3=wasm_v128_load(w+12);
          MA(x[0],p,w0);MA(x[1],p,w1);MA(x[2],p,w2);MA(x[3],p,w3);MA(y[0],q,w0);MA(y[1],q,w1);MA(y[2],q,w2);MA(y[3],q,w3);}}
      for(int i=0;i<4;i++){wasm_v128_store(out[a]+o*16+i*4,x[i]);if(two)wasm_v128_store(out[b]+o*16+i*4,y[i]);}
#else
      typedef float v16 __attribute__((vector_size(64)));
      v16 x=*(v16*)(CB[L]+o*16),y=x;
      for(int t=0;t<7;t++){const float*ia=in[a+off[t]],*ib=in[b+off[t]];
        for(int i=0;i<C;i++,w+=16){v16 ww=*(v16*)w;x+=ia[i]*ww;y+=ib[i]*ww;}}
      *(v16*)(out[a]+o*16)=x; if(two)*(v16*)(out[b]+o*16)=y;
#endif
    }}}
static float OP[MN*MN],OV;
float* EX(outp)(void){return OP;} float EX(outv)(void){return OV;}
static u8 IN[MN*MN]; u8* EX(inb)(void){return IN;}
void EX(net)(int n){ // IN: canonical n*n, 1 mover (joins rows), 2 other (joins columns)
  int S=n+2; memset(F0,0,sizeof(float)*C*S*S); memset(F1,0,sizeof(float)*C*S*S); memset(F2,0,sizeof(float)*C*S*S);
  for(int r=0;r<n;r++)for(int c=0;c<n;c++){float*o=F0[(r+1)*S+c+1]; for(int k=0;k<C;k++)o[k]=K5b[k];
    for(int i=0;i<5;i++)for(int j=0;j<5;j++){int y=r+i-2,x=c+j-2,iy=y>=0&&y<n,ix=x>=0&&x<n,s=0; if(iy&&ix)s=IN[y*n+x];else if(ix)s=1;else if(iy)s=2;
      if(s){const float*w=K5[i*5+j][s-1];for(int k=0;k<C;k++)o[k]+=w[k];}}
    for(int k=0;k<C;k++)o[k]=o[k]>0?o[k]:0;}
  for(int b=0;b<NB;b++){
    conv(n,F0,F1,2*b);
    for(int r=1;r<=n;r++){float*o=F1[r*S+1];for(int k=0;k<n*C;k++)o[k]=o[k]>0?o[k]:0;}
    if(b%3==2){float g[2*C],a[C]; for(int k=0;k<C;k++){g[k]=0;g[C+k]=-1e9;a[k]=GB[b][k];}
      for(int r=1;r<=n;r++)for(int c=1;c<=n;c++){float*o=F1[r*S+c];for(int k=0;k<C;k++){g[k]+=o[k];g[C+k]=o[k]>g[C+k]?o[k]:g[C+k];}}
      for(int k=0;k<C;k++)g[k]/=n*n;
      for(int i=0;i<2*C;i++)for(int k=0;k<C;k++)a[k]+=g[i]*GW[b][i][k];
      for(int r=1;r<=n;r++)for(int c=1;c<=n;c++){float*o=F1[r*S+c];for(int k=0;k<C;k++)o[k]+=a[k];}}
    conv(n,F1,F2,2*b+1);
    for(int r=1;r<=n;r++){float*x=F0[r*S+1],*y=F2[r*S+1];for(int k=0;k<n*C;k++){float z=x[k]+y[k];x[k]=z>0?z:0;}}
  }
  float g[64]; for(int k=0;k<32;k++){g[k]=0;g[32+k]=-1e9;}
  for(int r=0;r<n;r++)for(int c=0;c<n;c++){float*x=F0[(r+1)*S+c+1],q=P2b;
    for(int j=0;j<32;j++){float a=P1b[j],v=V1b[j];for(int k=0;k<C;k++){a+=P1[j][k]*x[k];v+=V1[j][k]*x[k];}
      if(a>0)q+=a*P2[j]; if(v<0)v=0; g[j]+=v; if(v>g[32+j])g[32+j]=v;}
    OP[r*n+c]=q;}
  for(int j=0;j<32;j++)g[j]/=n*n;
  float v=V3b; for(int j=0;j<64;j++){float a=V2b[j];for(int k=0;k<64;k++)a+=V2[j][k]*g[k]; if(a>0)v+=a*V3[j];}
  OV=1/(1+expf_(-v));
}

/* ---------------- board + win prover ---------------- */
// absolute board: cell = q*n+r, side 0 joins q=0..n-1, side 1 joins r=0..n-1; B[] 0 empty, 1 side0, 2 side1
static int N_; static u8 B[MN*MN];
typedef struct{u64 w[6];}bs;
static const int D6[7][2]={{1,0},{0,1},{-1,1},{-1,0},{0,-1},{1,-1},{1,0}};
static int inb_(int q,int r){return q>=0&&r>=0&&q<N_&&r<N_;}
static int cellof(int side,int a,int b){return side?b*N_+a:a*N_+b;} // a: along the side's own direction
// Is `side` already certain to join its edges with the opponent to move? Sound, not complete.
static int proven(int side,int rev){
  int n=N_; static u8 seen[MN*MN]; static bs car[MN*MN]; static u16 Q[MN*MN]; int h=0,t=0; u8 me=side+1; memset(seen,0,n*n);
#define AT(a,b) ((a)>=0&&(b)>=0&&(a)<n&&(b)<n?B[cellof(side,rev?n-1-(a):(a),rev?n-1-(b):(b))]:3)
#define ID(a,b) ((a)*n+(b))
  bs Z={{0}};
#define SET(s,i) (s).w[(i)>>6]|=1ull<<((i)&63)
#define HAS(s,i) ((s).w[(i)>>6]>>((i)&63)&1)
  // pass 0: adjacency and stones on the edge first, so cheap links are preferred
  for(int b=0;b<n;b++)if(AT(0,b)==me){seen[ID(0,b)]=1;car[ID(0,b)]=Z;Q[t++]=ID(0,b);}
  if(n>1)for(int b=0;b<n-1;b++)if(AT(1,b)==me&&!seen[ID(1,b)]&&!AT(0,b)&&!AT(0,b+1)){bs s=Z;SET(s,ID(0,b));SET(s,ID(0,b+1));seen[ID(1,b)]=1;car[ID(1,b)]=s;Q[t++]=ID(1,b);}
  if(n>4)for(int b=0;b<n;b++)if(AT(2,b)==me&&!seen[ID(2,b)])for(int m=0;m<2;m++){ // third-row edge template, two mirror forms
      static const signed char Zg[2][8][2]={{{2,-1},{1,-1},{1,0},{1,1},{0,-1},{0,0},{0,1},{0,2}},{{2,1},{1,0},{1,1},{1,2},{0,0},{0,1},{0,2},{0,3}}};
      bs s=Z;int ok=1;for(int k=0;k<8&&ok;k++){int A=Zg[m][k][0],E=b+Zg[m][k][1];if(AT(A,E)!=0)ok=0;else SET(s,ID(A,E));}
      if(ok){seen[ID(2,b)]=1;car[ID(2,b)]=s;Q[t++]=ID(2,b);break;}}
  while(h<t){int i=Q[h++],a=i/n,b=i%n; bs s=car[i];
    if(a==n-1)return 1;
    if(a==n-2&&b>0&&!AT(n-1,b)&&!AT(n-1,b-1)&&!HAS(s,ID(n-1,b))&&!HAS(s,ID(n-1,b-1)))return 1;
    if(n>4&&a==n-3)for(int m=0;m<2;m++){static const signed char Zg[2][8][2]={{{0,1},{1,1},{1,0},{1,-1},{2,1},{2,0},{2,-1},{2,-2}},{{0,-1},{1,0},{1,-1},{1,-2},{2,0},{2,-1},{2,-2},{2,-3}}};
      int ok=1;for(int k=0;k<8&&ok;k++){int A=a+Zg[m][k][0],E=b+Zg[m][k][1];if(AT(A,E)!=0||HAS(s,ID(A,E)))ok=0;} if(ok)return 1;}
    for(int d=0;d<6;d++){int A=a+D6[d][0],E=b+D6[d][1];if(AT(A,E)==me&&!seen[ID(A,E)]){seen[ID(A,E)]=1;car[ID(A,E)]=s;Q[t++]=ID(A,E);}}
    for(int d=0;d<6;d++){int a1=a+D6[d][0],b1=b+D6[d][1],a2=a+D6[d+1][0],b2=b+D6[d+1][1],A=a1+D6[d+1][0],E=b1+D6[d+1][1];
      if(AT(A,E)==me&&!seen[ID(A,E)]&&!AT(a1,b1)&&!AT(a2,b2)&&!HAS(s,ID(a1,b1))&&!HAS(s,ID(a2,b2))){bs u=s;SET(u,ID(a1,b1));SET(u,ID(a2,b2));seen[ID(A,E)]=1;car[ID(A,E)]=u;Q[t++]=ID(A,E);}}}
  return 0;}
static int joined(int side){ // real unbroken chain
  int n=N_,h=0,t=0; static u8 seen[MN*MN]; static u16 Q[MN*MN]; memset(seen,0,n*n); u8 me=side+1;
  for(int b=0;b<n;b++){int c=cellof(side,0,b);if(B[c]==me){seen[c]=1;Q[t++]=c;}}
  while(h<t){int i=Q[h++],q=i/n,r=i%n;if((side?r:q)==n-1)return 1;
    for(int d=0;d<6;d++){int a=q+D6[d][0],b=r+D6[d][1];if(inb_(a,b)&&B[a*n+b]==me&&!seen[a*n+b]){seen[a*n+b]=1;Q[t++]=a*n+b;}}}
  return 0;}
int EX(sure)(int side){return proven(side,0)||proven(side,1);}
int EX(chain)(int side){return joined(side);}

/* ---------------- search ---------------- */
#define MAXN 120000
#define MAXE 1650000 // room for 34000 network answers of 48 moves each
typedef struct{int par,e0; u16 ne,mv; int N,vl; float W; signed char st,ev;}node; // st: +1 mover wins, -1 mover loses; ev 0 new,1 pending,2 expanded
typedef struct{int ch; float p; u16 mv;}edge;
static node T_[MAXN]; static edge E_[MAXE]; static int nn,ne,root_side; static u8 RB[MN*MN]; static u32 rs=12345;
static float cp=1.3f,fpu=.25f; static int KEEP=48;
static u32 rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
u8* EX(rb)(void){return RB;}
void EX(cfg)(float c,float f,int k,u32 seed){cp=c;fpu=f;KEEP=k;if(seed)rs=seed;}
void EX(setpos)(int n,int side){N_=n;root_side=side;nn=1;ne=0;memset(T_,0,sizeof(node));T_[0].par=-1;memcpy(B,RB,n*n);}
static void back(int i,float v){ // v: value for the mover at node i, in [-1,1]
  for(;i>=0;i=T_[i].par){T_[i].N++;T_[i].W+=v;if(T_[i].vl>0)T_[i].vl--;v=-v;}}
static void solve(int i){ // node i just became decided: pass it up as far as it goes
  while(T_[i].par>=0){int p=T_[i].par;if(T_[p].st)return;
    if(T_[i].st<0)T_[p].st=1;else{for(int k=0;k<T_[p].ne;k++){int c=E_[T_[p].e0+k].ch;if(c<0||T_[c].st<=0)return;}T_[p].st=-1;}
    i=p;}}
static int leafside;
// 1: leaf waits for the network (id in leafid, board in IN); 0: handled without it; -1: nothing to do now
static int leafid; int EX(leaf)(void){return leafid;}
int EX(sel)(void){
  int n=N_,i=0,s=root_side; memcpy(B,RB,n*n);
  if(T_[0].st||nn>MAXN-4||ne>MAXE-400)return -1;
  while(T_[i].ev==2&&!T_[i].st){
    node*x=&T_[i]; int tot=x->N+x->vl; float sq=sqrtf_(tot<1?1:tot),q0=x->N?x->W/x->N:0,seen=0,cc=cp*(1+.35f*logf_((tot+600)/600.f));
    for(int k=0;k<x->ne;k++){int c=E_[x->e0+k].ch;if(c>=0&&T_[c].N)seen+=E_[x->e0+k].p;}
    float un=q0-fpu*sqrtf_(seen),best=-1e9;int bk=-1;
    for(int k=0;k<x->ne;k++){edge*e=&E_[x->e0+k];float q=un;int m=0;
      if(e->ch>=0){node*c=&T_[e->ch];if(c->st>0)continue;m=c->N+c->vl;if(m)q=(-c->W-c->vl)/m;}
      float u=q+cc*e->p*sq/(1+m);if(u>best){best=u;bk=k;}}
    if(bk<0){x->st=-1;solve(i);return i?0:-1;}
    edge*e=&E_[x->e0+bk]; if(e->ch<0){int c=nn++;T_[c]=(node){i,0,0,e->mv,0,0,0,0,0};e->ch=c;}
    B[e->mv]=s+1;s^=1;i=e->ch;}
  node*x=&T_[i]; if(x->ev==1)return -1; // already being evaluated elsewhere
  if(i){ // decided positions never reach the network
    if(!x->st){if(joined(s^1)||proven(s^1,0)||proven(s^1,1)){x->st=-1;solve(i);}
      else if(proven(s,0)||proven(s,1)){x->st=1;solve(i);}}
    if(x->st){for(int j=i;j>=0;j=T_[j].par)T_[j].vl++;back(i,x->st);return 0;}}
  x->ev=1; for(int j=i;j>=0;j=T_[j].par)T_[j].vl++;
  int f=rnd()&1; x->ne=f; // remember the symmetry used
  for(int a=0;a<n;a++)for(int b=0;b<n;b++){int c=s?b*n+a:a*n+b,v=B[c],z=f?(n-1-a)*n+(n-1-b):a*n+b;IN[z]=!v?0:v==s+1?1:2;}
  leafid=i;leafside=s;return 1;}
void EX(fin)(int i,float v){ // network answer for leaf i sits in OP
  int n=N_,s=root_side;for(int j=T_[i].par;j>=0;j=T_[j].par)s^=1;
  static u8 bb[MN*MN];memcpy(bb,RB,n*n);{int t=s^1;for(int j=i;T_[j].par>=0;j=T_[j].par){bb[T_[j].mv]=t+1;t^=1;}}
  int f=T_[i].ne;static float pr[MN*MN];static u16 mv[MN*MN];int m=0;float mx=-1e9;
  for(int a=0;a<n;a++)for(int b=0;b<n;b++){int c=s?b*n+a:a*n+b;if(bb[c])continue;float l=OP[f?(n-1-a)*n+(n-1-b):a*n+b];pr[m]=l;mv[m++]=c;if(l>mx)mx=l;}
  float sum=0;for(int k=0;k<m;k++){pr[k]=expf_(pr[k]-mx);sum+=pr[k];}
  int K=i?KEEP:m;if(K>m)K=m; // partial selection sort, best priors first
  for(int k=0;k<K;k++){int b=k;for(int j=k+1;j<m;j++)if(pr[j]>pr[b])b=j;float t=pr[k];pr[k]=pr[b];pr[b]=t;u16 u=mv[k];mv[k]=mv[b];mv[b]=u;}
  T_[i].e0=ne;T_[i].ne=K;for(int k=0;k<K;k++)E_[ne++]=(edge){-1,pr[k]/sum,mv[k]};
  T_[i].ev=2;back(i,2*v-1);}
int EX(run)(int k){int d=0,idle=0;while(d<k&&idle<50){int r=sel();if(r<0){if(T_[0].st)break;idle++;continue;}if(r){net(N_);fin(leafid,OV);}d++;}return d;}
int EX(visits)(void){return T_[0].N;} int EX(status)(void){return T_[0].st;}
float EX(value)(void){return T_[0].st?T_[0].st:T_[0].N?T_[0].W/T_[0].N:0;}
// top moves: 5 floats each (cell, visits, value for the side to move, prior, decided)
static float ST[MN*MN*5];float* EX(statp)(void){return ST;}
int EX(stats)(void){int m=0;for(int k=0;k<T_[0].ne&&T_[0].ev==2;k++){edge*e=&E_[T_[0].e0+k];node*c=e->ch>=0?&T_[e->ch]:0;
  ST[m*5]=e->mv;ST[m*5+1]=c?c->N:0;ST[m*5+2]=c?(c->st?-c->st:c->N?-c->W/c->N:0):0;ST[m*5+3]=e->p;ST[m*5+4]=c?-c->st:0;m++;}return m;}
static float score(edge*e){node*c=e->ch>=0?&T_[e->ch]:0;if(!c)return e->p*1e-3f;if(c->st<0)return 1e9f+c->N;if(c->st>0)return -1e6f+c->N;return c->N+e->p;}
static u16 PV[64];u16* EX(pvp)(void){return PV;}
int EX(pv)(int first){int i=0,m=0;while(m<30&&T_[i].ev==2&&T_[i].ne){int b=-1;float bs_=-1e18f;
    for(int k=0;k<T_[i].ne;k++){edge*e=&E_[T_[i].e0+k];float s=score(e);if(!i&&first>=0)s=e->mv==first;if(s>bs_){bs_=s;b=k;}}
    if(b<0)break;PV[m++]=E_[T_[i].e0+b].mv;i=E_[T_[i].e0+b].ch;if(i<0)break;}return m;}
