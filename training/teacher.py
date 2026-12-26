"""Prepares the teacher: an open, much larger Hex network that judges positions. It is downloaded for each
training run and used only there. It is not part of this repository or of the game."""
import sys,os,hashlib,numpy as np
SRC=os.environ.get('TEACHER_SRC','teacher_src'); OUT=os.environ.get('TEACHER_OUT','teacher'); SIZES=(11,7,8,9,10,12,13,14,16)
SHA='614c8f7ce3d1049101a2f3b784465b5c31598922cbf0bb443e8f6a86578c4e33'
def feed(b):
    n=b.shape[1]; s=np.zeros((len(b),n,n,22),'f4'); s[...,0]=1; s[...,1]=b==1; s[...,2]=b==2
    return {'spatial':s,'global':np.zeros((len(b),19),'f4')}
def main():
    todo=[n for n in SIZES if not os.path.exists(f'{OUT}/t{n}.xml')]
    if not todo: return
    import onnx,nncf,openvino as ov; sys.path.insert(0,SRC+'/scripts'); import katago_bin as K,bin_to_onnx as B
    path=SRC+'/public-web/net-fp16.bin.gz'; assert hashlib.sha256(open(path,'rb').read()).hexdigest()==SHA,'teacher file changed'
    def floats(self,count):
        self._skip_whitespace(); half=self.data[self.idx:self.idx+8]==K.BIN16; assert half or self.data[self.idx:self.idx+5]==K.BIN32
        self.idx+=8 if half else 5; e=self.idx+count*(2 if half else 4); o=np.frombuffer(self.data[self.idx:e],'<f2' if half else '<f4').astype('<f4'); self.idx=e; return o
    K.Reader.floats=floats; m=K.parse(K.read_maybe_gzipped(path)); c=ov.Core(); rng=np.random.default_rng(2); os.makedirs(OUT,exist_ok=True)
    for n in todo:
        onnx.save(B.build(m,n,False),'tmp.onnx'); q=c.read_model('tmp.onnx'); cm=c.compile_model(q,'CPU'); b=np.zeros((8,n,n),int); R=[]
        for t in range(int(n*2.5)):
            R.append(b.copy()); p=cm(feed(b))['policy'].copy(); p[b.reshape(8,-1)>0]=-1e9; nb=[]
            for i in range(8):
                e=np.exp((p[i]-p[i].max()).astype(float)); x=b[i].copy(); x.flat[rng.choice(n*n,p=e/e.sum())]=1; nb.append(np.where(x==1,2,np.where(x==2,1,0)).T)
            b=np.array(nb)
        R=np.concatenate(R); rng.shuffle(R)
        ov.save_model(nncf.quantize(q,nncf.Dataset(list(R[:120]),lambda x:feed(x[None])),preset=nncf.QuantizationPreset.MIXED,subset_size=120),f'{OUT}/t{n}.xml'); print('teacher ready for size',n,flush=True)
    os.remove('tmp.onnx')
if __name__=='__main__': main()
