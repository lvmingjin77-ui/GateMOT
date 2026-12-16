"""Frozen-head diagnostics. Usage: python probe.py <folder containing gatemot_{mot17,bee24}.pth>
Requires NumPy. Only accepts the two archived files specified below.
No tracking sequences, training, validation predictions, or tracker scores are used.
"""
import collections, csv, hashlib, io, json, pickle, sys, zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
HASHES={'mot17':'52263012356cbb9ce7f30fb1a584ce2d37eb920a988704829deaeaa6bb97825a',
        'bee24':'175a3067c162a9119bc22840bf966d4863a5f613e79d86c9d7f52fb598309c73'}
HEADS=['hm','reg','ltrb_amodal','tracking','reid']
def tensor(store,offset,shape,stride,*_):return (store,offset,shape,stride)
class Metadata(pickle.Unpickler):
    def find_class(self,module,name):
        return {('torch','FloatStorage'):'<f4',('torch','LongStorage'):'<i8',
                ('collections','OrderedDict'):collections.OrderedDict,
                ('torch._utils','_rebuild_tensor_v2'):tensor}[(module,name)]
    def persistent_load(self,key):
        assert key[0]=='storage'
        return key[1],key[2],key[4]
def read(p,key):
    with p.open('rb') as f:
        sig=hashlib.sha256()
        for part in iter(lambda:f.read(1048576),b''):sig.update(part)
    if sig.hexdigest()!=HASHES[key]:raise ValueError('Unrecognized file')
    out={}
    with zipfile.ZipFile(p) as z:
        root=z.namelist()[0].split('/')[0]+'/'
        assert z.read(root+'byteorder')==b'little'
        meta=Metadata(io.BytesIO(z.read(root+'data.pkl'))).load()
        s=meta['state_dict']
        for head in HEADS:
            weights=[]
            for k in range(1,5):
                (dtype,idx,n),off,shape,stride=s[f'model.{head}.0.conv{k}.weight']
                assert dtype=='<f4' and shape==(256,64 if k<4 else 512,1,1)
                assert off==0 and n==np.prod(shape) and stride[:2]==(shape[1],1)
                w=np.frombuffer(z.read(root+'data/'+idx),dtype=dtype).reshape(shape[:2]).astype(np.float64)
                assert np.isfinite(w).all()
                weights.append(w)
            out[head]=weights
        print(key,meta['epoch'],'size head',any(t.startswith('model.wh.') for t in s))
    return out
def test(weights):
    v,k,q,f=weights
    a=f[:,:256]@v
    s=np.linalg.svd(a,compute_uv=False)
    energy=s@s
    # Independent check from the Gram matrix.
    gram=a.T@a
    pr=energy**2/np.sum(s**4)
    np.testing.assert_allclose(pr,np.trace(gram)**2/np.sum(gram**2),rtol=1.e-10)
    out={'rank':int((s>s[0]*1e-6).sum()),'pr':pr,'s_min_over_max':s[-1]/s[0]}
    rng=np.random.Generator(np.random.PCG64(20261213))
    counts=np.zeros((3,3),dtype=np.int64)
    left=np.array([0,1,2,4,5,6,8,9,10])
    right=left+1
    def win(m,sites):return sites[m[:,sites].argmax(axis=1)]
    for _ in range(32):
        x=rng.standard_normal((128,12,64))
        K=x@k.T
        Q=x@q.T
        raw=win(K,left)
        for i,scale in enumerate([0.5,1.,2.]):
            # Factoring the positive scale out of K does not affect the maximum.
            g=K/(1+np.exp(-scale*Q))
            l,r=win(g,left),win(g,right)
            counts[i]+=[np.count_nonzero(raw!=l),np.count_nonzero(l==r),l.size]
            if i==1:
                np.testing.assert_array_equal(l==r,g[:,left].max(1)==g[:,right].max(1))
    for tag,(sw,co,n) in zip(['half','one','two'],counts):
        out['switch_'+tag]=100*sw/n
        out['share_'+tag]=100*co/n
    return out
if __name__=='__main__':
    rows=[]
    for key in HASHES:
        weights=read(Path(sys.argv[1])/('gatemot_'+key+'.pth'),key)
        for h in HEADS:
            row={'archive':key,'head':h,**test(weights[h])}
            rows.append(row)
            print(key,h,*(round(float(x),4) for x in list(row.values())[2:]),flush=True)
    with (ROOT/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    (ROOT/'run.json').write_text(json.dumps(dict(sha256=HASHES,numpy=np.__version__,seed=20261213,windows=4096,channels=256,scales=[0.5,1.,2.]),indent=2))
