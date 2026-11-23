"""Nominal array geometry, frequency-resolved covariance, phase and direction cues."""
from time import perf_counter
from scipy.signal import stft
from baselines.phasecoder.extractor import PhaseCoderExtractor
from .common import *

def physical(y,xyz):
    freq,_,z=stft(y.T,fs=SR,nperseg=256,noverlap=128,boundary=None,padded=False)
    theta=np.arange(-180,180,10)*np.pi/180
    freq_sel=(freq>=375)&(freq<=3375);z=z[:,freq_sel,:]
    steer=np.exp(2j*np.pi*(xyz[:,:2]@np.array([np.cos(theta),np.sin(theta)]))[:,None,:]*freq[freq_sel][None,:,None]/343)
    ref=z[0];ph=z[1:]*ref.conj()[None]
    ph/=np.maximum(abs(ph),1.e-12)
    bins=np.array_split(np.arange(ph.shape[1]),6)
    ipd=np.concatenate([ph[:,b].mean(axis=(1,2)) for b in bins])
    cov=np.einsum('cft,dft->cd',z,z.conj())
    diag=np.maximum(cov.diagonal().real,1.e-15)
    cov/=np.sqrt(diag[:,None]*diag[None,:]);scm=cov[np.triu_indices(len(xyz),1)]
    direction=np.real((ph.mean(axis=-1)[:,:,None]*steer[1:].conj()).mean(axis=(0,1)))
    k=int(np.argmax(direction))
    return np.r_[norm(np.r_[ipd.real,ipd.imag]),norm(np.r_[scm.real,scm.imag]),
                 np.cos(theta[k]),np.sin(theta[k]),float(abs(scm).mean()),float(direction[k])]

def main():
    model=PhaseCoderExtractor()
    xyz=np.array(read('results/metrics/phasecoder_probe_all_dev/geometry.json')['positions_m'])
    for s in read(ROOT/'protocol.json')['roster']:
        dest=ROOT/'spatial'/f"{s['session']}.npz"
        if dest.exists():continue
        x=waves(s);frames=[];cost=[]
        for i in range(COUNT):
            start=perf_counter()
            y=x[i*BLOCK*SR:(i+1)*BLOCK*SR]
            pcm=y[:,1:]* (.9/max(float(abs(y[:,1:]).max()),1.e-6))
            embedding=model.extract(pcm,SR,xyz[1:])['embeddings']
            cur=[]
            for j,e in enumerate(embedding):
                v=physical(y[j*4000:(j+1)*4000],xyz)
                cur.append(np.r_[v,norm(e)])
            frames.extend(cur);cost.append(perf_counter()-start)
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,features=np.asarray(frames,dtype='float32'),seconds=cost)
        print('physical',s['session'],flush=True)
if __name__=='__main__':main()
