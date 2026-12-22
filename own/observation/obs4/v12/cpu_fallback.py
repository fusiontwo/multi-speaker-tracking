"""An uninterrupted CPU stream can finish N08 even on a permanently occupied GPU."""
from inference.acoustic import Nemotron,compact,np,sf,time,torch,atomic
from pathlib import Path
torch.set_num_threads(4)
dest=Path('v12/cache/N08_A1_ac.npz')
def main():
    if dest.exists():return
    engine=Nemotron()
    audio,rate=sf.read('v12/uma/mic0.wav',dtype='float32')
    assert rate==16000 and audio.shape==(43624000,)
    wave=np.pad(audio,(0,-len(audio)%3840))[None]
    start=time.monotonic();parts=[]
    for i,(_,d,_) in enumerate(engine.stream(wave),1):
        parts.append(compact(d))
        if i%50==0:
            print(i,wave.shape[-1]//3840,round(time.monotonic()-start,3),flush=True)
            if dest.exists():
                print('GPU finished. CPU verification on prefix.',flush=True)
                with np.load(dest) as f:
                    p=np.concatenate([z['p'][0] for z in parts])
                    diff=np.abs(p-f['p'][:len(p)])
                    print('p MAE, max',diff.mean(),diff.max())
                return
    if not dest.exists():
        atomic(dest,**{k:np.concatenate([z[k][0] for z in parts]) for k in parts[0]})
        print('CPU finished',i,flush=True)
if __name__=='__main__':main()
