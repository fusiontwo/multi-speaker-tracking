"""Execute unmodified author MATLAB functions and compare the Python port.

Only driver paths/session list/diagnostic MAT export are changed in a hashed
overlay. Numeric VAD, mask stitching and segment conversion source is intact.
"""
from pathlib import Path
import json
import os
import subprocess
import numpy as np
from scipy.io import savemat,loadmat
from baselines.mca_dcf_ds.author_vad import stitch,detect,vad_to_points
from evaluation.io import digest


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'results/logs/author_vad_parity'
    out.mkdir(parents=True,exist_ok=True)
    src=root/'vendor/cacgmm_refinement/local/matlab'
    original=(src/'mask2rttm_egs.m').read_text()
    rng=np.random.default_rng(2026)
    # Required by the package's etc/conda/activate.d/octave_activate.sh.
    octave_env={**os.environ,'OCTAVE_HOME':str(root/'.octave')}
    results=[]
    for count in (1,2,3):
        folder=out/f'windows_{count}';folder.mkdir(exist_ok=True)
        masks=[];paths=[]
        for i in range(count):
            frames=5628 if i==0 or i<count-1 else 3000
            mask=rng.uniform(0,.025,(3,frames,200))
            mask[0,100:1000,:]=.8+rng.uniform(0,.01,(900,200))
            mask[0,1400:1900,:63]=.25+rng.uniform(0,.01,(500,63))
            mask[1,600:1450,:]=.7+rng.uniform(0,.01,(850,200))
            mask[1,2000:,:]=.6+rng.uniform(0,.01,(frames-2000,200))
            mask[:,250,:]=mask[:,249,:]  # Author preceding-frame zero rule.
            path=folder/f'mask_{i}.mat';savemat(path,{'cgmm_mask':mask})
            paths.append(str(path));masks.append(mask)
        (folder/'fixture.scp').write_text('\n'.join(paths)+'\n')
        driver="addpath('"+str(src)+"');\nsens={'fixture'};\n"+original[original.index('win_len=90;'):]
        driver=driver.replace("out_rtt_dir = 'exp/cacgmm_mask/nsf-eval_mc-diarizen-SEG_90_45/mask_scp/';",f"out_rtt_dir = '{folder}/';")
        insertion="    for num_spk = 1:spkn\n        VAD_all_temp"
        assert driver.count(insertion)==1
        driver=driver.replace(insertion,f"    save('-mat7-binary','{folder}/activity.mat','VAD_all');\n"+insertion)
        (folder/'driver.m').write_text(driver)
        command=[str(root/'.octave/bin/octave'),'--no-gui','--quiet',str(folder/'driver.m')]
        run=subprocess.run(command,text=True,capture_output=True,cwd=root,env=octave_env)
        (folder/'execution.log').write_text(run.stdout+'\n'+run.stderr)
        if run.returncode:raise RuntimeError(run.stderr)
        matlab=np.stack([x.ravel() for x in loadmat(folder/'activity.mat')['VAD_all'].ravel()])
        actual,segments,audit=stitch(masks,['0','1'])
        np.testing.assert_array_equal(actual,matlab)
        reference=[]
        for line in (folder/'rttm_fix').read_text().splitlines():
            x=line.split();reference.append((x[7],float(x[3]),float(x[4])))
        predicted=[(s['speaker'],float(f"{s['start']:.2f}"),float(f"{s['end']-s['start']:.2f}")) for s in segments]
        assert reference==predicted,(reference,predicted)
        results.append(dict(windows=count,shape=list(actual.shape),segments=len(segments),
            bitwise_activity_equal=True,rttm_equal=True,driver_sha256=digest(folder/'driver.m'),
            command=command,window_audit=audit))
    # Independent state-machine adversarial masks, including exact threshold.
    fixture=rng.uniform(0,.05,(200,1500))
    fixture[:13,20:170]=.21
    fixture[:,250:450]=.2
    fixture[:35,500:650]=.200001
    fixture[:12,750:900]=.9
    fixture[:,1000:1300]=.8
    savemat(out/'transitions.mat',{'mask':fixture})
    command_text=f"addpath('{src}');load('{out}/transitions.mat');Pars.Fs=16000;Pars.Shift=256;Pars.NFFT=400;[s,v]=use_VAD_detect(VAD_Ini(Pars),mask);[sr,vr]=use_VAD_detect_re(VAD_Ini(Pars),mask);save('-mat7-binary','{out}/transitions_out.mat','v','vr');"
    (out/'transitions.m').write_text(command_text)
    run=subprocess.run([str(root/'.octave/bin/octave'),'--no-gui','--quiet',str(out/'transitions.m')],capture_output=True,text=True,check=True,env=octave_env)
    (out/'transitions.log').write_text(run.stdout+'\n'+run.stderr)
    expected=loadmat(out/'transitions_out.mat')
    np.testing.assert_array_equal(detect(fixture)[0],expected['v'].ravel())
    np.testing.assert_array_equal(detect(fixture,reverse=True)[0],expected['vr'].ravel())
    result=dict(status='passed',seed=2026,window_fixtures=results,
        adversarial_forward_and_reverse_frames=3000,threshold=.2,
        matlab_files={f.name:digest(f) for f in src.glob('*.m')},
        octave_version=subprocess.check_output([str(root/'.octave/bin/octave'),'--version'],text=True,env=octave_env).splitlines()[0],
        scope='Literal author predecessor MATLAB parity, not target MCA SI-SSD or learned-model accuracy')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
