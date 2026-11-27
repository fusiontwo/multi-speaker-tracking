"""Validate the LOCATA wrapped error on every window exported by the tracked-array diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from prepare_arraydps_spatial import octave_env, matlab_path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
revision='2787cdabf21bc96453c0d4f3c66db9c9c9f40434'
organizer=root/('docs/locata-evaluation-'+revision[:8])
mapping=organizer/'octave'
package=mapping/'octave-mapping_1.4.2-3ubuntu6_amd64.deb'
package_sha='102463f53788d9cf5dde0d2b08c5d5c5e383fc65a8aec3670091af1c0751c28e'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def acquire():
    api='https://api.github.com/repos/cevers/sap_locata_eval/git/trees/'+revision+'?recursive=1'
    with urlopen(api,timeout=30) as response: tree=json.load(response)
    assert tree['sha']==revision and not tree['truncated']
    names={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob'}
    for name in ('utils/angdiff.m','functions/measures.m','functions/measures_statistics.m','functions/read_ground_truth.m'):
        path=organizer/name
        if path.exists():
            data=path.read_bytes()
        else:
            with urlopen('https://raw.githubusercontent.com/cevers/sap_locata_eval/'+revision+'/'+name,timeout=30) as response: data=response.read()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==names[name]
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    if not package.is_file():
        mapping.mkdir(parents=True,exist_ok=True)
        subprocess.run(['apt-get','download','octave-mapping=1.4.2-3ubuntu6'],cwd=mapping,check=True)
    assert digest(package)==package_sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--acquire',action='store_true',help='Obtain pinned challenge functions and the Octave mapping package if absent.')
    args=parser.parse_args()
    if args.acquire: acquire()
    raw=(organizer/'utils/angdiff.m').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()=='d994819a663b6065e2c528cad5154456cb44be04'
    assert digest(package)==package_sha
    rows=json.loads((args.trace.parent/'recordings.json').read_bytes())
    assert len(rows)==31
    usr,env,_=octave_env()
    truth=[-179,179,180,-180,0,0,0,0,179.5]
    pred=[179,-179,-180,180,180,10,9.999999,10.000001,-179.5]
    expected=[2,2,0,0,180,10,9.999999,10.000001,1]
    fixtures={'synthetic_angle_pairs':len(truth),'recordings':[]}
    with np.load(args.trace,allow_pickle=False) as trace:
        for i,row in enumerate(rows):
            p=trace[f'pred_{i}']
            n=trace[f'activity_count_{i}']
            inside=trace[f'tracker_ok_{i}']
            valid=inside & (n==1)
            det=valid & np.isfinite(p)
            error=trace[f'err_{i}']
            assert np.count_nonzero(det)==len(error)
            truth.extend(trace[f'ref_{i}'][det]); pred.extend(p[det]); expected.extend(error)
            truth.extend(trace[f'ref_{i}'][valid]); pred.extend(trace[f'external_pred_{i}'][valid]); expected.extend(trace[f'external_err_{i}'])
            fixtures['recordings'].append(dict(source=row['source'],raw_sha256=row['input_sha256'],probabilities_sha256=row['sha256'],
                 windows=len(n),tracker_in_range=int(inside.sum()),silent_in_range=int(sum(inside & (n==0))),
                 overlap_in_range=int(sum(inside & (n>1))),single_active=int(valid.sum()),detected=int(det.sum()),
                 no_source=int((valid & ~det).sum())))
    with TemporaryDirectory() as name:
        tmp=Path(name)
        subprocess.run(['dpkg-deb','-x',package,tmp],check=True)
        wrap,=tmp.glob('usr/share/octave/packages/mapping-*/wrapToPi.m')
        inputs=tmp/'input.txt'; outputs=tmp/'output.txt'
        np.savetxt(inputs,np.column_stack([truth,pred]))
        code=(f"addpath({matlab_path(organizer/'utils')});addpath({matlab_path(wrap.parent)});"
              f"v=dlmread({matlab_path(inputs)});e=abs(angdiff(v(:,1)*pi/180,v(:,2)*pi/180))*180/pi;"
              f"dlmwrite({matlab_path(outputs)},e,'precision','%.17g');")
        subprocess.run([usr/'bin/octave-cli','-q','--no-init-file','--eval',code],env=env,check=True)
        observed=np.loadtxt(outputs)
        np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-12)
        # Numerical equality at the threshold itself is tested separately from angular agreement.
        assert np.array_equal(observed[6:8]<=10,[True,False])
        fixtures.update(wrap_dependency_sha256=digest(wrap),synthetic_expected=expected[:9],synthetic_observed=observed[:9].tolist(),
                        real_angle_comparisons=len(observed)-9,max_deg_difference=float(np.max(np.abs(observed-expected))),
                        real_threshold_decision_changes=int(np.count_nonzero((observed[9:]<=10)!=(np.asarray(expected[9:])<=10))))
    fixtures.update(source='https://github.com/cevers/sap_locata_eval/tree/'+revision,
                    organizer_sha256={str(f.relative_to(organizer)):digest(f) for d in ('functions','utils') for f in (organizer/d).glob('*.m')},
                    octave_mapping_version='1.4.2-3ubuntu6',octave_mapping_package_sha256=package_sha,trace_sha256=digest(args.trace),
                    scope='Organizer angular operator and explicit counts for a local single-active mask. The PhaseCoder authors’ Table 1 selection is unresolved.')
    (base/'evidence/inputs/phase-organizer-window-errors.json').write_text(json.dumps(fixtures,indent=2)+'\n')
    print(fixtures['real_windows_scored'],fixtures['max_deg_difference'],fixtures['real_threshold_decision_changes'])

if __name__=='__main__':
    main()
