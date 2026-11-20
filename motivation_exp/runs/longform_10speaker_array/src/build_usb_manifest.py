"""Index actual USB experiments and hash the preserved evidence."""
import csv
import hashlib
import json
from pathlib import Path
from hardware_validation import R,B,dump


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    rows=[];artifacts={};visited=set()
    def remember(p):
        p=Path(p)
        if p.exists() and p.is_file() and str(p) not in artifacts:
            artifacts[str(p)]=dict(bytes=p.stat().st_size,sha256=sha(p))
    sources=[*R.joinpath('src').glob('*usb*.py'),R/'src/hardware_validation.py',R/'src/analyze_calibration.py',
             R/'src/legacy_player_validation.py',R/'src/cabinet_listen_test.py',B.parent/'play_10_speakers.py',
             *R.joinpath('src/archive').glob('*.py')]
    for p in sources:remember(p)
    for p in R.joinpath('data/calibration').glob('*'):remember(p)
    files=[]
    for p in R.joinpath('results/hardware').glob('*.json'):
        try:r=json.loads(p.read_text())
        except Exception:continue
        if isinstance(r,dict) and all(k in r for k in ['raw','devices','rows','label']):files.append((p,r,r['label']))
    for label in ['usb_stream_isolation','legacy_exact','legacy_normalized','rewire02_persistent','rewire03_restored']:
        p=R/f'results/{label}/result.json'
        if p.exists():files.append((p,json.loads(p.read_text()),label))
    for p in R.joinpath('results/usb_open_close').glob('*/result.json'):
        r=json.loads(p.read_text());files.append((p,r,'open_close_'+r['label']))
    for path,r,label in files:
        if label in visited:continue
        visited.add(label);remember(path);raw=Path(r['raw']);remember(raw)
        validity=R/f'results/audit/{label}_validity.json'
        v=json.loads(validity.read_text()) if validity.exists() else {}
        remember(validity)
        timings=r.get('timings') or []
        if 'devices' in r:devices=r['devices']
        else:devices=sorted({z['device'] for z in r['rows']})
        decision='See original result; detector gates differ by experiment'
        if r['rows'] and 'code_valid' in r['rows'][0]:
            decision='strict_code_devices='+json.dumps([z['device'] for z in r['rows'] if z['code_valid']])
        elif r['rows'] and 'slot_code_present' in r['rows'][0]:
            decision='raw_slot_code_devices='+json.dumps([z['device'] for z in r['rows'] if z['slot_code_present']])
        rows.append(dict(experiment_id=label,scope='USB hardware diagnosis; not long-form research completion',
            devices=json.dumps(devices),capture_seconds=v.get('frames',0)/v.get('sample_rate',16000),
            channels=v.get('channels'),sample_rate=v.get('sample_rate'),result_path=str(path),raw_path=str(raw),
            decision=decision,seed=2026110501,models='none',
            playback_runtime_s=json.dumps([t.get('elapsed') for t in timings]),
            cpu_gpu_cost='not metered; no model inference',
            status='executed; see result and report for outcome',result_sha256=sha(path)))
    for pattern in ['results/usb_packet_trace/*','results/usb_packet_analysis.*','results/usb_path_intervention_detector_check.json',
                    'results/usb_stream_isolation/*.json','results/rewire02_persistent/*.json','results/rewire03_restored/*.json',
                    'results/usb_open_close/*/*.json','results/legacy_*/*.json','results/legacy_player_source_audit.json',
                    'results/audit/rewire*.json','results/audit/final_speaker_volume.json','results/usb_stream_isolation/*.wav',
                    'results/rewire02_persistent/*.wav','results/rewire03_restored/*.wav','results/legacy_normalized/normalized/*/*.wav']:
        for p in R.glob(pattern):remember(p)
    remember(B/'reports/usb_10speaker_root_cause_analysis.md')
    with (R/'experiments/experiment_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(R/'experiments/usb_artifact_hashes.json',dict(artifacts=artifacts,
         caveats=['Code hashes describe saved versions; archival versions are separately indexed.',
                  'Initial usb_stream_isolation exact Popen metadata was lost after a serialization exception; raw, proc states and trace remain.',
                  'Four-signal result uses relocation-aware/bandlimited analysis in usb_path_intervention_detector_check.json; raw slot gate alone reports three.']))
    print('Experiments:',len(rows),'hashed files:',len(artifacts))


if __name__=='__main__':main()
