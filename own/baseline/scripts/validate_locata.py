"""Audit real downloaded members, original sample channels, and all scored outputs."""
from pathlib import Path
import hashlib,json,zlib
import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly
from evaluation.io import digest,read_jsonl


def main():
    data=Path('data_external/locata');acq=json.loads((data/'acquisition.json').read_text())
    members=[]
    for split in acq:
        for member in split['members']:
            content=Path(member['path']).read_bytes()
            assert len(content)==member['bytes']
            assert hashlib.sha256(content).hexdigest()==member['sha256']
            assert f'{zlib.crc32(content):08x}'==member['crc32']
            members.append(member)
    root=Path('results/metrics/phasecoder_locata');count=0;recordings=0
    for split in ['dev','eval']:
        p=json.loads((root/split/'provenance.json').read_text())
        assert p['loaded_checkpoint_leaves']==95 and not p['exact_paper_table_reproduction']
        assert p['config_sha256']==digest('configs/phasecoder_locata.json')
        lock=json.loads((root/split/'protocol_lock.json').read_text())
        assert lock['adapter_sha256']==digest('evaluation/locata.py')
        assert lock['runner_sha256']==digest('experiments/phasecoder_locata.py')
        for path in (root/split).glob('task*.jsonl'):
            r=read_jsonl(path);a=np.load(path.with_suffix('.npz'));count+=len(r);recordings+=1
            assert a['azimuth'].shape==(len(r),38) and a['distance'].shape==(len(r),13)
            assert a['elevation'].shape==(len(r),18) and a['embeddings'].shape==(len(r),256)
            for key in ['azimuth','distance','elevation']:
                assert np.isfinite(a[key]).all();np.testing.assert_allclose(a[key].sum(1),1,atol=2e-6)
            assert np.array_equal(a['azimuth'].argmax(1),[x['azimuth_bin'] for x in r])
            assert all(x['channel_subset']==list(range(8)) for x in r)
    assert count==771 and recordings==31 and len(members)==424
    aroot=Path('results/metrics/phasecoder_locata_ablation')
    av=json.loads((aroot/'provenance.json').read_text());assert av['recordings']==31 and av['profiles']==4
    assert av['code_sha256']==digest('experiments/locata_ablation.py')
    for name in ['first2','first4','full12','zero_MPE8']:
        files=list((aroot/name).glob('*.jsonl'));assert len(files)==31
        assert sum(len(read_jsonl(p)) for p in files)==771
    # Independent WAV reader equality and per-channel filtering check on real data.
    path=data/'dev/task1/recording1/benchmark2/audio_array_benchmark2.wav'
    audio,sr=sf.read(path,dtype='float64',always_2d=True);sr2,a2=wavfile.read(path)
    assert sr==sr2==48000;np.testing.assert_array_equal(audio,a2)
    joint=resample_poly(audio[:,:8],1,3,axis=0)
    for c in range(8):np.testing.assert_array_equal(joint[:,c],resample_poly(audio[:,c],1,3))
    scored=read_jsonl(root/'analysis/frame_scores.jsonl');assert len(scored)==771*4
    assert all(r['source_true_positives']<=1 for r in scored)
    assert all(not r['correct_at_10'] for r in scored if r['abstention'])
    diagnosis=read_jsonl('results/metrics/phasecoder_locata_contract_dev/frame_scores.jsonl')
    assert len(diagnosis)==107*4 and all(r['split']=='dev' and r['posthoc'] for r in diagnosis)
    summary=dict(status='actual_LOCATA_integrity_and_output_checks_passed_not_paper_reproduction',
        archive_members_verified=len(members),archive_member_bytes=sum(m['bytes'] for m in members),
        recordings=recordings,baseline_frames=count,ablation_frames=4*count,posthoc_dev_frames=107,
        native_scipy_soundfile_sample_equality=True,joint_resampling_equals_independent_same_filter=True,
        microphone_channel_order=list(range(8)),full_archive_MD5_verified=False,
        measured_localization_contract_unresolved=True)
    Path('results/logs/locata_validation.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
