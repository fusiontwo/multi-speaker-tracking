"""Verify independently generated DiCoW IHM conditioning from the wave to the decoder manifest."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from dicow_runs import base, direct_run, predicted_path, reference_path, root
from native_speaker_batches import speaker_pairs
from verify_dicow_predicted_roster import digest


def read(path):
    return json.loads(path.read_bytes())


def main():
    suffix = 'ami-ihm'
    reference = reference_path('ami/ami-ihm-mix_cutset_test')
    ref_hash = digest(reference)
    official = root / 'src/ts-asr'
    revision = read(base / 'locks/sources.json')['ts-asr']['commit']
    converter = 'utils/prepare_diar_cutset_from_rttm_dir.py'
    assert (official / converter).read_bytes() == subprocess.check_output(['git','-C',official,'show',revision+':'+converter])
    runs = {}
    payloads = []
    for independent, name in enumerate(('diarizen-dicow-ihm', 'diarizen-independent-dicow-ihm')):
        role = 'B' if independent else 'A'
        source = root / 'outputs' / name
        command = read(source / 'command.json')
        assert Path(command[0]).parent.parent.name == ('diarizen-independent' if independent else 'diarizen-gpu')
        assert command[2:5] == ['diarizen', 'ihm', str(source)]
        records = read(source / 'recordings.json')
        recordings = {r['uri']:r for r in records}
        manifest = predicted_path(suffix, independent)
        receipt = read(manifest.with_name(manifest.name+'.receipt.json'))
        asr = direct_run(suffix, independent)
        assert receipt == dict(reference_sha256=ref_hash, prefix='ihm-mix_',
            inputs_sha256=digest(source / 'recordings.json'), speaker_ids='predicted RTTM',
            converter_sha256=digest(official / converter), output_sha256=digest(manifest))
        cutsets = read(asr / 'cutsets.json')
        assert (cutsets['ref'],cutsets['diar']) == (ref_hash,receipt['output_sha256'])
        if independent:
            origin = read(asr / 'mask-origin.json')
            assert Path(origin['source_command']).samefile(source / 'command.json') and origin['source_command_sha256'] == digest(source / 'command.json')
            assert Path(origin['manifest']).samefile(manifest) and origin['manifest_sha256'] == digest(manifest)
        payload = gzip.decompress(manifest.read_bytes())
        payloads.append(payload)
        cuts = list(map(json.loads, payload.splitlines()))
        refs = list(map(json.loads,gzip.decompress(reference.read_bytes()).splitlines()))
        assert [c['id'] for c in cuts] == [c['id'] for c in refs]
        meetings = {}
        for cut, ref in zip(cuts, refs, strict=True):
            assert cut['recording'] == ref['recording'] and cut['duration'] == ref['duration']
            uid = cut['recording']['id'].removeprefix('ihm-mix_')
            wave = Path(cut['recording']['sources'][0]['source'])
            rttm = source / (uid+'.rttm')
            assert uid not in meetings and wave.name == uid+'.Mix-Headset.wav'
            assert digest(wave) == recordings[uid]['input_sha256'] and digest(rttm) == recordings[uid]['output_sha256']
            rows = [s.split() for s in rttm.read_text().splitlines()]
            assert all(r[0]=='SPEAKER' and r[1]==uid for r in rows)
            observed = [(s['speaker'],s['start'],s['duration'],s['channel']) for s in cut['supervisions']]
            assert observed == [(r[7],float(r[3]),float(r[4]),int(r[2])) for r in rows]
            meetings[uid] = dict(wave_sha256=digest(wave), rttm_sha256=digest(rttm), turns=len(rows))
        assert len(cuts)==len(records)==len(recordings)==len(meetings)==16
        runs[role] = dict(command=command, recordings_sha256=receipt['inputs_sha256'], manifest_sha256=receipt['output_sha256'],
                          decoder_cutsets_sha256=digest(asr/'cutsets.json'), meetings=meetings, batches=speaker_pairs(cuts))
    assert payloads[0] == payloads[1] and runs['A']['meetings'] == runs['B']['meetings']
    assert len(runs['A']['batches'])==37 and runs['A']['batches']==runs['B']['batches']
    turns = sum(m['turns'] for m in runs['A']['meetings'].values())
    result = dict(scope='Independent raw diarization and direct decoder inputs. ASR and scoring are separate stages.',
                  converter_commit=revision, converter_sha256=digest(official/converter), reference_sha256=ref_hash,
                  decompressed_manifest_sha256=hashlib.sha256(payloads[0]).hexdigest(), turns=turns, runs=runs)
    (base / 'evidence/inputs/dicow-ihm-direct-diarization-pair.json').write_text(json.dumps(result,indent=2)+'\n')
    print('AMI IHM-mix', len(runs['A']['meetings']), 'meetings,', turns, 'segments,', len(runs['A']['batches']), 'paired batches')


if __name__ == '__main__':
    main()
