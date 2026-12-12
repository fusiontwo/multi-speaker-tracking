"""Compare the AISHELL-4 paper's eight-channel mean to the waveform actually read by MOSS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from moss_transcribe_diarize import inference_utils
import numpy as np
import soundfile as sf

from verify_moss_ali_chain import base, root, inputs, read, sha


def main(pilot):
    origin = read(inputs/'community-aishell-channel.json')['rows']
    refs = read(inputs/'moss-aishell-reference.json')
    assert refs['full_matches']==20 and len(origin)==20
    sources = root/'data/aishell4/test/wav'
    mono = root/'data/moss-aishell/validation/audio'
    distribution = read(base/'locks/moss-aishell.json')
    by_name = {Path(r['rfilename']).name:r for r in distribution['files'] if r['rfilename'].endswith('.flac')}
    assert len(by_name)==20
    release = read(base/'locks/sources.json')['moss']['commit']
    module = Path(inference_utils.__file__)
    assert module.read_bytes()==subprocess.check_output(['git','-C',root/'src/moss','show',release+':moss_transcribe_diarize/inference_utils.py'])
    folder = root/'outputs/moss-aishell-2'
    manifest = folder/'preprocessing.sha256'
    known = {Path(name).stem:digest for digest,name in (l.split(maxsplit=1) for l in manifest.read_text().splitlines())}
    scope = sorted(refs['items'],key=lambda r:r['uid'])
    if pilot:
        scope=scope[:1]
    records = []
    for item in scope:
        uid=item['uid']
        raw=sources/(uid+'.flac')
        single=mono/item['published']
        assert sha(raw)==origin[uid]['original_sha256'] and sha(single)==by_name[single.name]['lfs']['sha256']
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='moss-aishell-reader-') as tmp:
            wav=Path(tmp)/(uid+'.wav')
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',raw,'-af',
                            'pan=mono|c0< c0+c1+c2+c3+c4+c5+c6+c7','-c:a','pcm_f32le',wav],check=True)
            wav_sha=sha(wav)
            if uid in known:
                assert wav_sha==known[uid]
            audio=inference_utils.load_audio_item(str(wav),16000)
            assert audio.dtype==np.float32 and audio.ndim==1 and np.isfinite(audio).all()
            direct=inference_utils.load_audio_item(str(raw),16000)
            assert direct.dtype==np.float32 and direct.shape==audio.shape
            changed=first_diff=0
            maximum=energy=0.0
            expected_hash=hashlib.sha256()
            with sf.SoundFile(raw) as channels,sf.SoundFile(single) as released,sf.SoundFile(wav) as rendered:
                assert channels.channels==8 and released.channels==1 and channels.samplerate==released.samplerate==16000
                assert channels.subtype=='PCM_16' and rendered.subtype=='FLOAT'
                assert channels.frames==released.frames==len(audio)
                offset=0
                for block in channels.blocks(blocksize=1<<17,dtype='int32'):
                    # libsndfile left-aligns signed PCM in int32. Sum in int64 before scaling once.
                    expected=(block.sum(axis=1,dtype=np.int64)*(2.0**-34)).astype('<f4')
                    reference_ch= released.read(len(block),dtype='int32')
                    assert np.array_equal(block[:,0],reference_ch)
                    observed=audio[offset:offset+len(block)]
                    assert np.array_equal(rendered.read(len(block),dtype='float32'),observed)
                    assert np.array_equal(np.floor(expected.astype(np.float64)*32768+.5)/32768,observed)
                    assert np.array_equal(direct[offset:offset+len(block)],expected)
                    delta=observed.astype(np.float64)-expected
                    maximum=max(maximum,float(np.abs(delta).max()))
                    changed+=int(np.count_nonzero(delta))
                    single_delta=reference_ch*(2.0**-31)-observed
                    first_diff+=int(np.count_nonzero(single_delta))
                    energy+=float(np.dot(single_delta,single_delta))
                    expected_hash.update(expected.tobytes())
                    offset+=len(block)
                assert offset==len(audio)
            row=dict(recording=uid,published_mono=single.name,frames=len(audio),raw_sha256=origin[uid]['original_sha256'],
                     provided_first_channel_flac_sha256=by_name[single.name]['lfs']['sha256'],mean_wav_sha256=wav_sha,
                     arithmetic_mean_f32le_sha256=expected_hash.hexdigest(),
                     direct_flac_reader_f32le_sha256=hashlib.sha256(direct.astype('<f4',copy=False).tobytes()).hexdigest(),
                     rendered_wav_equals_half_up_pcm16=True,raw_reader_equals_arithmetic_mean=True,
                     official_reader_f32le_sha256=hashlib.sha256(audio.astype('<f4',copy=False).tobytes()).hexdigest(),
                     reader_minus_mean_changed=changed,reader_minus_mean_max_abs=maximum,
                     reader_minus_provided_channel_changed=first_diff,reader_minus_provided_channel_rms=(energy/len(audio))**.5)
            assert row['direct_flac_reader_f32le_sha256']==row['arithmetic_mean_f32le_sha256']
            records.append(row)
            print(uid,changed,maximum,first_diff,flush=True)
    result=dict(official_code=release,official_reader_sha256=sha(module),python=sys.executable,
                comparison_corpus=distribution['id'],comparison_revision=distribution['sha'],paper_section='3.1, AISHELL-4',
                ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],recordings=len(records),
                frames=sum(r['frames'] for r in records),different_after_reader=sum(r['reader_minus_mean_changed'] for r in records),
                different_from_distributed_mono=sum(r['reader_minus_provided_channel_changed'] for r in records),
                rows=records)
    dst=inputs/('moss-aishell-eight-channel-reader'+('-pilot' if pilot else '')+'.json')
    temp=dst.with_suffix('.pending')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temp.replace(dst)
    print(result['recordings'],result['frames'],result['different_after_reader'],result['different_from_distributed_mono'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
