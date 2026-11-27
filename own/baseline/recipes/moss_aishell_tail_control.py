"""Decode two lossless windows to test lexical support beyond the final AISHELL annotation."""
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import soundfile as sf

from moss import ReleaseDecoder


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lexical(segments):
    return ''.join(c for seg in segments for c in seg['text'] if c.isalnum()).casefold()


def main():
    base=Path(__file__).resolve().parents[1]
    root=(base/'.artifacts').resolve()
    ev=base/'evidence/inputs'
    uid='S_R004S02C01'
    name='val_000003'
    wave=root/'data/aishell4/test/wav'/(uid+'.flac')
    textgrid=root/'data/aishell4/test/TextGrid'/(uid+'.TextGrid')
    item,=[r for r in read(ev/'moss-aishell-reference.json')['items'] if r['uid']==uid]
    assert item['exact'] and item['original_turns']==item['exact_turns']==364
    assert sha(textgrid)==item['TextGrid_sha256']
    metadata=root/'data/moss-aishell/validation/metadata.jsonl'
    assert sha(metadata)==read(ev/'moss-aishell-reference.json')['release_metadata_sha256']
    label,=[r for r in map(json.loads,metadata.read_text().splitlines()) if r['file_name']=='audio/'+name+'.flac']
    ref_end=max(map(float,re.findall(r'\[([\d.]+)\]',label['transcription'])))
    predictions=[root/'outputs'/folder/(name+'.json') for folder in ['moss-aishell-original','moss-aishell-original-independent']]
    full=[read(p) for p in predictions]
    raw_sha=sha(wave)
    assert all(d['input_sha256']==raw_sha and d['generation']['max_new_tokens']==65536 for d in full)
    assert full[0]['segments']==full[1]['segments'] and full[0]['raw_text']==full[1]['raw_text']
    assert full[0]['runtime']['python']!=full[1]['runtime']['python']
    info=sf.info(wave)
    assert info.channels==8 and info.subtype=='PCM_16' and info.samplerate==16000
    late=[s for s in full[0]['segments'] if s['start']>=ref_end]
    assert late and min(s['start'] for s in late)>ref_end+30
    scorer=root/'src/sglang-eval'
    source='benchmarks/metrics/transcribe_diarize_metrics.py'
    assert sha(scorer/source)==read(base/'locks/moss-scorer.json')['files'][source]
    sys.path.insert(0,str(scorer))
    from benchmarks.metrics.transcribe_diarize_metrics import _char_stats,clean_no_speaker,cp_cer_stats
    from moss_text_scoring import appendix_text
    from moss_transcribe_diarize import parse_transcript
    text=full[0]['raw_text']
    cut,=[m.start() for m in re.finditer(r'\[([\d.]+)\](?=\[S\d+\])',text) if float(m[1])==late[0]['start']]
    assert [s.text for s in parse_transcript(text[cut:])]==[s['text'] for s in late]
    errors={}
    for key,prediction in [('full',text),('before_late_turns',text[:cut])]:
        ref,hyp=map(appendix_text,(label['transcription'],prediction))
        cer=_char_stats(clean_no_speaker(ref),clean_no_speaker(hyp))
        cp=cp_cer_stats(ref,hyp)
        assert cp.valid and cer.ref_chars==cp.ref_chars
        errors[key]=dict(characters=cer.ref_chars,cer_errors=cer.errors,cp_errors=cp.errors)
    windows={'annotated_end':(ref_end-8,ref_end+1),
             'later_speech':(min(s['start'] for s in late)-2,max(s['end'] for s in late)+2)}
    directory=root/'outputs/moss-aishell-tail-control'
    directory.mkdir(exist_ok=True)
    decoder=None
    rows={}
    for case,(start,end) in windows.items():
        begin,stop=[round(t*info.samplerate) for t in (start,end)]
        assert 0<=begin<stop<=info.frames
        pcm,_=sf.read(wave,start=begin,stop=stop,dtype='int16',always_2d=True)
        clip=directory/(case+'.flac')
        if not clip.exists():
            sf.write(clip,pcm,info.samplerate,subtype='PCM_16')
        saved,rate=sf.read(clip,dtype='int16',always_2d=True)
        assert np.array_equal(pcm,saved) and rate==info.samplerate
        expected=pcm.astype('float32').mean(axis=1)/32768
        identity=dict(frames=len(expected),f32le_sha256=hashlib.sha256(expected.astype('<f4').tobytes()).hexdigest())
        dest=directory/(case+'.json')
        if not dest.is_file():
            if decoder is None:
                decoder=ReleaseDecoder(device='cpu')
            result=decoder.transcribe(clip,65536,'timestamps',expected_waveform=identity)
            temp=dest.with_suffix('.pending')
            temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            temp.replace(dest)
        result=read(dest)
        assert result['input_sha256']==sha(clip) and result['observed_waveform']==identity
        assert result['runtime']['checkpoint']==full[0]['runtime']['checkpoint']
        assert result['runtime']['device']=='cpu' and result['generation']['max_new_tokens']==65536
        assert result['generation']['prompt_sha256']==full[0]['generation']['prompt_sha256']
        whole_text=lexical([s for s in full[0]['segments'] if s['start']>=start and s['end']<=end])
        isolated_text=lexical(result['segments'])
        match=SequenceMatcher(None,whole_text,isolated_text,autojunk=False).find_longest_match()
        state=result['generation']['observed']
        rows[case]=dict(begin_frame=begin,end_frame=stop,source_channels=info.channels,clip_sha256=sha(clip),
                        output_sha256=sha(dest),full_text_in_window=whole_text,isolated_text=isolated_text,
                        longest_shared_substring=whole_text[match.a:match.a+match.size],eos=state['last_token_id'] in state['eos_token_ids'],
                        generated_tokens=state['generated_tokens'])
    out=dict(recording=uid,source_sha256=raw_sha,reference_sha256=sha(textgrid),source_seconds=info.duration,
             last_reference_end=ref_end,latest_prediction_end=max(s['end'] for s in full[0]['segments']),
             full_outputs_sha256=[sha(p) for p in predictions],checkpoint=full[0]['runtime']['checkpoint'],
             windows=rows,tail_attribution=errors,
             scope='The released full-recording score is retained. The suffix removal measures its error contribution only. The isolated decode uses the same model.')
    (ev/'moss-aishell-tail-control.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
