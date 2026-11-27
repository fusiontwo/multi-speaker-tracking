"""Compare the entire real serving response on the length-capped Movies recording with both HF runs."""
import json
import os
from pathlib import Path

from verify_moss_corpus_reducer import appendix_text, clean_no_speaker, cp_cer_stats, _char_stats, sha

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()


def read(path):
    return json.loads(path.read_bytes())


def errors(reference, hypothesis):
    ref, hyp = map(appendix_text, (reference,hypothesis))
    lexical = _char_stats(clean_no_speaker(ref), clean_no_speaker(hyp))
    attributed = cp_cer_stats(ref,hyp)
    return dict(cer_errors=lexical.errors,cer_chars=lexical.ref_chars,cp_errors=attributed.errors,cp_chars=attributed.ref_chars)


def main():
    env = ROOT/'outputs/moss-native-serving-full-movie'
    command = read(env/'command.json')
    completed = read(env/'completed.json')
    response = read(env/'response.json')
    assert sha(env/'response.json')==completed['response_sha256']
    assert sha(ROOT/'outputs/moss-native-serving-prefix-compiled/completed.json')==command['prefix_receipt_sha256']
    assert command['form']['max_new_tokens']=='5120' and command['form']['temperature']=='0'
    wave = Path(command['source_audio'])
    assert sha(wave)==command['audio_sha256']
    uid = str(wave.relative_to(ROOT/'data/moss-movies/validation'))
    primary = ROOT/'outputs/moss-movies-paper'/(wave.stem+'.json')
    repeat = ROOT/'outputs/moss-movies-independent'/primary.name
    a,b = read(primary),read(repeat)
    assert not primary.samefile(repeat) and sha(primary)==command['full_raw_control_sha256']
    assert a['input_sha256']==b['input_sha256']==command['audio_sha256']
    assert a['raw_text']==b['raw_text'] and a['generation']['generated_tokens']==b['generation']['generated_tokens']==5120
    hf, native = a['raw_text'],response['text']
    common = os.path.commonprefix((hf,native))
    assert len(common)==completed['common_prefix_characters'] and (hf==native)==completed['identical_text']
    controls = read(BASE/'evidence/inputs/moss-movies-error-counts.json')['references']
    result = {}
    for key,dataset in [('timed','moss-movies'), ('untimed','moss-movies-original')]:
        metadata = ROOT/'data'/dataset/'validation/metadata.jsonl'
        ref, = [row['transcription'] for line in metadata.read_bytes().splitlines()
                if (row:=json.loads(line))['file_name']==uid]
        previous, observed = errors(ref,hf), errors(ref,native)
        capped, = controls[key]['capped']
        assert uid==capped['sample'] and all(previous[k]==capped[k] for k in previous)
        result[key] = dict(metadata_sha256=sha(metadata),transformers=previous,sglang=observed,
                           error_count_difference={k:observed[k]-previous[k] for k in ('cer_errors','cp_errors')})
    report = dict(sample=uid, audio_sha256=sha(wave), command_sha256=sha(env/'command.json'), source_revision=command['source_revision'],
                  checkpoint_revision=command['checkpoint_revision'], checkpoint_sha256=command['checkpoint_sha256'],
                  transformers_full_files_sha256=[sha(primary),sha(repeat)], serving=completed,
                  identical_text=hf==native, first_unmatched_character=len(common) if hf!=native else None,
                  hf_characters=len(hf),native_characters=len(native),references=result,
                  scope='One previously identified capped recording. The HTTP response exposes duration and decoded text; no server token stream or termination category.')
    (BASE/'evidence/inputs/moss-native-full-movie-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(uid,len(hf),len(native),len(common),result,flush=True)


if __name__=='__main__':
    main()
