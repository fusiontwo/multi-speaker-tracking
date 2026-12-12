"""Compare real serving responses with both Transformers runs on the same Movies audio."""
import argparse
import json
import os
from pathlib import Path

import soundfile as sf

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


def budget_exposure():
    inputs = BASE/'evidence/inputs'
    lock = read(BASE/'locks/moss-serving-comparison.json')
    comparison = read(inputs/'moss-serving-comparison.json')
    effects_path = inputs/'moss-native-movies-ci-request-effects.json'
    effects = read(effects_path)
    revision = lock['code_revision']
    assert revision==effects['source_revision']==comparison['tested_head']
    relative = 'sglang_omni/models/moss_transcribe_diarize/request_builders.py'
    source = ROOT/('src/sglang-omni-'+revision[:12])/relative
    assert sha(source)==lock['code'][relative]
    floor = comparison['ci_unset_short_request_floor_tokens']
    assert floor==512 and comparison['ci_unset_short_request_tokens_per_second']==10
    runs = [ROOT/'outputs'/name for name in ('moss-movies-paper','moss-movies-independent')]
    scores = [read(p/'score.json') for p in runs]
    indexed = [{r['sample']:r for r in s['inputs']} for s in scores]
    assert indexed[0].keys()==indexed[1].keys() and len(indexed[0])==800
    eligible, finished = {}, []
    for uid in sorted(indexed[0]):
        wave = ROOT/'data/moss-movies/validation'/uid
        a,b = (i[uid] for i in indexed)
        assert sf.info(wave).frames>0 and sha(wave)==a['audio_sha256']==b['audio_sha256']
        paths = [p/entry['prediction'] for p,entry in zip(runs,(a,b),strict=True)]
        assert not paths[0].samefile(paths[1]) and [sha(p) for p in paths]==[a['prediction_sha256'],b['prediction_sha256']]
        outputs = [read(p) for p in paths]
        assert outputs[0]['raw_text']==outputs[1]['raw_text']
        gen = outputs[1]['generation']
        assert gen['prompt']=='movies' and gen['max_new_tokens']==5120 and not gen['do_sample']
        observed = gen['observed']
        assert observed['generated_tokens']==gen['generated_tokens']
        if observed['generated_tokens']>=floor:
            eligible[uid] = dict(generated_tokens=observed['generated_tokens'],duration_seconds=sf.info(wave).duration)
        else:
            assert observed['last_token_id'] in observed['eos_token_ids']
            finished.append(observed['generated_tokens'])
    uid,=eligible
    assert eligible[uid]['duration_seconds']*10<=floor
    ref = effects['samples'][uid]['references']['timed']
    stats = read(inputs/'moss-movies-error-counts.json')['references']['timed']['aggregate']
    projected = {}
    for metric in ('cer','cp'):
        key = metric+'_errors'
        totals = stats[key]+ref['difference']['budget'][key]
        projected[metric]=dict(errors=totals,characters=stats[metric+'_chars'],percent=100*totals/stats[metric+'_chars'])
    result = dict(setting_source_sha256=sha(source),timed_score_sha256=[sha(p/'score.json') for p in runs],
                  controls_sha256=sha(effects_path),records=len(indexed[0]),minimum_nonempty_budget=floor,
                  eos_before_floor=len(finished),longest_finished_tokens=max(finished),candidates=eligible,
                  fixed_other_outputs_counterfactual=projected,
                  scope='Observed greedy Transformers histories. Counterfactual substitutes one measured native response and holds 799 previously inferred outputs fixed. No third full-corpus inference and no evidence of the paper token budget.')
    (inputs/'moss-movies-budget-exposure.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


def ci_requests():
    folder = ROOT/'outputs/moss-native-movies-ci-controls'
    full = ROOT/'outputs/moss-native-serving-full-movie'
    inputs = BASE/'evidence/inputs'
    command = read(folder/'command.json')
    done = read(folder/'completed.json')
    assert done['complete_requests']==5 and done['requests_sha256']==sha(folder/'requests.json')
    assert command['full_native_control_sha256']==sha(full/'completed.json')
    matched = read(inputs/'moss-native-full-movie-comparison.json')
    parent = read(full/'command.json')
    for key in ('source_revision','checkpoint_revision','checkpoint_sha256','form'):
        assert command[key]==parent[key]
    expected = dict(parent['form'])
    assert expected.pop('max_new_tokens')=='5120'
    meta = {}
    for annotation,corpus in [('timed','moss-movies'),('untimed','moss-movies-original')]:
        path = ROOT/'data'/corpus/'validation/metadata.jsonl'
        assert sha(path)==matched['references'][annotation]['metadata_sha256']
        meta[annotation] = {r['file_name']:r['transcription'] for r in map(json.loads,path.read_bytes().splitlines())}
    rows = read(folder/'requests.json')
    results = {}
    for wave_name in ('val_000145.flac','val_000001.flac'):
        uid = 'audio/'+wave_name
        wave = ROOT/'data/moss-movies/validation'/uid
        hf_files = [ROOT/'outputs'/run/wave.with_suffix('.json').name for run in ('moss-movies-paper','moss-movies-independent')]
        assert not hf_files[0].samefile(hf_files[1])
        a,b = map(read,hf_files)
        assert a['input_sha256']==b['input_sha256']==sha(wave) and a['raw_text']==b['raw_text']
        variants = {'paper_explicit_5120':a['raw_text']}
        receipts = []
        if uid==matched['sample']:
            assert read(full/'response.json')['text']==a['raw_text'] and sha(full/'response.json')==matched['serving']['response_sha256']
        instructions = ('paper','ci_default') if uid==matched['sample'] else ('paper_5120','paper','ci_default')
        for instruction in instructions:
            row, = [r for r in rows if r['wave']==wave_name and r['instruction']==instruction]
            request = expected if instruction=='paper' else {k:v for k,v in expected.items() if k!='prompt'}
            if instruction=='paper_5120':
                request=parent['form']
            assert row['form']==request and row['audio_sha256']==sha(wave) and row['hf_control_sha256']==sha(hf_files[0])
            response = folder/row['response_file']
            assert sha(response)==row['response_sha256']
            text = read(response)['text']
            assert len(text)==row['serving_characters'] and len(os.path.commonprefix((text,a['raw_text'])))==row['common_hf_characters']
            if instruction=='paper_5120':
                variants['paper_explicit_5120']=text
            else:
                variants[instruction+'_default_budget']=text
            receipts.append(row)
        references = {}
        for label,labels in meta.items():
            values = {k:errors(labels[uid],text) for k,text in variants.items()}
            if uid==matched['sample']:
                assert values['paper_explicit_5120']==matched['references'][label]['sglang']
            delta = {}
            for k,left,right in [('budget','paper_explicit_5120','paper_default_budget'),
                                 ('prompt','paper_default_budget','ci_default_default_budget')]:
                delta[k]={metric:values[right][metric]-values[left][metric] for metric in ('cer_errors','cp_errors')}
            references[label]=dict(counts=values,difference=delta)
        results[uid]=dict(wave_sha256=sha(wave),hf_files_sha256=[sha(p) for p in hf_files],requests=receipts,
                          identical_native_hf_at_5120=variants['paper_explicit_5120']==a['raw_text'],
                          identical_text_after_budget_change=variants['paper_explicit_5120']==variants['paper_default_budget'],
                          identical_text_after_prompt_change=variants['paper_default_budget']==variants['ci_default_default_budget'],
                          references=references)
        print(uid,references['timed'],flush=True)
    result=dict(matched_native_sha256=sha(inputs/'moss-native-full-movie-comparison.json'),
                collaborator_ci_sha256=sha(inputs/'moss-serving-comparison.json'),completion_sha256=sha(folder/'completed.json'),
                command_sha256=sha(folder/'command.json'),checkpoint_revision=command['checkpoint_revision'],
                source_revision=command['source_revision'],samples=results,
                scope='Both recordings have an explicit 5120-budget native control and two Transformers controls. All budget and prompt contrasts are within the same native serving source and checkpoint. The corpus score is unchanged by these diagnostic requests.')
    (inputs/'moss-native-movies-ci-request-effects.json').write_text(json.dumps(result,indent=2)+'\n')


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
    parser = argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--ci-requests',action='store_true')
    group.add_argument('--budget-exposure',action='store_true')
    args=parser.parse_args()
    if args.budget_exposure:
        budget_exposure()
    elif args.ci_requests:
        ci_requests()
    else:
        main()
