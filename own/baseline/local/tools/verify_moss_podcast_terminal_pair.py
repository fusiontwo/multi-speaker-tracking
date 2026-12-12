"""Verify terminal model logits and reference coverage in independently decoded full episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import re

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(index):
    uid = f'audio/val_{index:06d}.wav'
    stem = Path(uid).stem
    bounds = read(inputs / 'moss-podcast-error-bounds-full.json')['recordings'][uid]
    frontend = read(inputs / 'moss-podcast-frontends.json')['rows'][uid]
    adapter = read(inputs / 'moss-podcast-native-request-full.json')['rows'][uid]
    metadata = root / 'data/moss-google/validation/metadata.jsonl'
    dataset = read(base / 'locks/moss-google.json')
    official = {r['rfilename']:r for r in dataset['files']}
    audio = metadata.parent / uid
    assert sha(audio) == official['validation/'+uid]['lfs']['sha256'] == bounds['audio_sha256']
    assert sha(metadata) == read(inputs/'moss-podcast-error-bounds-full.json')['metadata_sha256']
    ref, = [item['transcription'] for item in map(json.loads,metadata.read_text().splitlines()) if item['file_name']==uid]
    assert hashlib.sha256(ref.encode()).hexdigest()==bounds['reference_sha256']
    bfile = root/'outputs/moss-google-independent'/(stem+'.json')
    afile = root/'outputs/moss-google'/(stem+'.json')
    a,b = read(afile),read(bfile)
    assert sha(afile)==bounds['primary_sha256']
    assert sha(bfile)==bfile.with_suffix('.prediction.sha256').read_text().strip()
    assert a['file_name']==b['file_name']==uid and a['input_sha256']==b['input_sha256']==sha(audio)
    model = read(base/'locks/hub.json')['moss']['revision']
    assert a['runtime']['checkpoint']==b['runtime']['checkpoint']==model
    assert a['runtime']['python']==str(root/'env/moss/bin/python') and b['runtime']['python']==str(root/'env/moss-independent/bin/python')
    gen = b['generation']
    same = a['raw_text']==b['raw_text'] and a['segments']==b['segments']
    for key in ('prompt_sha256','max_new_tokens','do_sample'):
        assert a['generation'][key]==gen[key]
    obs = gen['observed']
    assert not gen['do_sample'] and gen['max_new_tokens']==obs['max_new_tokens']==65536
    assert obs['prompt_ids_i64le_sha256']==frontend['full_input_ids_sha256']==adapter['logical_ids_sha256'][0]
    assert obs['audio_placeholder_tokens']==sum(obs['audio_feature_lengths'])==frontend['audio_tokens']
    assert obs['audio_feature_lengths']==adapter['native_chunk_lengths']
    terminal = obs['terminal_forward']
    assert terminal['calls']==obs['generated_tokens']==gen['generated_tokens']
    assert terminal['emitted_token_id']==obs['last_token_id']==obs['final_token_ids'][-1]
    assert terminal['top_logits']==sorted(terminal['top_logits'],reverse=True) and len(terminal['top_ids'])==5
    eos = read(root/'models/moss/generation_config.json')['eos_token_id']
    assert obs['eos_token_ids']==[eos]
    context = read(root/'models/moss/config.json')['text_config']['max_position_embeddings']
    assert context==obs['max_position_embeddings']
    anchored = bounds.get('terminal_reference_control')
    ends = [float(x) for x in re.findall(r'\[([0-9.]+)\]',ref)][1::2]
    groups = read(inputs/'moss-podcast-stop-control.json')['terminal_matches'][uid]
    if anchored:
        assert ends[anchored['turn']]==anchored['reference_end_s']
        assert abs(max(ends)-ends[anchored['turn']]-anchored['omitted_reference_seconds'])<1e-6
        assert groups['terminal_3']['matches']==1 and groups['terminal_3']['words']==anchored['anchor_words']
    return dict(file=uid, input_sha256=sha(audio), reference_sha256=bounds['reference_sha256'],
                run_output_sha256=[sha(afile),sha(bfile)], generated_text_and_segments_match=same,
                model_revision=model, reference_end=max(ends), last_parsed_end_b=max(s['end'] for s in b['segments'] if s['end'] is not None),
                unique_reference_anchor_primary=anchored,
                matches_independent_reference_anchor=bool(anchored) and same, generation_observation=terminal,
                model_argmax_is_eos=terminal['argmax_id']==eos, emitted_eos=obs['last_token_id']==eos,
                remaining_generation_budget=obs['max_new_tokens']-obs['generated_tokens'],
                remaining_model_context=context-obs['prompt_tokens']-obs['generated_tokens'],
                seen_audio_tokens=obs['audio_placeholder_tokens'],prompt_tokens=obs['prompt_tokens'],generated=obs['generated_tokens'],
                ends_in_complete_timestamp=bool(re.search(r'\[\d+(?:\.\d+)?\]\s*$',b['raw_text'])),
                generated_ids_sha256_b=obs['generated_ids_i64le_sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--control-only',action='store_true')
    mode.add_argument('--observed-through',type=int,choices=range(25),metavar='0..24',
                      help='Inspect every completed episode in the inclusive prefix and identify runs that predate the logit observer.')
    args=parser.parse_args()
    if args.observed_through is None:
        rows=[verify(i) for i in ([10] if args.control_only else [10,11])]
        result=dict(rows=rows, scope='Unmodified full-audio generation. The observer reads the unprocessed model forward logits. Episode 10 is the adjacent complete control and episode 11 is the next independently decoded, previously uniquely anchored early stop. Raw-logit observations apply to environment B only.')
        suffix='complete-control' if args.control_only else 'paired-episodes'
    else:
        rows=[]
        without_logits=[]
        for index in range(args.observed_through+1):
            output=root/'outputs/moss-google-independent'/f'val_{index:06d}.json'
            prediction=read(output)
            assert prediction['file_name']==f'audio/{output.stem}.wav'
            observation=prediction['generation'].get('observed',{})
            if 'terminal_forward' in observation:
                rows.append(verify(index))
            else:
                without_logits.append(dict(file=prediction['file_name'],prediction_sha256=sha(output)))
        result=dict(rows=rows, without_terminal_logits=without_logits, through=args.observed_through,
                    scope='Consecutive completed raw-audio runs in B, in release order. Terminal logits are available only for instrumented runs. Missing reference duration uses a unique final three-word match in A and applies to B only when its complete generated text and segments agree.')
        suffix=f'prefix-{args.observed_through+1}'
    out=inputs/f'moss-podcast-terminal-{suffix}.json'
    if out.exists():
        assert result==read(out)
    else:
        tmp=out.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
    for r in rows:
        anchor=r['unique_reference_anchor_primary']
        print(r['file'],r['model_argmax_is_eos'],r['generation_observation']['emitted_probability'],
              anchor['omitted_reference_seconds'] if anchor else None)
