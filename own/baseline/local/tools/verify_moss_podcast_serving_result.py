"""Compare the complete Podcast 11 HTTP decode with both original-audio Transformers executions."""
import hashlib
import json
import os
import re
import struct

from verify_moss_label_revisions import base, errors, inputs, read, root, sha
from moss_podcast_stop_control import reference_turns, terminal_anchor


def main():
    uid = 'audio/val_000011.wav'
    corpus = root/'data/moss-google/validation'
    work = root/'outputs/moss-native-serving-podcast11-movie-memory'
    first = root/'outputs/moss-native-serving-podcast11'
    cmd = read(work/'command.json')
    previous = read(first/'command.json')
    receipt = read(work/'completed.json')
    reply = read(work/'response.json')
    trace, = (work/'observations').glob('*-generation.json')
    admission, = (work/'observations').glob('*-admission.json')
    generated, admitted = read(trace), read(admission)
    hf, = [row for row in read(inputs/'moss-podcast-terminal-paired-episodes.json')['rows'] if row['file']==uid]
    before = read(root/'outputs/moss-google-independent/val_000011.json')
    decoder = read(root/'models/moss/generation_config.json')
    locked, = [r for r in read(base/'locks/moss-google.json')['files'] if r['rfilename']=='validation/'+uid]
    assert sha(corpus/uid)==hf['input_sha256']==locked['lfs']['sha256']==cmd['audio_sha256']==previous['audio_sha256']
    assert cmd['checkpoint_sha256']==previous['checkpoint_sha256'] and cmd['checkpoint_revision']==hf['model_revision']
    assert cmd['form']==previous['form'] and cmd['previous_oom_log_sha256']==sha(first/'server.log')
    assert receipt['response_sha256']==sha(work/'response.json')
    assert generated['request_id']==admitted['request_id'] and admitted['error'] is None
    assert admitted['input_tokens']==hf['prompt_tokens']==generated['prompt_tokens']
    assert admitted['requested']==int(cmd['form']['max_new_tokens'])
    ids = generated['token_ids']
    assert len(ids)==generated['completion_tokens']
    assert hashlib.sha256(struct.pack(f'<{len(ids)}q',*ids)).hexdigest()==generated['token_ids_i64le_sha256']
    assert hashlib.sha256(reply['text'].encode()).hexdigest()==generated['text_sha256']
    assert len(os.path.commonprefix([before['raw_text'],reply['text']]))==receipt['common_prefix_characters']
    meta = corpus/'metadata.jsonl'
    bounds = read(inputs/'moss-podcast-error-bounds-full.json')
    assert sha(meta)==bounds['metadata_sha256']
    label, = [row['transcription'] for row in map(json.loads,meta.read_bytes().splitlines()) if row['file_name']==uid]
    assert hashlib.sha256(label.encode()).hexdigest()==hf['reference_sha256']
    turns = reference_turns(label)
    timings = {}
    for backend, segments, text in [('transformers',before['segments'],before['raw_text']),
                                    ('sglang',reply['segments'],reply['text'])]:
        anchor = terminal_anchor(segments,turns,3)
        # HTTP segments omit a final turn if its closing timestamp is incomplete.
        # Apply the same rule to both complete raw transcripts. Keep the earlier
        # segment-only anchor even if its words have no reference match.
        spoken = re.sub(r'\[[^\]]*$', '', text)
        spoken = re.sub(r'\[[^\]]*\]', ' ', spoken)
        raw_anchors = {str(size): terminal_anchor([{'text':spoken}],turns,size) for size in (3,6)}
        score = errors(label,text)
        assert score['cp_valid']
        timings[backend] = dict(segments=len(segments),last_parsed_end=segments[-1]['end'],terminal_anchor=anchor,
            final_spoken_word_anchors=raw_anchors,
            final_spoken_reference_tail_seconds=(hf['reference_end']-raw_anchors['3']['unique_reference_end']
                                                 if raw_anchors['3']['matches']==1 else None),
            reference_tail_seconds=(hf['reference_end']-anchor['unique_reference_end'] if anchor['matches']==1 else None),
            errors=score,cer_percent=100*score['cer_errors']/score['cer_chars'],cpcer_percent=100*score['cp_errors']/score['cp_chars'])
    old = bounds['recordings'][uid]
    assert all(timings['transformers']['errors'][k]==old[k] for k in ('cer_errors','cp_errors'))
    result = dict(file=uid,raw_sha256=sha(corpus/uid),checkpoint=hf['model_revision'],
        hf_record_sha256=hf['run_output_sha256'],failed_server_command_sha256=sha(first/'command.json'),
        server_command_sha256=sha(work/'command.json'),response_sha256=sha(work/'response.json'),
        observer_generation_sha256=sha(trace),observer_admission_sha256=sha(admission),
        admission=admitted,reported_finish_reason=generated['finish_reason'],completion_tokens=len(ids),
        last_id=ids[-1],eos_id=decoder['eos_token_id'],remaining_admitted_budget=admitted['applied']-len(ids),
        hf_generated_tokens=hf['generated'],hf_ended_at_eos=hf['emitted_eos'],request_seconds=receipt['request_seconds'],
        actual_text_prefix_chars=receipt['common_prefix_characters'],reference_end=hf['reference_end'],comparison=timings,
        scope='One full original recording on the SGLang collaborator CI source and two Transformers executions. Anchors are reported for both the last parsed segment and the last spoken words in the whole raw text, including an unterminated turn. The SGLang trace records the emitted ID. These scores are file-level diagnostics.')
    target = inputs/'moss-podcast11-native-serving-coverage.json'
    if target.exists():
        assert read(target)==result
    else:
        pending = target.with_suffix('.pending')
        pending.write_text(json.dumps(result,indent=2)+'\n')
        pending.replace(target)
    print(result['reported_finish_reason'],len(ids),result['remaining_admitted_budget'],timings,flush=True)


if __name__=='__main__':
    main()
