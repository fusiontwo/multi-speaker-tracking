"""Verify ordered original-eight-channel MOSS decodes and scores across two installations."""
import argparse
import hashlib
import json
from pathlib import Path
from verify_moss_ali_chain import base,inputs,read,root,sha


def verify(count):
    reader=read(inputs/'moss-aishell-eight-channel-reader.json')
    labels=read(inputs/'moss-aishell-reference.json')
    refs={row['published']:row for row in labels['items']}
    raw={row['published_mono']:row for row in reader['rows']}
    corpus=root/'data/moss-aishell/validation'
    metadata=corpus/'metadata.jsonl'
    ordered=[json.loads(line)['file_name'] for line in metadata.read_text().splitlines()]
    assert len(raw)==len(ordered)==labels['full_matches']==20 and 0<count<len(ordered)
    prompt=read(base/'locks/moss-paper-prompts.json')['prompts']['timestamps']
    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
    checkpoint=read(base/'locks/hub.json')['moss']['revision']
    runs={}
    paired={}
    for role,folder,environment in [('first','moss-aishell-original','moss'),
                                    ('independent','moss-aishell-original-independent','moss-independent')]:
        out=root/'outputs'/folder
        scorepath=out/f'score-first-{count}.json'
        score=read(scorepath)
        assert score['coverage']==dict(scope='ordered prefix',completed=count,full=20)
        assert score['metadata_sha256']==sha(metadata)==labels['release_metadata_sha256']
        assert [row['sample'] for row in score['inputs']]==ordered[:count]
        for row in score['inputs']:
            filename=Path(row['sample']).name
            source=raw[filename]
            label=refs[filename]
            assert source['recording']==label['uid'] and label['exact']
            original=root/'data/aishell4/test/wav'/(label['uid']+'.flac')
            assert sha(original)==row['audio_sha256']==source['raw_sha256']
            path=out/row['prediction']
            decoded=read(path)
            assert sha(path)==row['prediction_sha256']
            assert decoded['input_sha256']==row['audio_sha256'] and decoded['runtime']==row['runtime']
            assert decoded['observed_waveform']==row['observed_waveform']==dict(frames=source['frames'],f32le_sha256=source['direct_flac_reader_f32le_sha256'])
            assert row['runtime']['checkpoint']==checkpoint and row['runtime']['python']==str(root/'env'/environment/'bin/python')
            g=decoded['generation']
            assert g==row['generation'] and g['prompt_sha256']==prompt_sha and g['do_sample'] is False
            state=g['observed']
            common=dict(recording=label['uid'],source_audio_sha256=row['audio_sha256'],textgrid_sha256=label['TextGrid_sha256'],
                        reference_turns=label['original_turns'],mean_waveform=row['observed_waveform'],
                        prompt_token_sha256=state['prompt_ids_i64le_sha256'],generated_tokens_sha256=state['generated_ids_i64le_sha256'],
                        generated_tokens=state['generated_tokens'],ended_at_eos=state['last_token_id'] in state['eos_token_ids'],
                        transcript_sha256=hashlib.sha256(decoded['raw_text'].encode()).hexdigest())
            if role=='first':
                paired[filename]=dict(common=common)
            else:
                assert paired[filename]['common']==common
            paired[filename][role]=row['prediction_sha256']
        runs[role]=dict(score_sha256=sha(scorepath),native=score['metrics_percent'],appendix=score['appendix'])
    for key in ('native','appendix'):
        assert runs['first'][key]==runs['independent'][key]
    result=dict(count=count,total=20,checkpoint_revision=checkpoint,metadata_sha256=sha(metadata),
                native_reader_sha256=reader['official_reader_sha256'],ordered=ordered[:count],runs=runs,paired=paired,
                generated_tokens_per_environment=sum(v['common']['generated_tokens'] for v in paired.values()),
                scope='Independent original eight-channel inference on the ordered prefix.')
    (inputs/f'moss-aishell-original-first-{count}-pair.json').write_text(json.dumps(result,indent=2)+'\n')
    print(count,result['generated_tokens_per_environment'],runs['first']['native']['cer_no_spk'],runs['first']['native']['cp_cer'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',type=int,required=True)
    verify(parser.parse_args().prefix)
