"""Trace archived AliMeeting microphones and transcripts to MOSS reader inputs and observed decodes."""
import argparse
import hashlib
import json
from pathlib import Path


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
inputs = base / 'evidence/inputs'
data = root / 'data/alimeeting'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(prefix):
    archive = read(data / 'manifest.json')
    annotations = read(data / 'annotations.json')
    means_path = inputs / 'moss-alimeeting-channel-mean.json'
    reader_path = inputs / 'moss-alimeeting-reader.json'
    means, reader = read(means_path), read(reader_path)
    assert archive['archive_sha256'] == means['archive_sha256'] == annotations['archive_sha256']
    assert means['channels_per_frame'] == 8 and means['different_samples'] == reader['changed_samples'] == 0
    assert reader['source_commit'] == read(base / 'locks/sources.json')['moss']['commit']
    metadata = data / 'moss-far-mean.jsonl'
    assert sha(metadata) == means['metadata_sha256'] == reader['reference_metadata_sha256']
    rows = {v['file_name']: v for v in map(json.loads, metadata.read_text().splitlines())}
    waves = {Path(v['file']).name: v for v in archive['files'] if v['channels'] == 8}
    labels = {Path(v['file']).stem: v for v in annotations['files'] if '/far/' in v['file']}
    assert len(rows) == len(labels) == 20 and rows.keys() == waves.keys() == means['files'].keys() == reader['recordings'].keys()
    checkpoint = read(base / 'locks/hub.json')['moss']['revision']
    prompt = read(base / 'locks/moss-paper-prompts.json')['prompts']['timestamps']
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    observations = {}
    for name, row in rows.items():
        wave, mean, decoded = waves[name], means['files'][name], reader['recordings'][name]
        label = labels[Path(name).stem.rsplit('_', 1)[0]]
        assert mean['member'] == wave['member'] and mean['original_wav_sha256'] == wave['original_wav_sha256']
        assert sha(data / label['file']) == label['sha256'] == row['textgrid_sha256']
        assert row['frames'] == wave['frames'] == mean['frames'] == decoded['frames']
        assert row['sha256'] == mean['mean_flac_sha256'] == decoded['flac_sha256']
        assert decoded['changed_samples'] == 0 and mean['exact_mean_i32le_sha256'] == decoded['mean_i32le_sha256']
        record = dict(source=wave['member'], original_wav_sha256=wave['original_wav_sha256'], frames=row['frames'],
                      released_textgrid=label['member'], textgrid_sha256=label['sha256'],
                      reference_segments=row['segments'], mean_flac_sha256=row['sha256'],
                      reader_float32le_sha256=decoded['reader_float32le_sha256'])
        for role, folder in [('first', 'moss-ali-mean'), ('independent', 'moss-alimeeting-independent')]:
            prediction = root / 'outputs' / folder / (Path(name).stem + '.json')
            if not prediction.exists():
                continue
            value = read(prediction)
            assert value['runtime']['checkpoint'] == checkpoint and value['file_name'] == name
            assert value['input_sha256'] == row['sha256']
            env_name = 'moss' if role == 'first' else 'moss-independent'
            assert value['runtime']['python'] == str(root / 'env' / env_name / 'bin/python')
            generation = value['generation']
            assert generation['prompt_sha256'] == prompt_sha and generation['do_sample'] is False
            assert generation['max_new_tokens'] == 65536
            observed = generation['observed']
            record[role] = dict(prediction_sha256=sha(prediction), python=value['runtime']['python'],
                                prompt_ids_sha256=observed['prompt_ids_i64le_sha256'],
                                generated_ids_sha256=observed['generated_ids_i64le_sha256'],
                                raw_text_sha256=hashlib.sha256(value['raw_text'].encode()).hexdigest(),
                                generated_tokens=observed['generated_tokens'], segments=len(value['segments']),
                                ended_at_eos=observed['last_token_id'] in observed['eos_token_ids'])
            pilot = prediction.parent / 'score-pilot.json'
            if pilot.exists():
                score = read(pilot)
                sample, = score['inputs']
                if sample['sample'] == name:
                    assert sample['prediction_sha256'] == sha(prediction) and sample['audio_sha256'] == row['sha256']
                    record[role]['single_recording_score'] = dict(sha256=sha(pilot), **score['appendix'])
        if 'first' in record and 'independent' in record:
            record['paired'] = {k:record['first'][k] == record['independent'][k]
                                for k in ('prompt_ids_sha256','generated_ids_sha256','raw_text_sha256')}
        observations[name] = record
    frames = sum(r['frames'] for r in observations.values())
    assert frames == means['frames'] == reader['frames']
    result = dict(archive_sha256=means['archive_sha256'], metadata_sha256=sha(metadata),
                  channel_proof_sha256=sha(means_path), reader_proof_sha256=sha(reader_path),
                  checkpoint_revision=checkpoint, prompt_sha256=prompt_sha, frames=frames,
                  original_channel_values=frames * 8, different_reader_samples=0, recordings=observations)
    if prefix:
        assert 0 < prefix < len(rows)
        names=list(rows)[:prefix]
        scores={}
        for role, folder in [('first','moss-ali-mean'),('independent','moss-alimeeting-independent')]:
            path=root/'outputs'/folder/f'score-first-{prefix}.json'
            score=read(path)
            assert score['coverage']==dict(scope='ordered prefix',completed=prefix,full=len(rows))
            assert score['metadata_sha256']==sha(metadata) and [r['sample'] for r in score['inputs']]==names
            for row in score['inputs']:
                record=observations[row['sample']][role]
                assert record['prediction_sha256']==row['prediction_sha256']
                assert record['python']==row['runtime']['python']
            scores[role]=dict(score_sha256=sha(path),appendix=score['appendix'],native=score['metrics_percent'])
        for scoring in ('appendix','native'):
            assert scores['first'][scoring]==scores['independent'][scoring]
        assert all(all(observations[n]['paired'].values()) for n in names)
        result['ordered_prefix']=dict(count=prefix,recordings=names,scores=scores,
            generated_tokens_per_environment=sum(observations[n]['first']['generated_tokens'] for n in names),
            paired_eos=sum(observations[n]['first']['ended_at_eos'] and observations[n]['independent']['ended_at_eos'] for n in names))
    dest = inputs / 'moss-alimeeting-source-to-input.json'
    if prefix:
        dest=inputs/f'moss-alimeeting-first-{prefix}-pair.json'
    pending = dest.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(dest)
    print(len(rows), frames, sum('first' in r for r in observations.values()), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix',type=int)
    main(parser.parse_args().prefix)
