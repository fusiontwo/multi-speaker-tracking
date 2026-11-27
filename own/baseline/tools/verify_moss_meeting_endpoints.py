"""Measure terminal timestamps and observed stop tokens on every available full-length meeting decode."""
import json
from pathlib import Path
import re

from verify_moss_ali_chain import base, inputs, read, root, sha


def main():
    ali=read(inputs/'moss-alimeeting-source-to-input.json')
    ais=read(inputs/'moss-aishell-eight-channel-reader.json')
    ais_audio={r['published_mono']:r for r in ais['rows']}
    runs=[('AliMeeting',root/'data/alimeeting/moss-far-mean.jsonl',['moss-ali-mean','moss-alimeeting-independent']),
          ('AISHELL-4',root/'data/moss-aishell/validation/metadata.jsonl',['moss-aishell-original','moss-aishell-original-independent'])]
    report={}
    for corpus,metadata,folders in runs:
        target=ali['metadata_sha256'] if corpus=='AliMeeting' else read(inputs/'moss-aishell-reference.json')['release_metadata_sha256']
        assert sha(metadata)==target
        details={}
        for row in map(json.loads,metadata.read_text().splitlines()):
            name=row['file_name']
            stem=Path(name).stem
            ref_end=max(map(float,re.findall(r'\[([\d.]+)\]',row['transcription'])))
            sample=(ali['recordings'][name] if corpus=='AliMeeting' else ais_audio[Path(name).name])
            source=sample['mean_flac_sha256'] if corpus=='AliMeeting' else sample['raw_sha256']
            roles={}
            for role,folder,env in zip(('a','b'),folders,('moss','moss-independent'),strict=True):
                path=root/'outputs'/folder/(stem+'.json')
                if not path.exists():
                    continue
                result=read(path)
                assert result['file_name']==name and result['input_sha256']==source
                assert Path(result['runtime']['python'])==root/'env'/env/'bin/python'
                assert result['runtime']['checkpoint']==ali['checkpoint_revision']
                g=result['generation']
                assert g['prompt_sha256']==ali['prompt_sha256'] and not g['do_sample']
                t=g['observed']
                assert g['generated_tokens']==t['generated_tokens'] and t['max_new_tokens']==65536
                segments=result['segments']
                end=max(s['end'] for s in segments if s['end'] is not None)
                # Preserve even one fully post-reference segment as a distinct observation.
                tail=[s for s in segments if s.get('start') is not None and s['start']>=ref_end]
                roles[role]=dict(prediction_sha256=sha(path),end=end,signed_end_difference=round(end-ref_end,3),
                                 completed_eos=t['last_token_id'] in t['eos_token_ids'],tokens=t['generated_tokens'],
                                 generated_token_sha256=t['generated_ids_i64le_sha256'],fully_post_reference_turns=len(tail))
            if roles:
                details[name]=dict(reference_end=ref_end, waveform_seconds=sample['frames']/16000.,
                                   input_sha256=source,roles=roles)
        report[corpus]=dict(metadata_sha256=target,expected=20,recordings=details)
    target=inputs/'moss-long-meeting-endpoints.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    for corpus,values in report.items():
        for role in ('a','b'):
            rows=[item['roles'][role] for item in values['recordings'].values() if role in item['roles']]
            print(corpus,role,len(rows),sum(r['completed_eos'] for r in rows),
                  min(r['signed_end_difference'] for r in rows),max(r['signed_end_difference'] for r in rows))


if __name__=='__main__':
    main()
