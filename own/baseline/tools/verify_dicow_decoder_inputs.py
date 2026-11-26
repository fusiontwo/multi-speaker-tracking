"""Check the decoder settings and the exact oracle or estimated turns passed to completed AMI groups."""
from copy import deepcopy
import hashlib
import json

from dicow_runs import aligned_path, base, cuts, reference_path, root, verify_decoder_inputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    groups=[]
    negative_control=None
    for suffix,stem in [('ami-sdm','ami/ami-sdm_cutset_test'),('ami-ihm','ami/ami-ihm-mix_cutset_test')]:
        ref=reference_path(stem)
        roster={row['id']:row for row in cuts(ref)}
        assert len(roster)==16
        for independent in (False,True):
            prefix='dicow-independent-' if independent else 'dicow-'
            for mask in (False,True):
                name=prefix+suffix+('-diar' if mask else '-oracle')+('' if independent else '-ctc')
                folder=root/'outputs'/name
                receipts=sorted(folder.glob('group-*/attempt-*/completed.json'))
                if not receipts:
                    continue
                source=aligned_path(suffix,independent) if mask else None
                aligned={row['id']:row for row in cuts(source)} if source else None
                assert aligned is None or aligned.keys()==roster.keys()
                for receipt in receipts:
                    part=receipt.parent
                    reference=part/'reference.jsonl.gz'
                    row,=cuts(reference)
                    uid=row['id']
                    assert row==roster[uid]
                    verify_decoder_inputs(part,reference,[row],aligned)
                    config,=(part/'decode').rglob('.hydra/config.yaml')
                    groups.append(dict(run=name,recording=uid,config_sha256=digest(config),
                                       reference_sha256=digest(reference),full_reference_sha256=digest(ref),
                                       aligned_sha256=digest(part/'diarization.jsonl.gz') if mask else None,
                                       full_aligned_sha256=digest(source) if mask else None))
                    if mask and negative_control is None:
                        altered=deepcopy(aligned[uid])
                        first=altered['supervisions'][0]
                        first['start']+=0.1
                        try:
                            verify_decoder_inputs(part,reference,[row],{uid:altered})
                        except AssertionError:
                            negative_control=dict(recording=uid,same_cut_id=True,reference_turn_shift_seconds=0.1,
                                                  rejected=True)
                        else:
                            raise AssertionError('Altered diarization passed verification')
    assert negative_control and len(groups)==len({(r['run'],r['recording']) for r in groups})
    return dict(groups=groups,negative_control=negative_control)


if __name__=='__main__':
    result=audit()
    output=base/'evidence/inputs/dicow-ami-decoder-inputs.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print('Verified groups',len(result['groups']),result['negative_control'])
