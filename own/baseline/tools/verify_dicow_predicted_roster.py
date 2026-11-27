"""Check which native DiCoW targets changed when the decoder began consuming the released RTTM labels."""
from collections import Counter
import gzip
import hashlib
import json
import re

from dicow_runs import aligned_path, base, conditions, predicted_path, reference_path, root


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def segments(cut):
    tracks=[t['cut'] for t in cut['tracks']] if cut['type']=='MixedCut' else [cut]
    return [s for track in tracks for s in track.get('supervisions',[])]


def main():
    output={}
    preset=root/'src/ts-asr/configs/decode/dicow_v3_beam_joint_diar.yaml'
    presets=re.findall(r'MANIFEST_DIR_DIAR\}/([^\n]+)\.jsonl\.gz',preset.read_text())
    assert len(presets)==10
    for corpus,suffix,expected,_,_,stem in conditions:
        old,new=aligned_path(suffix),predicted_path(suffix)
        receipt=json.loads(new.with_name(new.name+'.receipt.json').read_bytes())
        assert receipt['output_sha256']==digest(new) and receipt['reference_sha256']==digest(reference_path(stem))
        assert receipt['speaker_ids']=='predicted RTTM'
        counts=Counter()
        seen=set()
        with gzip.open(old,'rt') as old_rows,gzip.open(new,'rt') as new_rows:
            for before,after in zip(map(json.loads,old_rows),map(json.loads,new_rows),strict=True):
                uid=before['id']
                assert uid==after['id'] and uid not in seen
                seen.add(uid)
                forward={}
                missing=0
                for a,b in zip(segments(before),segments(after),strict=True):
                    assert all(a[k]==b[k] for k in ('recording_id','start','duration','channel'))
                    assert forward.setdefault(b['speaker'],a['speaker'])==a['speaker']
                    assert b['speaker']!='-1'
                    missing+=a['speaker']=='-1'
                    counts['turns']+=1
                assert forward
                direct_order=[forward[key] for key in sorted(forward)]
                prior_order=sorted(set(forward.values()))
                counts['ordered_targets_changed']+=direct_order!=prior_order
                counts['cuts_with_unmapped_targets']+=missing>0
                counts['unmapped_turns']+=missing
                counts['direct_examples']+=len(direct_order)
                counts['prior_examples']+=len(prior_order)
        assert len(seen)==expected
        preset_stem=stem.replace('_noisy','_aligned_noisy_external_enrollment') if suffix.endswith('-both') else stem
        assert preset_stem in presets
        output[suffix]=dict(corpus=corpus,cuts=len(seen),**counts,submission_input=stem,
                            standalone_preset_input=preset_stem,standalone_preset_sha256=digest(preset),legacy_cutset_sha256=digest(old),
                            direct_cutset_sha256=receipt['output_sha256'],source_rttm_records_sha256=receipt['inputs_sha256'])
    evidence=base/'evidence/inputs/dicow-direct-predicted-roster.json'
    evidence.write_text(json.dumps(output,indent=2)+'\n')
    print(sum(r['cuts'] for r in output.values()),sum(r['cuts_with_unmapped_targets'] for r in output.values()),
          sum(r['ordered_targets_changed'] for r in output.values()))


if __name__=='__main__':
    main()
