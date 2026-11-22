"""Audit released source identities separately from recording-path disjointness."""
import json
from pathlib import Path
from evaluation.io import digest, read_jsonl


def main():
    path=Path('results/manifests/sessions.jsonl')
    sessions=[s for s in read_jsonl(path) if s['dataset']=='libricss']
    rows={split:[u for s in sessions if s['split']==split for u in s['utterances']]
          for split in ['dev','test']}
    audit={}
    for field in ['source_utterance_id','speaker']:
        sets={split:{u[field] for u in values} for split,values in rows.items()}
        common=sets['dev'] & sets['test']
        audit[field]=dict(dev_unique=len(sets['dev']),test_unique=len(sets['test']),
            common_unique=len(common),common_ids=sorted(common),
            dev_occurrences_with_common_id=sum(u[field] in common for u in rows['dev']),
            test_occurrences_with_common_id=sum(u[field] in common for u in rows['test']))
    groups=sorted({s['leakage_group'] for s in sessions if s['split']=='test'})
    source_sets={g:{u['source_utterance_id'] for s in sessions if s['leakage_group']==g
                   for u in s['utterances']} for g in groups}
    pairs=[dict(parent_a=a,parent_b=b,shared_sources=len(source_sets[a]&source_sets[b]))
           for i,a in enumerate(groups) for b in groups[i+1:]]
    result=dict(status='completed_annotation_source_reuse_audit',manifest_sha256=digest(path),
        source_sha256=digest(__file__),dev_utterances=len(rows['dev']),test_utterances=len(rows['test']),
        overlap=audit,test_parent_pairs=pairs,
        interpretation='Official recording/session partition is preserved, but source speech and speakers are not disjoint. No threshold or prediction is changed by this post-execution audit.',
        uncertainty_limit='Parent-session bootstrap captures recording-group variation conditional on this released reused-source corpus; it does not establish independence of underlying speech content or speaker identities, nor unseen-source generalization.')
    out=Path('results/metrics/libricss_source_reuse.json')
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='common_ids'} for k,v in audit.items()}))


if __name__=='__main__':main()
