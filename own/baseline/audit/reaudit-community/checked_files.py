"""sha256 of every evidence file the verdict relies on.  Run: /usr/bin/python3 -I checked_files.py <repo> <out.json>"""
import hashlib, json, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve()
paths = ['master_evaluation.csv', 'research_baseline/post_hoc_decisions.json', 'audit/REMEDIATION.md', 'audit/diarization/FINDINGS.md',
         'audit/machinery/FINDINGS.md', 'research_baseline/BASELINE_CARDS.md', 'locks/hub.json', 'locks/sources.json', 'locks/aishell4.json',
         'locks/voxconverse-refs.json', 'locks/ava-avd.json', 'locks/ami-audio.json', 'locks/environments/community.txt',
         'locks/environments/community-independent.txt', 'recipes/community_benchmark.py', 'recipes/community_native_trace.py',
         'recipes/community_recovery.py', 'tools/publish_protocol_audit.py', 'evidence/inputs/community-benchmark-protocol-first-divergence.json',
         'evidence/inputs/ava-avd-benchmark-excerpts.json', 'evidence/inputs/voxconverse-original-pcm.json', 'evidence/inputs/ami-test-ihm-edinburgh.json',
         'evidence/inputs/ami-sdm-provider.json',
         '.artifacts/src/community/README.md', '.artifacts/models/community/README.md', '.artifacts/models/community/config.yaml',
         '.artifacts/models/community/embedding/pytorch_model.bin', '.artifacts/models/community/segmentation/pytorch_model.bin',
         '.artifacts/models/community/plda/plda.npz', '.artifacts/models/community/plda/xvec_transform.npz',
         '.artifacts/docs/pyannote-classic-aishell-readme.md', '.artifacts/docs/pyannote-powerset-readme.md',
         '.artifacts/src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm',
         '.artifacts/data/ava-avd/benchmark-excerpts/manifest.json', '.artifacts/data/ava-avd/fixed-window/manifest.json',
         '.artifacts/outputs/community-benchmark-aishell4/microphone1-transport.json',
         '.artifacts/outputs/community-benchmark-independent-voxconverse/raw-resumption.json']
paths += sorted(str(p.relative_to(B)) for p in (B / '.artifacts/docs').glob('pyannote-v3-*'))
mine = B / 'audit/reaudit-community'
paths += sorted(str(p.relative_to(B)) for p in mine.iterdir() if p.is_file() and p.suffix in ('.json', '.py', '.sh', '.log') and p.name not in ('VERDICT.json',))
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as s:
        for b in iter(lambda: s.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
out = {p: sha(B / p) for p in paths}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n'); print(len(out))
