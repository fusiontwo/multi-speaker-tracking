"""Re-audit 2026-12-01: independent count of DiCoW speaker items (one per distinct speaker of a cut, as the release's dataset makes
them) of the cut list each decode read (oracle: the condition manifest; DiariZen: that installation's driver cut set), against the
launcher records; and the approved conditions' launcher records for comparison (same tool, same rule). Read-only; writes argv[1]."""
import gzip, hashlib, json, sys
from pathlib import Path
base = Path(__file__).resolve().parents[3]
def items(path):
    n, zero, cuts = 0, 0, 0
    with gzip.open(path, 'rt') as s:
        for line in s:
            c = json.loads(line); cuts += 1
            sups = c.get('supervisions') or [x for t in c.get('tracks', []) for x in t.get('cut', {}).get('supervisions', [])]
            k = len({x['speaker'] for x in sups}); n += k; zero += (k == 0)
    return n, zero, cuts
out = {'changed': {}, 'approved': {}}
tool = hashlib.sha256((base/'tools/dicow_launcher_batch.py').read_bytes()).hexdigest()
for split in ('lsmix-3', 'libri2-both', 'libri2-clean', 'libri3-clean'):
    for turns in ('oracle', 'diar-direct'):
        run = f'dicow-{split}-{turns}-ctc-native'
        for side, sfx in (('a', ''), ('b', '-b')):
            T = json.loads((base/f'evidence/inputs/dicow-official-tree-condition-{side}-{run}.json').read_bytes())
            L = json.loads((base/f'evidence/inputs/dicow-launcher-batch{sfx}-{run}.json').read_bytes())
            cutlist = T['official_command'][[i for i, a in enumerate(T['official_command']) if a.startswith('data.eval_diar_cutsets=' if turns != 'oracle' else 'data.eval_cutsets=')][0]].split('=[', 1)[1].rstrip(']')
            n, zero, cuts = items(cutlist)
            out['changed'][f'{run} {side}'] = dict(cut_list=cutlist, cuts=cuts, items=n, cuts_without_speakers=zero, odd=n % 2 == 1,
                                                   launcher_items=L['items'], launcher_odd=L['odd'], launcher_needed=L['needed'], launcher_passed=L['passed'],
                                                   launcher_tool_current=L['tool_sha256'] == tool, agree=(n == L['items'] and L['odd'] == (n % 2 == 1) and L['needed'] == (n % 2 == 1)))
            print(run, side, cuts, n, 'odd' if n % 2 else 'even', 'record', L['items'], L['odd'], L['needed'], 'agree', out['changed'][f'{run} {side}']['agree'])
for f in sorted((base/'evidence/inputs').glob('dicow-launcher-batch*-dicow-*-ctc-native.json')):
    L = json.loads(f.read_bytes())
    if any(s in f.name for s in ('lsmix-1', 'lsmix-2', 'ami-sdm', 'ami-ihm')):
        out['approved'][f.name] = dict(items=L.get('items'), odd=L.get('odd'), needed=L.get('needed'), identical=L.get('identical_to_single_process'),
                                       eight=L.get('tcpWER_percent_eight_process'), tool_current=L.get('tool_sha256') == tool)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
for k, v in out['approved'].items(): print('approved', k, v)
