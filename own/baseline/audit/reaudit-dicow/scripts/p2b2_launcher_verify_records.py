"""Re-audit: check the DiCoW launcher records against their attempt folders and the whole-condition decodes (read-only).

    python3 p2a_launcher_verify_records.py OUT.json RUN [RUN ...]   (phase-2a copy of launcher_verify_records.py)

For each done RUN x installation: item count and parity recomputed from the cut set the whole-condition decode read (oracle:
condition manifest; DiariZen: the passed driver record's cut set, SHA-256 checked against the tree-condition record); for odd
counts: the mini cut list in the attempt folder (ids, order, each cut byte-equal as JSON to the condition's / driver's cut, SHA-256
= record), the pair index of [last item, item 0] in the mini list, the decode's hydra config source (official tree of that
installation) and overrides, the official Config line compared with the whole-condition decode's Config line (paths masked),
and the target speaker's segments in mini vs whole-condition tcp_wer_hyp.json (identity flag recomputed); for a differing
item, the re-score folder's tcp_wer_hyp.json is rebuilt independently (whole-condition hypothesis with only the target speaker's
segments replaced by the mini decode's) and ref.json / tc_orc file compared with the whole-condition session folder.
"""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
ev = base/'evidence/inputs'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
MAN = dict(ami_sdm='ami/ami-sdm_cutset_test', ami_ihm='ami/ami-ihm-mix_cutset_test', lsmix_1='librispeechmix/librispeechmix_cutset_test-clean-1mix',
           lsmix_2='librispeechmix/librispeechmix_cutset_test-clean-2mix')
TREE = dict(a=root/'src/ts-asr-pristine-4f100c039dd1', b=root/'src/ts-asr-pristine-4f100c039dd1-b')
ENV = dict(a='dicow-official-torch270', b='dicow-official-torch270-b')
RUNS = sys.argv[2:]  # phase 2b (copy of the p2a script, outputs to out/phase2b): runs as arguments


def speakers(c):  # as the release: set of supervision speakers, sorted (MixedCut: the tracks' supervisions)
    sups = c.get('supervisions') or [s for t in c.get('tracks', []) for s in t.get('cut', {}).get('supervisions', [])]
    return sorted({s['speaker'] for s in sups})


uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']


def config_line(log):
    for line in Path(log).read_text(errors='replace').splitlines():
        if line.startswith('Config: '):
            line = re.sub(r"/home/yereum/speech-official-XyMSS1/[^'\]\s,)]*", '<PATH>', line)
            return re.sub(r"experiment='[^']*'|run_name='[^']*'", '<NAME>', line)
    return None


out = {}
for run in RUNS:
    split = run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
    manifest = root/'data/manifests'/(MAN[split.replace('-', '_')]+'.jsonl.gz')
    refs = load(manifest)
    for inst in 'ab':
        key = f'{run}:{inst}'
        res = out[key] = dict(problems=[])
        P = res['problems']
        lp = ev/f"dicow-launcher-batch{'-b' if inst == 'b' else ''}-{run}.json"
        if not lp.is_file() or not (ev/f'dicow-official-tree-condition-{inst}-{run}.json').is_file():
            res['verdict'] = 'no record yet'; continue
        rec = json.loads(lp.read_bytes())
        full = json.loads((ev/f'dicow-official-tree-condition-{inst}-{run}.json').read_bytes())
        diar = None
        if '-diar' in run:
            drv = json.loads((ev/f"dicow-official-diarizen-driver{'-b' if inst == 'b' else ''}-{run}.json").read_bytes())
            diar = Path(drv['diar_manifest'])
            if sha(diar) != drv['diar_manifest_sha256'] or sha(diar) != full['diarization_manifest_sha256'] or rec.get('diar_manifest_sha256') != sha(diar):
                P.append('diar cut set hash differs between driver / whole-condition decode / launcher record')
        cuts = load(diar) if diar else refs
        if [c['id'] for c in cuts] != [c['id'] for c in refs]:
            P.append('item cut ids != manifest ids')
        counts = [len(speakers(c)) for c in cuts]
        n = sum(counts)
        res.update(items=n, record_items=rec['items'], odd=n % 2 == 1, record_odd=rec['odd'], record_passed=rec.get('passed'),
                   record_tool_sha256=rec['tool_sha256'], zero_speaker_cuts=sum(k == 0 for k in counts))
        if n != rec['items'] or (n % 2 == 1) != rec['odd']:
            P.append('item count / parity differs from the record')
        if n % 2 == 0:
            res['verdict'] = 'even: nothing to decode' if rec.get('needed') is False and rec.get('passed') else 'record inconsistent'
            continue
        if counts[0] == 0 or counts[-1] == 0:
            P.append('first or last cut has no speaker: item 0 / item N-1 are not in cuts[0] / cuts[-1]')
        att = Path(rec['attempt'])
        mini = load(att/'mini.jsonl.gz')
        mini_diar = load(att/'mini-diar.jsonl.gz') if diar else None
        items_cuts = mini_diar if diar else mini
        by_ref = {c['id']: c for c in refs}
        by_item = {c['id']: c for c in cuts}
        res['mini_ids'] = [c['id'] for c in items_cuts]
        res['mini_uids'] = [uid(c) for c in items_cuts]
        if res['mini_uids'] != rec['mini_cuts']:
            P.append('mini cut list != record mini_cuts')
        if sha(att/'mini.jsonl.gz') != rec['mini_manifest_sha256'] or (diar and sha(att/'mini-diar.jsonl.gz') != rec['mini_diar_manifest_sha256']):
            P.append('mini file hash != record')
        if any(c != by_ref[c['id']] for c in mini):
            P.append('a mini reference cut is not byte-equal (as JSON) to the condition manifest cut')
        if diar and any(c != by_item[c['id']] for c in mini_diar):
            P.append('a mini diarization cut is not equal to the driver cut set cut')
        if items_cuts[-2]['id'] != cuts[-1]['id'] or items_cuts[-1]['id'] != cuts[0]['id']:
            P.append('mini list does not end with [last cut, first cut]')
        mcounts = [len(speakers(c)) for c in items_cuts]
        k_p = sum(mcounts[:-2])
        pair = (k_p + mcounts[-2] - 1, k_p + mcounts[-2])
        res.update(mini_counts=mcounts, pair_in_mini=list(pair), record_pair=rec['batch_in_mini'],
                   pair_items=[f"{uid(cuts[-1])}:{speakers(cuts[-1])[-1]}", f"{uid(cuts[0])}:{speakers(cuts[0])[0]}"],
                   record_pair_items=rec['batch_items'], prefix_counts_odd=all(k % 2 == 1 for k in mcounts[:-2]))
        if pair[0] % 2 or list(pair) != rec['batch_in_mini'] or res['pair_items'] != rec['batch_items']:
            P.append('the mini batch is not [last item, item 0]')
        if len(mcounts) == 3 and mcounts[0] % 2 == 0:
            P.append('prefix cut has an even count')
        # the mini decode: official tree of this installation, decode profile, overrides
        hydra_dir = next((att/'decode/outputs').rglob('.hydra'))
        hy = (hydra_dir/'hydra.yaml').read_text()
        res['hydra_config_source_is_installation_tree'] = f'path: {TREE[inst]}/configs' in hy
        overrides = (hydra_dir/'overrides.yaml').read_text()
        want = '+decode=dicow_v3_beam_joint' + ('_diar' if diar else '')
        res['override_decode_profile'] = f'- {want}\n' in overrides
        if not res['hydra_config_source_is_installation_tree'] or not res['override_decode_profile']:
            P.append('mini decode config source / profile is not the installation tree / official profile')
        if rec['official_command'][0] != str(root/'env'/ENV[inst]/'bin/python') or rec['official_command'][1] != str(TREE[inst]/'src/main.py'):
            P.append('record command is not the installation interpreter / tree')
        mini_cfg, full_cfg = config_line(att/'decode.log'), config_line(Path(full['official_log']))
        res['config_line_equal_to_whole_condition_decode_paths_masked'] = mini_cfg is not None and mini_cfg == full_cfg
        if not res['config_line_equal_to_whole_condition_decode_paths_masked']:
            a, b = mini_cfg or '', full_cfg or ''
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            res['config_first_difference'] = [a[max(0, i-120):i+120], b[max(0, i-120):i+120]]
        res['mini_log_has_metrics'] = any(l.startswith('Metrics {') for l in (att/'decode.log').read_text(errors='replace').splitlines())
        # hypothesis identity
        session, target = uid(cuts[-1]), speakers(cuts[-1])[-1]
        mini_dir = next((att/'decode').rglob(f'wer/{session}'))
        full_dir = next(Path(full['official_attempt']).joinpath('decode').rglob(f'wer/{session}'))
        mh = json.loads((mini_dir/'tcp_wer_hyp.json').read_bytes())
        fh = json.loads((full_dir/'tcp_wer_hyp.json').read_bytes())
        eight = [s for s in mh if s['speaker'] == target]
        single = [s for s in fh if s['speaker'] == target]
        res.update(session=session, target_speaker=target, segments=[len(eight), len(single)], identical=eight == single,
                   record_identical=rec['identical_to_single_process'],
                   session_speakers_full=sorted({s['speaker'] for s in fh}), session_speakers_mini=sorted({s['speaker'] for s in mh}),
                   whole_session_hyp_file_byte_identical=(mini_dir/'tcp_wer_hyp.json').read_bytes() == (full_dir/'tcp_wer_hyp.json').read_bytes(),
                   full_dir=str(full_dir), mini_dir=str(mini_dir))
        if res['identical'] != rec['identical_to_single_process']:
            P.append('identity flag differs from the record')
        if not res['identical']:
            words = lambda segs: sum(len(s['words'].split()) for s in segs)
            res['target_words'] = [words(eight), words(single)]
            rs = Path(rec['rescore_folder'])
            stored = json.loads((rs/'tcp_wer_hyp.json').read_bytes())
            rebuilt = sorted([s for s in fh if s['speaker'] != target] + eight, key=lambda s: (s['start_time'], s['speaker']))
            res['rescore_hyp_equals_rebuilt'] = stored == rebuilt
            res['rescore_non_target_equal_full'] = [s for s in stored if s['speaker'] != target] == sorted(
                [s for s in fh if s['speaker'] != target], key=lambda s: (s['start_time'], s['speaker']))
            res['rescore_target_equal_mini'] = [s for s in stored if s['speaker'] == target] == eight
            res['rescore_ref_byte_equal_full'] = (rs/'ref.json').read_bytes() == (full_dir/'ref.json').read_bytes()
            res['rescore_folder'] = str(rs)
            if not (res['rescore_hyp_equals_rebuilt'] and res['rescore_ref_byte_equal_full'] and res['rescore_target_equal_mini']):
                P.append('re-score folder is not [whole-condition hypothesis with only the target speaker replaced]')
            res['record_session_single'], res['record_session_eight'] = rec.get('session_single_process'), rec.get('session_eight_process')
            res['record_tcpWER'] = [rec.get('tcpWER_percent_single_process'), rec.get('tcpWER_percent_eight_process')]
        res['verdict'] = 'VERIFIED' if not P else 'NOT VERIFIED'
for k, v in out.items():
    print(k, v.get('items'), 'odd' if v.get('odd') else 'even', v.get('verdict'), v['problems'], v.get('identical', ''),
          v.get('pair_items', ''), v.get('config_line_equal_to_whole_condition_decode_paths_masked', ''))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
