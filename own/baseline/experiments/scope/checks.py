"""Independent consistency checks of the frozen study and its cost replay."""
from copy import deepcopy
import hashlib
import json

from .common import ROOT, read, save
from .decisions import run
from .evaluate import prep_policy
from .policy import load


def main():
    from .language import messages
    protocol = read(ROOT / 'protocol.json')
    frozen = read(ROOT / 'frozen_policy.json')
    folder = ROOT / 'evaluation'
    cap = frozen['extra_budgets'][1]
    action_log = read(folder / 'C_events.json')
    rows = load('test')
    by_id = {row['id']: row for row in rows}
    prompt_checks = 0
    for s in protocol['roster']:
        meeting = s['session']
        events = read(ROOT / 'events' / f'{meeting}.json')
        for directory in ('llm', 'llm_current'):
            records = read(ROOT / directory / f'{meeting}.json')
            for event, result in zip(events, records, strict=True):
                prompt, keys = messages(event if directory == 'llm' else event | {'contexts': []})
                assert result['keys'] == keys
                assert hashlib.sha256(json.dumps(prompt).encode()).hexdigest() == result['prompt_sha256']
                assert result['output_tokens'] == 1
                prompt_checks += 1

    # The frozen no-spatial ablation reserved time for the spatial features,
    # although it never used or charged them. Replay it without this reserve.
    corrected = deepcopy(frozen)
    corrected['feature_reserves']['sp'] = 0
    corrected['feature_reserves']['warm_sp'] = 0
    differences = []
    per_meeting = []
    for session in sorted({row['session'] for row in rows}):
        inputs = [prep_policy(row) for row in rows if row['session'] == session]
        at_cap = [r for r in action_log if r['session'] == session and r['budget'] == cap]
        for budget in frozen['extra_budgets'] + [1000000.0]:
            old = [r for r in action_log if r['session'] == session and r['budget'] == budget and r['policy'] == 'full_no_spatial']
            new = run(inputs, 'full_no_spatial', budget, corrected)
            for a, b in zip(old, new, strict=True):
                assert a['id'] == b['id']
                if a['code'] != b['code']:
                    differences.append(dict(id=a['id'], budget=budget, before=a['code'], after=b['code']))
        per_meeting.append(dict(session=session,
            net_seconds={p:round(sum(v['net_s'] for v in at_cap if v['policy']==p), 2)
                        for p in ('always', 'confidence', 'physical', 'verify_only', 'full', 'oracle_joint')}))
    severe_and_editable = 0
    for meeting in per_meeting:
        outcomes = read(folder / (meeting['session'] + '_outcomes.json'))
        severe_and_editable += sum(x['error_block'] and x['directly_correctable'] for x in outcomes)
    # Reconcile pooled fixed-ID gain, complete label count and legal two-arm menu.
    for v in action_log:
        e=by_id[v['id']]
        assert v['code'] in ('raw', 'channel', 'spatialnet') or (
            isinstance(v['code'], int) and 0 <= v['code'] < len(e['options']))
    summary = read(folder / 'C.json')
    for budget, models in summary.items():
        for name, totals in models.items():
            logs = [r for r in action_log if r['budget'] == float(budget) and r['policy'] == name]
            assert len(logs) == len(by_id)
            for field in ('damage_s', 'recovered_s', 'extra_s'):
                key='extra' if field=='extra_s' else field
                assert abs(sum(r[key] for r in logs) - totals[field]) < 1.e-7
            assert abs(sum(r['net_s'] for r in logs) - totals['gain_s']) < 1.e-7
    save(folder / 'checks.json', dict(
        severe_and_editable=severe_and_editable,prompts_verified=prompt_checks, blocks_verified=len(by_id), decision_records_verified=len(action_log),
        primary_budget=cap, no_spatial_reserve_action_differences=differences,
        primary_differences=sum(v['budget']==cap for v in differences),per_meeting=per_meeting,
        protocol_clarification='All policies start each excerpt with the entire common extra-processing allowance. Measured costs debit the remaining balance. No periodic replenishment was implemented.',
        data_reconciliation='Two ASR workers overlapped on MTG_32026. Before test scoring, the cached events were compared against finalized ASR, all transcripts, probabilities, menus and non-time fields matched, and the final measured times were adopted. All dev events were unchanged.'))
    print('Verified', prompt_checks, 'prompt hashes and',len(action_log),'counterfactual policy records.')

if __name__ == '__main__':
    main()
