"""Check real output lineage across the November follow-up experiments."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from jiwer import process_words
from evaluation.io import digest, read_jsonl

M=Path('results/metrics')
LOG=Path('results/logs')


def read(p):
    return json.loads(Path(p).read_text())


def validate_steering():
    base=M/'replay_steering_choice'
    cfg=Path('configs/replay_steering_choice.json')
    config=read(cfg)
    checked=[]
    for condition,n in zip(config['conditions'],config['dialogues_per_condition']):
        folder=base/condition
        outcome=folder/'summary.json'
        if not outcome.is_file():continue
        d=read(outcome)
        for key,name in [('rows','recordings.csv'),('budget','budgets.csv'),('recorded_receipts','recording_receipts.json'),('utterances','utterances.jsonl')]:
            assert digest(folder/name)==d[key+'_sha256']
        assert digest(cfg)==d['config_sha256'] and digest('experiments/replay_steering_choice.py')==d['driver_sha256']
        table=pd.read_csv(folder/'recordings.csv').set_index('recording')
        assert len(table)==n*4==d['recordings'] and all(table.groupby('session').size()==4) and table.session.nunique()==n
        assert table.words.sum()==d['reference_words']
        for action in ['raw','empirical','geometry']:
            assert abs(table[action+'_errors'].sum()/table.words.sum()-d[action+'_cpWER'])<1e-10
        for key,hashes in read(folder/'recording_receipts.json').items():
            name=Path(key).stem+'.json'
            source=[M/k/'recordings'/name for k in ['patse_replay_transfer','patse_replay_geometric/full_streamed']]
            assert [digest(f) for f in source]==hashes
        budget=pd.read_csv(folder/'budgets.csv').set_index(['method','fraction'])
        decisions=read_jsonl(folder/'selected.jsonl')
        assert len(decisions)==len(budget)==6*len(config['budget_fractions']) and budget.index.is_unique
        for decisions_row in decisions:
            b=budget.loc[(decisions_row['method'],decisions_row['fraction'])]
            picks=decisions_row['picks']
            assert len({r['recording'] for r in picks})==len(picks)==b.selected
            sums=[table.at[r['recording'],r['action']+'_extra_s'] for r in picks]
            assert sum(int(np.ceil(s/config['extra_time_quantum_s'])) for s in sums)==b.used_ticks<=b.capacity_ticks
            assert abs(sum(sums)-b.actual_extra_s)<1e-6
            assert sum(table.at[r['recording'],'raw_errors']-table.at[r['recording'],r['action']+'_errors'] for r in picks)==b.saved_errors
        u=pd.DataFrame(read_jsonl(folder/'utterances.jsonl'))
        lex=d['lexical']
        if len(u):
            clear=u[u.clear];miss=clear[~clear.raw_exact];good=clear[clear.raw_exact]
            assert len(clear)==lex['clear'] and len(u)==lex['verified']
            assert len(miss)==lex['initially_inexact']==sum(lex[k] for k in ('unique_empirical','unique_geometry','both','neither'))
            assert len(good)==lex['initially_exact']
            for a,b in [('geometry','empirical'),('empirical','geometry')]:
                assert (miss[a+'_exact'] & ~miss[b+'_exact']).sum()==lex['unique_'+a]
                assert (~good[a+'_exact']).sum()==lex['damaged_'+a]
        checked.append(outcome)
    return checked


def main():
    ids=M/'libricss_joint_failure'
    fixed=read(ids/'estimated_alignment_summary.json')
    alternative=read(ids/'summary.json')
    for mapping in [fixed['inputs'],alternative['source_files']]:
        for path,h in mapping.items():
            assert digest(path)==h,path
    table=pd.read_csv('results/recovery_oracle/libricss_estimated_alignment.csv')
    assert len(table)==4479 and table.utterance_id.is_unique
    aligned_libricss_test_utterances=len(table)
    missed=table[table.SC_mapped_activity_recall<.05]
    good=table[table.SC_mapped_activity_recall>=.5]
    cols=list(fixed['profiles'])
    recovered=missed[cols]>=.5
    assert len(missed)==301 and len(good)==3906
    assert int(recovered.any(axis=1).sum())==fixed['union']==150
    assert int(recovered.sum().max())==fixed['best_fixed']
    assert alternative['union']==159 and alternative['best_fixed_count']==150
    for col,row in fixed['profiles'].items():
        assert row['initially_good_lost']==int((good[col]<.5).sum())
    arr=M/'locata_arraydps'
    ta=M/'locata_patse_paired_room'
    inputs=read_jsonl(arr/'sessions.jsonl')
    assert len(inputs)==15 and len(read_jsonl(arr/'completed_runs.jsonl'))==15
    stream_count=0
    for row in read_jsonl(arr/'completed_runs.jsonl'):
        sid=row['session']
        run=arr/sid/'run.json'
        assert digest(run)==row['run_sha256']
        a=read(run)
        assert a['steps']==400 and a['channels']==[0,1,2,3] and a['source_count_provenance']=='oracle'
        assert len(list(run.parent.glob('trial0_reference_s*.wav')))==a['num_sources']
        folder=ta/sid
        pred=read(folder/'complete.json')
        assert pred['protocol_sha256']==digest(ta/'protocol.json')
        assert len(pred['targets'])==a['num_sources']
        for target in pred['targets']:
            assert digest(folder/(target['speaker']+'.wav'))==target['sha256']
            stream_count+=1
    assert stream_count==44
    paired=pd.read_csv('results/tables/locata_paired_extractors.csv')
    ev=paired[paired.split=='eval']
    summ=read(ta/'summary.json')
    assert len(ev)==summ['targets']==39 and summ['recordings']==13
    pilot=M/'patse_paired_room_supervision'
    assert digest(pilot/'best.pt')==read(pilot/'completion.json')['checkpoint_sha256']
    assert read(pilot/'completion.json')['updates']==28 and not read(pilot/'completion.json')['original_paper_reproduction']
    gold=read_jsonl(M/'patse_original_asr/clean_sources.jsonl')
    word_errors=0
    for row in gold:
        e=process_words(' '.join(row['reference']),' '.join(row['hypothesis']))
        assert e.deletions+e.substitutions+e.insertions==row['word_errors']
        word_errors+=row['word_errors']
    assert len(gold)==len({r['path'] for r in gold})==285 and word_errors==1278
    assert sum(len(r['reference']) for r in gold)==30329
    v=read(M/'locata_acoustic_asr/verified_summary.json')
    assert (v['comparisons'],v['verified'])==(840,2)
    assert len(read_jsonl(M/'locata_acoustic_asr/verified_sentences.jsonl'))==2
    assert len(read_jsonl(M/'locata_acoustic_asr/scored_sentence_actions.jsonl'))==8
    ami=read(M/'beyond_der_ami/summary.json')
    assert ami['scored_inputs']==96 and len(ami['conditions'])==6 and ami['nist_max_abs_seconds']<=.005001
    assert all(x['turns']==7493 for x in ami['conditions'])
    wolf=read(M/'wolf_spatial/summary.json')
    assert (wolf['sessions'],wolf['member_files'],wolf['windows'],wolf['pair_windows'])==(14,112,532,14896)
    manifest=read_jsonl('results/manifests_20261122/sessions.jsonl')
    assert sum(r.get('recording')=='central_array_1_to_8' for s in manifest if s['dataset']=='wolf' for r in s['recordings'])==14
    observations={x:read(M/x) for x in ('respeaker_geometry/summary.json','phasecoder_rsl/first_four.json')}
    mapping=observations['respeaker_geometry/summary.json']
    assert mapping['ordering_accepted'] and mapping['counts']=={'calibrate':16,'check':20}
    assert observations['phasecoder_rsl/first_four.json']['recordings']==4
    first=read(M/'phasecoder_rsl_test/first_two.json')
    ft=pd.read_csv(M/'phasecoder_rsl_test/first_two_frames.csv.gz')
    assert first['records_sha256']==digest(M/'phasecoder_rsl_test/first_two_frames.csv.gz')
    assert ft.recording.nunique()==first['recordings']==2
    for g in first['profiles']:
        t=ft[(ft.profile==g['profile']) & ft.active]
        assert len(t)==g['active_frames'] and t.error_deg.isna().sum()==g['abstentions']
        assert abs(t.error_deg.le(10).mean()-g['signed_accuracy10'])<1e-12
    canonical=read(M/'replay_utterance_references/summary.json')
    rows=read_jsonl(M/'replay_utterance_references/streams.jsonl')
    assert len(rows)==285 and canonical['stream_records_sha256']==digest(M/'replay_utterance_references/streams.jsonl')
    matched=[(r,s) for r in rows for s in r['segments'] if s['accepted']]
    assert len(matched)==369 and len({s['uid'] for r,s in matched})==332
    cohort=set(read(M/'patse_replay_transfer/protocol.json')['evaluation'])
    assert sum(r['session'] in cohort for r,s in matched)==212
    data=read('data_external/notsofar_simulation_ranges/receipt.json')['records']
    assert len(data)==12 and all(r['within_quantization_bound'] and r['channels']==7 and digest(r['arrays'])==r['arrays_sha256'] for r in data)
    mc=M/'mca_original_simulation'
    mask=read(mc/'summary.json')
    assert digest(mc/'separator.pt')==mask['checkpoint_sha256'] and digest(mc/'clip_scores.jsonl')==mask['records_sha256']
    b=read(mc/'beamforming/summary.json')
    targets=read_jsonl(mc/'beamforming/sources.jsonl')
    for r in targets:
        path=mc/'beamforming'/f"{r['source']}_{r['crop_start_sample']}_s{r['slot']}.wav"
        assert digest(path)==r['output_sha256'] and r['max_raw_roundtrip_error']<2e-5
    usable=[r for r in targets if r['scored']]
    assert len(targets)==18 and len(usable)==b['active_scored']==14
    assert abs(np.mean([r['beamformed_SI_SDR_dB']-r['raw_SI_SDR_dB'] for r in usable])-b['mean_improvement_dB'])<1e-12
    spatial=read(mc/'spatial_oracle/summary.json')
    actions=pd.DataFrame(read_jsonl(mc/'spatial_oracle/source_actions.jsonl'))
    assert len(actions)==spatial['source_action_rows']==180 and spatial['full_reference_parity_max']==0
    for sr in spatial['results']:
        z=actions[actions.coverage & actions['mask'].eq(sr['mask']) & actions.subset.eq(sr['action'])]
        assert len(z)==14 and abs(z.gain.mean()-sr['mean_gain_dB'])<1e-12
    if (M/'beyond_der_voxconverse/summary.json').exists():
        vox=read(M/'beyond_der_voxconverse/summary.json')
        vx=pd.read_csv('results/tables/voxconverse_session_scores.csv')
        assert len(vx)==vox['conditions_scored']==696 and vx.session.nunique()==232 and vx.nist_max_abs_s.max()<1e-8
        assert read(M/'beyond_der_voxconverse/complete.json')['archive_MD5']=='834558bbd9b1ffd2d4893181556ceddd'
    simulator=M/'beyond_der_simulation_audit'
    sim=read(simulator/'complete.json')
    evaluated=read(simulator/'frozen_evaluation/summary.json')
    assert sim['source_turns']==531 and sim['scenes']==8 and digest(simulator/'scenes.jsonl')==sim['index_sha256']
    assert evaluated['conditions']==24 and evaluated['max_nist_difference_seconds']<1e-6
    assert len(read_jsonl(simulator/'frozen_evaluation/turns.jsonl'))==evaluated['scored_turn_profile_rows']==651
    init=M/'beyond_der_pretraining_native_pilot'
    ck=read(init/'completion.json');steps=read_jsonl(init/'steps.jsonl')
    assert ck['inference_loader_strict_parity'] and ck['steps_completed']==len(steps)==3
    assert (digest(init/'latest.pt'),digest(init/'protocol.json'))==(ck['checkpoint_sha256'],ck['protocol_sha256'])
    assert all(np.isfinite(row['loss']) and row['gradient_norm']>0 for row in steps)
    gain=M/'phasecoder_rsl_test/gain_first12'
    trans=read(gain/'summary.json');f=pd.read_csv(gain/'paired_frames.csv.gz')
    assert digest(gain/'paired_frames.csv.gz')==trans['active_frame_csv_sha256']
    assert f.recording.nunique()==trans['recordings']==12 and len(f)==trans['frames']
    assert (f.gained.sum(),f.lost.sum())==(trans['gained'],trans['lost'])
    assert digest('results/tables/rsl_test_gain_transitions_first12.csv')==trans['by_recording_csv_sha256']
    matched=M/'replay_matched_actions/first32'
    base=read(matched/'summary.json');bound=read(matched/'bounds/summary.json')
    assert digest(matched/'instances.jsonl')==base['records_sha256']
    assert (base['recordings'],base['verified_target_instances'])==(128,352)
    assert digest(matched/'bounds/utterance_bounds.jsonl')==bound['records_sha256']
    assert digest(matched/'summary.json')==bound['source_summary_sha256']
    for x in bound['conditions']:
        assert 0<=x['guaranteed_gain']<=x['possible_gain']<=x['instances']
        assert 0<=x['guaranteed_damage']<=x['possible_damage']<=x['instances']
    repeats=read(M/'native_compute/arraydps_repeatability.json')
    assert len(repeats['runs'])==4 and len(repeats['comparisons'])==6
    det=read(M/'native_compute/deterministic_backend/summary.json')
    assert det['sample_bitwise_equal'] and det['decoded_float32_sha256'][0]==det['decoded_float32_sha256'][1]
    assert det.get('public_cli_sample_parity') and det['public_cli_decoded_float32_sha256']==det['decoded_float32_sha256'][0]
    qualitative=read(matched/'qualitative_cases.json')
    assert {row['event'] for row in qualitative['cases']}=={'guaranteed_gain','guaranteed_damage'}
    assert qualitative['source_bounds']==digest(matched/'bounds/summary.json')
    counts=read(M/'native_compute/summary.json')
    assert digest(counts['table'])==counts['table_sha256']
    for path, hashed in counts['evidence'].items():assert digest(path)==hashed
    roster=M/'mcorec_roster'
    if (roster/'summary.json').is_file():
        report=read(roster/'summary.json');sc=pd.read_csv(roster/'scores.csv')
        assert len(sc)==report['rows']==268 and sc.session.nunique()==67 and report['UEM_labelled_identity_agreements']==81
        assert digest(roster/'scores.csv')==report['source_table_sha256']
        for z in report['conditions']:
            v=sc[sc.profile==z['profile']]
            assert v.first_stop.eq(v.participants).sum()==z['exact_matches']
    phrase=M/'replay_phrase_attribution'
    if (phrase/'summary.json').is_file():
        info=read(phrase/'summary.json');tbl=pd.read_csv(phrase/'summary.csv')
        assert digest(phrase/'phrases.jsonl.gz')==info['observations_sha256'] and digest(phrase/'summary.csv')==info['table_sha256']
        assert tbl[tbl.n==4]['count'].sum()==info['primary_phrase_instances']
        for _,x in tbl.groupby(['n','raw_present']):assert x['count'].sum()==x.total.iloc[0]
    context=M/'mca_long_context'
    if (context/'summary.json').exists():
        rec=read(context/'summary.json'); receipt=Path('data_external/notsofar_long_context/receipt.json')
        assert digest(receipt)==rec['acquisition_sha256'] and digest(context/'source_actions.jsonl')==rec['ledger_sha256']
        assert rec['max_stft_difference']<=2e-5 and digest(M/'mca_original_simulation/separator.pt')==rec['training_weights_sha256']
        entries=read(receipt)['records']
        assert len(entries)==rec['crops']==12 and len({e['source'] for e in entries})==rec['scenes']==6
        for e in entries:
            assert e['within_quantization_bound'] and digest(e['arrays'])==e['arrays_sha256'] and digest(e['metadata'])==e['metadata_sha256']
        rows=pd.read_json(context/'source_actions.jsonl',lines=True)
        pairs=rows.pivot(index=['source','crop','slot'],columns='action',values='gain_dB')
        assert len(pairs)==rec['targets'] and pairs.shape[1]==5 and not pairs.isna().any().any()
        for item in rec['comparisons']:
            delta=pairs[item['left']]-pairs[item['right']]
            assert abs(delta.mean()-item['delta_dB'])<1e-8 and (delta>0).sum()==item['positive']
    proposed=M/'replay_proposed_phrases'
    if (proposed/'summary.json').is_file():
        rec=read(proposed/'summary.json');counts=pd.read_csv(proposed/'dialogue_counts.csv')
        assert (rec['dialogues'],rec['recordings'],rec['target_streams'])==(65,260,616)
        assert counts['count'].sum()==rec['candidates'] and digest(proposed/'candidates.jsonl.gz')==rec['ledger_sha256']
        assert digest(proposed/'dialogue_counts.csv')==rec['counts_sha256']
        for r in rec['conditions']:
            t=counts[counts.in_raw.eq(r['in_raw']) & counts.duplicate.eq(r['duplicate'])]
            assert t['count'].sum()==r['total'] and t[t.category.eq(r['category'])]['count'].sum()==r['count']
    ldc=M/'beyond_der_dihard_sample'
    if (ldc/'summary.json').exists():
        v=read(ldc/'summary.json')
        assert v['session']=='DH_EVAL_0002' and v['reference_turns']*4==len(read_jsonl(ldc/'turns.jsonl'))
        assert digest(ldc/'turns.jsonl')==v['ledger_sha256'] and len(v['profiles'])==4
        assert max(r['nist_max_abs_seconds'] for r in v['profiles'])<.005001
    ramc_copy=M/'beyond_der_ramc_repack'
    if (ramc_copy/'summary.json').is_file():
        rec=read(ramc_copy/'summary.json');done=read(ramc_copy/'complete.json')
        assert rec['conditions_scored']==129 and rec['sessions']==43 and rec['max_nist_difference_seconds']<.005001
        assert done['gzip_crc_verified'] and done['archive_sha256']==rec['source_archive_sha256']
        assert digest('results/tables/ramc_repack_session_scores.csv')==rec['table_sha256']
        for name,e in done['receipts'].items():
            for member,h in e.items():assert digest(ramc_copy/name/member)==h
    real_asr=M/'spatialnet_selective_asr'
    if (real_asr/'summary.json').is_file():
        data=read(real_asr/'summary.json');phy=read(real_asr/'measured_run/measured.json')
        assert phy==data['measured'] and digest(real_asr/'scored_utterances.jsonl')==data['ledger_sha256']
        assert digest(real_asr/'measured_run/frozen_outputs.jsonl')==phy['output_sha256']
        tab=pd.read_json(real_asr/'scored_utterances.jsonl',lines=True)
        assert len(tab)==data['recordings']==54 and tab.parent.nunique()==9 and data['words']==tab.reference_words.sum()
        assert data['raw_errors']==tab.raw_errors.sum() and data['errors']==tab.selected_errors.sum() and data['triggered']==tab.triggered.sum()
        assert data['correct_recovery']==tab.recovered.sum() and data['damaged']==tab.damaged.sum()
        assert abs(phy['whole_wall_s']/phy['source_seconds']-phy['cohort_RTF'])<1e-8
    release=M/'wolf_archive_annotations'
    if (release/'summary.json').is_file():
        rec=read(release/'summary.json')
        assert rec['archives']==14 and len(rec['receipts'])==14
        for archive,sha in rec['receipts'].items():
            file=release/(archive+'.json')
            assert digest(file)==sha and read(file)['gzip_crc_valid']
    angle=M/'patse_replay_transfer/target_angle_summary.json'
    if angle.is_file():
        info=read(angle);scores=pd.read_csv(angle.parent/'target_angles.csv')
        assert len(scores)==info['target_streams']==616 and int(scores.nearest.ne(scores.nominal).sum())==info['different_from_slots_0_1']
        assert digest(angle.parent/'target_angles.csv')==info['ledger_sha256']
    budget=M/'replay_processing_budget'
    if (budget/'summary.json').is_file():
        info=read(budget/'summary.json');ledger=pd.read_csv(budget/'recordings.csv');policies=pd.read_csv(budget/'policies.csv')
        assert (info['recordings'],info['dialogues'])==(260,65) and digest(budget/'policies.csv')==info['policy_sha256']
        assert digest(budget/'recordings.csv')==info['ledger_sha256'] and int(ledger.saved_edits.sum())==info['full_saved_edits']
        assert int((-ledger.saved_edits.clip(upper=0)).sum())==info['harm_edits'] and digest(M/'patse_replay_transfer/summary.json')==info['native_summary_sha256']
        for _,g in policies.groupby('fraction'):
            assert len(g[g.method=='Random'])==100 and g[g.method=='Reference oracle'].saved_edits.max()==g.saved_edits.max()
    latest_nist=M/'beyond_der_local/nist_all_local'
    if (latest_nist/'summary.json').is_file():
        nr=read(latest_nist/'summary.json')
        assert digest(latest_nist/'recordings.csv')==nr['table_sha256'] and nr['conditions']==732 and nr['max_abs_difference_seconds']<=.005001
    original=read(LOG/'spatialnet_complete_source_integrity.json')
    assert original['files']==132553 and all(s['files']==read(f"data_external/spatialnet_original/librispeech_{s['subset']}_local.json")['flac_files'] for s in original['subsets'])
    partial=M/'spatialnet_eight_updates_libricss'
    sn=read(partial/'summary.json'); pairs=read_jsonl(partial/'paired_utterances.jsonl')
    spec=read(partial/'protocol.json')
    assert digest(partial/'protocol.json')==sn['protocol_sha256'] and digest(partial/'model.pt')==spec['weights_sha256']
    assert digest(partial/'paired_utterances.jsonl')==sn['paired_sha256']
    assert len(pairs)==len({r['session'] for r in pairs})==sn['recordings']==54
    assert len({r['parent'] for r in pairs})==sn['parent_sessions']==9 and sn['optimizer_updates']==8
    for r in pairs:
        for field,err in [('raw_hypothesis','raw_errors'),('hypothesis','word_errors')]:
            w=process_words(' '.join(r['reference']),' '.join(r[field]))
            assert w.substitutions+w.deletions+w.insertions==r[err]
        assert min(r['stream_errors'])==r['word_errors']
    assert sum(r['reference_words'] for r in pairs)==sn['reference_words']==1128
    for field,total,rate in [('raw_errors','raw_word_errors','raw_WER'),('word_errors','separated_word_errors','separated_oracle_stream_WER')]:
        assert sum(r[field] for r in pairs)==sn[total] and sn[total]/sn['reference_words']==sn[rate]
    assert sum(r['raw_errors']==0 and r['word_errors']>0 for r in pairs)==sn['newly_damaged']
    streams=read_jsonl(partial/'streams.jsonl')
    assert len(streams)==108 and all(digest(r['path'])==r['separated_sha256'] for r in streams)
    newer=M/'spatialnet_first_periodic_libricss'
    if (newer/'summary.json').is_file():
        comparison=read(newer/'summary.json')
        current=read_jsonl(newer/'paired_utterances.jsonl')
        protocol=read(newer/'protocol.json')
        assert comparison['optimizer_updates']==100 and comparison['recordings']==len(current)==54
        assert protocol['inputs']==spec['inputs'] and protocol['grid']==spec['grid']
        assert digest(newer/'model.pt')==protocol['weights_sha256'] and digest(newer/'paired_utterances.jsonl')==comparison['paired_sha256']
        assert [(r['session'],r['raw_errors'],r['reference']) for r in current]==[(r['session'],r['raw_errors'],r['reference']) for r in pairs]
        for r in current:
            w=process_words(' '.join(r['reference']),' '.join(r['hypothesis']))
            assert w.deletions+w.insertions+w.substitutions==min(r['stream_errors'])==r['word_errors']
        assert sum(r['word_errors'] for r in current)==comparison['separated_word_errors']
    probe=M/'spatialnet_original_sim_transfer'; sp=read(probe/'summary.json')
    assert digest(probe/'targets.jsonl')==sp['target_table_sha256'] and digest(probe/'frame_count_probes.jsonl')==sp['frame_table_sha256']
    target=read_jsonl(probe/'targets.jsonl'); frame=pd.DataFrame(read_jsonl(probe/'frame_count_probes.jsonl'))
    assert len(target)==14 and sum(r['assigned_stream'] is None for r in target)==sp['capacity_unassigned']==3
    assert len([r for r in target if r['active_slots']<=2])==sp['gain'][0]['targets']==5
    assert sp['representation_forward_max_abs']==0 and set(frame[frame.split=='train'].source).isdisjoint(frame[frame.split=='val'].source)
    valid=frame[frame.split=='val']
    for method,row in sp['probes'].items():
        assert len(valid)==row['frames']==1027 and valid[method].eq(valid.concurrent).sum()==row['correct']
    for corpus in ['aishell4','alimeeting']:
        domain=M/('beyond_der_'+corpus)
        if (domain/'summary.json').is_file():
            report=read(domain/'summary.json')
            csv_path=Path('results/tables')/(corpus+'_session_scores.csv')
            scores=pd.read_csv(csv_path)
            assert digest(csv_path)==report['table_sha256'] and len(scores)==report['conditions_scored']==60
            assert scores.session.nunique()==report['sessions']==20 and scores.nist_max_abs_s.max()<=.005001
    important=[mc/'spatial_oracle/summary.json',mc/'beamforming/summary.json',mc/'summary.json',LOG/'spatialnet_complete_source_integrity.json',M/'phasecoder_rsl_test/first_two.json',M/'replay_array_pose/summary.json',ids/'estimated_alignment_summary.json',ids/'summary.json',arr/'summary.json',ta/'summary.json',
               pilot/'completion.json',M/'patse_original_asr/activity_and_WER.json',M/'wolf_spatial/summary.json',
               M/'beyond_der_ami/summary.json',M/'arraydps_author_examples/summary.json',M/'locata_acoustic_asr/scored_sentences.json',
               *[M/key for key in observations],'docs/sources/original_assets_20261122/index.json','results/manifests_20261122/summary.json']
    for opt in ('beyond_der_dihard_sample/summary.json','spatialnet_selective_asr/summary.json','replay_proposed_phrases/summary.json','mca_long_context/summary.json','patse_replay_transfer/target_angle_summary.json','wolf_archive_annotations/summary.json','spatialnet_first_periodic_libricss/summary.json','mcorec_roster/summary.json','replay_phrase_attribution/summary.json','replay_processing_budget/summary.json','beyond_der_local/nist_all_local/summary.json','beyond_der_ramc_repack/summary.json','spatialnet_original_sim_transfer/summary.json','spatialnet_eight_updates_libricss/summary.json','beyond_der_aishell4/summary.json','beyond_der_alimeeting/summary.json','native_compute/deterministic_backend/summary.json','replay_matched_actions/first32/bounds/summary.json','replay_matched_actions/whole/bounds/summary.json','native_compute/summary.json','native_compute/arraydps_repeatability.json','beyond_der_pretraining_native_pilot/completion.json','beyond_der_simulation_audit/complete.json','beyond_der_simulation_audit/frozen_evaluation/summary.json','phasecoder_rsl_test/gain_first12/summary.json','phasecoder_rsl_test/gain_whole/summary.json','beyond_der_voxconverse/summary.json','beyond_der_ramc/summary.json','patse_replay_transfer/summary.json',
                'phasecoder_rsl/all_positions.json','phasecoder_rsl_test/whole_test_directory.json','patse_replay_geometric/first_dialogue/acoustic_summary.json',
                'patse_replay_geometric/first_dialogue/lexical_summary.json','replay_verified_words/summary.json','replay_utterance_references/summary.json','beyond_der_local/analysis_eda/summary.json'):
        if (M/opt).is_file():important.append(M/opt)
    important.extend(validate_steering())
    demo=M/'spatialnet_author_demos'
    if (demo/'summary.json').exists():
        v=read(demo/'summary.json');proto=read(demo/'protocol.json')
        inv=Path('data_external/spatialnet_author_audio/inventory.json');pub=read(inv)
        assert len(pub['assets'])==v['release_files']==110 and digest(inv)==proto['publisher_inventory_sha256']
        for row in pub['assets']:assert digest(row['path'])==row['sha256']
        rows=read_jsonl(demo/'scored.jsonl')
        assert len(rows)==8*(v['anchor_examples']+v['extra_verified'])==88 and digest(demo/'scored.jsonl')==v['scored_sha256']
        assert digest(demo/'outputs.jsonl')==v['asr_output_sha256'] and digest('experiments/spatialnet_author_demo_scores.py')==v['analysis_sha256']
        for row in rows:
            e=process_words(' '.join(row['reference']),' '.join(row['hypothesis']))
            assert row['errors']==e.deletions+e.substitutions+e.insertions
            assert row['exact_registration']['min_quarter_channel_corr']>.999 and row['exact_registration']['relative_residual']<.0015
        for cell in v['scopes']:
            source_free=cell['scope']=='author_anchor_source_disjoint'
            sub=[r for r in rows if r['action']==cell['action'] and r['split']==cell['split'] and
                 r['scope']==('author_anchor' if source_free else cell['scope']) and (not source_free or not r['source_seen_in_dev'])]
            assert sum(r['errors'] for r in sub)==cell['errors'] and sum(r['words'] for r in sub)==cell['words'] and len(sub)==cell['utterances']
        att=read(demo/'attribution.json')
        assert digest(demo/'phrase_support.jsonl')==att['ledger_sha256'] and digest(demo/'scored.jsonl')==att['matched_scores_sha256']
        important.extend([demo/'summary.json',demo/'attribution.json'])
    vdir=M/'spatialnet_demo_verification'
    if (vdir/'summary.json').exists():
        d=read(vdir/'summary.json');seal=read(vdir/'prediction_complete.json');pts=read_jsonl(vdir/'predictions.jsonl')
        assert len(pts)==seal['decisions']==44 and digest(vdir/'predictions.jsonl')==seal['predictions_sha256']
        assert digest(vdir/'protocol.json')==seal['protocol_sha256'] and digest(vdir/'scored.jsonl')==d['scored_sha256']
        assert digest('experiments/spatialnet_demo_verification.py')==read(vdir/'protocol.json')['source_sha256']
        assert digest('experiments/spatialnet_demo_verification_scores.py')==d['source_sha256']
        enrolled=read_jsonl(vdir/'enrollment.jsonl');excluded={v['case']['source_id'] for v in enrolled}
        for v in enrolled:
            e=v['enrollment']
            if e:assert e['source_id'] not in excluded and e['speaker']==v['case']['speaker'] and e['recording_end']<e['anchor_start'] and digest(e['path'])==e['original_sha256']
        for item in pts:
            scores=item['cosine']
            assert item['selected']==(item['method']+'_'+str(int(np.argmax(scores))) if scores else 'author_raw')
        for v in read_jsonl(vdir/'scored.jsonl'):
            e=process_words(' '.join(v['target_reference']),' '.join(v['hypothesis']))
            assert e.insertions+e.deletions+e.substitutions==v['errors']
        important.append(vdir/'summary.json')
    for cohort,expected in [('first',54),('all',4479)]:
        ddir=M/'spatialnet_transcript_consistency'/cohort
        if (ddir/'summary.json').exists():
            d=read(ddir/'summary.json');rec=read_jsonl(ddir/'utterances.jsonl');c=d['conditions']['all']
            assert len(rec)==expected and len({r['utterance_id'] for r in rec})==expected
            assert digest(ddir/'decisions.jsonl')==d['decisions_sha256'] and digest(ddir/'utterances.jsonl')==d['results_sha256']
            assert digest('experiments/spatialnet_transcript_consistency.py')==d['scorer_sha256']
            for r in rec:assert r['stream']==int(r['distances'][1]<r['distances'][0]) and r['word_errors']==r['stream_errors'][r['stream']]
            assert sum(r['word_errors'] for r in rec)==c['selected_errors'] and sum(r['recovery_success'] for r in rec)==c['new_exact']
            important.append(ddir/'summary.json')
    for cohort,expected in [('first',54),('all',4479)]:
        root=M/'spatialnet_corpus_voice_choice';path=root/cohort
        if (path/'summary.json').exists():
            d=read(path/'summary.json');recs=read_jsonl(path/'utterances.jsonl');s=d['conditions']['all']
            assert len(recs)==expected and d['source_sha256']==digest('experiments/spatialnet_corpus_voice_scoring.py')
            assert digest(path/'utterances.jsonl')==d['results_sha256'] and digest(root/'protocol.json')==d['protocol_sha256']
            assert all(digest(f)==h for f,h in d['receipts'].items())
            assert len({r['utterance_id'] for r in recs})==expected
            reserved={r['source_utterance_id'] for session in read_jsonl('results/manifests/sessions.jsonl') if session['dataset']=='libricss' and session['split']=='test' for r in session['utterances']}
            for enrol in read(root/'development_enrollment.json').values():assert enrol['split']=='dev' and enrol['source_id'] not in reserved and digest(enrol['path'])==enrol['sha256']
            for r in recs:
                assert r['mixture_stream']==int(np.argmax(r['mixture_scores'])) and r['word_errors']==r['stream_errors'][r['mixture_stream']]
                assert r['enrollment_errors']==(r['stream_errors'][int(np.argmax(r['enrollment_scores']))] if r['enrolled'] else r['raw_errors'])
            assert sum(r['word_errors'] for r in recs)==s['mixture_errors']
            important.append(path/'summary.json')
    sr=M/'spatialnet_author_reverb'
    if (sr/'summary.json').exists():
        d=read(sr/'summary.json');tbl=pd.read_csv(sr/'scores.csv');fx=pd.read_csv(sr/'official_fixtures.csv')
        assert len(tbl)==d['source_files']==60 and len(fx)==d['challenge_fixtures']==10
        assert digest(sr/'scores.csv')==d['scores_sha256'] and digest(sr/'official_fixtures.csv')==d['fixtures_sha256']
        assert abs((fx.expected-fx.observed).abs().max()-d['challenge_max_abs_difference'])<1e-10
        for group in d['results']:
            matches=tbl[tbl.action.eq(group['action']) & tbl.room.eq(group['room'])]
            assert len(matches)==group['examples']==5 and abs(matches.SRMR.mean()-group['mean'])<1e-10
        important.append(sr/'summary.json')
    cross=M/'notsofar_matched_extractors'
    if (cross/'summary.json').exists():
        d=read(cross/'summary.json');df=pd.read_json(cross/'sources.jsonl',lines=True);cost=read_jsonl(cross/'sampler_costs.jsonl')
        assert len(cost)==10 and len(df)==d['targets']==13 and df.scene.nunique()==3 and df.crop.nunique()==5
        assert digest(cross/'sources.jsonl')==d['sources_sha256'] and digest(cross/'sampler_costs.jsonl')==d['cost_sha256']
        for row in cost:
            folder=cross/row['crop']/row['action'].removeprefix('array_')
            assert read(folder/'run.json')['steps']==400
            for i,h in enumerate(row['signal_sha256']):assert digest(folder/f'trial0_reference_s{i}.wav')==h
        for v in d['results']:
            sub={'all':df,'all_systems_emit':df[df.spatialnet.notna()],'two_active_sources':df[df.roster.eq(2)]}[v['scope']]
            a=sub[d['actions']].gt(v['threshold_dB']);assert int(a.any(axis=1).sum())==v['any'] and int(a.sum().max())==v['best']
        important.append(cross/'summary.json')
    for cohort,n in [('first',54),('all',4479)]:
        root=M/'spatialnet_thousand_updates_libricss'
        p=root/cohort/'summary.json'
        if p.exists():
            s=read(p);rows=read_jsonl(p.parent/'utterances.jsonl');a=s['conditions']['all']
            assert len(rows)==n==s['utterances'] and len({r['utterance_id'] for r in rows})==n
            assert digest(p.parent/'utterances.jsonl')==s['ledger_sha256'] and digest('experiments/spatialnet_partial_analysis.py')==s['analysis_sha256']
            assert digest(root/'model.pt')==read(root/'protocol.json')['weights']
            for f,h in s['receipts'].items():assert digest(f)==h
            for r in rows:
                errors=[]
                for sequence in r['streams']:
                    edits=process_words(' '.join(r['asr_reference']),' '.join(sequence))
                    errors.append(edits.substitutions+edits.deletions+edits.insertions)
                assert errors==r['stream_errors'] and min(errors)==r['word_errors']
                assert r['asr_hypothesis']==r['streams'][r['oracle_stream']]
            assert sum(r['raw_errors'] for r in rows)==a['raw_errors'] and sum(r['word_errors'] for r in rows)==a['separated_errors']
            assert sum(r['recovery_success'] for r in rows)==a['newly_exact'] and sum(r['previously_exact_damaged'] for r in rows)==a['newly_damaged']
            if cohort=='all':
                assert sum(r['source_seen_in_dev'] for r in rows)==946 and sum(r['initially_SC_missed'] for r in rows)==301
            important.append(p)
    for name in ['patse_replay_geometric/full_streamed/summary.json','patse_replay_geometric/full_streamed/target_angle_summary.json']:
        if (M/name).is_file():important.append(M/name)
    for split,expected in [('dev',2),('test',129)]:
        for name in ['notsofar_timed_asr','notsofar_organizer_asr']:
            base=M/name/split
            if not (base/'summary.json').exists():continue
            v=read(base/'summary.json');table=pd.read_csv(base/'meeting_scores.csv')
            assert v['table_sha256']==digest(base/'meeting_scores.csv') and v['meetings']==expected and len(v['receipts'])==expected
            if name=='notsofar_timed_asr':
                assert v['scorer_sha256']==digest('experiments/notsofar_word_attribution.py')
            else:
                assert v['source_sha256']==digest('experiments/notsofar_original_word_scorer.py')
            for sid,h in v['receipts'].items():
                folder=base/sid;receipt=folder/('word_scores.json' if name=='notsofar_timed_asr' else 'scores.json')
                assert digest(receipt)==h;rec=read(receipt)
                if name=='notsofar_timed_asr':
                    assert all(digest(folder/k)==val for k,val in rec['files'].items()) and digest(folder/'ctm.jsonl')==rec['hypothesis_sha256']
                else:assert rec['official_code_sha256']==digest('vendor/notsofar_challenge/utils/scoring.py') and digest(folder/'normalized_reference.json')==rec['normalized_ref_sha256']
            for group in v['conditions']:
                sub=table[table.profile.eq(group['profile'])];metric=group['metric']
                if name=='notsofar_timed_asr':assert sub[metric+'_errors'].sum()==group['errors'] and sub.ref_words.sum()==group['words']
                else:
                    prefix='tc' if metric=='tcpWER' else 'orc'
                    assert sub[prefix+'_errors'].sum()==group['errors'] and sub[prefix+'_words'].sum()==group['words']
            important.append(base/'summary.json')
    word_failure=M/'notsofar_word_failure'
    if (word_failure/'summary.json').exists():
        v=read(word_failure/'summary.json')
        assert digest(word_failure/'per_utterance.csv.gz')==v['matrix_sha256'] and digest(word_failure/'insertions.csv.gz')==v['insertions_sha256']
        assert v['meetings']==129 and v['code_sha256']==digest('experiments/notsofar_word_failure.py')
        pts=pd.read_csv(word_failure/'per_utterance.csv.gz')
        assert len(pts)==v['utterances'] and pts.utterance.nunique()==len(pts)
        missed=pts[~pts.baseline];actions=['baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline']
        expected=next(r for r in v['upper_bounds'] if r['condition']=='all')
        assert missed[actions].any(axis=1).sum()==expected['union'] and missed[actions].sum().max()==expected['best_fixed']
        important.append(word_failure/'summary.json')
    verified_ramc=M/'ramc_official_member_identity/complete.json'
    if verified_ramc.exists():
        a=read(verified_ramc);canonical=read(M/'beyond_der_ramc_repack/complete.json')
        assert a['compressed_bytes']==15470673657 and a['gzip_crc_verified']
        assert a['original_audio_sha256']==canonical['waveforms'] and a['original_transcript_sha256']==canonical['references']
        assert len(a['original_audio_sha256'])==43 and len(a['original_transcript_sha256'])==43
        important.append(verified_ramc)
    for block,num in [('ta',3),('eda',1)]:
        rd=M/'ramc_reference_counts'/block
        if (rd/'summary.json').is_file():
            g=read(rd/'summary.json');scores=pd.read_csv(rd/'scores.csv');roles=pd.read_csv(rd/'reference_roles.csv')
            assert all(digest(k)==v for k,v in g['inputs'].items()) and all(digest(rd/k)==v for k,v in g['files'].items())
            assert len(scores)==43*num*2 and len(roles)==43 and roles.participant_ids.eq(2).all() and roles.publisher_ids.eq(3).all()
            assert sum(g['event_text_counts'].values())==roles.event_rows.sum()==g['unattributed_events']
            assert scores.groupby(['session','profile']).first_stop.nunique().eq(1).all()
            for v in g['conditions']:
                df=scores[scores.profile.eq(v['profile']) & scores.reference.eq(v['reference'])]
                assert len(df)==43 and abs((df.first_stop-df.reference_count).abs().mean()-v['count_MAE'])<1e-9
                assert abs(df[['miss_seconds','confusion_seconds','false_alarm_seconds']].sum().sum()/df.reference_speaker_seconds.sum()-v['pooled_DER'])<1e-9
            important.append(rd/'summary.json')
    native_eda=M/'ramc_eda/complete.json'
    if native_eda.is_file():
        z=read(native_eda);src=read(verified_ramc)
        assert set(z['receipts'])==set(src['original_audio_sha256'])
        for sid,h in z['receipts'].items():
            p=native_eda.parent/(sid+'.json')
            assert digest(p)==h and read(p)['audio_sha256']==src['original_audio_sha256'][sid]
        important.append(native_eda)
    choice=M/'speaker_channel_choice'
    if (choice/'summary.json').exists():
        res=read(choice/'summary.json')
        for f,h in res['evidence'].items():assert digest(choice/f)==h
        frame=pd.read_csv(choice/'turn_decisions.csv.gz')
        assert len(frame)==4479*6 and frame.groupby('level').utterance_id.nunique().eq(4479).all()
        for v in res['profiles']:
            group=frame[frame.level.eq(v['level'])]
            assert group.recovered.sum()==v['recoveries'] and group.damaged.sum()==v['damages']
            assert group.initial_miss.sum()==301
        important.append(choice/'summary.json')
    priced=M/'speaker_channel_budget'
    if (priced/'summary.json').exists():
        res=read(priced/'summary.json'); budgets=pd.read_csv(priced/'budgets.csv')
        assert digest(priced/'purchase_ledger.jsonl')==res['ledger_sha256'] and digest(priced/'budgets.csv')==res['table_sha256']
        assert (budgets.charged_s<=budgets.budget_s+1e-6).all()
        for row in read_jsonl(priced/'purchase_ledger.jsonl'):
            a=budgets[(budgets.fraction==row['fraction'])&(budgets.policy==row['unit'])].iloc[0]
            assert sum(q['recovered'] for q in row['selected'])==a.recovered and sum(q['damaged'] for q in row['selected'])==a.damaged
            assert len(set(q['session'] for q in row['selected']))==len(row['selected'])
        important.append(priced/'summary.json')
    ablation=M/'spatialnet_representation_ablation'
    if (ablation/'figure.json').is_file():
        stats=read(ablation/'summary.json')
        prot=read(ablation/'protocol.json')
        assert len(prot['train'])==3 and len(prot['val'])==9 and not set(prot['train'])&set(prot['val'])
        assert digest(ablation/'protocol.json')==stats['protocol_sha256'] and digest('experiments/spatialnet_representation_ablation.py')==prot['code_sha256']
        predictions=pd.read_csv(ablation/'frame_predictions.csv')
        assert set(predictions.source)==set(prot['val'])
        for row in stats['probes']:
            col=row['representation']+'_'+row['readout']
            assert row['n']==len(predictions) and row['correct']==int(predictions[col].eq(predictions.concurrent).sum())
        use=read(ablation/'figure.json')
        assert use['figure_data_sha256']==digest('results/tables/spatialnet_frozen_cue_ablation.csv') and use['summary_sha256']==digest(ablation/'summary.json')
        important.extend([ablation/'summary.json',ablation/'figure.json'])
    challenge=M/'notsofar_challenge_devices'
    if (challenge/'roster_complete.json').is_file():
        v=read(challenge/'roster_complete.json');roster=read(challenge/'roster.json')
        assert digest(challenge/'roster.json')==v['roster_sha256'] and len(roster)==160
        assert len({r['session'] for r in roster})==80 and sum(len(r['input_sha256']) for r in roster)==1120
        important.append(challenge/'roster_complete.json')
    if (challenge/'summary.json').is_file():
        v=read(challenge/'summary.json');jobs=read(challenge/'diarization_complete.json')
        assert digest(challenge/'diarization_complete.json')==v['evaluation_sha256'] and len(jobs['devices'])==160
        assert all(digest(challenge/'predictions'/k/'complete.json')==h for k,h in jobs['devices'].items())
        assert digest(challenge/'device_metrics.csv')==v['per_device_sha256'] and digest(challenge/'paired_activity.csv.gz')==v['turns_sha256']
        turns=pd.read_csv(challenge/'paired_activity.csv.gz')
        for name,res in v['paired'].items():
            rows=turns[turns.baseline_prediction.eq(name)]
            assert rows.utterance_id.is_unique and len(rows)==res['utterances']
            assert int((rows.mapped_activity_recall_plaza.lt(.05)&rows.mapped_activity_recall_rockfall.ge(.5)).sum())==res['plaza_missed_rockfall_covered']
        important.append(challenge/'summary.json')
    links=M/'notsofar_device_identity'
    if (links/'summary.json').exists():
        v=read(links/'summary.json');f=pd.read_csv(links/'turns.csv.gz')
        assert len(f)==4*v['turns_per_profile'] and f.session.nunique()==80 and len(read(links/'mappings.json'))==320
        assert digest(links/'turns.csv.gz')==v['ledger_sha256'] and digest(links/'conditions.csv')==v['table_sha256']
        assert digest(links/'mappings.json')==v['mappings_sha256'] and digest(links/'protocol.json')==v['protocol_sha256']
        for z in v['all_conditions']:
            g=f[f.profile.eq(z['profile'])];c=g.fixed_identity if z['identity']=='predicted' else g.rockfall
            assert int((g.plaza.lt(.05)&c.ge(.5)).sum())==z['recovered']
            assert int((g.plaza.ge(.5)&c.lt(.5)).sum())==z['damaged']
        important.append(links/'summary.json')
    teacher_data=M/'mca_reconstructed_teacher_corpus'
    if (teacher_data/'completion.json').is_file():
        data=read(teacher_data/'completion.json');sessions={'train':set(),'dev':set()}
        assert digest(teacher_data/'protocol.json')==data['protocol_sha256']
        for key,h in data['receipts'].items():
            d=teacher_data/key; r=read(d/'complete.json')
            assert digest(d/'complete.json')==h and key==r['split']+'/'+r['session']
            assert len(r['channels'])==len(r['sha256_by_channel'])==7 and r['windows']>0
            assert all(digest(d/name)==r[field] for name,field in [('features.npz','features_sha256'),('recipe.json','recipe_sha256'),('commands.json','commands_sha256')])
            with np.load(d/'features.npz') as z:
                assert z['ivectors'].shape==(len(r['speakers']),100) and z['fbank'].shape==(r['frames'],40)
                assert z['initial_activity'].shape==(len(r['speakers']),r['frames'])
            sessions[r['split']].add(r['session'])
        assert [len(sessions[s]) for s in ('train','dev')]==[72,36] and not sessions['train']&sessions['dev']
        important.append(teacher_data/'completion.json')
    teacher=M/'mca_reconstructed_teacher'
    for first,expected in [(True,1),(False,3)]:
        d=teacher/'first_train_scene' if first else teacher
        if not (d/'completion.json').is_file():continue
        c=read(d/'completion.json')
        assert c['epochs']==len(c['history'])==expected and c['original_teacher'] is False
        assert all(np.isfinite(r['training']['BCE']) and r['training']['steps']>0 for r in c['history'])
        if first:
            assert digest(d/'one_scene.pt')==c['checkpoint_sha256'] and c['history'][0]['training']['steps']==14
        else:
            m=read(d/'teacher_manifest.json')
            assert c['independently_optimized'] and digest(d/'teacher_manifest.json')==c['teacher_manifest_sha256']
            assert digest(d/'selected.pt')==m['checkpoint_sha256'] and digest(d/'latest.pt')==c['optimizer_checkpoint_sha256']
            assert set(m['training_recording_ids'])==sessions['train']
            assert all(r['training']['windows']==1648 and r['development']['windows']==797 for r in c['history'])
        important.append(d/'completion.json')
    for split,name,n in [('dev','scores',2),('test','scores_first_pair',2),('test','scores',160)]:
        base=M/'notsofar_native_whisper'/split; d=base/name
        if not (d/'summary.json').is_file():continue
        s=read(d/'summary.json')
        assert s['devices']==len(s['scores'])==n and digest(d/'device_scores.csv')==s['table_sha256']
        assert digest(d/'same_waveform_backends.csv')==s['kaldi_comparison_sha256']
        table=pd.read_csv(d/'device_scores.csv')
        for key,files in s['scores'].items():
            sid,dev=key.split('/');where=base/key
            assert digest(where/'ctm.jsonl')==read(where/'complete.json')['word_sha256']
            assert digest(where/'word_scores.json')==files['timed']
            assert digest(base/'organizer'/dev/split/sid/'scores.json')==files['organizer']
        for v in s['conditions']:
            group=table[(table.profile==v['profile'])&(table.metric==v['metric'])]
            assert group.words.sum()==v['words'] and group.errors.sum()==v['errors']
        important.append(d/'summary.json')
    for split,name,n in [('dev','scores',2),('test','scores_first_pair',2),('test','scores',160)]:
        base=M/'notsofar_challenge_sc_nsd'/split;d=base/name
        if not (d/'summary.json').is_file():continue
        res=read(d/'summary.json');table=pd.read_csv(d/'device_metrics.csv')
        assert digest(d/'device_metrics.csv')==res['table_sha256'] and len(table)==2*n
        assert all(digest(k)==v for k,v in res['sources'].items())
        for key,h in res['receipts'].items():
            sid,device=key.split('/');fg=base/key
            assert digest(fg/'words/word_scores.json')==h['word_timed'] and digest(base/'organizer'/device/split/sid/'scores.json')==h['official']
            assert all(digest(fg/k)==v for k,v in read(fg/'complete.json')['files'].items())
        for v in res['profiles']:
            g=table[table.profile.eq(v['profile'])]
            assert g.organizer_words.sum()==v['reference_words'] and abs(g.organizer_errors.sum()/g.organizer_words.sum()-v['organizer_tcpWER'])<1e-12
            assert abs((g.miss_s.sum()+g.fa_s.sum()+g.confusion_s.sum())/g.ref_s.sum()-v['DER'])<1e-10
        important.append(d/'summary.json')
    for split,total in [('dev',6),('test',54)]:
        base=M/'mca_five_epoch_local_teacher'/split
        for cohort,expected in [('failure_first',1),('failure_all',total)]:
            d=base/cohort
            if not (d/'summary.json').is_file():continue
            v=read(d/'summary.json');df=pd.read_json(d/'turns.jsonl.gz',lines=True)
            assert len(df)==v['turns'] and df.session.nunique()==expected and df.utterance_id.is_unique
            assert digest(d/'turns.jsonl.gz')==v['turns_sha256'] and digest(d/'training_cost.csv')==v['cost_sha256']
            assert int((df.before_recall.lt(.05)&df.mapped_activity_recall.ge(.5)).sum())==v['recovered']
            assert int((df.before_recall.ge(.5)&df.mapped_activity_recall.lt(.5)).sum())==v['damaged']
            important.append(d/'summary.json')
        effects=base/'failure_all/condition_effects.json'
        if effects.is_file():
            e=read(effects);t=pd.read_csv(effects.parent/'recording_adaptation.csv')
            assert e['records_sha256']==digest(effects.parent/'recording_adaptation.csv')
            assert e['source_sha256']==digest(base/'summary.json') and e['turns_sha256']==digest(effects.parent/'summary.json')
            assert len(t)==e['recordings']==total and set(t.session)==set(e['nist']) and t.epochs.eq(5).all()
            assert int(t.delta_pp.gt(0).sum())==e['worsened'] and int(t.delta_pp.lt(0).sum())==e['improved']
            assert abs(t.training_s.sum()-e['total_training_s'])<1e-6
            assert abs((t.delta_pp*t.reference_s).sum()/t.reference_s.sum()-e['pooled_delta_pp'])<1e-8
            for row in t.itertuples():
                for state in ['before','after']:
                    official=e['nist'][row.session][state]
                    den=official['reference_speaker_seconds']
                    rate=sum(official[k] for k in ['miss_seconds','confusion_seconds','false_alarm_seconds'])/den
                    assert abs(rate-getattr(row,state))<.00005
            important.append(effects)
    counting=M/'mmau_speaker_count'
    if (counting/'summary.json').is_file():
        x=read(counting/'summary.json');df=pd.read_csv(counting/'questions.csv')
        assert digest(counting/'questions.csv')==x['cohort_scores_sha256'] and digest(counting/'eend.jsonl')==x['native_predictions_sha256']
        assert df.id.nunique()==29 and len(df)==145 and not df.duplicated(['id','model']).any()
        for r in x['groups']:
            g=df[df.model.eq(r['model'])]
            if r['cohort']!='all':g=g[g.truncated.eq(r['cohort']=='truncated')]
            assert len(g)==r['n'] and r['correct']==g.reference_count.eq(g.estimated_count).sum()
        important.append(counting/'summary.json')
    for split,name,n in [('dev','scores',2),('test','scores_first_pair',2),('test','scores',160)]:
        base=M/'notsofar_challenge_nsd_spatial'/split;d=base/name
        if not (d/'summary.json').is_file():continue
        v=read(d/'summary.json');df=pd.read_csv(d/'device_metrics.csv')
        assert len(df)==v['devices']==len(v['receipts'])==n
        assert v['table_sha256']==digest(d/'device_metrics.csv') and df.words.sum()==v['reference_words'] and df.errors.sum()==v['word_errors']
        for k,rec in v['receipts'].items():
            sid,dev=k.split('/');sdir=base/k
            assert digest(sdir/'complete.json')==rec['activity'] and digest(sdir/'words/word_scores.json')==rec['timed']
            assert digest(base/'organizer'/dev/split/sid/'scores.json')==rec['official']
            assert len(read(sdir/'input.json')['ordered_hashes'])==7
            assert all(digest(sdir/path)==h for path,h in read(sdir/'complete.json')['files'].items())
        important.append(d/'summary.json')
    for cohort,n in [('dev/scores',2),('test/scores_first_pair',2),('test/scores',160)]:
        droot=M/'notsofar_device_adaptation'/cohort
        if (droot/'support.json').is_file():
            support=read(droot/'support.json');co=read(droot/'synthesis.json')
            assert len(co['rows'])==len(support['rows'])==len(co['receipts'])==n
            assert support['source_sha256']==digest(droot/'synthesis.json')
            for key,h in co['receipts'].items():
                src=droot.parent/key/'synthesis';result=read(src/'complete.json')
                assert digest(src/'complete.json')==h and all(digest(src/k)==v for k,v in result['files'].items())
                assert result['eligible_native_mixtures']<=result['mixtures'] and result['eligible_seconds']<=result['rendered_seconds']
            important.append(droot/'support.json')
        if (droot/'KD.json').is_file():
            kd=read(droot/'KD.json');assert kd['devices']==n and len(kd['rows'])==kd['adapted_devices']
            for key,h in kd['receipts'].items():
                folder=droot.parent/key/'adapted';rec=read(folder/'complete.json')
                assert digest(folder/'complete.json')==h and all(digest(folder/k)==v for k,v in rec['files'].items())
                if rec['status']=='scored_five_epochs':
                    assert rec['training_examples']==rec['windows']*5 and rec['epochs']==5
                    assert rec['full_optimizer_sha256']==read(folder/'training_completion.json')['checkpoint_sha256']
                    assert all(abs(m[k]-v)<=.005001 for m in read(folder/'metrics.json').values() for k,v in m['nist'].items())
            important.append(droot/'KD.json')
        folder=M/'notsofar_channel_fusion'/cohort
        if not (folder/'summary.json').is_file():continue
        d=read(folder/'summary.json');df=pd.read_csv(folder/'device_scores.csv')
        assert d['devices']==n==len(d['receipts']) and digest(folder/'device_scores.csv')==d['table_sha256']
        for key,h in d['receipts'].items():
            run=folder.parent/key;assert digest(run/'complete.json')==h
            assert all(digest(run/k)==v for k,v in read(run/'complete.json')['files'].items())
            for i in range(7):
                ch=run/f'ch{i}';assert all(digest(ch/k)==v for k,v in read(ch/'complete.json')['files'].items())
        for r in d['profiles']:
            z=df[df.profile.eq(r['profile'])]
            assert len(z)==n and abs(z.word_errors.sum()/z.words.sum()-r['tcpWER'])<1e-10
            assert abs((z.miss_s.sum()+z.fa_s.sum()+z.cf_s.sum())/z.ref_s.sum()-r['DER'])<1e-10
        important.append(folder/'summary.json')
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        folder=Path('results/recovery_oracle/notsofar_native_actions')/cohort
        if not (folder/'summary.json').exists():continue
        d=read(folder/'summary.json')
        assert all(digest(p)==h for p,h in d['inputs'].items())
        assert digest(folder/'initial_misses.csv.gz')==d['matrix_sha256']
        mat=pd.read_csv(folder/'initial_misses.csv.gz',index_col=[0,1,2])
        assert mat.index.is_unique and len(mat)==d['initially_missed'] and len(mat.columns)==15
        assert int(mat.any(axis=1).sum())==d['any_action']
        assert int((mat.any(axis=1)&~mat[d['dev_fixed']]).sum())==d['oracle_gap_vs_dev_recoveries']
        for a in d['actions']:
            assert int(mat[a['action']].sum())==a['recovered']
        for key,h in d['receipts'].items():
            local=folder/key;assert digest(local/'complete.json')==h
            assert all(digest(local/p)==sha for p,sha in read(local/'complete.json')['files'].items())
        if (folder/'figure.json').exists():assert read(folder/'figure.json')['summary_sha256']==digest(folder/'summary.json')
        important.append(folder/'summary.json')
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        root=M/'notsofar_adapted_separation'
        p=root/cohort/'summary.json'
        if not p.is_file():continue
        d=read(p)
        assert len(d['rows'])==len(d['receipts'])
        for r in d['rows']:
            key=r['session']+'/'+r['device']
            run=root/cohort.split('/')[0]/key
            z=read(run/'complete.json')
            assert digest(run/'complete.json')==d['receipts'][key]
            assert all(digest(run/n)==v for n,v in z['files'].items())
            assert z['max_raw_roundtrip_error']<=2e-5 and z['windows']>0 and z['streams']>0
            assert r['raw_errors']==sum(r['organizer']['raw'][k] for k in ['sub','ins','delete'])
            assert r['enhanced_errors']==sum(r['organizer']['enhanced'][k] for k in ['sub','ins','delete'])
            turns=pd.read_csv(run/'turn_word_transitions.csv')
            assert len(turns)==r['turns'] and int(turns.lexically_gained.sum())==r['newly_all_words']
            assert int(turns.lexically_damaged.sum())==r['damaged_all_words']
        important.append(p)
        paired=M/'notsofar_joint_checkpoint'/cohort/'summary.json'
        if paired.is_file():
            comparison=read(paired)
            assert comparison['source_sha256']==digest(p) and comparison['devices']==len(d['rows'])
            for r in comparison['rows']:
                folder=M/'notsofar_joint_checkpoint'/cohort.split('/')[0]/r['recording']
                run=read(folder/'complete.json')
                assert digest(folder/'complete.json')==comparison['receipts'][r['recording']]
                assert all(digest(folder/n)==h for n,h in run['checksums'].items())
                assert run['raw_roundtrip_max']<=2e-5
                assert r['joint_errors']==r['joint_substitutions']+r['joint_deletions']+r['joint_insertions']
                assert r['unique_early']+r['unique_joint']+r['shared_gains']==r['oracle_gains']
                assert r['raw_to_joint_gains']==r['unique_joint']+r['shared_gains']
            important.append(paired)
        risk=Path('results/failure_analysis/notsofar_separated_words')/cohort/'summary.json'
        if risk.is_file():
            v=read(risk)
            assert v['parent_sha256']==digest(p) and v['devices']==len(d['rows'])
            if v['devices']:
                assert all(digest(f)==h for f,h in v['mapping_source_hashes'].items())
                assert digest(risk.parent/'words.jsonl.gz')==v['details_sha256']
                assert digest(Path('results/tables')/(v['figure']+'.csv'))==v['table_sha256']
                for r in v['rows']:
                    assert all(0<=r[k]<=r['all_insertions'] for k in ('no_reference_speech','unmapped_identity','different_active_speaker_only','other_stream_same_word'))
                    assert r['no_reference_speech']+r['different_active_speaker_only']<=r['all_insertions']
            important.append(risk)
        calibration=Path('results/failure_analysis/notsofar_word_consistency')/cohort/'summary.json'
        if calibration.is_file():
            v=read(calibration)
            assert v['source_sha256']==digest(p)
            if v['status']=='measured':
                assert digest(calibration.parent/'words.csv.gz')==v['tokens_sha256']
                assert sum(b['words'] for b in v['calibration'])==v['scored_words']
                assert abs(sum(b['words']*b['observed'] for b in v['calibration'])-v['insertions'])<1e-8
                assert 0<=v['Brier']<=1 and 0<=v['constant_dev_Brier']<=1
                assert digest(Path('results/failure_analysis/notsofar_word_consistency/dev/scores/model.json'))==v['fit_sha256']
            important.append(calibration)
            available=calibration.parent/'available_streams.json'
            if available.is_file():
                q=read(available)
                assert q['parent_sha256']==digest(calibration) and q['original_policy_words_unchanged']==v['scored_words']
                assert q['original_policy_words_unchanged']<=q['scored_words']<=q['retained_words']
                assert digest(available.parent/'available_streams.csv.gz')==q['table_sha256']
                important.append(available)
        case=Path('results/failure_analysis/notsofar_separated_words')/cohort/'case.json'
        if case.is_file():
            q=read(case)
            assert q['source_sha256']==digest(p)
            if q['status']=='measured':
                assert digest(case.parent/'case_arrays.npz')==q['arrays_sha256']
                assert digest(Path('results/tables')/(q['figure']+'.csv'))==q['table_sha256']
            important.append(case)
    nf=Path('data_external/mca_near_field')
    if (nf/'schedule.json').is_file():
        q=read(nf/'schedule.json');assert q['samples']>=700*3600*16000 and q['catalog_sha256']==digest(nf/'catalog.json')
        source=read(nf/'catalog.json')['sources'];ids={s['utterance_id'] for s in source};rooms=samples=0
        assert len(ids)==len(source) and all('/train_set/' in s['file'] for s in source)
        for name,h in q['round_receipts'].items():
            cp=nf/name;v=read(cp);table=cp.with_name(cp.name.replace('.receipt.json','.gz'))
            assert digest(cp)==h and digest(table)==v['sha256']
            samples+=v['samples'];rooms+=v['rooms']
        assert samples==q['samples'] and rooms==q['rooms']
        important.append(nf/'schedule.json')
        if (nf/'native_audio.json').is_file():
            d=read(nf/'native_audio.json');clips=set();idx={s['file']:s['sha256'] for s in source}
            for f,h in d['source_receipts'].items():
                cp=nf/'source_receipts'/(idx[f]+'.json');assert digest(cp)==h
                for uid,c in read(cp)['clips'].items():
                    assert digest(nf/'solo'/(uid+'.wav'))==c;clips.add(uid)
            assert clips==ids and len(clips)==d['train_sources']
            important.append(nf/'native_audio.json')
        room=M/'mca_near_field/first_room.json'
        if room.is_file():
            probe=read(room);first=read(room.parent/'rounds/0000/0000.json')
            assert first['samples']==probe['samples'] and len(first['waveform_sha256'])==len(first['speakers'])+1
            for filename,h in first['waveform_sha256'].items():assert digest(room.parent/'example'/filename)==h
            important.append(room)
            round_zero=room.parent/'round_0000.json'
            if round_zero.is_file():
                r=read(round_zero);parent=room.parent/'rounds/0000'
                assert r['rooms']==len(r['receipts']) and r['samples']==sum(read(parent/n)['samples'] for n in r['receipts'])
                assert all(digest(parent/n)==h for n,h in r['receipts'].items())
                important.append(round_zero)
            replay=room.parent/'original_replay.json'
            if replay.is_file():
                repeated=read(replay)
                assert repeated['parent_sha256']==digest(room.parent/'rounds/0000/0000.json')
                assert repeated['files']==first['waveform_sha256']
                assert repeated['build_sha256']==digest('results/logs/jsalt_nf_build.json')
                important.append(replay)
    wearer_inputs=Path('data_external/notsofar_close_talk/matched_audio.json')
    if wearer_inputs.is_file():
        v=read(wearer_inputs)
        assert digest(wearer_inputs.parent/'speaker_turns.csv.gz')==v['roster_sha256']
        for n,z in v['files'].items():assert digest(wearer_inputs.parent/n)==z['sha256']
        important.append(wearer_inputs)
        for cohort in v['cohorts']:
            p=Path('results/failure_analysis/notsofar_wearer_reference')/cohort/'summary.json'
            if not p.is_file():continue
            r=read(p);t=pd.read_csv(p.parent/'words.csv.gz')
            assert r['wearer_sources_sha256']==digest(wearer_inputs) and r['table_sha256']==digest(p.parent/'words.csv.gz')
            assert len(t)==r['records'] and t.exclusion.isna().sum()==r['eligible']
            assert sum(z['tokens'] for z in r['groups'])==r['eligible']*2
            for c in ['enhanced_wearer','raw_wearer','enhanced_strongest_other','raw_strongest_other']:
                assert t.loc[t.exclusion.isna(),c].between(0,1).all()
            important.append(p)
    roster=Path('data_external/mca_joint_context/inventory/summary.json')
    if roster.is_file():
        manifest=read(roster)
        table=roster.parent/'original_scenes.csv'
        assert digest(table)==manifest['table_sha256']
        scenes=pd.read_csv(table,dtype={'scene':str})
        sets={}
        assert len(manifest['shard_receipts'])==999
        for name,checksum in manifest['shard_receipts'].items():
            assert digest(roster.parent/name)==checksum
        for split,rows in scenes.groupby('split'):
            stats=manifest['splits'][split]
            assert rows.scene.is_unique and len(rows)==stats['scenes']
            assert rows.shard.nunique()==stats['shards'] and rows.samples.sum()==stats['samples']
            assert abs(stats['hours']-rows.samples.sum()/(16000*3600))<1e-8
            sets[split]=set(rows.scene)
        assert sorted(sets['train']&sets['val'])==manifest['scene_ids_in_both_splits']
        important.extend([roster,table])
    joint=M/'mca_joint_original_crops'
    if (joint/'summary.json').is_file():
        v=read(joint/'summary.json')
        assert v['epochs']==len(v['epochs_sha256'])==20 and v['updates']==20*v['train_windows']
        assert v['minimum_mask_to_activity_gradient']>0 and v['validation_windows']>0
        assert all(digest(joint/'training'/n)==h for n,h in v['epochs_sha256'].items())
        assert digest(joint/'joint_final.pt')==v['checkpoint_sha256']
        important.append(joint/'summary.json')
        if (joint/'source_evaluation.json').is_file():
            z=read(joint/'source_evaluation.json')
            assert z['weights_sha256']==v['checkpoint_sha256'] and z['formula_training_sha256']==digest(joint/'summary.json')
            assert z['targets']>0 and z['windows']==v['validation_windows']
            assert digest(Path('results/tables')/(z['figure']+'.csv'))==z['table_sha256']
            important.append(joint/'source_evaluation.json')
    long=M/'mca_joint_long_context'
    if (long/'source_evaluation.json').is_file():
        q=read(long/'source_evaluation.json');v=read(long/'summary.json')
        assert v['epochs']==20 and v['updates']==20*v['train_windows'] and v['minimum_mask_to_nsd_gradient']>0
        assert digest(long/'final_weights.pt')==v['weights_sha256'] and q['training_sha256']==digest(long/'summary.json')
        for n,h in v['epoch_sha256'].items():assert digest(long/'epochs'/n)==h
        table=Path('results/tables')/(q['figure']+'.csv')
        assert digest(table)==q['table_sha256'] and len(pd.read_csv(table))==3*q['targets'] and q['worst_roundtrip']<2e-5
        important.extend([long/'summary.json',long/'source_evaluation.json'])
    for phase in ['available_pair','all']:
        root=M/'beyond_der_ami_eda'
        p=root/phase/'summary.json'
        if not p.is_file():continue
        d=read(p);table=pd.read_csv(p.parent/'meetings.csv')
        assert digest(p.parent/'meetings.csv')==d['table_sha256']
        assert len(table)==len(d['receipts']) and table.groupby('meeting').channel.nunique().eq(2).all()
        for key,sha in d['receipts'].items():
            r=read(root/key/'complete.json')
            assert digest(root/key/'complete.json')==sha
            assert all(digest(root/key/name)==h for name,h in r['files'].items())
            scores=read(root/key/'metrics.json')
            assert max(abs(scores[k]-v) for k,v in scores['nist'].items())<=.005001
        for r in d['rows']:
            g=table[table.channel.eq(r['channel'])]
            assert len(g)==r['meetings'] and g.turns.sum()==r['reference_turns']
            assert abs(g.eda_error_s.sum()/g.ref_s.sum()-r['EDA_DER'])<1e-9
        important.append(p)
    demo=M/'patse_author_activity'
    if (demo/'summary.json').is_file():
        d=read(demo/'summary.json');assert digest('experiments/patse_author_activity.py')==d['driver_sha256']
        assert d['validated_patse_streams']==3 and d['streams']==15 and len(d['source_sha256'])==16
        for name,sha in d['source_sha256'].items():assert digest(Path('data_external/patse_teidan_demo')/name)==sha
        for name,sha in d['hashes'].items():assert digest(demo/name)==sha
        for s in d['stats']:assert np.isclose(sum(s['active_'+str(k)+'_s'] for k in range(4)),d['common_seconds'])
        important.append(demo/'summary.json')
    part=M/'phasecoder_rsl_test/recovered_first60/completion.json'
    if part.is_file():
        d=read(part)
        assert len(d['receipts'])==d['recordings']==60
        for name,sha in d['receipts'].items():assert digest(part.parent.parent/name/'complete.json')==sha
        important.append(part)
    policy=LOG/'hour_scale_training_policy.json'
    if policy.is_file():
        v=read(policy);active=read(v['active']);deferred=read(v['deferred'])
        ids={j['name'] for j in active};off={j['name'] for j in deferred['model_jobs']}
        restored=set()
        target_cost=M/'mca_five_epoch_local_teacher/cohort_cost_at_first_recording.json'
        if target_cost.is_file():
            cost=read(target_cost)
            for row in cost['rows']:
                split=row['split'];first=target_cost.parent/split/'000'
                assert digest(first/'training_epochs.json')==row['original_epoch_sha256']
                assert np.isclose(sum(x['seconds'] for x in read(first/'training_epochs.json')),row['first_recording_loop_s'])
                assert sum(row['examples_per_recording'].values())-row['first_recording_examples']==row['additional_examples']
                for idx,sha in row['feature_inventory_sha256'].items():
                    assert digest(M/'mca_session_enrolled_features'/split/idx/'summary.json')==sha
            restored={'mca_adapt_dev_all','mca_turns_dev_all','mca_changes_dev_all','mca_adapt_test_all','mca_turns_test_all','mca_changes_test_all','publication_local_KD'}
            assert restored<=ids
            important.append(target_cost)
        device_cost=M/'notsofar_device_adaptation/measured_device_training_time.json'
        if device_cost.is_file():
            cost=read(device_cost)
            assert len(cost['observations'])==4 and digest('experiments/notsofar_adaptation_time.py')==cost['code_sha256']
            for row in cost['observations']:
                assert digest(row['epochs_file'])==row['epochs_sha256']
                epochs=read(row['epochs_file'])
                assert len(epochs)==5 and sum(r['examples'] for r in epochs)==row['examples']
                assert np.isclose(sum(r['seconds'] for r in epochs),row['seconds'])
            followup={'notsofar_device_synthesis_full','notsofar_device_synthesis_full_support','publication_notsofar_device_synthesis_full',
                      'notsofar_device_kd_full','publication_notsofar_device_kd_full','native_actions_full','native_actions_full_figure','publication_native_actions_full',
                      'notsofar_adapted_separation_full','notsofar_separation_damage_full','publication_notsofar_adapted_separation_full'}
            assert followup<=ids
            restored.update(followup);important.append(device_cost)
        assert not ids.intersection(off) and off|restored==set(v['deferred_jobs'])
        assert {'spatialnet_training','spatialnet_large_full','patse_corpus_pass'}<=off
        source=read(v['renderer_receipt'])
        assert source['rooms']==len(source['room_receipts']) and np.isclose(source['hours'],source['samples']/57600000)
        assert all(digest(p)==h for p,h in source['room_receipts'].items())
        budget=read(v['bounded_training']);assert budget['maximum_wall_seconds']==3600
        assert next(j for j in active if j['name']=='mca_training_nf_joint')['argv'][-2:]==['scripts.bounded_training',v['bounded_training']]
        important.extend([policy,Path(v['renderer_receipt'])])
    timing=M/'spatialnet_training_timing/summary.json'
    if timing.is_file():
        d=read(timing);table=Path('results/tables/spatialnet_training_intervals.csv')
        assert digest(table)==d['table_sha256']
        times=pd.read_csv(table)
        for k in d['groups']:
            rows=times[times.profile==k['profile']]
            assert len(rows)==k['intervals'] and rows.steps.sum()==k['updates']
            assert np.isclose(rows.wall_seconds.sum(),k['wall_seconds'])
        important.append(timing)
    fixed_word=Path('results/recovery_oracle/notsofar_fixed_word_identity/summary.json')
    proj=M/'notsofar_device_adaptation/first_pair_inference_cost.json'
    if proj.is_file():
        d=read(proj)
        assert d['devices']==160 and d['remaining_devices']==158 and d['meetings']==80
        for p,sha in d['sources'].items():assert digest(p)==sha
        for r in d['stages']:
            assert np.isclose(r['projected_remaining_seconds'],r['sampled_seconds']*r['remaining_work_seconds']/r['sampled_work_seconds'])
        important.append(proj)
    for n in (10,80):
        base=M/'notsofar_native_whisper/test'
        p=base/f'timing_{n}_meetings/summary.json'
        if p.is_file():
            v=read(p);df=pd.read_csv(p.parent/'devices.csv')
            assert len(df)==2*n and df.meeting.nunique()==n and df.groupby('meeting').size().eq(2).all()
            assert digest(p.parent/'devices.csv')==v['table_sha256'] and len(v['receipts'])==2*n
            assert all(digest(base/key/'complete.json')==h for key,h in v['receipts'].items())
            assert np.isclose(v['ASR_RTF'],df.asr_s.sum()/df.input_s.sum()) and np.isclose(v['projected_remaining_s'],v['ASR_RTF']*v['remaining_input_s'])
            important.append(p)
    cdir=M/'phasecoder_rsl_test/confidence'
    if (cdir/'summary.json').is_file():
        d=read(cdir/'summary.json')
        assert digest(cdir/'per_frame.csv.gz')==d['frames_sha256'] and digest(cdir/'policies.csv')==d['policies_sha256']
        assert digest('experiments/rsl_confidence_verification.py')==d['code_sha256']
        frames=pd.read_csv(cdir/'per_frame.csv.gz')
        assert len(frames)==d['frames']==12220 and frames.recording.nunique()==d['recordings']==80
        assert not frames.duplicated(['recording','frame']).any()
        for row in d['policies']:
            assert row['correct']-frames.raw_correct.sum()==row['gained']-row['lost']
        for row in d['calibration']:
            emitted=frames[frames[row['mode']+'_emitted']]
            assert len(emitted)==row['emitted'] and np.isclose(row['Brier'],((emitted[row['mode']+'_correct']-emitted[row['mode']+'_confidence'])**2).mean())
        important.append(cdir/'summary.json')
    cprofile=M/'phasecoder_rsl_test/channel_subsets/native_compute.json'
    if cprofile.is_file():
        d=read(cprofile)
        assert digest('experiments/rsl_subset_compute.py')==d['code_sha256']
        assert {(r['channels'],r['batch']) for r in d['rows']}=={(n,b) for n in (2,3,4) for b in (1,16)}
        assert all(r['XLA_flops']>0 and len(r['warm_seconds'])==7 and max(r['full_head_max_abs'].values())<1e-4 for r in d['rows'])
        important.append(cprofile)
    subset_dir=M/'phasecoder_rsl_test/channel_subsets'
    if (subset_dir/'unavailable_singletons.json').is_file():
        s=read(subset_dir/'unavailable_singletons.json')
        assert set(s['nonfinite_elements'])=={'1','2','3','4'} and all(all(q>0 for q in v.values()) for v in s['nonfinite_elements'].values())
        assert digest('vendor/phasecoder/phasecoder_jax/phasecoder_model.py')==s['geometry_code_sha256']
        important.append(subset_dir/'unavailable_singletons.json')
    subset_scores=subset_dir/'scores/summary.json'
    paired_gain=subset_dir/'gain_interaction/summary.json'
    if paired_gain.is_file():
        d=read(paired_gain);fp=paired_gain.parent/'recording_scores.csv';reg=paired_gain.parent/'protocol.json'
        assert digest(fp)==d['records_sha256'] and digest(reg)==d['protocol_sha256']
        assert read(reg)['code_sha256']==digest('experiments/rsl_gain_channel_interaction.py')
        obs=pd.read_csv(fp,dtype={'subset':str})
        assert len(obs)==80*5 and obs.recording.nunique()==d['recordings']==80
        for key,sha in d['receipts'].items():assert digest(paired_gain.parent/key/'complete.json')==sha
        for v in d['rows']:
            rows=obs[obs.subset==v['subset']]
            assert rows.active.sum()==v['active']==12220 and np.isclose(rows.scaled_correct.sum()/v['active'],v['common_peak'])
            assert int(rows.gained.sum()-rows.lost.sum())==int(rows.scaled_correct.sum()-rows.raw_correct.sum())
        important.append(paired_gain)
    if subset_scores.is_file():
        d=read(subset_scores);folder=subset_scores.parent
        assert digest(folder/'decisions.csv.gz')==d['decisions_sha256'] and digest(folder/'recordings.csv')==d['table_sha256']
        assert digest(folder/'oracle.csv')==d['oracle_sha256'] and digest(subset_dir/'inference_complete.json')==d['roster_sha256']
        table=pd.read_csv(folder/'recordings.csv',dtype={'subset':str})
        assert table.recording.nunique()==d['recordings']==80 and len(d['subsets'])==11
        for row in d['subsets']:
            g=table[table.subset==row['subset']]
            assert g.correct.sum()==row['correct'] and g.active.sum()==d['frames']==12220 and g.gained.sum()-g.lost.sum()==row['correct']-d['full_correct']
        assert d['full_correct']<=d['best_fixed_correct']<=d['recording_oracle']<=d['frame_oracle']<=d['frames']
        important.append(subset_scores)
    for cohort in ('2100','paired'):
        cdir=M/'spatialnet_intermediate_dev'/('condition_'+cohort)
        if (cdir/'summary.json').is_file():
            c=read(cdir/'summary.json');df=pd.read_csv(cdir/'utterances.csv')
            assert c['turns']==len(df)==544 and df.utterance_id.is_unique and df.session.nunique()==6
            assert digest(cdir/'utterances.csv')==c['turns_sha256'] and digest(cdir/'conditions.csv')==c['conditions_sha256']
            assert all(digest(p)==h for p,h in c['source_hashes'].items()) and df.reference_words.sum()==c['reference_words']==10798
            for step in c['steps']:
                assert df[str(step)].sum()==read(cdir.parent/str(step)/'summary.json')['word_errors']
            important.append(cdir/'summary.json')
    original_epoch=M/'spatialnet_full_source_recovery/epoch_001.json'
    if original_epoch.is_file():
        from evaluation.validation_contract import require_session0_asr
        e=read(original_epoch);v=read(original_epoch.parent/'validation_001.json')
        require_session0_asr(v)
        assert e['updates']==10000 and e['epoch']==1 and e['checkpoint_sha256']==v['checkpoint_sha256']==digest(original_epoch.with_suffix('.pt'))
        assert np.isclose(e['validation_WER'],v['word_errors']/v['reference_words'])
        important.append(original_epoch)
    test_one=original_epoch.parent/'test_epoch_001/completion.json'
    if test_one.is_file():
        v=read(test_one);d=test_one.parent
        assert v['supervised_epoch']==1 and v['checkpoint_kind']=='spatialnet_supervised_epoch' and v['checkpoint_sha256']==read(original_epoch)['checkpoint_sha256']
        assert v['utterances']==4479 and v['recordings']==54 and v['protocol_sha256']==digest(d/'protocol.json')
        assert v['paired_word_recovery_sha256']==digest(d/'paired_word_recovery.jsonl')
        for k,g in v['results'].items():
            rows=read_jsonl(d/(k+'.jsonl'))
            assert len(rows)==4479 and len({r['utterance_id'] for r in rows})==len(rows) and len({r['session'] for r in rows})==54
            assert digest(d/(k+'.jsonl'))==g['predictions_sha256'] and sum(r['word_errors'] for r in rows)==g['word_errors']
            assert sum(r['reference_words'] for r in rows)==g['reference_words'] and np.isclose(g['WER'],g['word_errors']/g['reference_words'])
        important.append(test_one)
    missed=Path('results/failure_analysis/beyond_der_missed_speakers')
    if (missed/'summary.json').is_file():
        receipt=read(missed/'summary.json')
        assert digest(missed/'speakers.csv')==receipt['table_sha256']
        assert digest(missed/'paired_crowded.csv')==receipt['paired_sha256']
        assert digest('experiments/beyond_der_missed_speakers.py')==receipt['code_sha256']
        source=pd.read_csv(missed/'speakers.csv')
        assert len(source)==4684 and not source.duplicated(['dataset','session','speaker','profile']).any()
        assert np.allclose(source.speech_s,source.overlap_s+source.solo_correct_s+source.solo_other_id_s+source.solo_silent_s)
        assert np.array_equal(source.paper_miss,(source.correct_s/source.speech_s)<.05)
        for change in pd.read_csv(missed/'paired_crowded.csv').itertuples():
            matrix=source[(source.dataset==change.dataset)&source.total_speakers.between(5,8)].pivot(
                index=['session','speaker'],columns='profile',values='paper_miss')
            assert len(matrix)==change.speaker_recordings
            assert (matrix.baseline & ~matrix[change.profile]).sum()==change.no_longer_below_5pct
            assert (~matrix.baseline & matrix[change.profile]).sum()==change.newly_below_5pct
        for file,h in receipt['inputs'].items():
            assert digest(file)==h
        important.append(missed/'summary.json')
    for profile in ('gated_duration','hybrid_duration'):
        out=M/'beyond_der_local_loss_comparison'/profile
        if (out/'scores/summary.json').is_file():
            study=read(out/'scores/summary.json')
            assert read(out/'complete.json')['optimizer_steps']==2400 and study['profile']==profile
            assert digest(out/'scores/nist/summary.json')==study['nist_sha256']
            assert read(out/'scores/nist/summary.json')['conditions']==183
            assert digest(out/'scores/scores.csv')==study['score_table_sha256']
            assert digest(out/'scores/per_recording.csv')==study['table_sha256']
            assert len(pd.read_csv(out/'scores/per_recording.csv'))==3*183
            important.append(out/'scores/summary.json')
        if (out/'mcorec/summary.json').is_file():
            native=read(out/'mcorec/summary.json')
            assert native['profile']==profile and not native['control_parity']
            assert digest(out/'mcorec/protocol.json')==native['protocol_sha256']
            assert digest(out/'mcorec/sessions.csv')==native['table_sha256']
            totals=pd.read_csv(out/'mcorec/sessions.csv')
            dev=totals[totals.split=='dev']
            test=totals[totals.split=='test']
            assert len(dev)==dev.session.nunique()==native['development']['recordings']==25
            assert len(test)==test.session.nunique()==native['test']['recordings']==67
            assert int(dev.turns.sum())==native['development']['turns']==8535
            assert test.DER.isna().all() and int((test.first_stop==test.target_participants).sum())==native['test']['roster_matches']
            for row in totals.itertuples():
                assert digest(out/'mcorec'/row.split/row.session/'complete.json')==row.receipt_sha256
            important.append(out/'mcorec/summary.json')
    for update in (1000,2100):
        dev_ck=M/'spatialnet_intermediate_dev'/str(update)/'summary.json'
        if dev_ck.is_file():
            d=read(dev_ck);reg=read(dev_ck.parent/'protocol.json')
            assert digest(dev_ck.parent/'protocol.json')==d['protocol_sha256']
            from experiments.spatialnet_intermediate_dev import INITIAL_HASH, INITIAL_RUNNER
            current_runner=digest('experiments/spatialnet_intermediate_dev.py')
            if reg['code_sha256'] != current_runner:
                assert reg['code_sha256']==INITIAL_HASH==digest(INITIAL_RUNNER)
            assert d['recordings']==6
            rows=[]
            for name,sha in d['groups'].items():
                assert digest(dev_ck.parent/name)==sha
                batch=read(dev_ck.parent/name)
                if 'runner_sha256' in batch:
                    assert batch['runner_sha256']==current_runner
                    assert batch['separator_cpu_threads']==(3 if name=='group_0000.json' else 4)
                else:
                    assert reg['code_sha256']==INITIAL_HASH
                assert {v['utterance_id']:v['input_sha256'] for v in batch['audio']}=={v['utterance_id']:reg['inputs'][v['utterance_id']] for v in batch['utterances']}
                rows.extend(batch['utterances'])
            assert len(rows)==d['utterances']==len(reg['inputs'])==544 and d['update']==update
            assert sum(v['word_errors'] for v in rows)==d['word_errors'] and sum(v['reference_words'] for v in rows)==d['reference_words']==10798
            important.append(dev_ck)
    replay=Path('results/logs/spatialnet_2100_independent_replay.json')
    if replay.is_file():
        r=read(replay)
        assert r['verifier_sha256']==digest('scripts/verify_spatialnet_dev_replay.py')
        assert r['resumed_runner_sha256']==digest('experiments/spatialnet_intermediate_dev.py')
        run=M/'spatialnet_intermediate_dev/2100'
        assert r['summary_sha256']==digest(run/'summary.json')
        assert r['annotation_rows']=={'dev':544,'test':4479}
        assert r['word_edits']==read(run/'summary.json')['word_errors'] and r['rescored_utterances']==544
        assert r['reference_words']==10798 and r['WER']==r['word_edits']/r['reference_words']
        assert [x['matched_separator_threads'] for x in r['replayed']]==[3,4]
        for x in r['replayed']:
            assert len(x['output_sha256'])==2 and x['utterance']==x['native_decoder_replay']['utterance_id']
        important.append(replay)
    support=Path('results/failure_analysis/notsofar_nsd_support/summary.json')
    if support.is_file():
        d=read(support)
        assert digest(support.parent/'per_utterance.csv.gz')==d['records_sha256']
        assert digest('experiments/notsofar_nsd_support.py')==d['code_sha256']
        assert digest('results/failure_analysis/notsofar_initializer_full/summary.json')==d['parent_sha256']
        turns=pd.read_csv(support.parent/'per_utterance.csv.gz')
        assert len(turns)==d['turn_devices'] and turns.session.nunique()==d['meetings']==80
        assert (turns.posterior_coverage<=turns.selected_coverage+1e-9).all()
        missed=turns[turns.initial_miss]
        for row in d['stats']:
            subset={'All':missed,'Without overlap':missed[missed.overlap_ratio==0],'With overlap':missed[missed.overlap_ratio>0]}[row['condition']]
            assert len(subset)==row['initially_missed'] and subset.reason.eq(row['reason']).sum()==row['turn_devices']
        important.append(support)
    cross=Path('results/recovery_oracle/notsofar_sc_array/summary.json')
    if cross.is_file():
        d=read(cross)
        assert digest(cross.parent/'per_utterance.csv.gz')==d['records_sha256']
        assert digest(cross.parent/'identity_mappings.json')==d['identity_sha256']
        assert digest('experiments/notsofar_sc_array_oracle.py')==d['code_sha256']
        assert digest('results/failure_analysis/notsofar_initializer_full/summary.json')==d['parent_sha256']
        df=pd.read_csv(cross.parent/'per_utterance.csv.gz')
        assert df.utterance_id.is_unique and len(df)==d['turns'] and df.session.nunique()==d['meetings']==80
        win=df[[a['action'] for a in d['actions']]].ge(.5)
        misses=df.before.lt(.05)
        assert int(misses.sum())==d['missed'] and int((misses&win.any(axis=1)).sum())==d['oracle']
        for a in d['actions']:
            ok=win[a['action']]
            assert int((misses&ok).sum())==a['recovered'] and int((df.before.ge(.5)&~ok).sum())==a['damaged']
            assert int((misses&ok&win.sum(axis=1).eq(1)).sum())==a['uniquely_recovered']
        assert d['oracle']-max(a['recovered'] for a in d['actions'])==d['gap']
        important.append(cross)
    full_sc=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
    if full_sc.is_file():
        d=read(full_sc);src=M/'notsofar_challenge_sc_nsd/test/completion.json'
        assert digest(src)==d['source_sha256'] and len(read(src)['receipts'])==d['devices']==160
        assert digest(full_sc.parent/'per_utterance.csv.gz')==d['records_sha256']
        assert digest(full_sc.parent/'device_scores.csv')==d['devices_sha256']
        vals=pd.read_csv(full_sc.parent/'device_scores.csv')
        assert vals.session.nunique()==d['meetings']==80 and (vals.groupby('key').size()==2).all()
        for q in d['scores']:
            g=vals[vals.action==q['action']];den=g.reference_s.sum()
            assert np.isclose(sum(g[k].sum() for k in ('miss_seconds','confusion_seconds','false_alarm_seconds'))/den,q['DER'])
        important.append(full_sc)
    if fixed_word.is_file():
        d=read(fixed_word)
        for file,sha in d['inputs'].items():assert digest(file)==sha
        for file,sha in d['outputs'].items():assert digest(fixed_word.parent/file)==sha
        turns=pd.read_csv(fixed_word.parent/'per_utterance.csv.gz')
        assert turns.session.nunique()==d['meetings']==129 and len(turns)==d['utterances']
        assert int(turns.reference_words.sum())==d['timed_words']
        for condition in d['rules']:
            rule=condition['rule'];base=turns[rule+'_baseline']
            assert int(base.sum())==condition['initially_covered']
            for action in condition['actions']:
                choice=turns[rule+'_'+action['action']]
                assert int((~base & choice).sum())==action['recovered'] and int((base & ~choice).sum())==action['damaged']
        important.append(fixed_word)
    for label in ('first60','whole'):
        decoder=M/'phasecoder_rsl_test'/('colab_'+label)/'summary.json'
        if decoder.is_file():
            d=read(decoder)
            assert digest(decoder.parent/'active_frames.csv.gz')==d['frame_sha256']
            assert digest('vendor/phasecoder/colabs/localization_demo_colab.ipynb')==d['notebook_sha256']
            frames=pd.read_csv(decoder.parent/'active_frames.csv.gz')
            for q in d['conditions']:
                zz=frames[frames.profile==q['profile']]
                assert len(zz)==q['active_frames'] and zz.recording.nunique()==d['recordings']
                assert np.isclose(zz.correct_at_10.mean(),q['colab_acc10'])
            important.append(decoder)
    physical=M/'phasecoder_rsl_test/original_conditions/summary.json'
    if physical.is_file():
        d=read(physical);reg=read(physical.parent/'registration.json')
        assert digest(physical.parent/'recording_counts.csv')==d['record_sha256']
        assert d['metadata_sha256']==reg['metadata_sha256']==digest('data_external/rsl2019/RSL2019/test_data/Readme.txt')
        assert d['config_sha256']==reg['config_sha256'] and d['code_sha256']==reg['code_sha256']
        assert d['source_sha256']==digest(M/'rsl_release_inventory/complete.json')
        counts=pd.read_csv(physical.parent/'recording_counts.csv')
        assert counts.recording.nunique()==d['recordings'] and set(counts.tag)=={'t1','t2','t3','t4'}
        for row in d['totals']:
            group=counts[(counts.gain==row['gain']) & (counts.tag==row['tag'])]
            assert np.isclose(group.correct.sum()/group.frames.sum(),row['acc10'])
        important.append(physical)
    devmc=M/'mcorec_development_diarization'
    if (devmc/'summary.json').is_file():
        v=read(devmc/'summary.json')
        assert (v['recordings'],v['conditions'])==(25,100) and v['turn_records']>0
        assert digest(devmc/'protocol.json')==v['rule_sha256'] and digest(devmc/'sessions.csv')==v['table_sha256']
        frame=pd.read_csv(devmc/'sessions.csv');assert frame.groupby('session').profile.nunique().eq(4).all()
        assert digest(Path('results/tables')/(v['figure']+'.csv'))==v['figure_table_sha256']
        for name,sha in v['receipts'].items():
            f=devmc/name/'complete.json';r=read(f)
            assert digest(f)==sha and digest(f.parent/'predictions.json')==r['predictions_sha256']
            for row in r['profiles'].values():
                assert digest(row['record_path'])==row['record_sha256']
                assert max(abs(row[k]-q) for k,q in row['nist'].items())<=.005001
        important.append(devmc/'summary.json')
    cohort=M/'mcorec_development_diarization'
    if (cohort/'count_and_activity.json').is_file():
        d=read(cohort/'count_and_activity.json')
        assert digest(cohort/'summary.json')==d['source_sha256'] and digest(cohort/'paired_model_differences.csv')==d['pairs_sha256']
        t=pd.read_csv(cohort/'paired_model_differences.csv');assert len(t)==75 and t.groupby('profile').session.nunique().eq(25).all()
        for v in d['contrasts']:
            q=t[t.profile.eq(v['profile'])]
            value=q.absolute_count_error_change.mean() if 'MAE' in v['metric'] else 100*q.error_s_change.sum()/q.ref_s.sum()
            assert np.isclose(value,v['mean'])
        important.append(cohort/'count_and_activity.json')
    rs=M/'phasecoder_rsl_test/recovered_first60/native_scores.json'
    if rs.is_file():
        v=read(rs);assert v['recordings']==60 and digest(rs.parent/'completion.json')==v['cohort_sha256']
        assert digest(rs.parent/'native_frames.csv.gz')==v['records_sha256']
        tab=pd.read_csv(rs.parent/'native_frames.csv.gz')
        for row in v['profiles']:
            a=tab[tab.active & tab.profile.eq(row['profile'])]
            assert len(a)==row['active_frames'] and a.error_deg.isna().sum()==row['abstentions']
            assert np.isclose(a.correct_at_10.mean(),row['signed_accuracy10']) and np.isclose(a.error_deg.mean(),row['signed_conditional_MAE_deg'])
        important.append(rs)
    near_train=M/'mca_joint_near_field'
    if (near_train/'features.json').is_file():
        v=read(near_train/'features.json');assert len(v['records'])==len(v['receipts'])==6
        for row in v['records']:
            folder=near_train/'inputs'/row['source']
            assert row['split']=='train' and digest(folder/'complete.json')==v['receipts'][row['source']]
            assert digest(row['arrays'])==row['arrays_sha256'] and digest(row['metadata'])==row['metadata_sha256']
            assert digest(folder/'features.npz')==read(folder/'complete.json')['features_sha256']
        important.append(near_train/'features.json')
    if (near_train/'source_evaluation.json').is_file():
        nf=read(near_train/'training.json');v=read(near_train/'source_evaluation.json')
        assert nf['epochs']==20 and nf['updates']==240 and nf['minimum_mask_to_nsd_gradient']>0
        assert len(nf['training_roster'])==12 and len(set(nf['validation_keys']))==12
        assert sum(k.startswith('nf_') for k in nf['training_roster'])==6
        for room in nf['near_field_frame_support'].values():
            assert room['used']>0 and room['used']+room['excluded_from_annotated']==room['annotation_eligible']<=room['frames']
        assert digest(near_train/'final_weights.pt')==nf['weights_sha256'] and digest(near_train/'training.json')==v['training_sha256']
        for n,sha in nf['epoch_sha256'].items():assert digest(near_train/'epochs'/n)==sha
        f=Path('results/tables')/(v['figure']+'.csv');df=pd.read_csv(f)
        assert digest(f)==v['table_sha256'] and len(df)==v['targets']==36
        assert np.allclose(df.near_field_gain-df.original_gain,df.delta) and np.isclose(df.delta.mean(),v['contrast']['mean'])
        important.extend([near_train/'training.json',near_train/'source_evaluation.json'])
    decomp=Path('results/failure_analysis/beyond_der_ami_concurrency')
    if (decomp/'summary.json').is_file():
        v=read(decomp/'summary.json')
        assert digest(decomp/'count_pairs.csv.gz')==v['grid_sha256'] and digest(decomp/'meeting_errors.csv')==v['examples_sha256']
        assert digest('experiments/beyond_der_ami_concurrency.py')==v['driver_sha256']
        assert digest(M/'beyond_der_ami_eda/all/summary.json')==v['nist_parent_sha256']
        grid=pd.read_csv(decomp/'count_pairs.csv.gz')
        assert len(grid.groupby(['meeting','channel','profile']))==v['model_recordings']==128
        for k,hashes in v['native_receipts'].items():
            for root,key in [('beyond_der_ami','ta'),('beyond_der_ami_eda','eda')]:
                assert digest(M/root/k/'complete.json')==hashes[key]
        for row in v['conditions']:
            sub=grid[grid.channel.eq(row['channel']) & grid.profile.eq(row['profile'])]
            if row['scope']!='all':sub=sub[sub.exact.eq(row['scope']=='exact roster')]
            assert len(sub.meeting.unique())==row['meetings']
            assert np.isclose(sub.fa_s.sum(),row['false_alarm_s'])
            assert np.isclose(sub.loc[sub.active_ref.eq(1),'fa_s'].sum()/sub.fa_s.sum(),row['solo_fraction_of_FA'])
            assert np.isclose(sub.loc[sub.active_ref.eq(1)&sub.active_hyp.ge(2),'wall_s'].sum(),row['solo_reported_overlap_s'])
        important.append(decomp/'summary.json')
    window_archive=Path('results/nsd_window_archive')
    if (window_archive/'placement.json').is_file():
        contract=read(window_archive/'placement.json');catalog=read(window_archive/'manifest.json')
        assert digest(window_archive/'manifest.json')==contract['manifest_sha256']
        assert len(catalog['files'])==contract['files']==60
        for name,entry in catalog['files'].items():
            old=Path(entry['original']);native=old.with_name('probabilities.npz.json')
            assert digest(native)==entry['inference_receipt_sha256'] and read(native)['input_sha256']==entry['sha256']
            if old.is_symlink():assert old.resolve()==(window_archive/'view'/name).resolve()
            assert old.stat().st_size==entry['bytes']
            for member,sha in entry['members'].items():assert digest(window_archive/entry['key']/(member+'.zst'))==sha
        important.append(window_archive/'placement.json')
    large=M/'spatialnet_large_eight_updates'
    if (large/'summary.json').is_file():
        d=read(large/'summary.json');g=large/'first_utterances';pairs=read_jsonl(large/'paired_utterances.jsonl')
        assert len(pairs)==d['recordings']==54 and len({r['parent'] for r in pairs})==d['parents']==9
        assert d['paired_sha256']==digest(large/'paired_utterances.jsonl') and d['native_sha256']==digest(g/'completion.json')
        assert d['protocol_sha256']==digest(large/'protocol.json') and read(g/'completion.json')['prefix']==d['protocol_sha256']
        assert sum(r['reference_words'] for r in pairs)==d['reference_words']
        for k,metric in [('raw_errors','raw_WER'),('small_errors','small_WER'),('word_errors','large_WER')]:
            assert sum(r[k] for r in pairs)/d['reference_words']==d[metric]
        important.append(large/'summary.json')
    task_table=Path('results/tables/measured_task_performance.csv')
    if task_table.exists():
        metrics=pd.read_csv(task_table)
        assert len(metrics)>0 and len(set(metrics.baseline))==7 and metrics.value.notna().all() and metrics.n.gt(0).all()
        for source,group in metrics.groupby('source'):assert set(group.source_sha256)=={digest(source)}
        important.append(task_table)
    pres=read(LOG/'presentation_validation.json')
    for r in pres['reports']:
        assert digest(Path('results/observations')/(r['name']+'.pdf'))==r['sha256']
    audit=read(Path('results/observations/completion_audit.json'))
    ami_ta=read(M/'beyond_der_ami/summary.json')['scored_inputs']
    ami_eda=len({p.parent for p in (M/'beyond_der_ami_eda').glob('*/*/complete.json')})
    out=dict(status='verified_measured_recovery_followup',full_original_paper_reproductions=sum(int(e['complete']) for e in audit['baselines']),
             aligned_libricss_test_utterances=aligned_libricss_test_utterances,complete_locata_target_streams_per_extractor=stream_count,
             original_ami_conditions=ami_ta+ami_eda,original_ami_TA=ami_ta,original_ami_EDA=ami_eda,verified_clean_asr_words=30329,
             figure_formats_validated=len(pres['figures']),reports=pres['reports'],
             artifact_sha256={str(p):digest(p) for p in important},validator_sha256=digest(__file__))
    (LOG/'measured_recovery_validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='artifact_sha256'},indent=2))


if __name__=='__main__':main()
