"""Publish six-method evaluation reports from checkpoint, native inference and scoring receipts."""
import csv
import json
from pathlib import Path

import pandas as pd
from reportlab.platypus import PageBreak

from evaluation.io import digest
from scripts.reports import Report
from scripts.serial_experiments import save

REG=Path('configs/active_baselines_before_final_audit.json')
Q=Path('results/metrics/baseline_qualification')
SP=Path('results/metrics/spatialnet_full_source_recovery')
OBS=Path('results/observations')
TAB=Path('results/tables')


def read(p):return json.loads(Path(p).read_text())


def write_csv(path,data):
    temp=path.with_suffix('.tmp')
    pd.DataFrame(data).to_csv(temp,index=False);temp.replace(path)


def report(interim=False):
    active=read(REG);base={r['id']:r for r in read(active['historical_manifest'])['models']}
    beyond=read(Q/'beyond_der/summary.json')
    patse=read(Q/'patse/summary.json')['scores']['eval']
    recent=read(Q/'spatialnet/summary.json')['results']['paired'];prevdev=read('results/metrics/spatialnet_intermediate_dev/2100/summary.json')
    stage=read(Q/'mca_four/MTG_32000/mask_diagnosis.json')
    rawscore=read(Q/'mca_four/MTG_32000/word_scores.json')['scores']
    transfer=read(Q/'mca_acceptance/identity_stitched/transfer/summary.json')
    nv=read(Q/'mca_acceptance/native_dev/summary.json')['results']['transfer']
    trace=read(Q/'mca_lineage/separated_audio.json')
    oracle=read(Q/'mca_lineage/oracle.json')
    complete=(SP/'stop_epoch_001.json').is_file()
    if not complete and not interim:
        raise FileNotFoundError('First-epoch training and development recognition must finish before final publication')
    if complete:
        from experiments.spatialnet_first_epoch_comparison import main as compare_epoch, OUT as comparable
        compare_epoch()
        matched=read(comparable/'summary.json')
        epoch=read(SP/'epoch_001.json');validation=read(SP/'validation_001.json');stop=read(SP/'stop_epoch_001.json')
        if not (epoch['updates']==stop['updates']==10000 and validation['utterances']==544 and epoch['checkpoint_sha256']==digest(SP/'epoch_001.pt')==stop['checkpoint_sha256']
                and digest(SP/'validation_001.json')==stop['validation_sha256'] and validation['reference_words']==prevdev['reference_words']):
            raise ValueError('Epoch validation differs')
    if (digest(Q/'beyond_der/turns.csv.gz')!=beyond['turns_sha256'] or
            digest(Q/'patse/room_71.pt')!=read(Q/'patse/export.json')['checkpoint_sha256']):raise ValueError('Changed qualification data')
    b=beyond['results'];trial=read('results/metrics/arraydps_local_notsofar/summary.json')
    fp=read('results/metrics/phasecoder_full_probe/summary.json')
    rowp=next(r for r in fp['feature_summary'] if r['split']=='test' and r['feature'].lower()=='phasecoder')
    c=transfer['conditions']
    separation_grade='Passed the controlled single-, two- and four-target tests.' if transfer['passed'] else 'Controlled target separation remains unqualified.'
    if complete:
        same=matched['scores']
        spatial=f"At the same raw-development LM setting, LibriCSS session0 WER on {matched['utterances']} utterances and {matched['words']:,} words was {100*same['raw']['WER']:.2f}% raw, {100*same['step2100']['WER']:.2f}% at 2,100 updates and {100*same['epoch1']['WER']:.2f}% at 10,000 updates. The development-selected 33-point grid yielded {100*epoch['validation_WER']:.2f}%. Stream selection uses the reference. All six recordings share one parent."
    else:
        live=read(SP/'status.json')
        spatial=f"First-epoch training or validation in progress, last durable status {live['completed_updates']:,}/10,000. Prior LibriCSS development WER at 2,100 updates was {100*prevdev['WER']:.2f}% versus raw {100*prevdev['raw_WER']:.2f}% on 544 utterances. No first-epoch score is available in this interim report."
    denom=f"{nv['scenes']} validation scenes and {nv['targets']} targets"
    mca=f"{separation_grade} After repair, mean fixed-target SI-SDR {nv['after']:.2f} dB versus {nv['before']:.2f} dB before repair and raw {nv['raw']:.2f} dB on {denom}."
    after_word=Q/'mca_spatial_repair/MTG_32000/word_scores.json'
    if after_word.is_file() and not transfer['passed']:raise ValueError('ASR output exists for rejected repair')
    if after_word.is_file():
        new=read(after_word)['scores']
        mca+=f" On four full continuous outputs tcpWER is {100*new['separated']['tcpWER']:.2f}% with {new['separated']['insertions']:,} insertions and cpWER is {100*new['separated']['cpWER']:.2f}%." 
        mca+=f" Matched raw tcpWER {100*new['raw']['tcpWER']:.2f}%. Historical failed separated tcpWER 230.05% is retained as a fault diagnosis. All comparisons cover one previously examined meeting."
    else:
        mca+=" The failed waveform pipeline yielded 230.05% tcpWER on a prior real meeting. It is excluded from baseline performance."
    cropped=after_word.parent/'rttm_asr/summary.json'
    if cropped.exists():
        cp=read(cropped)
        if cp['raw']['crops']!=cp['separated']['crops'] or cp['raw']['reference_words']!=cp['separated']['reference_words']:
            raise ValueError('Segment ASR control differs')
        mca+=f" With the DCF-DS RTTM export and identical estimated segments ({cp['separated']['crops']} clips), tcpWER is {100*cp['separated']['tcpWER']:.2f}% on separated audio and {100*cp['raw']['tcpWER']:.2f}% on the matched microphone."
    elif not interim:
        raise FileNotFoundError('Matched recognition of the upstream RTTM exports is still pending')
    replication=Q/'mca_acceptance/dev_replication.json'
    errfile=cropped.parent/'error_audit.json'
    if not interim and (not errfile.exists() or not replication.exists()):
        raise FileNotFoundError('RTTM error decomposition and conditional development follow-up must finish')
    final_record=Q/'mca_final/independent.json'
    if final_record.exists():
        final=read(final_record)
        if final['selection']!=digest(Q/'mca_final/frozen.json') or digest(final['scores'])!=final['score_sha256'] or digest(final['error_audit'])!=final['audit_sha256']:
            raise ValueError('Independent held-out score no longer bound to the frozen plan')
        mca+=f" In the frozen independent meeting {final['session']} ({final['raw']['crops']} estimated clips, {final['raw']['reference_words']} words), raw tcpWER is {100*final['raw']['tcpWER']:.2f}% and separated tcpWER is {100*final['separated']['tcpWER']:.2f}%."
    elif not interim:
        raise FileNotFoundError('Independent frozen test meeting is incomplete')
    fields={
      'beyond_der':dict(status='Local diarization model qualified with dataset-specific operating point',performance=f"NOTSOFAR, 129 meetings and 29,777 turns. TA DER {100*b['original']['DER']:.2f}% with activity 0.50 and {100*b['dev_selected']['DER']:.2f}% at the development threshold. Archived hybrid alpha=1 and alpha=2 DER were 72.23% and 70.42% at their native thresholds.",
          cause='Activity posteriors of the local TA seldom crossed 0.50. The frame clock discrepancy was at most 2.625 ms. Full-session optimal ID matching was applied.',fix='Bound the development operating point to dataset and checkpoint. First-stop existence threshold remains 0.50.',remaining='Original 80,000 h simulation pretraining or corresponding initialization and exact author frontend remain unavailable.',
          resources='Four local 150-epoch stages, each 2,400 updates. Measured training loop time per stage 32.7–127.1 min. Local 128 train meetings, distinct development groups. Author-scale GPU time unknown.',
          e2e='Real waveform to local speaker activity and count. Updated inference CLI exercised on MTG_32000.'),
      'mca_dcf_ds':dict(status=separation_grade,performance=mca,cause=f"All {stage['time_frequency_cells']:,} cells favored an unsupervised noise output. Winner-take-all replaced every speech mask with the same floor, propagating through covariance, MVDR, synthesis and WAV.",
          fix='Preserve enrollment order up to capacity and anchor the last full window at the recording end as in the DCF-DS reader. Fit the noise output to labeled native noise, then jointly optimize the full-width MC and NSD. Preserve trained SC input and output meanings and validate common-frequency projection parity. Real recognition requires a passing controlled test.',
          remaining='The scored branch runs unadapted NSD on the reference channel. Published all-channel posterior fusion, session adaptation with an independent RTM teacher and paper-selected MC weights are outside this measurement. Local training has few scenes, and its source and enrollment distribution differs from meetings.',
          resources=f"Corrected full model used 12 original train and 12 development windows, 20 epochs, 240 updates, {read(Q/'mca_spatial_repair/summary.json')['seconds']/60:.1f} min on the shared RTX 5080. Paper used about 1,000+700 h simulation, 20 training and 5 adaptation epochs. Full GPU time unmeasured.",
          e2e='Real microphone to SC, native NSD, four masks, original seven-channel MVDR and stored waveforms traced on one meeting. Test results below identify which weight qualifies.'),
      'spatialnet':dict(status=('Official architecture and first local Small epoch measured' if complete else 'Local Small first epoch in progress'),performance=spatial,cause='The 2,100-update test comparison gave no clear fixed-stream advantage across nine parent meetings.',fix='Resume exact training state to 10,000 updates. Stop immediately after development ASR and scheduler checkpoint.',remaining='A full validation-selected ten-epoch average, a well-trained Large model, and independent held-out performance for this epoch remain open.',
          resources='20,000 simulated mixtures at batch two for epoch one. Native room simulation, 460-hour source inventory, REVERB noise and LibriCSS development WER. The original stopping epoch and author GPU time are unknown.',
          e2e='Native seven-channel mixture to two separated waveforms and original BLSTM/Kaldi ASR.'),
      'patse':dict(status='Conditional extraction qualified on external recorded arrays',performance=f"Static measured-direction LOCATA, {patse['scenes']} eval recordings and {patse['targets']} targets. Raw eSTOI {patse['raw'][0]:.3f}, 28-step {patse['pilot'][0]:.3f}, 2,152-step {patse['room71'][0]:.3f}. Gain {patse['gain'][0]:+.3f}, 95% recording-bootstrap interval {patse['gain'][1]:+.3f} to {patse['gain'][2]:+.3f}.",
          cause='Earlier qualification loaded a 28-update checkpoint. A much longer trained room milestone had already been saved.',fix='Export the 71-room milestone and verify all 2,593 tensors against the native training checkpoint.',remaining='Four local corpora lack confirmed speaker-specific target DOA. The author target-model checkpoint and full training equivalence remain unresolved.',
          resources='2,152 supervised updates, 3.18 h of measured room processing. Paper needs 50 h train and 6 h validation with source, target activity and geometry. Full training wall time unreported.',
          e2e='Real four-channel measured LOCATA array plus oracle target direction to target waveform and dry-reference eSTOI.'),
      'phasecoder':dict(status='Official pretrained inference qualified',performance=f"Local NOTSOFAR identity transfer {100*rowp['mean']:.2f}% on {rowp['n']:,} probes from 129 meetings. Local physical DOA error lacks position labels.",cause='Physical direction labels and sufficient ordered array metadata are missing in the local localization task.',fix='Existing official checkpoint and inference preserved.',remaining='Local absolute azimuth, elevation and distance accuracy need calibrated geometry and source positions.',
          resources='Pretrained inference requires zero additional GPU training hours. Local transfer uses nominal geometry.',e2e='Real synchronized array waveform to localization distributions and 256-dimensional embedding.'),
      'arraydps':dict(status='Official pretrained posterior sampler qualified under oracle count',performance=f"NOTSOFAR one 4 s two-speaker example. Raw cpWER 10/20 and separated cpWER 19/20. Sampler RTF {trial['sampler']['RTF']:.2f}. LibriCSS diagnostics cover 10 development excerpts from one parent session.",cause='A verified source count and crop were supplied. Aligned clean references for recording-level native SI-SDR are unavailable.',fix='Existing 434-tensor EMA and 400-step inference preserved.',remaining='Source counts are input conditions. Sample sizes limit generalization. Author retry rule uses reference quality.',
          resources='Pretrained inference requires zero additional GPU training hours. The original prior would require LibriTTS and 840,000 updates if retrained.',e2e='Microphone mixtures to blind room-filter estimates, separated audio streams and matched-bandwidth ASR.')}
    rows=[];matrix=[];checks={}
    for spec in active['models']:
        key=spec['id'];info=base[key];row=fields[key];evidence=list(spec['evidence'])
        if key=='mca_dcf_ds':evidence+=list(map(str,[Q/'mca_four/MTG_32000/mask_diagnosis.json',Q/'mca_acceptance/identity_stitched/transfer/summary.json',Q/'mca_acceptance/native_dev/summary.json',Q/'mca_lineage/separated_audio.json',Q/'mca_lineage/observations.json',Q/'mca_spatial_repair/MTG_32000/mask_diagnosis.json',Q/'mca_spatial_repair/summary.json']))
        if key=='mca_dcf_ds' and after_word.is_file():evidence+=[str(after_word),str(after_word.parent/'paired_words.json')]
        if key=='mca_dcf_ds' and cropped.exists():evidence.append(str(cropped))
        if key=='mca_dcf_ds' and errfile.exists():evidence.append(str(errfile))
        if key=='mca_dcf_ds' and replication.exists():
            evidence.append(str(replication))
            rep=read(replication)
            if rep['triggered']:
                evidence.extend([rep['dev'],str(Path(rep['dev']).parent/'error_audit.json')])
        if key=='mca_dcf_ds' and final_record.exists():
            evidence.extend([str(final_record),str(Q/'mca_final/frozen.json'),final['scores'],final['error_audit']])
        if key=='spatialnet' and complete:evidence+=list(map(str,[SP/'epoch_001.json',SP/'validation_001.json',SP/'stop_epoch_001.json']))
        hashes={f:digest(f) for f in evidence};checks[key]=hashes
        rows.append(dict(model=info['name'],qualified_scope=spec['role'],architecture=info['readiness']['architecture'],checkpoint=spec['weights'],
            **row,training_entry=spec['training'],inference_entry=spec['inference'],equation_map=f'docs/specs/{key}.md',evidence=json.dumps(hashes)))
        for ds,(flag,reason) in zip(active['datasets'],info['cells'],strict=True):
            if (key,ds)==('beyond_der','notsofar'):reason=row['performance']
            if (key,ds)==('spatialnet','libricss'):flag='first epoch development measured' if complete else 'development measured at 2,100 steps';reason=spatial+' At 1,000 updates, the original test covered 4,479 utterances.'
            if (key,ds)==('mca_dcf_ds','notsofar'):flag='local MC separation measured' if after_word.is_file() else 'controlled MC separation measured';reason=mca
            if key=='patse':reason+=' The new 2,152-step conditional LOCATA result uses external recordings.'
            matrix.append(dict(model=info['name'],dataset=ds,local_status=flag,measurement_or_reason=reason))
    if len(rows)!=6 or len(matrix)!=24:raise ValueError('Wrong active model count')
    if complete:
        same=matched['scores']
        if same['epoch1']['word_errors']<min(same['step2100']['word_errors'],same['raw']['word_errors']):
            comparison='First local epoch improves over both controls in the reference-assisted development comparison; test generalization is open.'
        else:
            comparison='Runnable first local epoch. An improvement over both controls is unconfirmed on matched development data.'
        next(r for r in rows if r['model']=='SpatialNet')['status']=comparison
    write_csv(TAB/'active_baseline_readiness.csv',rows);write_csv(TAB/'active_baseline_datasets.csv',matrix)
    r=Report('active_evaluation_report','Evaluation of the six active baselines',stable_output=True)
    r.p('Local corpora are LibriCSS, MCoRec, NOTSOFAR and WOLF. Each model is qualified for its own output and supervision. RAISE was retired by the investigator. Earlier reports and checkpoints retain their original scope.')
    for i,row in enumerate(rows):
        if i in (2,4):r.flow.append(PageBreak())
        r.h(row['model']);r.p(row['architecture']+' '+row['checkpoint']);r.p(row['e2e']+' '+row['performance'])
        r.p(row['cause']+' '+row['fix']);r.p(row['resources']+' '+row['remaining'])
    r.h('Integrity of real-meeting outputs')
    post=read(Q/'mca_spatial_repair/MTG_32000/mask_diagnosis.json')
    r.p(f"At the corrected inference entry point all four real-meeting waveforms differ. The noise mask won {post['noise_winner_cells']:,} of {post['time_frequency_cells']:,} T–F cells ({100*post['noise_winner_cells']/post['time_frequency_cells']:.1f}%). All {post['windows']} windows were traced through covariance and synthesis. Diagnostic parity with stored float PCM was exact.")
    r.p(f"The three-stream historical damage examples use a separate checkpoint. The native replay covers {len(trace['cases'])} device recordings. Each waveform and collapsed local window is listed in mca_lineage/separated_audio.json.")
    r.flow.append(PageBreak());r.h('MCA separation fault and acceptance')
    r.p(f"The original 57-window replay exactly recovered the archived PCM samples. Four independent raw masks collapsed at WTA in all windows. {rawscore['separated']['insertions']:,} insertion errors contributed to {rawscore['separated']['tcp_errors']:,} errors on {rawscore['separated']['reference_words']:,} reference words. The failed-run score is retained for diagnosis.")
    tab=[]
    for profile in ['before','noise','transfer']:
        gr=read(Q/f'mca_acceptance/identity_stitched/{profile}/summary.json')['conditions']
        for n in ('1','2','4'):
            t=gr[n];tab.append([profile,n,f"{t['mean_gain_db']:+.2f}",f"{t['correct_identities']}/{n}",'pass' if t['passed'] else 'fail'])
    r.table(['Weights','Speakers','Mean gain (dB)','Fixed IDs','Acceptance'],tab,[117,70,108,99,99])
    r.p('Each condition has one 12.8 s simulated scene with a common overlap interval, separate enrollment recordings and known input identities. Positive target gain is measured against channel zero for the identical samples. The ideal-mask results in downstream_control.csv isolate the beamformer.')
    r.fig('mca_repair/fixed_identity')
    if errfile.exists():
        r.flow.append(PageBreak());r.h('Recognition after estimated RTTM export')
        r.p('The original DCF-DS writer cuts each speaker stream at the estimated RTTM boundaries and peak-normalizes each clip. The identical operation was applied to the raw-microphone control. Native Whisper Large-v3 transcribes each clip and the scorer restores the absolute meeting clock. No reference segments enter the decoder.')
        cohorts=[cropped]
        if replication.exists() and read(replication)['triggered']:
            cohorts.append(Path(read(replication)['dev']))
        if final_record.exists():cohorts.append(Path(final['scores']))
        details=[];measured=[]
        for entry in cohorts:
            words=read(entry);err=read(entry.parent/'error_audit.json')
            for arm in ('raw','separated'):
                sc=words[arm];le=err['models'][arm]
                role='frozen independent test' if final_record.exists() and err['session']==final['session'] else ('development replication' if err['split']=='dev' else 'exploratory test used for diagnosis')
                measured.append(dict(session=err['session'],official_split=err['split'],role=role,signal=arm,
                    estimated_RTTM_crops=sc['crops'],reference_words=sc['reference_words'],tcpWER=sc['tcpWER'],
                    cpWER=sc['cpWER'],chronological_WER=sc['chronological_WER']['WER'],insertions=sc['insertions'],deletions=sc['deletions'],
                    substitutions=sc['substitutions'],duplicate_pairs=le['duplicate_pairs'],insertions_in_duplicate_pairs=le['insertions_in_duplicate_pairs'],
                    reference_supported_other_speaker_copies=le['reference_supported_other_speaker_copies'],weight_sha256=read(entry.parent.parent/'protocol.json')['model'],
                    score_receipt=str(entry),score_sha256=digest(entry),audit_sha256=digest(entry.parent/'error_audit.json')))
                details.append([err['session'].removeprefix('MTG_'),arm,f"{100*sc['chronological_WER']['WER']:.2f}",f"{100*sc['tcpWER']:.2f}",sc['insertions'],sc['deletions'],sc['substitutions'],le['duplicate_pairs'],le['insertions_in_duplicate_pairs']])
        write_csv(TAB/'mca_estimated_rttm_final.csv',measured)
        r.table(['Meeting','Signal','Time-order WER (%)','tcpWER (%)','Ins','Del','Sub','Duplicate pairs','Ins with duplicate'],details,[52,62,64,57,36,36,36,68,79])
        for entry in cohorts:
            words=read(entry);err=read(entry.parent/'error_audit.json');lost=err['crop_coverage'];leak=err['solo_audio_leakage']
            role='held-out final' if final_record.exists() and err['session']==final['session'] else ('development replication' if err['split']=='dev' else 'previously inspected, exploratory')
            r.p(f"{err['session']} ({role}) has {err['crops']} identical raw/enhanced crop boundaries and {words['raw']['reference_words']} organizer reference words. The upstream roster has {err['estimated_speakers']} estimated tracks for {err['reference_speakers']} reference speakers. Among {err['normalized_timed_reference_words']} normalized timed reference words, {lost.get('outside_all_crops',0)} midpoints were outside all exported intervals and {lost.get('only_other_track',0)} fell only on other tracks. In {leak['other_equal_or_louder']} of {leak['eligible_single_speaker_intervals']} annotated solo intervals the strongest other output matched or exceeded target power before peak normalization.")
        r.p('Duplicate pairs contain equal normalized tokens in different streams with intersecting ASR word intervals. Some are genuine simultaneous words. The final column counts unique official insertions in such pairs. Chronological WER pools speakers by word onset. tcpWER uses optimal session speaker assignment and a five-second collar. Evidence and per-token edit ledgers accompany each score.')
    r.finish()
    o=Report('active_research_observation_report','Research observations after baseline qualification',stable_output=True)
    o.h('Reliability of missed speech')
    o.p(f"On 129 NOTSOFAR test meetings, turns with less than 5% activity coverage irrespective of identity fell from {b['original']['missing_any']:,} to {b['dev_selected']['missing_any']:,} of 29,777 when only the development-calibrated activity threshold changed. Missed turns with the correct session identity fell from {b['original']['misses']:,} to {b['dev_selected']['misses']:,}. The remaining false alarms and confusion constrain a detector based on raw activity alone.")
    o.fig('beyond_activity_review/activity_cases_01')
    cards=read(OBS/'local_observations.json')
    for i in (1,2,3):
        card=cards[i];o.h(card['research_question']);o.p(card['experimental_setup']+' '+card['quantitative_evidence']);o.p(card['interpretation']+' '+card['design_implication']);o.p(card['limitations'])
    o.flow.append(PageBreak());o.h('Damage-aware recovery')
    card=cards[4]
    o.p(f"The 80-meeting cohort used {oracle['reference_turns']:,} turns and 160 array recordings. Across the three fixed actions, the reference-informed union recovered {oracle['oracle']} severe misses versus {oracle['best_fixed']} for the strongest fixed action, which damaged {oracle['damage']:,} previously covered turns. This compares devices and diarization stages. The source matrix uses SC and NSD activity.")
    o.fig('local_closeout/notsofar_oracle_audit')
    o.p('Penalizing lost coverage and redundant output is the strongest design motivation. Selective reprocessing of missed speakers is a second candidate. Scheduling spatial descriptors is a third candidate. Existing oracle results establish headroom; a held-out, inference-time policy needs its own measured costs, error rates and damage.')
    o.p(f"Correction of the local four-stream branch produced the following native diagnostic. {mca} A poor reconstructed model does not establish a limitation of the paper.")
    o.p(f"Net gain from severe recoveries minus damage for the best fixed action was {oracle['best_fixed']-oracle['damage']:,} turns. Obtaining {oracle['oracle']-oracle['best_fixed']} additional oracle recoveries alone gives no deployable policy for protecting previously correct output.")
    o.p('The earlier duplicate-word example is historical, from a separate, weak three-stream separator. Attribution of general damage to a separation method requires a qualified separator. All 972 local windows were replayed. Every pair of local output spectra differed. See the recorded window replay by physical device in mca_lineage/separated_audio.json.')
    o.finish()
    artifacts=[TAB/'active_baseline_readiness.csv',TAB/'active_baseline_datasets.csv',OBS/'active_evaluation_report.pdf',OBS/'active_research_observation_report.pdf']
    if errfile.exists():artifacts.append(TAB/'mca_estimated_rttm_final.csv')
    save(OBS/'active_baseline_evidence.json',dict(registry=digest(REG),models=checks,artifacts={str(p):digest(p) for p in artifacts}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--interim',action='store_true',help='Permit clearly marked in-progress SpatialNet status')
    report(parser.parse_args().interim)
