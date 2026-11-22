"""Check delivered files and provenance, not whether seven papers are reproduced."""
from pathlib import Path
import json, re, hashlib
import numpy as np
import soundfile as sf
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def main():
    figures=[]
    captions=json.loads((ROOT/'results/figures/captions.json').read_text())
    for png in sorted((ROOT/'results/figures').glob('*.png')):
        name=png.stem
        image=Image.open(png)
        dpi=image.info.get('dpi',(0,0))
        pdf=png.with_suffix('.pdf');svg=png.with_suffix('.svg')
        doc=pymupdf.open(pdf)
        raster=sum(len(page.get_images()) for page in doc)
        assert min(dpi)>=300 and raster==0, (name,dpi,raster)
        assert '<image ' not in svg.read_text(), name
        assert name in captions and (ROOT/'results/tables'/f'{name}.csv').is_file(), name
        assert png.with_suffix('.caption.txt').read_text().strip()==captions[name], name
        figures.append(dict(figure=name,png_pixels=image.size,png_dpi=dpi,pdf_exists=True,
                            svg_exists=True,caption_exists=True,embedded_raster_images=raster))
    assert len(figures)==len(captions) and len(figures)>=54
    cases=[]
    for folder in sorted((ROOT/'results/metrics/arraydps_overlap_v2').glob('case_*')):
        run=json.loads((folder/'run.json').read_text())
        assert run['adapter_version']==2 and run['steps']==400 and run['trials']==1
        assert (run['sigma_min'],run['Schurn'],run['hop_length'])==(1e-4,5,128)
        assert run['channels']==[0,1,2] and run['source_count_provenance']=='oracle'
        assert run['status']=='completed_cross_dataset_inference_only'
        assert (folder/'asr.json').is_file() and (folder/'command.json').is_file()
        waveforms=list(folder.glob('trial0_*.wav'));assert len(waveforms)==4
        lengths=[]
        for wav in waveforms:
            data,sr=sf.read(wav)
            assert sr==8000 and data.ndim==1 and np.isfinite(data).all()
            lengths.append(len(data))
        assert len(set(lengths))==1
        for m in run['measurements']:
            assert m['sampling_and_postfilter_seconds']>0 and m['peak_gpu_memory_bytes']>0
        cases.append(dict(case=folder.name,steps=run['steps'],output_frames=lengths[0]))
    assert len(cases)==10
    recipe_cases=[]
    for recipe,folder_name in [('paper_hyperparameter_ablation','arraydps_paper_parameters'),('paper_c2_qualified','arraydps_paper_c2'),('independent_guidance_ablation','arraydps_independent_guidance')]:
        folders=sorted((ROOT/'results/metrics'/folder_name).glob('case_*'));assert len(folders)==10
        for folder in folders:
            run=json.loads((folder/'run.json').read_text())
            assert run['recipe']==recipe and run['steps']==400 and run['trials']==1
            assert (run['sigma_min'],run['Schurn'],run['hop_length'])==(1e-6,30,64)
            assert (folder/'asr.json').is_file()
            assert run['checkpoint_sha256']=='34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24'
            if recipe=='paper_c2_qualified':
                assert run['score_execution_counts']==dict(first_scores=400,second_scores=399,iva_filter_scores=201,reference_scores=401)
                assert (folder/'paper_resolutions.json').is_file()
            if recipe=='independent_guidance_ablation':
                ablation=json.loads((folder/'ablation.json').read_text())
                assert ablation['source_sha256']==hashlib.sha256((ROOT/'baselines/arraydps/guidance_ablation.py').read_bytes()).hexdigest()
            waveforms=list(folder.glob('trial0_*.wav'));assert len(waveforms)==4
            for wav in waveforms:
                data,sr=sf.read(wav);assert sr==8000 and data.ndim==1 and np.isfinite(data).all()
            recipe_cases.append(dict(case=folder.name,recipe=recipe))
    guidance=json.loads((ROOT/'results/metrics/arraydps_guidance_comparison/summary.json').read_text())
    guidance_records=[json.loads(l) for l in (ROOT/'results/failure_analysis/guidance_timed_phrase_records.jsonl').open()]
    assert guidance['per_utterance_records']==len(guidance_records)==40
    assert len({(r['case'],r['utterance_id']) for r in guidance_records})==20
    assert all(x['cases']==10 and x['reference_words']==228 and x['CI'] is None for x in guidance['aggregate'])
    assert len(guidance['provenance'])==20
    recipe=json.loads((ROOT/'results/metrics/arraydps_recipe_comparison/summary.json').read_text())
    assert recipe['action_records']==140 and recipe['candidates']==15 and recipe['random_policy_seed_count']==50
    policy_rows=[json.loads(l) for l in (ROOT/'results/recovery_oracle/recipe_budget_results.jsonl').open()]
    random_rows=[json.loads(l) for l in (ROOT/'results/recovery_oracle/recipe_random_results.jsonl').open()]
    assert len(random_rows)==50*13
    for row in policy_rows+random_rows:
        assert row['seconds']<=row['budget_seconds']+1e-6
        assert len({x['case'] for x in row['selected']})==len(row['selected'])
    # Reused original outputs/costs must agree exactly with the earlier pilot.
    old_actions=[json.loads(l) for l in (ROOT/'results/recovery_oracle/pilot_segment_actions.jsonl').open()]
    new_actions=[json.loads(l) for l in (ROOT/'results/recovery_oracle/recipe_segment_actions.jsonl').open()]
    names={'arraydps_3ch':'released',**{f'oracle_cacgmm_mvdr_{n}ch':f'mvdr{n}' for n in (2,4,7)}}
    for old in old_actions:
        new=next(x for x in new_actions if x['case']==old['case'] and x['action']==names[old['action']])
        assert old['gain']==new['gain'] and old['damage']==new['damage']
        assert abs(old['seconds']-new['seconds'])<1e-9
    mvdr=[]
    for folder in sorted((ROOT/'results/metrics/mvdr_oracle_pilot').glob('case_*')):
        result=json.loads((folder/'result.json').read_text())
        assert len(result['outputs'])==3
        for name,output in result['outputs'].items():
            assert len(output['channel_subset']) in (2,4,7)
            assert output['measured_processing_seconds']>0 and output['asr_seconds']>0
            mvdr.append(dict(case=folder.name,action=name,channels=output['channel_subset']))
    assert len(mvdr)==30
    utterances=[json.loads(l) for l in (ROOT/'results/failure_analysis/pilot_timed_phrase_records.jsonl').open()]
    assert len(utterances)==100 and len({(r['case'],r['utterance_id']) for r in utterances})==20
    assert all(r['speaker_confusion'] is None and r['false_acoustic_recovery'] is None for r in utterances)
    assert all(r['duration']>0 and r['runtime']>0 and r['total_speaker_count']==8 for r in utterances)
    recovery=json.loads((ROOT/'results/recovery_oracle/pilot_summary.json').read_text())
    assert recovery['complementarity']['unconstrained_per_utterance_oracle_gap']==0
    policies=[json.loads(l) for l in (ROOT/'results/recovery_oracle/pilot_budget_results.jsonl').open()]
    for r in policies:
        assert r['measured_additional_seconds']<=r['budget_seconds']+1e-6
        assert len({a['case'] for a in r['selected']})==len(r['selected'])
    phase=json.loads((ROOT/'results/metrics/phasecoder_probe/summary.json').read_text())
    assert phase['utterances']==539 and phase['sessions']==6 and phase['doa_accuracy'] is None
    learned=[json.loads(l) for l in (ROOT/'results/metrics/phasecoder_probe/predictions.jsonl').open()]
    assert len(learned)==2695 and all(r['split']=='dev' and r['channels']==7 for r in learned)
    fullphase=json.loads((ROOT/'results/metrics/phasecoder_full_probe/summary.json').read_text())
    assert fullphase['split_summary']=={'dev':{'meetings':36,'probes':4638},'test':{'meetings':129,'probes':12778}}
    phase_cohorts={}
    for split,meetings,probes in [('dev',36,4638),('test',129,12778)]:
        folder=ROOT/'results/metrics'/f'phasecoder_probe_all_{split}'
        meta=json.loads((folder/'provenance.json').read_text())
        assert meta['split']==split and meta['session_count']==meetings and meta['prediction_rows']==5*probes
        assert meta['checkpoint_leaves']==95
        cohort=json.loads((folder/'cohort.json').read_text())
        phase_cohorts[split]=set(cohort['sessions']);assert len(phase_cohorts[split])==meetings
        rows=[json.loads(l) for l in (folder/'predictions.jsonl').open()]
        assert len(rows)==5*probes and {r['session'] for r in rows}==phase_cohorts[split]
        assert all(r['split']==split and r['oracle_enrollment'] and r['channels']==7 for r in rows)
        assert all(not r['correct'] for r in rows if not r['enrolled'])
    assert not phase_cohorts['dev'] & phase_cohorts['test']
    nsd=json.loads((ROOT/'results/logs/mca_dcf_ds_architecture_smoke_v2.json').read_text())
    assert nsd['nsd']['state_tensors']==531 and nsd['mc_separator']['finite_gradients']
    frontend=ROOT/'results/metrics/mca_real_frontend_10ms'
    meta=json.loads((frontend/'metadata.json').read_text())
    assert meta['conditioning']=='oracle' and meta['fbank_provenance']['frame_shift_ms']==10
    assert meta['fbank_shape']==[37758,40] and meta['ivectors_shape']==[4,100]
    with np.load(frontend/'features.npz') as data:
        assert all(np.isfinite(data[k]).all() for k in data.files)
    nsdroot=ROOT/'results/metrics/nsd_real_oracle_diagnostic_10ms'
    nsdreal=json.loads((nsdroot/'summary.json').read_text())
    assert nsdreal['windows']==399 and nsdreal['input_frames']==37758
    assert nsdreal['metrics'][0]['prediction_provenance']['conditioning']=='oracle'
    with np.load(nsdroot/'probabilities.npz') as data:
        assert np.isfinite(data['activity']).all() and np.all((data['activity']>=0)&(data['activity']<=1))
        np.testing.assert_allclose(data['activity'],1/(1+np.exp(-data['logits'])),rtol=1e-5,atol=1e-7)
    eend=json.loads((ROOT/'results/logs/beyond_der_real_audio_smoke_v2.json').read_text())
    assert eend['split']=='train' and eend['performance_metrics'] is None
    assert eend['feature_shape']==[3000,23] and eend['finite_gradient_tensors']>0
    assert np.isfinite(eend['loss']) and eend['optimizer_step_seconds']>0
    assert eend['config_sha256']==hashlib.sha256((ROOT/'baselines/beyond_der/train_config.json').read_bytes()).hexdigest()
    author=json.loads((ROOT/'results/metrics/mca_author_spatial_smoke/run.json').read_text())
    assert author['conditioning']=='oracle' and author['windows'][0]['shape']==[9,5628,513]
    numeric=json.loads((ROOT/'results/logs/mca_author_numeric_parity.json').read_text())
    assert numeric['status']=='passed' and numeric['posterior_max_absolute_error']<1e-7
    vad_parity=json.loads((ROOT/'results/logs/author_vad_parity/summary.json').read_text())
    assert vad_parity['status']=='passed' and len(vad_parity['window_fixtures'])==3
    assert all(r['bitwise_activity_equal'] and r['rttm_equal'] for r in vad_parity['window_fixtures'])
    full_vad=json.loads((ROOT/'results/metrics/mca_author_full_vad/summary.json').read_text())
    assert full_vad['windows']==13 and full_vad['input_speaker_count']==8 and not full_vad['speaker_count_inferred']
    assert full_vad['utterance_records']==55 and full_vad['audio_seconds']==603.794375
    assert full_vad['metrics'][0]['prediction_provenance']['conditioning']=='oracle'
    sc=json.loads((ROOT/'results/metrics/initial_clustering_analysis/summary.json').read_text())
    assert [(r['split'],r['recordings'],r['reference_utterances']) for r in sc['aggregate']]==[('dev',6,544),('test',54,4479)]
    for split,count in [('dev',6),('test',54)]:
        folder=ROOT/f'results/metrics/espnet_libricss_sc_{split}'
        predictions=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
        assert len(predictions)==count
        for index,pred in enumerate(predictions):
            run=folder/f'{index:03d}'
            meta=json.loads((run/'metadata.json').read_text())
            assert pred['conditioning']==meta['conditioning']=='estimated'
            assert set(meta['input'])=={'dataset','session','recording','audio_path','channel','sample_rate','duration'}
            assert pred['checkpoint_sha256']==meta['checkpoint_sha256']=='e116443ca1eca81fdec0ed94643115c13a83d9f2a6a7d7b9e6cf1544957c0ff5'
            assert meta['adapter_sha256']==hashlib.sha256((ROOT/'baselines/mca_dcf_ds/initial_clustering.py').read_bytes()).hexdigest()
            assert meta['frame_shift_seconds']==.01 and meta['physical_channels']==[0]
            assert all(c['returncode']==0 for c in json.loads((run/'commands.json').read_text()))
    real_parity=json.loads((ROOT/'results/logs/sc_initializer_scorer_parity/summary.json').read_text())
    assert real_parity['recordings']==60 and real_parity['all_within_native_print_precision']
    attribution=json.loads((ROOT/'results/metrics/sc_miss_mechanisms/summary.json').read_text())
    attribution_rows=[json.loads(line) for line in (ROOT/'results/failure_analysis/sc_speaker_vad_attribution.jsonl').open()]
    assert len(attribution_rows)==attribution['total_speaker_instances']==480
    missed=[r for r in attribution_rows if r['split']=='test' and r['speaker_level_miss']]
    assert len(missed)==attribution['test_exact_zero_speaker_misses']==9
    assert all(r['existing_mapped_speaker_recall']==0 and r['solo_vad_seconds']>0 for r in missed)
    for row in missed:
        assert row['solo_vad_only_seconds']<1e-8 and row['solo_output_only_seconds']<1e-8
    for source,expected in attribution['source_hashes'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==expected
    for item in attribution['provenance']:
        for field in ['vad','prediction']:
            assert hashlib.sha256((ROOT/item[field]).read_bytes()).hexdigest()==item[field+'_sha256']
    spatial_estimated=json.loads((ROOT/'results/metrics/mca_estimated_spatial_dev/summary.json').read_text())
    assert spatial_estimated['total_utterance_records']==158 and len(spatial_estimated['comparisons'])==2
    for index in [0,5]:
        run=json.loads((ROOT/f'results/metrics/mca_estimated_spatial_dev/{index:03d}/spatial/run.json').read_text())
        assert run['conditioning']=='estimated' and len(run['windows'])==13
        assert run['activity_sha256']==hashlib.sha256((ROOT/f'results/metrics/espnet_libricss_sc_dev/{index:03d}/prior.json').read_bytes()).hexdigest()
    estimated_nsd=json.loads((ROOT/'results/metrics/mca_estimated_nsd_dev/summary.json').read_text())
    assert estimated_nsd['utterance_records']==474 and estimated_nsd['candidate_segments']==3934
    assert estimated_nsd['independent_parent_sessions']==1 and estimated_nsd['confidence_interval'] is None
    nsd_windows=0
    for index in [0,5]:
        folder=ROOT/f'results/metrics/mca_estimated_nsd_dev/{index:03d}'
        ns=json.loads((folder/'nsd/summary.json').read_text())
        prior=json.loads((folder/'adaptation_v2/summary.json').read_text())
        nsd_windows+=ns['windows']
        assert ns['prediction']['conditioning']==prior['conditioning']=='estimated'
        assert ns['prediction']['protocol']['hop_frames']==100
        assert ns['prediction']['checkpoint_sha256']=='1036bca55b9737f41eed52fc7e4292a805798027e13af45119f920e249ea4091'
        for path,expected in ns['source_hashes'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
        assert prior['source_hashes']['code']==hashlib.sha256((ROOT/'baselines/mca_dcf_ds/adaptation_prior.py').read_bytes()).hexdigest()
        x=np.load(folder/'adaptation_v2/priors.npz')
        assert np.all(np.diff(x['boundaries_samples'])>0)
        assert x['window_coverage'].min()>0
        supported=x['nsd_supported']
        assert np.isnan(x['nsd_probability'][:,~supported]).all()
        assert not x['clean_activity'][:,~supported].any()
        np.testing.assert_array_equal(x['spatial_activity'],x['spatial_probability']>.2)
        np.testing.assert_array_equal(x['nsd_overlap'][supported],(x['nsd_probability'][:,supported]>.5).sum(0)>1)
        np.testing.assert_array_equal(x['clean_activity'][:,supported],x['spatial_activity'][:,supported]&~x['nsd_overlap'][None,supported])
        assert all(c['returncode']==0 for c in json.loads((folder/'frontend/commands.json').read_text()))
    assert nsd_windows==1195
    tiger=json.loads((ROOT/'results/logs/patse_tiger_backbone_smoke.json').read_text())
    assert tiger['state_tensors']==838 and tiger['paper_PATSE_metrics'] is None
    direct=json.loads((ROOT/'results/logs/raise_direct_smoke.json').read_text())
    assert direct['route']=='DIRECT' and direct['dataset_accuracy_claim'] is False
    # Five fixed samples, no early stopping, all original audio hashes intact.
    from evaluation.io import digest,read_jsonl
    five_root=ROOT/'results/metrics/arraydps_five_trials'
    five=json.loads((five_root/'summary.json').read_text())
    assert five['cases']==10 and five['total_sampling_trials']==50 and five['new_sampling_trials']==40
    assert 'within_mixture_five_sample_aggregation' in five
    assert five['utterance_action_records']==160
    assert len(read_jsonl(ROOT/'results/failure_analysis/arraydps_five_trial_records.jsonl'))==160
    for i in range(10):
        folder=five_root/f'case_{i:02d}'
        run=json.loads((folder/'run.json').read_text())
        selection=json.loads((folder/'selection.json').read_text())
        asr=json.loads((folder/'five_trial_asr.json').read_text())
        assert run['steps']==400 and run['trials']==4 and run['trial_start']==1
        assert [r['seed'] for r in run['measurements']]==[2027,2028,2029,2030]
        assert len(asr['outputs'])==5 and len(selection['source_trials'])==5
        assert selection['selected_trial']==int(np.argmax(selection['mixture_snr_db']))==asr['selected_trial']
        assert asr['selection_sha256']==digest(folder/'selection.json')
        assert selection['protocol_sha256']==digest(five_root/'protocol.json')
        for trial in selection['source_trials']:
            assert trial['run_sha256']==digest(ROOT/trial['source_run'])
            for path,sha in trial['audio_hashes'].items():assert digest(ROOT/path)==sha
    mmar_root=ROOT/'results/metrics/mmar_direct_full'
    mmar=json.loads((mmar_root/'summary.json').read_text())
    protocol=json.loads((mmar_root/'protocol.json').read_text())
    completion=json.loads((mmar_root/'completion.json').read_text())
    plan=read_jsonl(mmar_root/'inference_plan.jsonl');preds=read_jsonl(mmar_root/'predictions.jsonl')
    scored=read_jsonl(ROOT/'results/failure_analysis/mmar_direct_questions.jsonl')
    assert len(plan)==len(preds)==len(scored)==mmar['items']==completion['items']==1000
    assert {x['id'] for x in plan}=={x['id'] for x in preds}=={x['id'] for x in scored}
    assert mmar['correct']==sum(r['correct'] for r in scored)
    assert mmar['strict_correct']==sum(r['strict_correct'] for r in scored)
    assert all(not r['strict_correct'] or r['valid'] for r in scored)
    assert mmar['author_credited_invalid_answers']==sum(r['correct'] and not r['valid'] for r in scored)
    assert sum(r['truncated_samples']>0 for r in preds)==mmar['truncated_items']==17
    assert completion['predictions_sha256']==mmar['predictions_sha256']==digest(mmar_root/'predictions.jsonl')
    assert protocol['plan_sha256']==digest(mmar_root/'inference_plan.jsonl')
    assert protocol['code_sha256']==digest(ROOT/'experiments/mmar_direct.py')
    assert protocol['backend_sha256']==digest(ROOT/'baselines/raise/backends.py')
    assert all(set(row)=={'id','audio_path','audio_sha256','question','choices','duration_seconds'} for row in plan)
    for row,pred in zip(plan,preds):
        assert row['id']==pred['id'] and digest(ROOT/row['audio_path'])==row['audio_sha256']==pred['audio_sha256']
        assert pred['protocol_sha256']==digest(mmar_root/'protocol.json')
        assert pred['retained_samples']<=480000 and pred['warm_end_to_end_seconds']>0
        assert pred['timestamp_ns']>=protocol['prepared_timestamp_ns']
    author_score=re.search(r'Total Accuracy: ([0-9.]+)% over ([0-9]+) samples',
                           (mmar_root/'author_scoring.log').read_text())
    assert author_score and int(author_score[2])==1000
    assert abs(float(author_score[1])-100*mmar['accuracy'])<0.0051
    assert mmar['author_grader_sha256']==digest(ROOT/'docs/sources/mmar/evaluation.py')
    mmau_root=ROOT/'results/metrics/mmau_direct_full'
    mmau=json.loads((mmau_root/'summary.json').read_text())
    au_protocol=json.loads((mmau_root/'protocol.json').read_text())
    au_plan=read_jsonl(mmau_root/'inference_plan.jsonl');au_preds=read_jsonl(mmau_root/'predictions.jsonl')
    au_scored=read_jsonl(ROOT/'results/failure_analysis/mmau_direct_questions.jsonl')
    assert len(au_plan)==len(au_preds)==len(au_scored)==mmau['items']==1000
    assert {x['id'] for x in au_plan}=={x['id'] for x in au_preds}=={x['id'] for x in au_scored}
    assert mmau['correct']==sum(r['correct'] for r in au_scored)
    assert mmau['strict_correct']==sum(r['strict_correct'] for r in au_scored)
    assert mmau['singleton_list_category_annotations']==13
    assert sum(g['n'] for g in mmau['groups'] if g['grouping']=='category')==1000
    header_audit=json.loads((mmau_root/'header_decode_audit.json').read_text())
    assert header_audit['items']==1000 and header_audit['duration_differences']==38
    assert all(r['audio_format']=='MP3' for r in header_audit['cases'])
    assert all(not r['strict_correct'] or r['valid'] for r in au_scored)
    assert mmau['author_credited_invalid_answers']==sum(r['correct'] and not r['valid'] for r in au_scored)
    assert sum(r['truncated_samples']>0 for r in au_preds)==mmau['truncated_items']==66
    assert mmau['predictions_sha256']==digest(mmau_root/'predictions.jsonl')
    assert au_protocol['wrapper_sha256']==digest(ROOT/'experiments/mmau_direct.py')
    assert au_protocol['code_sha256']==protocol['code_sha256']==digest(ROOT/'experiments/mmar_direct.py')
    assert au_protocol['prompts_sha256']==protocol['prompts_sha256']
    assert au_protocol['model_file_hashes']==protocol['model_file_hashes']
    assert json.loads((ROOT/'data_external/mmau/annotation_audit.json').read_text())['mismatches']==[]
    for row,pred in zip(au_plan,au_preds):
        assert set(row)=={'id','audio_path','audio_sha256','question','choices','duration_seconds'}
        assert row['id']==pred['id'] and digest(ROOT/row['audio_path'])==row['audio_sha256']==pred['audio_sha256']
        assert pred['protocol_sha256']==digest(mmau_root/'protocol.json')
        assert pred['retained_samples']<=480000 and pred['timestamp_ns']>=au_protocol['prepared_timestamp_ns']
    author_score=re.search(r'Total Accuracy: ([0-9.]+)% over ([0-9]+) samples',
                           (mmau_root/'author_scoring.log').read_text())
    assert author_score and int(author_score[2])==1000
    assert abs(float(author_score[1])-100*mmau['accuracy'])<0.0051
    assert mmau['author_grader_sha256']==digest(ROOT/'docs/sources/mmau/evaluation.py')
    for qa_root,qa_summary,qa_rows in [(mmar_root,mmar,scored),(mmau_root,mmau,au_scored)]:
        assert qa_summary['author_credited_wrong_valid_options']==sum(
            r['correct'] and r['valid'] and not r['strict_correct'] for r in qa_rows)
        assert qa_summary['correct']-qa_summary['strict_correct']==(
            qa_summary['author_credited_invalid_answers']+qa_summary['author_credited_wrong_valid_options']-
            qa_summary['author_rejected_strict_answers'])
        disagreements=read_jsonl(qa_root/'author_scoring_disagreements.jsonl')
        assert len(disagreements)==qa_summary['original_scoring_disagreements']
        collision=json.loads((qa_root/'author_choice_collision_audit.json').read_text())
        assert collision['questions']==1000 and len(collision['cases'])==collision['collision_questions']
    reports=[]
    for name in ['evaluation_report','research_observation_report']:
        path=ROOT/'results/observations'/f'{name}.pdf';doc=pymupdf.open(path)
        text='\n'.join(page.get_text() for page in doc)
        assert len(text)>5000 and ('partial' in text.lower() or 'not complete' in text.lower())
        for page in doc:
            for block in page.get_text('dict')['blocks']:
                if block['type']==0:
                    x0,y0,x1,y1=block['bbox']
                    assert x0>=0 and y0>=0 and x1<=page.rect.width+.1 and y1<=page.rect.height+.1, (name,block['bbox'])
        reports.append(dict(name=name,pages=len(doc),bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    unit=(ROOT/'results/logs/unit_tests_completion_followup_v2.log').read_text()
    unit_count=re.search(r'(\d+) passed',unit)
    assert unit_count and int(unit_count[1])>=104 and not re.search(r'\d+ failed',unit)
    locata=json.loads((ROOT/'results/logs/locata_validation.json').read_text())
    assert locata['archive_members_verified']==424 and locata['baseline_frames']==771
    assert locata['ablation_frames']==3084 and locata['measured_localization_contract_unresolved']
    parity=json.loads((ROOT/'results/logs/scorer_parity/summary.json').read_text())
    assert len(parity)==32 and all(x['pass_'] for x in parity)
    records=sum(1 for _ in (ROOT/'results/failure_analysis/ground_truth_utterances.jsonl').open())
    assert records==90922
    clean=json.loads((ROOT/'results/metrics/libricss_clean_reference_audit.json').read_text())
    assert clean['manifest_sessions']==60 and clean['development_windows']==192
    compiled=0
    for directory in ['baselines','evaluation','experiments','scripts','tests']:
        for source in (ROOT/directory).rglob('*.py'):
            compile(source.read_text(),str(source),'exec');compiled+=1
    from scripts.validate_full_cohort import validate as validate_full_cohort
    extended=validate_full_cohort()
    from scripts.validate_spatial_channels import validate as validate_channels
    channels=validate_channels()
    from scripts.validate_locata_transfer import validate as validate_transfer
    transfer=validate_transfer()
    from scripts.validate_nsd_full_cohort import validate as validate_nsd
    nsd_full=validate_nsd()
    synthesis=json.loads((ROOT/'results/logs/mca_synthesis_validation.json').read_text())
    assert synthesis['recordings']==60 and synthesis['mixtures']==25026
    assert synthesis['validator_sha256']==hashlib.sha256((ROOT/'scripts/validate_mca_synthesis.py').read_bytes()).hexdigest()
    for path,sha in synthesis['validated_source_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
    from scripts.validate_mca_integration import validate as validate_synthesis_integration
    synthesis_integration=validate_synthesis_integration()
    result=dict(synthesis_integration=synthesis_integration,synthesis_extension=synthesis,full_cohort_extension=extended,spatial_channel_extension=channels,phasecoder_transfer_extension=transfer,nsd_full_extension=nsd_full,status='artifact_consistency_checks_passed_not_full_reproduction',figures=len(figures),
                five_sample_ArrayDPS_trials=50,five_sample_utterance_action_records=160,MMAR_DIRECT_questions=1000,MMAU_public_DIRECT_questions=1000,
                completed_arraydps_pilot_cases=cases,completed_oracle_mvdr_actions=len(mvdr),
                additional_arraydps_recipe_cases=recipe_cases,expanded_action_records=recipe['action_records'],
                controlled_guidance_ablation_records=guidance['per_utterance_records'],
                random_policy_seed_runs=len(random_rows),author_spatial_full_windows=full_vad['windows'],
                estimated_SC_recordings=60,estimated_SC_utterances=5023,real_NIST_comparisons=60,
                SC_speaker_VAD_attribution_instances=480,SC_complete_misses_attributed=9,
                estimated_spatial_paired_utterances=158,estimated_spatial_windows=26,
                estimated_NSD_windows=nsd_windows,adaptation_candidate_audits=3934,estimated_NSD_component_utterance_records=474,
                timed_phrase_action_records=len(utterances),phasecoder_probe_utterances=phase['utterances'],
                phasecoder_full_cohorts=fullphase['split_summary'],phasecoder_LOCATA=locata,nsd_oracle_component_windows=nsdreal['windows'],
                gt_condition_records=records,unit_tests=int(unit_count[1]),
                scorer_parity_comparisons=32,compiled_python_files=compiled,reports=reports,
                scope='Seven complete trained reproductions and full A–E are still incomplete.')
    (ROOT/'results/logs/figure_validation.json').write_text(json.dumps(figures,indent=2))
    (ROOT/'results/logs/artifact_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
