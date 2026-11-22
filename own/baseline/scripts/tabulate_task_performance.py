"""Write cohort-level measured performance with compatible units, denominators and cost scope."""
import csv
import json
from pathlib import Path

from evaluation.io import digest

M=Path('results/metrics')
TABLE=Path('results/tables/measured_task_performance.csv')


def main():
    rows=[]
    def source(folder):
        p=M/folder/'summary.json'
        return p,json.loads(p.read_text())
    def add(path,model,variant,corpus,split,n,unit,metric,value,scope,ci=None,rtf=None,peak=None,time_scope=None):
        if not path.is_file() or value is None or n<=0:raise ValueError('Missing measured value')
        lo,hi=ci if ci is not None else (None,None)
        rows.append(dict(baseline=model,configuration=variant,dataset=corpus,split=split,n=n,count_unit=unit,
            metric=metric,value=value,CI95_low=lo,CI95_high=hi,scope=scope,RTF=rtf,peak_GPU_bytes=peak,
            timing_scope=time_scope,source=str(path)))
    p,d=source('beyond_der_local/analysis_triple')
    for r in d['summary']:
        for k,index,label in [('DER_MI_FA_CF',0,'DER'),('DER_MI_FA_CF',1,'MI'),('DER_MI_FA_CF',2,'FA'),('DER_MI_FA_CF',3,'CF'),('JER',0,'JER'),('first_stop_count_MAE',0,'active speaker count MAE')]:
            b=r[k]
            add(p,'Beyond DER',r['profile'],r['dataset'],'test',r['sessions'],'recordings',label,b['value'][index],'Local 150-epoch TA, 10-checkpoint average',
                [b['ci_low'][index],b['ci_high'][index]],r['measured_inference_rtf'],r['peak_gpu_allocated_bytes'],r['cost_scope'])
    p,d=source('beyond_der_local/analysis_eda')
    for r in d['performance']:
        if r['profile']!='eda_baseline':continue
        for j,label in enumerate(['DER','MI','FA','CF']):
            b=r['DER_components'];add(p,'Beyond DER',r['profile'],r['dataset'],'test',r['recordings'],'recordings',label,b['value'][j],'Local 150-epoch EDA with a separate stop attractor',
                [b['ci_low'][j],b['ci_high'][j]],r['RTF'],r['peak_bytes'],'Audio read through decoding')
        add(p,'Beyond DER',r['profile'],r['dataset'],'test',r['recordings'],'recordings','JER',r['JER'],'Local 150-epoch EDA',rtf=r['RTF'],peak=r['peak_bytes'],time_scope='Audio read through decoding')
    p,d=source('mcorec_roster')
    for r in d['conditions']:
        limits=r['recording_bootstrap_CI95']
        add(p,'Beyond DER',r['profile'],'MCoRec','test',67,'recordings','participant roster MAE',r['mean_absolute_difference'],
            'Local model with mono audio. Counts compared to named target participants. Active speech membership unverified.',[limits[0][1],limits[1][1]],r['RTF'],time_scope='Whole recording mono inference')
    mandarin=[('beyond_der_voxconverse','VoxConverse'),('beyond_der_ramc_repack','MagicData-RAMC test-only redistribution'),('beyond_der_aishell4','AISHELL-4'),('beyond_der_alimeeting','AliMeeting')]
    if (M/'beyond_der_ramc/summary.json').exists():mandarin.append(('beyond_der_ramc','MagicData-RAMC full official distribution'))
    for folder,corpus in mandarin:
        p,d=source(folder)
        for r in d['conditions']:
            if r['group']!='all':continue
            add(p,'Beyond DER',r['profile'],corpus,'test',r['recordings'],'recordings','DER',r['DER'],'Fixed local TA transfer with NIST comparison',
                [r['DER_ci_low'],r['DER_ci_high']],r.get('RTF'),time_scope='Full recording local inference, source-specific timing')
    p,d=source('beyond_der_ami')
    for r in d['conditions']:
        add(p,'Beyond DER',r['profile']+' '+r['channel'],'AMI','test',r['meetings'],'meetings','DER',r['DER'],'Fixed local TA transfer',
            [r['DER_low'],r['DER_high']],r['RTF'],r['peak_gpu_allocated_bytes'],'Full recording local inference')
    p,d=source('mca_original_simulation/spatial_oracle')
    for r in d['results']:
        add(p,'MCA-DCF-DS',r['mask']+' mask, '+r['action'],'NOTSOFAR original simulation','validation',r['targets'],'source slots',
            'mean SI-SDR change (dB)',r['mean_gain_dB'],'Six-update MC, true source activity and explicit mask/channel choice. Three scenes.')
    p,d=source('phasecoder_full_probe')
    for r in d['feature_summary']:
        if r['feature']=='PhaseCoder':
            add(p,'PhaseCoder','original JAX, nominal array identity probe','NOTSOFAR',r['split'],r['n'],'utterances','speaker identity accuracy',r['mean'],
                'Within-session enrollment with annotated solo speech and nominal array geometry',[r['ci_low'],r['ci_high']])
    for folder in ['phasecoder_rsl_test/gain_first12','phasecoder_rsl_test/gain_pre_reset36','phasecoder_rsl_test/gain_whole']:
        if not (M/folder/'summary.json').exists():continue
        p,d=source(folder)
        for k,label in [('raw_correct','PCM'),('scaled_correct','common peak')]:
            add(p,'PhaseCoder',label,'RSL2019','test_data',d['frames'],'active frames','azimuth within 10 degrees',d[k]/d['frames'],f"{d['recordings']} physical recordings, verified mic order, microphone WebRTC VAD and local label mapping")
    for cohort in ['dev/scores','test/scores_first_pair','test/scores']:
        kd=M/'notsofar_device_adaptation'/cohort/'KD.json'
        if kd.is_file():
            d=json.loads(kd.read_text());z=d['rows']
            for state in ('before','after'):
                den=sum(v['ref_s'] for v in z);words=sum(v['words'] for v in z)
                if den:
                    add(kd,'MCA-DCF-DS','NSD '+state+' recording-specific KD','NOTSOFAR',cohort,len(z),'devices','DER',sum(v[state+'_DER']*v['ref_s'] for v in z)/den,d['scope'])
                    add(kd,'MCA-DCF-DS','NSD '+state+' recording-specific KD','NOTSOFAR',cohort,words,'words','organizer tcpWER',sum(v[state+'_errors'] for v in z)/words,d['scope'])
        p=M/'notsofar_adapted_separation'/cohort/'summary.json'
        if p.is_file():
            d=json.loads(p.read_text());z=d['rows'];words=sum(v['reference_words'] for v in z)
            if words:
                add(p,'MCA-DCF-DS','Locally adapted NSD, six-update MC, MVDR, new Large-v3 recognition','NOTSOFAR',cohort,words,'words','organizer tcpWER',sum(v['enhanced_errors'] for v in z)/words,d['scope'],
                    rtf=sum(v['processing_s'] for v in z)/sum(v['source_s'] for v in z),peak=max(v['peak_bytes'] for v in z),time_scope='Separator inference, waveform reconstruction and all new ASR streams. Excludes preceding adaptation, startup and scoring.')
        folder='notsofar_channel_fusion/'+cohort
        paired=M/'notsofar_joint_checkpoint'/cohort/'summary.json'
        if paired.exists():
            q=json.loads(paired.read_text());z=q['rows'];n=sum(row['words'] for row in z)
            add(paired,'MCA-DCF-DS','Joint-trained MC, fixed adapted NSD, new Large-v3 recognition','NOTSOFAR',cohort,n,'words',
                'organizer tcpWER',sum(row['joint_errors'] for row in z)/n,q['scope'])
        if not (M/folder/'summary.json').is_file():continue
        p,d=source(folder)
        for v in d['profiles']:
            add(p,'MCA-DCF-DS','NSD posterior '+v['profile'],'NOTSOFAR',cohort,d['devices'],'devices','DER',v['DER'],d['scope'],v['DER_CI95'],rtf=v['sum_stage_RTF'],time_scope='Sum of measured stages')
            add(p,'MCA-DCF-DS','NSD posterior '+v['profile'],'NOTSOFAR',cohort,v['words'],'words','organizer tcpWER',v['tcpWER'],d['scope'])
    long_root=M/'mca_joint_long_context'
    if (long_root/'source_evaluation.json').is_file():
        p=long_root/'source_evaluation.json';d=json.loads(p.read_text())
        for condition,value in d['means'].items():
            add(p,'MCA-DCF-DS',condition+' / 12.8 s inference','NOTSOFAR simulation','validation',d['targets'],'active source images','SI-SDR improvement (dB)',value,'Same 12.8 s original windows, reference source enrollment, fixed speaker slots and seven-channel MVDR.')
    joint=M/'mca_joint_original_crops/summary.json'
    if joint.is_file():
        d=json.loads(joint.read_text())
        for time_label in ['before','after']:
            for key in ['mask_mae','activity_bce']:
                add(joint,'MCA-DCF-DS','Joint NSD and MC / '+time_label,'NOTSOFAR simulation','validation',
                    d['validation_windows'],'eligible 3-second windows',key,d['validation_'+time_label][key],d['scope'])
    for phase in ['available_pair','all']:
        p=M/'beyond_der_ami_eda'/phase/'summary.json'
        if p.is_file():
            d=json.loads(p.read_text())
            for r in d['rows']:
                for metric,key in [('DER','EDA_DER'),('speaker count MAE','EDA_count_MAE')]:
                    add(p,'Beyond DER','Local EDA / '+r['channel'],'AMI',phase,r['meetings'],'meetings',metric,r[key],d['scope'],
                        rtf=r['EDA_RTF'],peak=r['EDA_peak_bytes'],time_scope='Complete original recording, feature extraction and EDA decoding')
    if (M/'spatialnet_large_eight_updates/summary.json').is_file():
        p,d=source('spatialnet_large_eight_updates')
        add(p,'SpatialNet','Large, first 8 optimizer updates','LibriCSS','test',d['reference_words'],'words','WER',d['large_WER'],d['scope'],
            rtf=d['RTF'],peak=d['peak_torch_bytes'],time_scope='Separation and original Kaldi decoding. Model initialization excluded.')
    for name in ['first','all']:
        p,d=source('spatialnet_thousand_updates_libricss/'+name) if (M/f'spatialnet_thousand_updates_libricss/{name}/summary.json').exists() else (None,None)
        if p is None:continue
        r=d['conditions']['all']
        add(p,'SpatialNet','Small 1000 updates, reference output choice','LibriCSS','test',r['words'],'words','WER',r['separated_WER'],f"{r['utterances']} supplied utterances, same original Kaldi decoder",rtf=d['RTF'],peak=d['peak_torch_bytes'],time_scope='CUDA separation and CPU ASR groups, stage wall time')
        p,d=source('spatialnet_transcript_consistency/'+name)
        r=d['conditions']['all'];add(p,'SpatialNet','Small 1000 updates, raw-word output choice','LibriCSS','test',r['reference_words'],'words','WER',r['selected_errors']/r['reference_words'],f"{r['n']} supplied utterances, both streams decoded")
        if (M/f'spatialnet_corpus_voice_choice/{name}/summary.json').exists():
            p,d=source('spatialnet_corpus_voice_choice/'+name);r=d['conditions']['all']
            for key,label in [('mixture_errors','mixture voice'),('enrollment_errors','development enrollment or bypass')]:
                add(p,'SpatialNet','Small 1000 updates, '+label,'LibriCSS','test',r['reference_words'],'words','WER',r[key]/r['reference_words'],
                    f"{r['n']} supplied utterances. Enrolled condition receives target ID and has coverage {r['enrolled']}.")
    p,d=source('spatialnet_selective_asr')
    add(p,'SpatialNet','Small 100 updates, selective ASR confidence','LibriCSS','test',d['words'],'words','WER',d['errors']/d['words'],
        '54 held-out utterances with fresh source IDs. Real conditional execution.',rtf=d['measured']['cohort_RTF'],peak=d['measured']['gpu_model_bytes'],time_scope=d['measured']['time_scope'])
    p,d=source('spatialnet_author_demos')
    for r in d['scopes']:
        if r['scope']=='author_anchor' and r['split']=='test' and r['action'] in ('author_raw','small_oracle','large_oracle','small_margin','large_margin'):
            add(p,'SpatialNet',r['action'],'LibriCSS author demonstrations','test',r['words'],'words','WER',r['WER'],'Nine selected 40% examples, seven parent sessions. Original trained output WAVs.')
    p,d=source('spatialnet_author_reverb')
    for r in d['results']:
        add(p,'SpatialNet',r['action'],'REVERB author demonstrations',r['room'],r['examples'],'recordings','SRMR',r['mean'],'Reference-free, five examples per microphone condition, original author-released audio')
    for folder,label in [('patse_replay_transfer','empirical steering'),('patse_replay_geometric/full_streamed','Eq. 7 geometry')]:
        if not (M/folder/'summary.json').exists():continue
        p,d=source(folder);add(p,'PATSE','28-update TIGER-Large, '+label,'LibriReplay','evaluation',d['reference_words'],'words across placements','cpWER',d['cpWER'],
            f"{d['sessions']} calibration-speaker-disjoint dialogues, {d['recordings']} recordings",[float(a) for a in d['session_cluster_ci95']['cpWER']])
    if (M/'patse_full_dialogue_replay/summary.json').is_file():
        p,d=source('patse_full_dialogue_replay')
        add(p,'PATSE','One complete room pass, Eq. 7','LibriReplay','evaluation',d['reference_words'],'words across placements','cpWER',d['cpWER'],d['score_scope'],d['session_cluster_ci95']['cpWER'])
    p,d=source('locata_arraydps')
    for r in d['summary']:
        add(p,'ArrayDPS','original 400-step prior, true source count','LOCATA task 2',r['split'],r['targets'],'speaker recordings','eSTOI change',r['mean_gain'],
            'Original room recordings and registered playback references',[r['ci_low'],r['ci_high']])
    p,d=source('arraydps_author_examples')
    add(p,'ArrayDPS','original published ML outputs','SMS-WSJ author demonstrations','selected examples',d['examples'],'examples','mean SI-SDR (dB)',d['author_ML_mean_db'],'Original author demonstration outputs, independently rescored')
    for folder,corpus,k in [('mmar_direct_full','MMAR','strict_ci95_source_bootstrap'),('mmau_direct_full','MMAU test-mini','strict_ci95_audio_hash_bootstrap')]:
        p,d=source(folder);add(p,'RAISE','DIRECT only, Qwen2-Audio',corpus,'public evaluation',d['items'],'questions','strict choice accuracy',d['strict_accuracy'],
            'Frozen reconstructed prompt and 30-second frontend',d[k],d['warm_RTF_native_audio'],d['peak_gpu_allocated_bytes'],'Warm generator, native audio duration denominator')
    for split in ['dev','test']:
        for folder,convention in [('notsofar_timed_asr','timed word references'),('notsofar_organizer_asr','unmodified organizer scorer')]:
            if not (M/folder/split/'summary.json').exists():continue
            p,d=source(folder+'/'+split)
            for r in d['conditions']:
                if r['metric']=='tcorcWER' and r['profile']!='single_stream':continue
                add(p,'Beyond DER',r['profile']+' with common Kaldi; '+convention,'NOTSOFAR',split,r['words'],'reference words',r['metric'],r['rate'],
                    f"{d['meetings']} meetings, one native microphone and 5 s collar for time-constrained metrics. Lowercase profile reference_activity supplies oracle labels.",r['meeting_CI95'])
    for phase in ('dev','test'):
        base=M/'mca_five_epoch_local_teacher'/phase
        cohort=base/'summary.json' if (base/'summary.json').is_file() else base/'first.json'
        if not cohort.is_file():continue
        d=json.loads(cohort.read_text())
        values={name:[0.,0.] for name in ('before','after')}
        for f in sorted(base.glob('*/complete.json')):
            r=json.loads(f.read_text())
            if r['session'] not in d['receipts']:continue
            if digest(f)!=d['receipts'][r['session']]:raise ValueError('Changed adaptation score')
            for name,m in r['metrics'].items():
                values[name][0]+=m['miss_seconds']+m['false_alarm_seconds']+m['confusion_seconds']
                values[name][1]+=m['reference_speaker_seconds']
        for name,(errors,denom) in values.items():
            add(cohort,'MCA-DCF-DS','Local NSD '+name+' session-specific KD','LibriCSS',phase,d['recordings'],'recordings','DER',errors/denom,
                'Separately trained local NOTSOFAR simulation teacher, SC initialization and LibriCSS pseudo-labels. No original RTM or trained MC front end.')
    if (M/'notsofar_verified_prefix/summary.json').is_file():
        p,d=source('notsofar_verified_prefix')
        for r in d['conditions']:
            add(p,'Beyond DER',r['profile']+' and fixed native Kaldi','NOTSOFAR','test recovery-time prefix',r['words'],'reference words',r['metric'],r['rate'],f"{d['meetings']} meetings with verified transcription before host interruption.",r['ci95'])
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        if not (M/'notsofar_native_whisper'/cohort/'summary.json').is_file():continue
        p,d=source('notsofar_native_whisper/'+cohort)
        for r in d['conditions']:
            if r['metric']=='organizer tcorcWER' and r['profile']!='single_stream':continue
            add(p,'Beyond DER','Organizer native Whisper Large-v3 / '+r['profile'],'NOTSOFAR',cohort,r['words'],'reference words',r['metric'],r['rate'],
                f"{d['devices']} microphone-zero inputs, {d['meetings']} meetings. reference_activity supplies the original GT labels. Same released native ASR for all speaker assignments.",r['CI95'])
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        if not (M/'notsofar_challenge_sc_nsd'/cohort/'summary.json').is_file():continue
        p,d=source('notsofar_challenge_sc_nsd/'+cohort)
        for v in d['profiles']:
            for metric,key in [('DER','DER'),('organizer tcpWER','organizer_tcpWER')]:
                lexical=key=='organizer_tcpWER'
                bounds=v['paired_meeting_CI95']
                add(p,'MCA-DCF-DS',v['profile']+' precursor','NOTSOFAR '+cohort,cohort.split('/')[0],
                    v['reference_words'] if lexical else v['devices'],'reference words' if lexical else 'physical devices',
                    metric,v[key],f"{v['meetings']} meetings, original unseparated channel zero and fixed native Whisper.",
                    bounds[key] if bounds else None,rtf=v['combined_stage_RTF'],time_scope='Recorded diarizer stages and ASR, excludes scorer and cached model load')
    if (M/'mmau_speaker_count/summary.json').is_file():
        p,d=source('mmau_speaker_count')
        for v in d['groups']:
            model='RAISE' if v['model']=='DIRECT' else 'Beyond DER'
            scope='Closed-set multiple-choice question' if model=='RAISE' else 'Open-set audio-only estimate from frozen local EEND'
            add(p,model,v['model'],'MMAU speech Counting','test-mini '+v['cohort'],v['n'],'questions','exact speaker count',v['accuracy'],scope,v['CI95'])
    for cohort in ('dev/scores','test/scores_first_pair','test/scores'):
        if not (M/'notsofar_challenge_nsd_spatial'/cohort/'summary.json').is_file():continue
        p,v=source('notsofar_challenge_nsd_spatial/'+cohort)
        for metric,key in [('DER','DER'),('organizer tcpWER','organizer_tcpWER')]:
            lex=key=='organizer_tcpWER'
            add(p,'MCA-DCF-DS','Qualified SC + NSD + native 7-channel WPE/cACGMM','NOTSOFAR '+cohort,cohort.split('/')[0],
                v['reference_words'] if lex else v['devices'],'reference words' if lex else 'physical devices',
                metric,v[key],'Activity-conditioned assignment of unchanged organizer Whisper words',v['interval_tcpWER' if lex else 'interval_DER'],
                rtf=v['stage_RTF'],time_scope='Measured SC, NSD, original spatial, verified interleaving and ASR stages')
    if (M/'notsofar_challenge_devices/summary.json').is_file():
        p,d=source('notsofar_challenge_devices')
        for row in d['profiles']:
            for key in ('DER','MI','FA','CF','mean_meeting_JER','first_stop_MAE'):
                add(p,'Beyond DER',row['profile']+' / '+row['family'],'NOTSOFAR CHiME-8 Task 2','eval-small',row['meetings'],'meetings',key,row[key],
                    'Locally trained model. Both physical arrays supplied by the organizer for each meeting. Zero collar, overlap included.', row['DER_CI95'] if key=='DER' else None)
    if (M/'spatialnet_representation_ablation/summary.json').exists():
        p,d=source('spatialnet_representation_ablation')
        for r in d['probes']:
            add(p,'SpatialNet',r['representation']+' / '+r['readout'],'NOTSOFAR simulation','validation',r['n'],'labeled STFT frames','concurrent-count probe accuracy',r['accuracy'],'1,000-update frozen checkpoint, 9 validation scenes. Raw input control is log magnitude at microphone zero.')
        for r in d['acoustic']:
            add(p,'SpatialNet',r['action'],'NOTSOFAR simulation','validation',r['targets'],'matched target images','SI-SDR gain over raw (dB)',r['mean_gain'],'Capacity-matched 1,000-update Small, common original seven-channel mixtures, oracle output permutation.')
    if (M/'notsofar_matched_extractors/summary.json').is_file():
        p,d=source('notsofar_matched_extractors')
        names={'array_four':'ArrayDPS','array_seven':'ArrayDPS','mca':'MCA-DCF-DS','spatialnet':'SpatialNet'}
        for result in d['results']:
            if result['threshold_dB']!=0:continue
            for action,model in names.items():
                add(p,model,action,'NOTSOFAR original simulation','validation',result['available'][action],'assigned source images',
                    'mean SI-SDR change (dB)',result['gains_dB'][action],result['scope']+'; 8 kHz common band, mic zero. Oracle source assignment or supplied activity. Unassigned source images excluded from the mean.')
    for folder,label in [('mca_joint_long_context','Original training'),('mca_joint_near_field','Six near-field room substitutions')]:
        f=M/folder/'source_evaluation.json'
        if f.is_file():
            v=json.loads(f.read_text())
            gain=v['near_field_gain'] if folder.endswith('near_field') else v['means']['12.8 s joint training']
            add(f,'MCA-DCF-DS',label,'NOTSOFAR official simulations','validation',v['targets'],'active source images','SI-SDR change vs microphone (dB)',gain,'12.8-second shared validation inputs. Equal 240-update local joint models and oracle source enrollment.')
    f=M/'mca_joint_near_field/source_evaluation.json'
    if f.is_file():
        v=json.loads(f.read_text());c=v['contrast']
        add(f,'MCA-DCF-DS','Near-field substitution vs original training','NOTSOFAR official simulations','validation',v['targets'],'matched source images','Paired SI-SDR difference (dB)',c['mean'],'Identical six evaluation scenes and update budget.',[c['ci_low'],c['ci_high']])
    f=M/'patse_author_activity/summary.json'
    if f.is_file():
        v=json.loads(f.read_text());q=next(r for r in v['stats'] if r['method']=='PATSE')
        add(f,'PATSE','Released trained-model audio with a fixed Silero VAD','TEIDAN','author demo',1,'selected recording','Fraction of output time with two or more VAD-active streams',(q['active_2_s']+q['active_3_s'])/v['common_seconds'],'Descriptive overlapping output activity. No reference turn or transcript annotation.')
    f=M/'mcorec_development_diarization/summary.json'
    if f.is_file():
        v=json.loads(f.read_text())
        for q in v['profiles']:
            for label,col in [('DER','DER'),('mean session JER','mean_session_JER'),('first-stop count MAE','first_stop_MAE')]:
                add(f,'Beyond DER',q['profile'],'MCoRec','dev',v['recordings'],'development sessions',label,q[col],v['scope'],rtf=q['RTF'],time_scope='Read native mono audio, shared FBANK and a single model CPU forward and decoding. Excludes scoring.')
    f=M/'phasecoder_rsl_test/recovered_first60/native_scores.json'
    if f.is_file():
        v=json.loads(f.read_text())
        for q in v['profiles']:
            n=q['active_frames']
            add(f,'PhaseCoder',q['profile'],'RSL2019','first 60 test files in archive order',n,'active 250 ms frames','Azimuth accuracy within 10 degrees',q['signed_accuracy10'],v['scope'],q['recording_bootstrap_accuracy95'])
            add(f,'PhaseCoder',q['profile'],'RSL2019','first 60 test files in archive order',n-q['abstentions'],'non-abstained active frames','Conditional azimuth MAE (degrees)',q['signed_conditional_MAE_deg'],v['scope'])
            add(f,'PhaseCoder',q['profile'],'RSL2019','first 60 test files in archive order',q['distance_coverage'],'non-abstained distance frames','Conditional distance MAE (m)',q['distance_MAE_m'],v['scope'])
    f=Path('results/failure_analysis/notsofar_initializer_full/summary.json')
    if f.is_file():
        d=json.loads(f.read_text())
        for row in d['scores']:
            for name,key in [('DER','DER'),('Miss rate','miss_seconds'),('False alarm rate','false_alarm_seconds'),('Confusion rate','confusion_seconds'),('Mean device JER','mean_device_JER')]:
                add(f,'MCA-DCF-DS','Single-channel precursor / '+row['action'],'NOTSOFAR official paired devices','test',d['devices'],'microphone arrays',name,row[key],d['scope'],rtf=row['stage_RTF'],time_scope='Recorded SC frontend or complete SC-to-NSD processing per device. Excludes post-hoc scoring.')
    for cohort in ['first60','whole']:
        f=M/f'phasecoder_rsl_test/colab_{cohort}/summary.json'
        if not f.is_file():continue
        v=json.loads(f.read_text())
        for q in v['conditions']:
            profile=q['profile']+' / released Colab decoder'
            add(f,'PhaseCoder',profile,'RSL2019',cohort,q['active_frames'],'active 250 ms frames','Colab azimuth accuracy within 10 degrees',q['colab_acc10'],v['scope'],q['accuracy_recording_CI95'])
            add(f,'PhaseCoder',profile,'RSL2019',cohort,q['active_frames']-q['azimuth_abstentions'],'non-abstained active frames','Colab conditional azimuth MAE (degrees)',q['colab_azimuth_conditional_MAE_deg'],v['scope'])
            add(f,'PhaseCoder',profile,'RSL2019',cohort,q['active_frames']-q['distance_last_class'],'non-abstained distance frames','Conditional distance MAE on Colab grid (m)',q['colab_conditional_physical_distance_MAE_m'],v['scope'])
    f=M/'phasecoder_rsl_test/whole_test_directory.json'
    if f.is_file():
        d=json.loads(f.read_text())
        for q in d['profiles']:
            profile=q['profile']+' / registered signed azimuth and physical-only distance bins'
            add(f,'PhaseCoder',profile,'RSL2019','complete original test directory',q['active_frames'],'active 250 ms frames','Azimuth accuracy within 10 degrees',q['signed_accuracy10'],'Four physical microphone channels, local activity and coordinate convention. All active frames include abstentions.',q['recording_bootstrap_accuracy95'])
            add(f,'PhaseCoder',profile,'RSL2019','complete original test directory',q['active_frames']-q['abstentions'],'non-abstained active frames','Conditional azimuth MAE (degrees)',q['signed_conditional_MAE_deg'],'Abstentions excluded from angular error.')
            add(f,'PhaseCoder',profile,'RSL2019','complete original test directory',q['distance_coverage'],'non-abstained distance frames','Conditional distance MAE (m)',q['distance_MAE_m'],'Local physical-only bin grid; last class excluded.')
    f=M/'phasecoder_rsl_test/original_conditions/summary.json'
    if f.is_file():
        d=json.loads(f.read_text())
        for q in d['matched']:
            add(f,'PhaseCoder',q['gain']+' / '+q['condition'],'RSL2019','complete original test directory',q['matched_positions'],'matched azimuth-distance positions','Change in Acc@10 vs undisturbed (percentage points)',q['delta_pp'],d['scope'],[q['low_pp'],q['high_pp']])
    for updates in (1000,2100):
        f=M/'spatialnet_intermediate_dev'/str(updates)/'summary.json'
        if f.is_file():
            q=json.loads(f.read_text())
            add(f,'SpatialNet',f'Original Small, {updates} local updates, oracle output stream','LibriCSS','dev, complete session0',
                q['reference_words'],'reference words','WER',q['WER'],q['scope'],rtf=q['stage_RTF'],
                time_scope='CPU model inference and native BLSTM/lattice decoding at fixed raw-development setting.')
    f=M/'phasecoder_rsl_test/channel_subsets/scores/summary.json'
    if f.is_file():
        q=json.loads(f.read_text())
        for v in q['subsets']:
            cfg='Original PCM, microphone IDs '+v['subset']
            add(f,'PhaseCoder',cfg,'RSL2019','complete original test directory',v['active'],'active 250 ms frames','Azimuth within 10 degrees',v['acc10'],'Subset ablation on the registered signed-angle coordinates. The four-channel control reproduced the original outputs.')
            add(f,'PhaseCoder',cfg,'RSL2019','complete original test directory',v['active'],'active 250 ms frames','Abstention fraction',v['abstained']/v['active'],'No-source head decision at known active time.')
    f=M/'phasecoder_rsl_test/confidence/summary.json'
    if f.is_file():
        q=json.loads(f.read_text())
        for v in q['calibration']:
            for k in ['ECE','Brier']:
                add(f,'PhaseCoder',v['mode'],'RSL2019','complete original test directory',v['emitted'],'frames with emitted azimuth',k,v[k],q['scope'])
    for block in ['ta','eda']:
        f=M/'ramc_reference_counts'/block/'summary.json'
        if f.exists():
            q=json.loads(f.read_text())
            for v in q['conditions']:
                variant=v['profile']+' / '+v['reference']
                for metric,key in [('DER','pooled_DER'),('first-stop count MAE','count_MAE')]:
                    add(f,'Beyond DER',variant,'MagicData-RAMC','test',v['meetings'],'conversations',metric,v[key],q['scope'],v[key+'_CI95'])
    timing_rows=[]
    for n in (10,80):
        f=M/'notsofar_native_whisper/test'/f'timing_{n}_meetings/summary.json'
        if f.exists():
            q=json.loads(f.read_text())
            timing_rows.append(dict(meetings=n,devices=q['devices'],input_s=q['source_s'],ASR_s=q['observed_s'],
                              RTF=q['ASR_RTF'],RTF_CI95_low=q['RTF_paired_recording_bootstrap_CI95'][0],
                              RTF_CI95_high=q['RTF_paired_recording_bootstrap_CI95'][1],peak_GPU_bytes=q['peak_gpu_bytes'],
                              projected_remaining_ASR_s=q['projected_remaining_s'],scope=q['scope'],source=str(f),sha256=digest(f)))
    if timing_rows:
        with (TABLE.parent/'notsofar_organizer_asr_efficiency.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=timing_rows[0].keys());writer.writeheader();writer.writerows(timing_rows)
    cache={p:digest(p) for p in {r['source'] for r in rows}}
    for r in rows:r['source_sha256']=cache[r['source']]
    with TABLE.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(len(rows),'measured task/condition/metric rows from',len(cache),'native summaries')


if __name__=='__main__':main()
