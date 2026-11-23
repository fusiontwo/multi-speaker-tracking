"""Index the exact definitions that underlie the independent measurements and release gaps."""
import ast
import csv
import json
from pathlib import Path
import subprocess
from evaluation.io import digest

OUT=Path('results/metrics/independent_audit')
TABLE=Path('results/tables/independent_paper_to_code.csv')
PAPERS={
    'SpatialNet':('spatialnet','https://doi.org/10.1109/TASLP.2024.3357036'),
    'MCA-DCF-DS':('mca_dcf_ds','https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf'),
    'PATSE':('patse','https://arxiv.org/abs/2606.29497'),
    'Beyond DER':('beyond_der','https://arxiv.org/abs/2609.27315'),
    'PhaseCoder':('phasecoder','https://proceedings.mlr.press/v306/dementyev26a.html'),
    'ArrayDPS':('arraydps','https://proceedings.mlr.press/v267/xu25f.html')}
# Each row identifies an actual call or an explicitly inactive training/diagnostic path.
MAP = {
'SpatialNet': """
III complex TF and ref normalization|baselines/spatialnet/system.py|SpatialSystem.spectra|strict seven-channel input, interleaved real/imag
III cross-band and narrow-band residual order|vendor/nbss/models/arch/SpatialNet.py|SpatialNetLayer.forward|all eight layers traced
III grouped local frequency and full band|vendor/nbss/models/arch/SpatialNet.py|SpatialNetLayer._fconv,SpatialNetLayer._full|two local stages and shared full-band transform
III narrow-band self attention and temporal conv FFN|vendor/nbss/models/arch/SpatialNet.py|SpatialNetLayer._tsa,SpatialNetLayer._tconvffn|all blocks traced
III transform to waveform|vendor/nbss/SharedTrainer.py|TrainModule.forward|verbatim official method versus wrapper, same weights
IV training target, PIT negative SA-SDR|baselines/spatialnet/system.py|SpatialSystem.supervised_loss,load_trained|training objective and strict loader
IV LibriCSS mixture simulation|vendor/nbss/data_loaders/libricss.py|LibriCSSDataset.__getitem__|official mixer used by local streaming training
IV train schedule and assets|baselines/spatialnet/train_streaming.py|main|historical local training, 20k mixtures in epoch one
Evaluation chunk identity|baselines/spatialnet/continuous.py|stitch|4 s with 2 s hop, overlap-based stream alignment
Evaluation stream choice and ASR|experiments/spatialnet_paper_streams.py|select_energy,run_group|only sum of waveform squares for deployed choice
Evaluation original Kaldi decoder|evaluation/libricss_original_asr.py|decode|release excerpt boundaries, locked LM/WIP
""",
'MCA-DCF-DS':"""
Fig.1 reference channel estimated enrollment and NSD|baselines/mca_dcf_ds/infer_four_stream.py|main|active SC prior, enrollment, same seven physical channels
Eq.1 public SC NSD model|vendor/nsd_ms2s/local/model_S2S_weight_input_DIM.py|MULTI_MAM_SE_S2S_model.forward|author NSD code with locally joint-trained parameters
Eq.1 and window identity|baselines/mca_dcf_ds/session_nsd.py|identity_overlap_mean,binary_segments|NSD estimates maintain global speaker indices
Eqs.2-4 and 6 IPD|baselines/mca_dcf_ds/components.py|mc_features|activity broadcast, magnitude, six signed IPDs
Eqs.6-7 normalized features and mask order|baselines/mca_dcf_ds/repair_spatial_transfer.py|TransferredMC.forward|active local transferred MC network
Eq.7 Conformer|vendor/dcf_ds/local_gb/css_conformer_noise_jointrain_800_sc/css_with_conformer/nnet/conformer.py|ConformerCSS.forward|public predecessor with local dimensions, 18 blocks traced
Eq.8 WTA SCM and MVDR|baselines/mca_dcf_ds/author_mvdr.py|original_functions,beamform|predecessor beamformer, all six output pairs checked
Eq.4 window mean and speaker indexing|baselines/mca_dcf_ds/continuous_mc.py|select_roster,separate|stable slot-to-enrollment mapping, overlap accumulation
Eq.5 and local noise objective|baselines/mca_dcf_ds/repair_spatial_transfer.py|initialize,main|training provenance, fitted speech and noise heads
Fig.1 estimated RTTM to ASR|experiments/mca_rttm_words.py|main|identical integer boundaries and frozen Whisper for both arms
Eqs.9-13 SI-SSD and spatial refinement|baselines/mca_dcf_ds/official_spatial.py|spatial_window|separate spatial experiment, inactive in frozen MC branch
Eqs.10-13 posterior cleanup|baselines/mca_dcf_ds/components.py|clean_spatial_prior|separate adaptation path, inactive in frozen branch
Eqs.14-16 data adaptation and distillation|baselines/mca_dcf_ds/components.py|shifted_multichannel_sum,distillation|separate training code, absent from frozen weight lineage
RTM teacher/student provenance|baselines/mca_dcf_ds/train_adaptation.py|checkpoint_contract,main|separate student training, never supplies frozen weight
Fig.1(d) channel probability mean|baselines/mca_dcf_ds/channel_fusion.py|fuse|separate channel-fusion branch, frozen NSD uses reference channel
""",
'PATSE':"""
Fig.1 official TIGER and band feature encoder|baselines/patse/tiger_backbone.py|load_backbone|strict public precursor, trained local weights
Fig.1 recurrent band separator|vendor/tiger/look2hear/models/tiger.py|Recurrent.forward|shared separator compared with the precursor at identical weights
Sec.2 MCFF|baselines/patse/components.py|ConvMCFF.forward|local transformation and fusion with channel averages
DOA-guided spatial encoder, IPD/PSF|baselines/patse/components.py|pair_features|all six pairs, known plane wave
Eq.7 far-field phase|baselines/patse/model.py|phases_from_geometry|metres, Hz, directed pairs
DOA-conditioned TF encoding and scale / shift|baselines/patse/model.py|SpatialEncoder.forward,PATSE.forward|per-band pair processing, target decoder
Fig.1 FiLM|baselines/patse/components.py|SpatialConditioner.forward|feature scaling and offset before separator
Eqs.12-14 silent energy and active SNR|baselines/patse/components.py|activity_aware_loss|loss and exact independent waveform gradient
Sec.3.1 simulation and target image|baselines/patse/simulated_dialogues.py|render|common gain, reference mic image and target activity
Long-form target extraction|baselines/patse/session_inference.py|extract_session|explicit local seam convention, fixed target direction
""",
'Beyond DER':"""
Sec.IV-B input labels and clock|baselines/beyond_der/data.py|features,targets|23-dimensional mono fbank, frame-centre labels
Eq.1 summary and temporal upsampling|baselines/beyond_der/model.py|Encoder.forward,SummaryConformerBlock.forward|CSV bypasses convolution, six Conformers
Eq.1 EEND-TA and sequential EDA|baselines/beyond_der/model.py|TransformerAttractor.forward,EncoderDecoderAttractor.forward|distinct frozen checkpoints
Eq.2 logits and ordered first stop|baselines/beyond_der/model.py|EEND.forward,decode_segments|normalized attractors, no session-local sorting
Inference threshold and all-positive fallback|baselines/beyond_der/losses.py|first_stop|0.5 existence, equals stops, all above returns nine
Eqs.3-4 Hungarian BCE and ordered existence|baselines/beyond_der/losses.py|hungarian_match,components|candidate domain given explicitly, independent exhaustive assignment
Eqs.5-9 gated BCE and speaker balancing|baselines/beyond_der/losses.py|components,objective|alpha2, beta1 and empty-slot term, value and both gradients
Sec.IV-B physical batch and top-ten average|baselines/beyond_der/physical_batch.py|forward_recordings,normalize_batch|shared unpadded BN, training profile correction
Sec.IV training entry|baselines/beyond_der/train.py|main,physical_batch_backward|paper mode batch fix, original local checkpoint uses serial BN
Sec.IV-B local averaging|baselines/beyond_der/run.py|average|ten validation-ranked models, original pretraining absent
""",
'PhaseCoder':"""
Sec.3 magnitude and phase|vendor/phasecoder/phasecoder_jax/utils.py|get_mag_phase_features|16 kHz STFT and synchronized PCM
Official checkpoint restore|vendor/phasecoder/phasecoder_jax/checkpoint_utils.py|load_model|unmodified native restore on schema-only overlay; original OCDBT weights
Geometry positional encoding|vendor/phasecoder/phasecoder_jax/phasecoder_model.py|arbitrary_mic_geometry_embeddings,convert_mics_to_spherical_coordinates|ordered measured XYZ, centroid and geometry
Sec.3 frame/mic patches, CLS, heads|vendor/phasecoder/phasecoder_jax/phasecoder_model.py|PhasecoderModel.__call__|released geometry repeat, all five transformer blocks traced
Sec.3 microphone i geometry assignment|baselines/phasecoder/frame_major.py|microphone_tokens,eval_step|explicit paper-index diagnostic, weights frozen
Official pretrained leaves|baselines/phasecoder/checkpoint_compat.py|load_published_ocdbt|strict OCDBT restore
Sec.3 inference and public embeddings|baselines/phasecoder/extractor.py|PhaseCoderExtractor.extract|release layout default, frame-major opt-in
Physical frame and ground truth|evaluation/locata.py|source_coordinates,load_recording|measured geometry, original sample clock
Azimuth-bin audit|experiments/independent_phase_audit.py|record,parity|prespecified signed mapping, no-source counts as an error
""",
'ArrayDPS':"""
Released EMA loading order|vendor/arraydps/src/utils/setup.py|load_ema_weights|actual separate.py reference driver, unmodified restore
Sec.3 released EDM prior and inference parameters|baselines/arraydps/run.py|main|strict EMA, common 8 kHz signal, power-of-two padding
Release prior parameter graph|baselines/arraydps/run.py|configure_inference_prior|release graph by default, pre-audit graph explicitly replayable
Algorithm 2 and Appendix C conditional gradients|vendor/arraydps/src/sampler_spatial_v1_reverb_iva_8kHz.py|Sampler.get_score_rec_guidance,Sampler.separate|local overlay vs unmodified upstream, 400 steps
Blind RIR estimate by FCP|vendor/arraydps/src/FCP.py|FCP_V1.forward|blind filtering and unpadded final reference image
IVA initialization|vendor/arraydps/src/IVA.py|IVA.forward|Gaussian/T-ISS with projection back to mic 0
Evaluation, target early+tail, ref mic|vendor/arraydps/separate.py|run_inference|released code uses source references for benchmarking and optional trial stopping
Scale-fit SDR in release|vendor/arraydps/sdr.py|calc_sdr,batch_SDR_torch|uncentered one-tap projection, separate from 512-tap BSS Eval SDR
Appendix E.1 geometry and Section 4.4 scoring|experiments/independent_array_audit.py|render,score|local 2-talker 3-mic scenes, independent PIT SDR and SI-SDR
"""}
EVIDENCE={'SpatialNet':'spatial_parity.json / spatial_test.json','MCA-DCF-DS':'spatial_equations.json / mca/mask_diagnosis.json / real_rescores.json','PATSE':'spatial_equations.json / patse.json','Beyond DER':'beyond.json / beyond_batch_fix.json / beyond_capacity.json / real_rescores.json','PhaseCoder':'phasecoder/results.json','ArrayDPS':'arraydps/scores_v3.json / arraydps/meetings/paired.json / arraydps/scene0/release_cli.json'}
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tables=[];source_manifest={}
    for model,entries in MAP.items():
        slug,url=PAPERS[model]
        for row in entries.strip().splitlines():
            part,file,symbols,path=row.split('|')
            f=Path(file)
            src=f.read_bytes();tree=ast.parse(src)
            for symbol in symbols.split(','):
                node=tree
                for name in symbol.split('.'):
                    node=next(n for n in node.body if getattr(n,'name',None)==name)
                tables.append(dict(model=model,primary=url,paper_section=part,file=file,symbol=symbol,line=node.lineno,
                    executed_or_excluded=path,evidence_folder='results/metrics/independent_audit',evidence_files=EVIDENCE[model]))
            source_manifest[file]=digest(f)
            if file.startswith('vendor/'):
                repo=Path(*f.parts[:2])
                blob=subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+str(f.relative_to(repo))])
                assert src==blob,file
    with TABLE.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
    repos={}
    for p in ['arraydps','phasecoder','nbss','nsd_ms2s','dcf_ds','tiger','cacgmm_refinement','notsofar_challenge']:
        repo=Path('vendor')/p
        repos[p]={k:subprocess.check_output(cmd,text=True).strip() for k,cmd in [('commit',['git','-C',str(repo),'rev-parse','HEAD']),('origin',['git','-C',str(repo),'remote','get-url','origin'])]}
    sources={slug:dict(url=url,pdf=digest(f'docs/papers/{slug}.pdf'),text=digest(f'docs/papers/{slug}.txt')) for slug,url in PAPERS.values()}
    for slug in ('dcf_ds','si_ssd','eend_ta','eend_summary','eend_limits','eend_chunk_shuffle','tiger'):
        sources[slug]=dict(pdf=digest(f'docs/papers/{slug}.pdf'),text=digest(f'docs/papers/{slug}.txt'))
    (OUT/'primary_sources.json').write_text(json.dumps(dict(papers=sources,upstream=repos,files=source_manifest,equations=digest(TABLE)),indent=2))
if __name__=='__main__':main()
