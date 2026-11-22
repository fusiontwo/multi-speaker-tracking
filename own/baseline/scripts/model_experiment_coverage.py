"""Map each requested research experiment to model-specific measurements and open questions."""
import csv
from pathlib import Path
from evaluation.io import digest

M=Path('results/metrics')
OUT=Path('results/tables/baseline_experiment_coverage.csv')


def main():
    records=[]
    def add(model,exp,scope,corpus,metric,artifact,limit):
        p=Path(artifact) if artifact.startswith('results/') else M/artifact
        if not p.is_file():raise FileNotFoundError(p)
        records.append(dict(baseline=model,experiment=exp,status=scope,dataset_or_cohort=corpus,measurement=metric,
                            evidence=str(p),sha256=digest(p),remaining_or_applicability=limit))
    for exp,cohort,metric,file,remaining in [
        ('A','LibriCSS, NOTSOFAR','Estimated counts, speaker-time errors, missed turns across four locally trained models','beyond_der_local/nist_all_local/summary.json','Original pretrained baselines and licensed benchmark speakers.'),
        ('B','NOTSOFAR original evaluation devices','Device-dependent coverage on paired physical arrays','notsofar_device_identity/summary.json','Mono diarization frontend; the model has no IPD, SCM or DOA stream to remove.'),
        ('C','LibriCSS','Same initially missed utterances, mapped activity recovery','libricss_joint_failure/estimated_alignment_summary.json','The diarizer emits activity. Lexical recovery requires independently recognized and attributed words.'),
        ('D','Instrumented EEND runs','Native model operator counts and elapsed cost','native_compute/summary.json','The EEND-only profile measures computation. A diarizer-only matched-budget recovery curve was not measured.'),
        ('E','NOTSOFAR original evaluation devices','Gains and losses of fixed-identity activity when changing devices','notsofar_device_identity/summary.json','A missed word or hallucinated source cannot be labeled from activity alone.')]:
        add('Beyond DER',exp,'measured local transfer',cohort,metric,file,remaining)
    for exp,cohort,metric,file,remaining in [
        ('A','LibriCSS','NSD, estimated prior, channel and spatial errors, independently scored','nsd_initialized_spatial/summary.json','Original independently trained RTM and joint MC missing.'),
        ('B','NOTSOFAR first official test pair','Thirteen genuine microphone subsets, NIST DER and organizer tcpWER','notsofar_channel_fusion/test/scores_first_pair/summary.json','Shared estimated prior, repeated physical views of one meeting.'),
        ('C','LibriCSS','Fixed-speaker activity success matrix and recovery upper bound','libricss_joint_failure/estimated_alignment_summary.json','GT used for oracle choice; original final model absent.'),
        ('D','LibriCSS','Matched-budget fixed, dynamic and speaker-level oracle','speaker_channel_budget/summary.json','Complete-stage replay charges measured costs; online scheduling is untested.'),
        ('E','NOTSOFAR development','Paired recovered activity, full-token transitions, time-stamped insertions','results/recovery_oracle/notsofar_native_actions/dev/scores/summary.json','Local student/teacher, fixed words in this comparison. Separate re-decoding uses a qualified separator.')]:
        add('MCA-DCF-DS',exp,'measured components',cohort,metric,file,remaining)
    for exp,cohort,metric,file,remaining in [
        ('A','LibriCSS','Full 4,479-turn transcript changes','spatialnet_thousand_updates_libricss/all/summary.json','Utterance boundaries supplied. Separation has no native persistent speaker IDs.'),
        ('B','NOTSOFAR simulation','Cue removal, frozen representations, held-out target SI-SDR','spatialnet_representation_ablation/summary.json','Intermediate training, restricted scenes; retrained ablations outstanding.'),
        ('C','NOTSOFAR simulation crops','Same-source acoustic successes in multiple extractors','notsofar_matched_extractors/summary.json','Source-image improvement does not establish meeting-level missed-word recovery.'),
        ('D','LibriCSS 54 utterances','Actual selective second pass, measured detector and processing cost','spatialnet_selective_asr/summary.json','Available segment boundaries, not a continuous unknown-boundary scheduler.'),
        ('E','LibriCSS 54 utterances','Word-damage mechanisms in selective processing','spatialnet_selective_asr/damage_mechanism.json','Unpublished trained weights and fully trained entire-cohort comparison outstanding.')]:
        add('SpatialNet',exp,'measured local transfer',cohort,metric,file,remaining)
    for exp,cohort,metric,file,remaining in [
        ('A','LibriReplay','Transcript and target errors across 260 original recordings','patse_replay_transfer/summary.json','Local 28-update weights and supplied target direction; original TEIDAN unavailable.'),
        ('B','LibriReplay','Two steering conditions on identical microphones and dialogs','replay_steering_choice/all/summary.json','Room pose estimated using the declared calibration; not matched to original simulation training.'),
        ('C','LibriReplay','Unambiguous target-turn lexical gains and losses','replay_verified_words/summary.json','Word-identity and clock eligibility restrict denominator.'),
        ('D','LibriReplay','Estimated processing costs on actual recording outputs','replay_processing_budget/summary.json','Measured-stage replay, frozen choices, full PT/FT weights outstanding.'),
        ('E','LibriReplay','Previously fully correct reference phrases damaged after extraction','replay_verified_words/summary.json','Ambiguous boundaries and physically unverified word attribution excluded.')]:
        add('PATSE',exp,'measured local transfer',cohort,metric,file,remaining)
    loc='phasecoder_locata_transfer/analysis/summary.json'
    for exp,cohort,metric,file,remaining in [
        ('A','LOCATA','Source-frame hits and single-output misses in multi-source recordings',loc,'Head produces one direction. Persistent speaker IDs and separated speech are absent.'),
        ('B','LOCATA','Geometry, true channel subsets, learned representation and matched directions',loc,'Exact original evaluation conventions and elevation label grid unverified.'),
        ('C','LOCATA','Pairwise direction successes and union across channel profiles',loc,'Direction recovery only. Speech or word recovery would require a separate extraction action.'),
        ('D','LOCATA','Measured feature/model costs of channel profiles','phasecoder_locata_transfer/eval/costs.json','Measured localization cost only; equal-budget end-to-end missed-turn policy absent.'),
        ('E','RSL2019','Correct directions lost or gained across raw versus common input gain','phasecoder_rsl_test/gain_pre_reset36/summary.json','A localization loss is not a changed word or generated artifact.')]:
        add('PhaseCoder',exp,'measured localization scope',cohort,metric,file,remaining)
    for exp,cohort,metric,file,remaining in [
        ('A','LOCATA, original SMS-WSJ examples','Per-source blind separation on the matched reference subset','locata_arraydps/summary.json','Known source count and retrospective assignment; blind meeting diarization unavailable.'),
        ('B','NOTSOFAR simulation','Original 400-step prior with 4 versus 7 physical microphones','notsofar_matched_extractors/summary.json','Five crops from three scenes and one draw per tested subset.'),
        ('C','NOTSOFAR simulation','Exclusive successes and union on 13 target images','notsofar_matched_extractors/summary.json','Acoustic improvement threshold, no claim of extra recognized words.'),
        ('D','LibriCSS development','Five independent sampler draws, GT-free mixture likelihood, measured ASR cost','arraydps_five_trials/summary.json','One parent session, oracle boundaries/source count; full original WSJ benchmark missing.'),
        ('E','LibriCSS development','Reference phrases newly correct and previously correct phrases lost','arraydps_recipe_comparison/summary.json','Transcript/sampling diagnostics cannot establish the acoustic origin of every error.')]:
        add('ArrayDPS',exp,'measured separation scope',cohort,metric,file,remaining)
    for exp,scope,cohort,metric,file,remaining in [
        ('A','measured count/QA only','MMAU','Human-annotated speech-count questions','mmau_speaker_count/summary.json','QA has no reference speaker turns, identity assignment or complete word timeline.'),
        ('B','inapplicable to original path','MMAR/MMAU','Audio representation and actual question scope','raise_imagine_structured/summary.json','The original reasoning backends receive mono evidence; generated reference clips are not simultaneous microphones.'),
        ('C','measured QA component only','MMAR/MMAU selected QA fixtures','Explicit imagination path and choice verification','raise_imagine_structured/summary.json','A correct answer does not identify a previously missed speaker turn. Router is deferred.'),
        ('D','partial route costs','MMAR/MMAU selected QA fixtures','Actual backend-stage costs of explicit paths','raise_imagine_structured/summary.json','A reference-matched missed-turn compute frontier and autonomous paid routing were not measured.'),
        ('E','measured QA component only','Original EXTRACT fixture','Energy gate and real extracted-audio QA outcome','raise_extraction_validation/summary.json','An incorrect QA response with no acoustic source reference cannot label a hallucinated output.')]:
        add('RAISE',exp,scope,cohort,metric,file,remaining)
    for exp,rel,scope,metric,limit in [
        ('C','results/recovery_oracle/notsofar_native_actions','measured matched native actions','15-action fixed-identity activity and word transition matrix','Same original recognition, one fixed mapping, local teacher and retrospective oracle.'),
        ('E','results/failure_analysis/notsofar_separated_words','measured freshly recognized words','Initially correct reference words lost, unmatched tokens on different streams, tolerance sensitivity','The local separator has six optimizer updates. Timing and lexical duplication can flag candidates for acoustic review.')]:
        for cohort in ['test/scores','test/scores_first_pair','dev/scores']:
            p=Path(rel)/cohort/'summary.json'
            if not p.is_file():continue
            old=next(r for r in records if r['baseline']=='MCA-DCF-DS' and r['experiment']==exp)
            old.update(status=scope,dataset_or_cohort='NOTSOFAR '+cohort,measurement=metric,evidence=str(p),
                       sha256=digest(p),remaining_or_applicability=limit)
            break
    if len(records)!=35 or len({(x['baseline'],x['experiment']) for x in records})!=35:raise ValueError('Incomplete experiment register')
    with OUT.open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)


if __name__=='__main__':main()
