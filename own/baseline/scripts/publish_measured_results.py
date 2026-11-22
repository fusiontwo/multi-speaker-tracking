"""Refresh reports, requirement registers and validation hashes after a completed analysis."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from scripts.provenance import source_hashes


def main():
    with Path('results/logs/report_refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if Path('results/metrics/patse_replay_transfer/target_scores.jsonl').exists() and Path('results/metrics/replay_verified_words/scored_utterances.jsonl').exists():
            subprocess.run([sys.executable,'-m','experiments.replay_steering_choice','--ready'],check=True)
        if Path('results/metrics/spatialnet_thousand_updates_libricss/groups/first_utterances/completion.json').exists():
            subprocess.run([sys.executable,'-m','experiments.spatialnet_partial_analysis'],check=True)
            subprocess.run([sys.executable,'-m','experiments.spatialnet_transcript_consistency'],check=True)
            if Path('results/metrics/spatialnet_corpus_voice_choice/groups/first_utterances.json').exists():
                subprocess.run([sys.executable,'-m','experiments.spatialnet_corpus_voice_scoring'],check=True)
        if Path('results/metrics/notsofar_timed_asr/test/scoring_complete.json').exists() and not Path('results/metrics/notsofar_word_failure/summary.json').exists():
            subprocess.run([sys.executable,'-m','experiments.notsofar_word_failure'],check=True)
        for module in ['scripts.tabulate_task_performance','scripts.update_measured_recovery_status','scripts.refresh_completion_audit',
                       'scripts.reports','scripts.validate_presentation','scripts.validate_measured_recovery','scripts.current_reproduction_status']:
            subprocess.run([sys.executable,'-m',module],check=True)
        record=Path('results/logs/own_source_snapshot.json')
        current=json.loads(record.read_text()) if record.exists() else {}
        manifest=Path(current.get('manifest','no_manifest'))
        if not manifest.is_file() or json.loads(manifest.read_text())['source_hashes']!=source_hashes():
            subprocess.run([sys.executable,'-m','scripts.snapshot_sources'],check=True)
        subprocess.run([sys.executable,'-m','scripts.provenance'],check=True)


if __name__=='__main__':main()
