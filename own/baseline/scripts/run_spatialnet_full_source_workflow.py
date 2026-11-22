"""Durable acquisition -> parity -> full-budget training workflow, no completion shortcut."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--acquisition-pid', type=int)
    parser.add_argument('--output', default='results/metrics/spatialnet_full_source_local')
    args = parser.parse_args()
    root = Path('results/logs/spatialnet_full_source_workflow'); root.mkdir(parents=True, exist_ok=True)
    state_path = root/'state.json'
    def state(stage, **values):
        item = dict(stage=stage, supervisor_pid=os.getpid(), time_unix=time.time(),
            training_output=args.output, full_seven_baselines_complete=False, **values)
        temp = state_path.with_suffix('.tmp'); temp.write_text(json.dumps(item,indent=2)+'\n'); temp.replace(state_path)
        print(json.dumps(item),flush=True)
    def run(name, command, handle_native_oom=False):
        path=root/(name+'.log')
        initial_bytes=path.stat().st_size if path.exists() else 0
        with path.open('a') as log:
            child = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            state(name, child_pid=child.pid, command=command)
            code = child.wait()
        if code and handle_native_oom:
            with path.open('rb') as log:
                log.seek(max(initial_bytes,path.stat().st_size-8192))
                if b'GPUassert: out of memory' in log.read():return False
        if code:
            state('failed', failed_stage=name, returncode=code, log=str(root/(name+'.log')))
            raise SystemExit(code)
        return True
    if args.acquisition_pid:
        process = Path('/proc')/str(args.acquisition_pid)/'cmdline'
        def acquisition_alive():
            try: return b'scripts.acquire_librispeech460_local' in process.read_bytes()
            except FileNotFoundError: return False
        while acquisition_alive():
            state('acquiring_full_original_corpus', child_pid=args.acquisition_pid,
                log='results/logs/librispeech460_local_acquisition_v2.log')
            time.sleep(30)
    # This verifies/reuses already completed extraction or reacquires interrupted data.
    run('acquire_verify', [sys.executable,'-u','-m','scripts.acquire_librispeech460_local'])
    if not Path(args.output).exists():
        run('original_mixer_parity', [sys.executable,'-u','-m','scripts.validate_spatialnet_streaming',
            '--assets','configs/spatialnet_local_original.json'])
    command = [sys.executable,'-u','-m','baselines.spatialnet.train_streaming',
        '--assets','configs/spatialnet_local_original.json','--output',args.output,'--epochs','100','--size','small']
    if Path(args.output).exists(): command.append('--resume')
    training = Path(args.output)
    if not (training/'completion.json').exists():
        # Native gpuRIR may request up to 4 GB for initialRIR alone. The trainer
        # releases its own cache before calling it. Raise admission headroom only
        # after an actual failed attempt, and retain every early completed step.
        required=3500
        while True:
            free_mib=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                '--format=csv,noheader,nounits'],text=True).strip())
            if free_mib<required:
                state('waiting_for_GPU_after_measured_gpuRIR_allocation_failure',free_mib=free_mib,
                      required_free_mib=required,training_checkpoint=str(training/'latest.pt'))
                time.sleep(30)
                continue
            if run('full_source_training',command,handle_native_oom=True):break
            if '--resume' not in command:command.append('--resume')
            if free_mib>=14500:
                raise RuntimeError('Native gpuRIR allocation failed even with most of the device free. See full_source_training.log.')
            required=min(14500,max(required+768,free_mib+768))
    dev_output = training/'validation_averaged.json'
    if not dev_output.exists():
        run('averaged_model_development_ASR', [sys.executable,'-u','-m','baselines.spatialnet.validate_asr',
            '--checkpoint',str(training/'averaged.pt'),'--output',str(dev_output),
            '--selection-policy','corrected_dev_min','--asr-device','cpu'])
    from baselines.spatialnet.train_streaming import compact_validation
    compact_validation(dev_output)
    run('held_out_original_utterance_evaluation', [sys.executable,'-u','-m','experiments.spatialnet_trained_original_asr',
        '--training-run',args.output,'--development',str(dev_output),'--output',str(training/'test_original_ASR')])
    state('small_training_and_original_ASR_finished_other_baselines_pending',
        completion_receipt=str(training/'test_original_ASR/completion.json'))


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
