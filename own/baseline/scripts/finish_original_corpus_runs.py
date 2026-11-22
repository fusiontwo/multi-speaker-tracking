"""Supervise the registered local experiments and publish only completed, validated results."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
M=Path('results/metrics')
LOG=Path('results/logs/original_corpus_workflow')
GPU='.venv-gpu/bin/python'
CPU='.venv/bin/python'
JAX='.venv-phasecoder/bin/python'
EDA=Path('checkpoints/beyond_der_local_eda_baseline')
EDA_PLAN=Path('configs/beyond_der_eda_evaluation.json')


def stage(name,done,python,module,*args,needs=(),extra=()):
    return dict(name=name,done=Path(done),python=python,module=module,args=list(map(str,args)),
                needs=list(map(Path,needs)),extra=list(extra))


def live(stage):
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            cmd=p.read_bytes().decode(errors='replace').split('\0')
            if '-m' not in cmd or len(cmd)<=cmd.index('-m')+1:continue
            if cmd[cmd.index('-m')+1]!=stage['module']:continue
            if stage['module'].startswith('experiments.mandarin_meeting_') and stage['args'][-1] not in cmd:continue
            if stage['module']=='experiments.ramc_analysis' and ('--repack' in stage['args']) != ('--repack' in cmd):continue
            if stage['module']=='experiments.replay_patse_scoring' and ('--geometry' in stage['args']) != ('--geometry' in cmd):continue
            if stage['module']=='experiments.replay_geometric_scoring' and stage['args'][0] not in cmd:continue
            if stage['name'] in ('eda_training','eda_average','eda_evaluate') and not any('eda_baseline' in s or 'eda_evaluation' in s for s in cmd):continue
            return int(p.parent.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    return None


def main():
    os.chdir(ROOT)
    LOG.mkdir(exist_ok=True,parents=True)
    lock=(LOG/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_file=LOG/'state.json'
    state=json.loads(state_file.read_text()) if state_file.exists() else {'runs':{},'published_inputs':[]}
    def record():
        state['supervisor_pid']=os.getpid()
        state['updated_unix']=time.time()
        state['full_seven_reproductions_complete']=False
        tmp=state_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(state_file)
    jobs=[
        *[stage(n+'_inference',M/('beyond_der_'+n)/'complete.json',GPU,'experiments.mandarin_meeting_transfer','--corpus',n) for n in ['aishell4','alimeeting']],
        *[stage(n+'_score',M/('beyond_der_'+n)/'summary.json',CPU,'experiments.mandarin_meeting_analysis','--corpus',n,needs=[M/('beyond_der_'+n)/'complete.json']) for n in ['aishell4','alimeeting']],
        stage('replay_quality',M/'replay_processing_budget/quality_complete.json',CPU,'experiments.replay_channel_quality'),
        stage('replay_budget',M/'replay_processing_budget/summary.json',CPU,'experiments.replay_processing_budget',needs=[M/'patse_replay_transfer/summary.json',M/'replay_processing_budget/quality_complete.json']),
        stage('ramc_repack',M/'beyond_der_ramc_repack/complete.json',GPU,'experiments.ramc_test_repack'),
        stage('ramc_repack_score',M/'beyond_der_ramc_repack/summary.json',CPU,'experiments.ramc_analysis','--repack',needs=[M/'beyond_der_ramc_repack/complete.json']),
        stage('replay_exact_matched',M/'replay_matched_actions/whole/summary.json',CPU,'experiments.replay_matched_actions','--cohort','whole',needs=[M/'patse_replay_geometric/full_streamed/inference_complete.json',M/'patse_replay_transfer/inference_complete.json']),
        stage('replay_exact_bounds',M/'replay_matched_actions/whole/bounds/summary.json',CPU,'experiments.replay_word_bounds','--cohort','whole',needs=[M/'replay_matched_actions/whole/summary.json']),
        stage('vox_inference',M/'beyond_der_voxconverse/complete.json',GPU,'experiments.voxconverse_transfer'),
        stage('vox_score',M/'beyond_der_voxconverse/summary.json',CPU,'experiments.voxconverse_analysis',needs=[M/'beyond_der_voxconverse/complete.json']),
        stage('ramc_inference',M/'beyond_der_ramc/complete.json',GPU,'experiments.ramc_transfer'),
        stage('ramc_score',M/'beyond_der_ramc/summary.json',CPU,'experiments.ramc_analysis',needs=[M/'beyond_der_ramc/complete.json']),
        stage('replay_inference',M/'patse_replay_transfer/inference_complete.json',GPU,'experiments.replay_patse_transfer'),
        stage('replay_score',M/'patse_replay_transfer/summary.json',CPU,'experiments.replay_patse_scoring',needs=[M/'patse_replay_transfer/inference_complete.json']),
        stage('replay_word_score',M/'replay_verified_words/summary.json',CPU,'experiments.replay_verified_words',needs=[M/'patse_replay_transfer/summary.json',M/'replay_utterance_references/summary.json']),
        stage('replay_geometry',M/'patse_replay_geometric/first_dialogue/inference_complete.json',GPU,'experiments.replay_geometric_patse','--first-dialogue','--device','cpu'),
        stage('replay_geometry_acoustic',M/'patse_replay_geometric/first_dialogue/acoustic_summary.json',CPU,'experiments.replay_geometric_scoring','acoustic',needs=[M/'patse_replay_geometric/first_dialogue/inference_complete.json']),
        stage('replay_geometry_asr',M/'patse_replay_geometric/first_dialogue/lexical_summary.json',CPU,'experiments.replay_geometric_scoring','lexical',needs=[M/'patse_replay_geometric/first_dialogue/inference_complete.json',M/'patse_replay_transfer/inference_complete.json']),
        stage('replay_full_geometry',M/'patse_replay_geometric/full_streamed/inference_complete.json',GPU,'experiments.replay_geometric_full',needs=[M/'patse_replay_transfer/inference_complete.json',M/'patse_replay_geometric/first_dialogue/lexical_summary.json']),
        stage('replay_full_geometry_score',M/'patse_replay_geometric/full_streamed/summary.json',CPU,'experiments.replay_patse_scoring','--geometry',needs=[M/'patse_replay_geometric/full_streamed/inference_complete.json']),
        stage('rsl_acquisition',M/'rsl_release_inventory/complete.json',CPU,'scripts.rsl_release_inventory'),
        stage('rsl_native_score',M/'phasecoder_rsl_test/whole_test_directory.json',JAX,'experiments.rsl_test_localization','--watch'),
        stage('rsl_gain_full',M/'phasecoder_rsl_test/gain_whole/summary.json',CPU,'experiments.rsl_gain_analysis','--whole',needs=[M/'phasecoder_rsl_test/whole_test_directory.json']),
        stage('rsl_fixed_source',M/'phasecoder_rsl/all_positions.json',JAX,'experiments.phasecoder_rsl','--require-full',needs=[M/'rsl_release_inventory/complete.json']),
        stage('eda_training',EDA/'completion.json',GPU,'baselines.beyond_der.train_cached','--datasets','mcorec','notsofar','--config','baselines/beyond_der/train_eda_baseline_config.json','--output',EDA,'--device','cuda',extra=['--resume']),
        stage('eda_average',EDA/'averaged.pt',GPU,'baselines.beyond_der.run','average','--index',EDA/'validation_index.json','--output',EDA/'averaged.pt',needs=[EDA/'completion.json']),
        stage('eda_evaluate',M/'beyond_der_local/eda_baseline/libricss/completion.json',GPU,'experiments.beyond_der_local','evaluate','--plan',EDA_PLAN,'--profile','eda_baseline','--training',EDA,'--checkpoint',EDA/'averaged.pt',needs=[EDA/'averaged.pt']),
        stage('eda_score',M/'beyond_der_local/analysis_eda/summary.json',CPU,'experiments.beyond_der_eda_analysis',needs=[M/'beyond_der_local/eda_baseline/libricss/completion.json',M/'beyond_der_local/eda_baseline/notsofar/completion.json']),
        stage('patse_train',M/'patse_full_dialogue_pass/completion.json',GPU,'baselines.patse.train_dialogues','--epochs','1','--output',M/'patse_full_dialogue_pass',extra=['--resume']),
        stage('spatial_original_evaluation',M/'spatialnet_full_source_local/test_original_ASR/completion.json',GPU,'scripts.run_spatialnet_full_source_workflow')]
    publish={'replay_budget','ramc_repack_score','aishell4_score','alimeeting_score','replay_exact_bounds','rsl_gain_full','replay_full_geometry_score','replay_geometry_acoustic','replay_geometry_asr','vox_score','ramc_score','replay_score','replay_word_score','rsl_native_score','rsl_fixed_source','eda_score','patse_train','spatial_original_evaluation'}
    children={}
    environment=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    def launch(name,command,env):
        log=(LOG/(name+'.log')).open('a')
        p=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        log.close();children[name]=p
        return p.pid
    while True:
        for key,proc in list(children.items()):
            returned=proc.poll()
            if returned is not None:
                row=state['runs'][key]
                row['last_exit_code']=returned
                if returned:
                    row['failures']=row.get('failures',0)+1
                    row['last_failure_unix']=time.time()
                if key=='reports' and not returned:state['published_inputs']=row['pending']
                del children[key]
        for j in jobs:
            name=j['name'];row=state['runs'].setdefault(name,{})
            row.update(completion=str(j['done']),log=str(LOG/(name+'.log')))
            if name in children:
                row.update(status='running',pid=children[name].pid);continue
            if j['done'].exists():
                row['status']='completed_artifact';continue
            if any(not p.exists() for p in j['needs']):
                row['status']='waiting_on_required_artifact';continue
            pid=live(j)
            if pid:
                row.update(status='running',pid=pid);continue
            if row.get('failures',0)>=3:
                row['status']='failed_after_retries';continue
            if time.time()-row.get('last_failure_unix',0)<90:continue
            argv=[j['python'],'-u','-m',j['module'],*j['args'],*j['extra']]
            env=environment.copy()
            if name=='replay_geometry_asr':
                nvidia=Path('/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia')
                env['LD_LIBRARY_PATH']=os.pathsep.join([str(nvidia/'cublas/lib'),str(nvidia/'cudnn/lib'),env.get('LD_LIBRARY_PATH','')])
            if j['python']==JAX:
                env.update(JAX_PLATFORMS='cpu',XLA_FLAGS='--xla_cpu_multi_thread_eigen=false')
            pid=launch(name,argv,env)
            row.update(status='restarted_or_started',pid=pid,command=argv)
        ready=sorted(j['name'] for j in jobs if j['name'] in publish and j['done'].exists() and j['name'] not in children)
        if ready!=state['published_inputs'] and 'reports' not in children:
            row=state['runs'].setdefault('reports',{})
            if row.get('pending')!=ready:row['failures']=0
            if row.get('failures',0)<3 and time.time()-row.get('last_failure_unix',0)>90:
                cmd=[CPU,'-u','-m','scripts.publish_measured_results']
                if 'reports' not in children:row.update(pending=ready,pid=launch('reports',cmd,environment))
        record()
        if all(j['done'].exists() for j in jobs) and ready==state['published_inputs']:return
        time.sleep(30)


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
