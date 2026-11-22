"""Repeat the registered paired comparison once on the preselected independent development meeting."""
import json
from pathlib import Path

from baselines.mca_dcf_ds import infer_four_stream
from evaluation.io import digest
from experiments.mca_rttm_words import main as score, Q, ACCEPT
from scripts.serial_experiments import save

PLAN=Q/'mca_acceptance/dev_replication_plan.json'
MODEL=Q/'mca_spatial_repair'


def read(path):return json.loads(path.read_text())


def main():
    plan=read(PLAN)
    test=MODEL/'MTG_32000/rttm_asr/summary.json';paired=read(test)
    if not paired['separated']['tcpWER']<paired['raw']['tcpWER']:
        save(Q/'mca_acceptance/dev_replication.json',dict(triggered=False,plan=digest(PLAN),test=digest(test)))
        return
    chosen=plan['selected']
    if digest(chosen['source'])!=chosen['sha256']:raise ValueError('Changed dev selection input')
    sid=chosen['session'];root=MODEL/sid
    if not (root/'complete.json').exists():
        infer_four_stream.main(['--model-dir',str(MODEL),'--session',sid,'--recording','mc_plaza_0',
                                '--output',str(root),'--acceptance',str(ACCEPT)])
    score(root)
    dev=root/'rttm_asr/summary.json';replication=read(dev)
    save(Q/'mca_acceptance/dev_replication.json',dict(triggered=True,plan=digest(PLAN),test=digest(test),session=sid,
        dev=str(dev),dev_hash=digest(dev),replicated=replication['separated']['tcpWER']<replication['raw']['tcpWER'],
        raw=replication['raw'],separated=replication['separated']))


if __name__=='__main__':main()
