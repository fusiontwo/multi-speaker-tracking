"""Publish development outcomes with the actual eligible sample size in each overlap stratum."""
import json
from pathlib import Path

import pandas as pd
from evaluation.io import digest
from experiments.mcorec_development_inference import ROOT,main as infer
from scripts.serial_experiments import save


def main():
    if not (ROOT/'summary.json').exists():infer()
    outcome=json.loads((ROOT/'summary.json').read_text())
    table=Path('results/tables')/(outcome['figure']+'.csv')
    if digest(table)!=outcome['figure_table_sha256']:raise ValueError('Different development outcome')
    groups=pd.read_csv(table)
    sizes=groups.groupby('overlap')[['n','clusters']].nunique()
    if not sizes.eq(1).all().all():raise ValueError('Profiles used different development rosters')
    by=groups.drop_duplicates('overlap').set_index('overlap')
    caption=(f"Utterance misses on all 25 MCoRec development meetings under a 5% mapped-activity recall threshold. "
             f"The no-overlap stratum has {by.at[False,'n']:,} turns in {by.at[False,'clusters']} meetings, and the any-overlap "
             f"stratum has {by.at[True,'n']:,} turns in {by.at[True,'clusters']} meetings. Intervals resample the eligible meetings "
             "within each stratum. Four models take only native mono audio. These development meetings contributed to checkpoint selection. "
             "The public test split lacks timed reference speech.")
    figures=Path('results/figures');file=figures/(outcome['figure']+'.caption.txt')
    file.write_text(caption+'\n')
    index={p.name.removesuffix('.caption.txt'):p.read_text().strip() for p in sorted(figures.glob('*.caption.txt'))}
    save(figures/'captions.json',index)
    save(ROOT/'publication.json',dict(summary_sha256=digest(ROOT/'summary.json'),caption_sha256=digest(file),driver_sha256=digest(__file__)))


if __name__=='__main__':main()
