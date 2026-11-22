"""Compare native tcpWER and paired, fixed-speaker lexical recoveries on the actual recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from evaluation.io import digest
from experiments.figures import plt,save as save_figure
from scripts.serial_experiments import save


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort=p.parse_args().cohort
    folder=Path('results/metrics/notsofar_joint_checkpoint')/cohort
    summary=folder/'summary.json';v=json.loads(summary.read_text());df=pd.DataFrame(v['rows'])
    y=np.arange(len(df));labels=[k.replace('MTG_','').replace('/mc_',' / ').removesuffix('_0') for k in df.recording]
    fig,(left,right)=plt.subplots(1,2,figsize=(7.1,max(2.6,.35*len(df)+1.25)),layout='constrained',sharey=True)
    methods=[('Raw','raw_errors','#596575','o'),('6 updates','early_errors','#127885','s'),('Joint 20 epochs','joint_errors','#a85034','D')]
    for label,key,color,m in methods:
        left.scatter(df[key]/df.words*100,y,color=color,marker=m,s=32,label=label,zorder=3)
    for i,r in df.iterrows():
        vals=[100*r[k]/r.words for _,k,_,_ in methods]
        left.hlines(i,min(vals),max(vals),color='#a5abad',lw=.9)
    left.set(yticks=y,yticklabels=labels,xlabel='Organizer tcpWER (%)',title='Word errors on every stream',ylim=(len(df)-.42,-.58))
    left.set_xlim(left=0);left.grid(axis='x',alpha=.2)
    left.legend(loc='upper center',bbox_to_anchor=(.5,-.28),frameon=False,ncol=3,fontsize=6.7)
    base=np.zeros(len(df))
    for key,label,col in [('unique_early','6 updates only','#127885'),('shared_gains','Both','#c3d3d2'),('unique_joint','Joint only','#a85034')]:
        vals=df[key].to_numpy()
        right.barh(y,vals,left=base,height=.37,color=col,edgecolor='white',linewidth=.7,label=label)
        for yi,(a,n) in enumerate(zip(base,vals,strict=True)):
            if n>=3:right.text(a+n/2,yi,str(n),ha='center',va='center',fontsize=7,color='#202b2c' if key=='shared_gains' else 'white')
        base+=vals
    right.set(xlabel='Newly covered turns (count)',title='Which separator recovered the words?')
    right.grid(axis='x',alpha=.18);right.legend(loc='upper center',bbox_to_anchor=(.5,-.28),frameon=False,ncol=3,fontsize=6.7)
    name='notsofar_paired_word_recovery_'+cohort.replace('/','_')
    save_figure(fig,name,'Matched organizer recognition on '+cohort+'. Left, tcpWER pools edit operations over all reference words per physical device. Right, count underlying turn/device instances where a separator newly covered all reference words on the fixed identity compared with the attributed raw microphone. Extra hypothesis words are scored separately. Shared and exclusive successes partition the retrospective union. The six-update and 20-epoch MC variants also differ in head count and training input. Devices from the same meeting share reference speech.',df)
    save(folder/'figure.json',dict(figure=name,table_sha256=digest(Path('results/tables')/(name+'.csv')),source_sha256=digest(summary)))


if __name__=='__main__':
    main()
