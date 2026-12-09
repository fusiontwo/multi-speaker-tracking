"""Held-out cross tabs; masked outside the final A1 time block for figures 4 and 5."""
import numpy as np
import pandas as pd
import evaluate as v
import experiment as e

cs,z=v.load(4,['joint'])
tab=pd.read_csv(v.RT/'subsets-4.csv')
lookup={v.bitmask(c):i for i,c in enumerate(cs)}
ids=pd.read_csv(v.RT/'envelope_windows.csv').subset_mask.map(lookup).to_numpy()
fixed=tab.joint_dev.idxmax()
full=v.FULL['joint']
predictions={'full':full, 'fixed_dev':z['joint'][fixed], 'envelope_ridge':z['joint'][ids,v.W]}
for name in v.GROUPS:v.GROUPS[name]=v.GROUPS[name]&v.TEST
rows=[]
for name,y in predictions.items():
    rows.extend(v.policy_stats(4,'joint',name,y,full==v.GT))
v.save_csv(rows,'heldout_strata.csv')
