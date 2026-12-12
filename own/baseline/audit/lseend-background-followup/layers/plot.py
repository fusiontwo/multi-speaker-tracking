"""Plot the registered whole-meeting probe directly from the 18 scored recordings."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root / 'whole/result.json').read_bytes())
assert len(data['recordings']) == 18 and data['minimum_interior_agreement'] >= .999
summary = data['summaries']['whole']
stages = list(summary['stages'])
x = np.arange(len(stages))
fig, ax = plt.subplots(figsize=(9, 4.3), layout='constrained')
for key, val in data['recordings'].items():
    if key != 'IB4002':
        scores = [val['views']['whole']['stages'][s].get('adjusted', np.nan) for s in stages]
        ax.scatter(x, scores, s=12, color='#afbbc1', alpha=.65, zorder=1)
for field, title, color, style in [
        ('peer_median', 'Other meetings, median', '#687078', '--'),
        ('IB4001', 'IB4001 control', '#1c6e82', '-'), ('IB4002', 'IB4002', '#ab4b16', '-')]:
    ax.plot(x, [summary['stages'][k][field] for k in stages], style, marker='o',
            color=color, linewidth=2, markersize=4, label=title)
ax.axhline(0, linewidth=.8, color='#555', zorder=0)
ax.set_xticks(x, ['Acoustic\nfeatures','Projection','Layer\nnorm','Block 1','Block 2',
                  'Block 3','Block 4','Speaker\nembedding','Speaker\nposterior'])
ax.set_ylabel('Chance-adjusted balanced accuracy')
ax.set_title('LS-EEND speaker separability across the 18 complete AMI dev meetings', loc='left')
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y', alpha=.15)
ax.legend(loc='lower center', bbox_to_anchor=(.5, -.34), ncol=3, frameon=False)
fig.savefig(root/'whole-meeting-layers.png', dpi=175)
