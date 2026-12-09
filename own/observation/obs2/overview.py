"""Compare fixed, loudest and learned four-mic selections on the same A1 audio."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

import experiment as e
from energy_selector import envelope
from evaluate import RT, bitmask
from paper_figures import DEFAULT_FONT, setup

EXAMPLE_S = 2192.1
OUT = e.OUT / 'figures'


def measured_example():
    frame = round(EXAMPLE_S * e.m.FS)
    reference = pd.read_csv(RT / 'windows.csv').set_index('end_frame').loc[frame]
    truth = (reference.seat_a, reference.seat_b)
    assert reference.test
    waves = e.waves()
    clip = np.stack([ch[frame-e.m.BACK:frame-e.m.END_GAP] for ch in waves]).astype(float) / 2**31
    power = np.mean(clip**2, axis=1)
    with np.load(RT / 'envelope_model.npz') as model:
        features = (envelope(power[None])[0] - model['mean']) / model['scale']
        scores = model['coefficients'] @ features + model['intercept']
        winner = model['candidate_ids'][np.argmax(scores)]
    with np.load(e.OUT / 'catalog-4.npz') as catalog:
        learned = catalog['channels'][winner]
    decision = pd.read_csv(RT / 'envelope_windows.csv').set_index('end_frame').loc[frame]
    assert bitmask(learned) == decision.subset_mask

    fixed = pd.read_csv(RT / 'fixed-4.csv').query("method=='joint' and policy=='fixed_dev'").iloc[0]
    methods = [
        ('fixed_dev', 'Fixed 4 mics', [int(c)-1 for c in fixed.channels.split('+')]),
        ('energy', '4 loudest mics', np.argsort(-power)[:4]),
        ('envelope_ridge', 'Model using 16 mic levels', learned),
    ]
    predictions = []
    for _, _, channels in methods:
        audio = [waves[i] for i in sorted(channels)]
        signatures = np.stack([e.m.template(audio, seat['start']['frame']) for seat in e.SLOTS], axis=2)
        cross = (signatures[:, :, e.P[:, 0]].conj() * signatures[:, :, e.P[:, 1]]).sum(axis=1)
        spectrum = e.m.spectrum(audio, frame-e.m.BACK, e.m.CONTEXT)
        _, pair_scores = e.m.projection_scores(spectrum, signatures, cross, verify=True)
        predictions.append(tuple(e.P[pair_scores.argmax()] + 1))
    assert (predictions[0] == truth) == reference.fixed_hit
    assert (predictions[-1] == truth) == decision.hit
    return clip, methods, predictions, truth


def draw():
    setup(DEFAULT_FONT)
    clip, methods, predictions, truth = measured_example()
    metrics = pd.concat([pd.read_csv(RT / name) for name in ('metrics-4.csv', 'envelope_metrics.csv')])
    test = metrics.query("k==4 and method=='joint' and group=='test'").set_index('policy')
    counts = test.loc[[key for key, _, _ in methods], 'n']
    assert counts.nunique() == 1
    width, height = 508, 108  # Points, measured from the top left.
    fig = plt.figure(figsize=(width/72, height/72))
    page = fig.add_axes([0, 0, 1, 1], xlim=(0,width), ylim=(height,0))
    page.set_axis_off()

    def label(x, y, s, size=8, align='center', color='black'):
        page.text(x,y,s,ha=align,va='center',fontsize=size,color=color)

    def arrow(x1, x2, y):
        page.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',
                                       mutation_scale=7,linewidth=.8,color='black'))

    label(57,9,'1   Record 16 Channels',11)
    label(230,9,'2   Select 4 Microphones',11)
    label(429,9,'3   Predict Active Speakers',11)
    label(57,26,f'{EXAMPLE_S:.1f} s',8)
    chart = fig.add_axes([19/width, (height-83)/height, 76/width, 48/height])
    # Stack all 16 measured channels using the same amplitude scale.
    bins = np.array_split(clip, 120, axis=1)
    lows = np.column_stack([s.min(axis=1) for s in bins])
    highs = np.column_stack([s.max(axis=1) for s in bins])
    centers = (np.cumsum([s.shape[1] for s in bins]) - np.array([s.shape[1] for s in bins])/2)*1000/e.m.FS
    scale = .46 / np.abs(clip).max()
    for i in range(16):
        chart.fill_between(centers,i+1-scale*highs[i],i+1-scale*lows[i],
                           color='#203556',linewidth=.35)
    duration = clip.shape[1]*1000/e.m.FS
    chart.set(xlim=(0,duration),ylim=(16.7,.3),xticks=[0,duration],yticks=[1,16],
              xlabel='Time (ms)',ylabel='Mic')
    chart.tick_params(labelsize=7)
    arrow(99,119,59)

    left, right = 214, 348
    top, grid_height = 36, 54
    grid = fig.add_axes([left/width,(height-top-grid_height)/height,(right-left)/width,grid_height/height])
    grid.set(xlim=(.5,16.5),ylim=(len(methods)-.5,-.5),xticks=range(1,17),yticks=[])
    grid.xaxis.tick_top()
    grid.tick_params(axis='x',length=0,pad=2,labelsize=6.8)
    label((left+right)/2,101,'Selected microphone number',7.8)
    label(397,28,f'This window\nTrue seats {truth[0]} + {truth[1]}',7.5)
    label(471,28,f'Both seats correct\n({counts.iloc[0]} test windows)',7.5)
    for row, ((key,name,channels), pair) in enumerate(zip(methods,predictions)):
        y = top+(row+.5)*grid_height/len(methods)
        grid.scatter(np.asarray(channels)+1,np.full(len(channels),row),s=15,marker='s',
                     c='#2781C5',edgecolors='none')
        label(left-6,y,name,8.2,'right')
        arrow(352,366,y)
        label(397,y,f'{pair[0]} + {pair[1]}',9,
              color='black' if pair==truth else '#B83F3D')
        label(471,y,f'{100*test.loc[key,"both"]:.1f}%',9)

    OUT.mkdir(exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(OUT / f'obs2-experiment-overview.{ext}',dpi=600,
                    bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


if __name__ == '__main__':
    draw()
