"""Extract per-class optimizer changes from the two newly committed native updates."""
import json
from pathlib import Path
import numpy as np
from contextlib import ExitStack

here = Path(__file__).resolve().parent
replay = here.parent / 'completion-20261203/phasecoder/replay'
cursor = json.loads((replay / 'cursor.json').read_text())
result = {}
for event, name in cursor['events'].items():
    folder = replay / name
    witness = json.loads((folder / 'event.json').read_bytes())
    with ExitStack() as files:
        def inputs(label):
            return files.enter_context(np.load(folder / (label + '.npz'), allow_pickle=False))
        old, new = inputs('before'), inputs('after')
        old_adam, new_adam = inputs('adam-before'), inputs('adam-after')
        labels = inputs('last-minibatch')['lab'][:, 0]
        assert int(old_adam['[0].count']) + 1 == int(new_adam['[0].count']) == witness['step']
        prediction = inputs('class-indices')
        distributions = [np.bincount(prediction[key][:, 1], minlength=38) for key in ('before', 'after')]
        label_counts = np.bincount(labels, minlength=38)
        columns = {}
        for part in ('bias', 'kernel'):
            key = f"['dense_azimuth']['{part}'].value"
            before = old[key].astype('f8')
            after = new[key].astype('f8')
            previous = old_adam['[0].mu' + key].astype('f8')
            current = new_adam['[0].mu' + key].astype('f8')
            second = new_adam['[0].nu' + key].astype('f8')
            # Invert the exact first-moment recursion. The native witness separately
            # recorded its array-wide floating-point difference from autodiff.
            gradient = (current - .9 * previous) / .1
            assert gradient.shape[-1] == 38
            if part == 'bias':
                columns.update(bias_before=before,bias_after=after,bias_delta=after-before,
                               bias_gradient_estimate=gradient,bias_first_moment_before=previous,
                               bias_first_moment_after=current,bias_second_moment_after=second)
            else:
                columns.update(kernel_gradient_l2=np.linalg.norm(gradient,axis=0),
                               kernel_update_l2=np.linalg.norm(after-before,axis=0),
                               kernel_carried_moment_l2=np.linalg.norm(.9*previous,axis=0),
                               kernel_new_moment_contribution_l2=np.linalg.norm(.1*gradient,axis=0))
        rows=[dict(cls=i,train_labels=int(label_counts[i]),heldout_before=int(distributions[0][i]),
                   heldout_after=int(distributions[1][i]),**{k:float(val[i]) for k,val in columns.items()}) for i in range(38)]
        result[event]=dict(step=witness['step'],constant_class=witness['direction_class'],rows=rows,
                           witness=name,first_moment_gradient_max_abs=witness['first_moment_gradient_max_abs'])
out=here/'phase-head-transition.json'
temp=out.with_suffix('.pending')
temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
temp.replace(out)
