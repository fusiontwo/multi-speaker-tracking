"""Pair two full raw SPATEX evaluations by scene and compare the published acoustic metrics."""
import argparse
import csv
import hashlib
import io
import math
import statistics
import subprocess

from spatex_figure2 import base, checkpoint, checkpoint_hash, evidence, read, root, sha, write


signal = 'reference_scale_invariant_signal_noise_ratio_i'
columns = {
    '1_4ch_fixed': (signal,'delta_IPD_mean','delta_ITD_gccphat_mean'),
    '3_var_match': (signal,'reference_signal_noise_ratio_i','pesq_nb','stoi','delta_IPD_mean',
                    'delta_ITD_gccphat_mean','delta_ILD_mean'),
    '4_var_unmatch': (signal,),
}


def compare(subset):
    primary = root/'outputs/spatex-gpu-regenerated'
    repeat = root/'outputs/spatex-cpu-repeat'/subset
    completion = read(repeat/'completed.json')
    config = read(repeat/'command.json')
    assert sha(repeat/'command.json') == completion['command_sha256']
    assert config['source_commit']==read(base/'locks/sources.json')['spatex']['commit']
    assert config['checkpoint_sha256']==sha(checkpoint)==checkpoint_hash
    data = root/'outputs/spatex-regenerated/data/seg_2s'/subset
    assert all(sha(data/name)==digest for name,digest in config['inputs'].items())
    part = 'per_scene/seg_2s/'+subset+'/spatex_variable/per_sample.csv'
    assert sha(repeat/part)==completion['per_scene_sha256']
    assert not (primary/part).samefile(repeat/part)
    probe = read(evidence/'spatex-scene-channels.json')
    source = probe['subsets'][subset]
    assert source['raw_run_csv_sha256']==sha(primary/part)
    original = subprocess.check_output(['git','-C',root/'src/spatex','show',probe['author_commit']+':'+source['author_file']])
    assert hashlib.sha256(original).hexdigest()==source['author_csv_sha256']
    author={r['sample_key']:r for r in csv.DictReader(io.StringIO(original.decode()))}
    ordered = []
    aggregates = []
    for folder in (primary,repeat):
        with (folder/part).open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows)==500 and [r['sample_id'] for r in rows]==[f'{i:06d}' for i in range(500)]
        assert all(r['sample_key']==f"{subset}/{r['sample_id']}" for r in rows)
        ordered.append(rows)
        manifest = read(folder/'per_scene/manifest.json')
        summary, = [row for row in manifest['entries'] if row['subset']==subset and row['experiment']=='spatex_variable']
        assert summary['num_samples']==500 and summary['per_sample_csv']==part.removeprefix('per_scene/')
        aggregates.append(summary['aggregate_metrics'])
    counts = []
    same_mics=[]
    for a,b in zip(*ordered,strict=True):
        uid = a['sample_id']
        meta = read(data/'meta'/(uid+'.json'))
        assert int(a['n_valid_mics'])==int(b['n_valid_mics'])==len(meta['mic_xyz'])
        assert a['geometry_type']==b['geometry_type']==meta['geometry_type']
        assert a['azim_deg']==b['azim_deg'] and math.isclose(float(b['azim_deg']),meta['azim_deg'])
        counts.append(len(meta['mic_xyz']))
        same_mics.append(int(author[a['sample_key']]['n_valid_mics'])==counts[-1])
    assert len(author)==len(counts)==500 and same_mics.count(False)==source['different_microphone_count']
    differences = {}
    for col in columns[subset]:
        first, second = [[float(r[col]) for r in rows] for rows in ordered]
        assert all(math.isfinite(v) for v in first+second)
        means = list(map(statistics.mean,(first,second)))
        for mean,summary in zip(means,aggregates,strict=True):
            assert math.isclose(mean,summary[col],abs_tol=2e-6), (col,mean,summary[col])
        # The release's text summary retains six decimals.
        assert math.isclose(aggregates[1][col],completion['metrics'][col],abs_tol=0.51e-6,rel_tol=0)
        delta = [abs(b-a) for a,b in zip(first,second,strict=True)]
        worst = delta.index(max(delta))
        differences[col] = dict(first_mean=means[0],independent_mean=means[1],
            independent_minus_first=means[1]-means[0],same_value_scenes=delta.count(0),
            mean_abs_scene_difference=statistics.mean(delta),maximum_abs_scene_difference=delta[worst],
            largest_difference_scene=ordered[0][worst]['sample_key'])
        published=[float(author[row['sample_key']][col]) for row in ordered[0]]
        assert all(math.isfinite(x) for x in published)
        compare_author = {}
        for label,values in [('first',first),('independent',second)]:
            deviations=[v-p for v,p in zip(values,published,strict=True)]
            maximum=max(range(len(deviations)),key=lambda i:abs(deviations[i]))
            compare_author[label]=dict(mean_signed=statistics.mean(deviations),
                median_absolute=statistics.median(map(abs,deviations)),mean_absolute=statistics.mean(map(abs,deviations)),
                maximum_absolute=abs(deviations[maximum]),largest_difference_scene=ordered[0][maximum]['sample_key'],
                original_at_largest=published[maximum],observed_at_largest=values[maximum],
                mean_absolute_by_mic_agreement={group:statistics.mean(abs(d) for d,match in zip(deviations,same_mics) if match==flag)
                                                for group,flag in [('same_count',True),('different_count',False)] if flag in same_mics})
        differences[col].update(author_mean=statistics.mean(published),against_published_scene=compare_author)
    result = dict(scope='500 regenerated two-second scenes',subset=subset,scenes=len(counts),
                  microphone_range=[min(counts),max(counts)],inputs_and_command_sha256=completion['command_sha256'],
                  source_commit=config['source_commit'],checkpoint_sha256=checkpoint_hash,
                  primary_csv_sha256=sha(primary/part),independent_csv_sha256=sha(repeat/part),metrics=differences,
                  author_commit=probe['author_commit'],author_csv_sha256=source['author_csv_sha256'],
                  matching_microphone_counts=same_mics.count(True),different_microphone_counts=same_mics.count(False))
    write(evidence/f'spatex-{subset}-paired-acoustics.json',result)
    print(subset,differences[signal])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset',choices=columns)
    compare(parser.parse_args().subset)
