"""Extract the actual spatial Gemma targets from the paper. The historic Strict register covers only encoders."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SOURCE = BASE / '.artifacts/docs/phasecoder-v2-source.tar.gz'
OUT = HERE / 'GEMMA_TABLE3_20261203.csv'
SYSTEMS = {'Gemma SFT (Ours)': 'spatial SFT', 'Gemma (Baseline)': 'untuned control'}
DATASETS = ('Synthetic', 'RSL2019')
MEASURES = [('T1', 'azimuth MAE', 'deg'), ('T1', 'elevation MAE', 'deg'), ('T1', 'distance MAE', 'm'),
            ('T2', 'accuracy', '%'), ('T3', 'mean WER', '%'), ('T3', 'median WER', '%'),
            ('T3', 'azimuth MAE', 'deg'), ('T3', 'elevation MAE', 'deg'), ('T3', 'distance MAE', 'm'),
            ('T4', 'accuracy', '%'), ('T4', 'mean WER', '%'), ('T4', 'median WER', '%')]


def render():
    with tarfile.open(SOURCE) as archive:
        tex = archive.extractfile('example_paper.tex').read()
    lines = tex.decode().splitlines()
    table = lines.index(r'\label{tab:main-results}')
    end = lines.index(r'\end{tabular*}', table)
    with (HERE / 'phasecoder_llm_20261202.csv').open() as f:
        old = list(csv.DictReader(f))
    cells = []
    dataset = None
    digest = hashlib.sha256(tex).hexdigest()
    for idx in range(table, end):
        line = lines[idx]
        if 'textbf{Gemma SFT}' in line:
            dataset = next(d for d in DATASETS if d in line)
            name = 'Gemma SFT (Ours)'
        elif r'\shortstack[l]{Gemma' in line and '(Baseline)' in line:
            name = 'Gemma (Baseline)'
            if dataset is None:
                raise ValueError('Missing dataset heading')
        else:
            continue
        values = []
        for j in range(idx + 1, end):
            values.extend(re.findall(r'\d+\.\d+', lines[j]))
            if lines[j].strip().endswith(r'\\'):
                break
        historic = [r for r in old if r['paper_condition'] == name and r['dataset'] == dataset]
        if list(map(Decimal, values)) != [Decimal(r['paper_value']) for r in historic] or len(values) != len(MEASURES):
            raise ValueError(f'Inconsistent paper reference for {name} on {dataset}')
        for (task, metric, unit), val in zip(MEASURES, values):
            cells.append(dict(system=SYSTEMS[name], dataset=dataset, task=task, metric=metric, unit=unit,
                              paper_value=val, reproduced_A='', reproduced_B='', registered_tolerance='',
                              status='BLOCKED', reason='E4B repository access and official evaluation roster required',
                              reference_source=f'example_paper.tex:{idx+1}-{j+1}; arXiv 2601.21124v2',
                              source_tex_sha256=digest, historic_strict_condition_id=''))
    assert len(cells) == len({(r['system'], r['dataset'], r['task'], r['metric']) for r in cells}) == 48
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, cells[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(cells)
    return buf.getvalue().encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    content = render()
    if parser.parse_args().check:
        if OUT.read_bytes() != content:
            raise SystemExit('Gemma Table 3 targets differ from the paper extraction')
    else:
        OUT.write_bytes(content)
    print('Verified 24 spatial SFT cells and 24 untuned E4B control cells across four tasks and two datasets.')
