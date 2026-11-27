"""Check the registered Dixtral targets against the final ISCA publication."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

base = Path(__file__).resolve().parents[1]
inputs = base / 'evidence/inputs'
sources = base / '.artifacts/src/dixtral'
documents = base / '.artifacts/docs/dixtral-isca'
page = 'https://www.isca-archive.org/interspeech_2026/polok26b_interspeech'
doi = '10.21437/Interspeech.2026-445'


def row(table, prefix):
    cells, = [line[len(prefix):].split() for line in table.splitlines() if line.startswith(prefix)]
    return [float(value.replace(',', '')) for value in cells]


def main():
    pdf = documents / 'polok26b_interspeech.pdf'
    html = (documents / 'polok26b_interspeech.html').read_text()
    assert f'name="citation_pdf_url" content="{page}.pdf"' in html
    assert f'name="citation_doi" content="{doi}"' in html
    paper = subprocess.check_output(['pdftotext', '-raw', pdf, '-'], text=True)
    assert doi in paper and 'https://github.com/BUTSpeechFIT/Dixtral' in paper
    assert 'https://hf.co/datasets/popcornell/NSF-QA' in paper
    _, table3 = paper.split('Table 3: Ablation study')
    table3, table4 = table3.split('Table 4: QA and summarization results')
    assert 'NSF-1 AMI LSMix MX6\nSmall SDM 1 2 3 CH4' in table3
    assert 'System Content Emotion Gender ROUGE-L ↑\nFar-field' in table4
    asr_datasets = ['NOTSOFAR-1 Small-SDM', 'AMI SDM', 'LibriSpeechMix 1 speaker',
                    'LibriSpeechMix 2 speakers', 'LibriSpeechMix 3 speakers', 'Mixer 6 CH4']
    qa_metrics = ['content_accuracy', 'emotion_accuracy', 'gender_accuracy', 'ROUGE-L']
    asr = dict(zip(asr_datasets, row(table3, 'QA+Summ ft '), strict=True))
    qa = dict(zip(qa_metrics, row(table4.split('Close-talk')[0], 'Dixtral (finetuned) '), strict=True))
    protocol = json.loads((inputs / 'dixtral-asr-protocol.json').read_text())
    assert asr == {key: value['cpWER_percent'] for key, value in protocol['table_3'].items()}
    with (base / 'master_evaluation.csv').open() as stream:
        ledger = [r for r in csv.DictReader(stream) if r['model'] == 'dixtral']
    assert len(ledger) == len({r['condition_id'] for r in ledger}) == 10
    for r in ledger:
        published = asr[r['dataset']] if r['paper_table'] == 'Table 3' else qa[r['metric']]
        assert float(r['published_score']) == published
    roster = json.loads((inputs / 'dixtral-eval-roster.json').read_text())
    roster_keys = ['entity', 'topic', 'yes_no', 'detail', 'emotion', 'summary_speakers']
    eval_counts = dict(zip(roster_keys, map(int, row(paper, 'Eval ')), strict=True))
    assert eval_counts == roster['published']
    revisions = ['4aefd43d37e4166956ea42ae6ca19fc41517d873', protocol['dixtral_commit']]
    changes = subprocess.check_output(['git', '-C', sources, 'diff', '--name-only', *revisions], text=True).splitlines()
    assert changes == ['README.md']
    trees = [subprocess.check_output(['git', '-C', sources, 'ls-tree', '-rz', rev]) for rev in revisions]
    implementations = [b'\0'.join(entry for entry in tree.split(b'\0') if not entry.endswith(b'\tREADME.md'))
                       for tree in trees]
    assert implementations[0] == implementations[1]
    evidence = dict(url=page+'.pdf', landing_page=page+'.html', doi=doi,
                    pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(), asr_table_3=asr,
                    far_field_table_4=qa, published_eval_roster=eval_counts,
                    public_annotation_counts=roster['public_annotation_counts'],
                    public_commits_compared=revisions, changed_paths=changes,
                    shared_tracked_entries_except_root_readme_sha256=hashlib.sha256(implementations[0]).hexdigest(),
                    scope='Final publication cells and cited public implementation. The article does not identify a run commit.')
    (inputs / 'dixtral-isca-proceedings.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(pdf.name, len(ledger), changes)


if __name__ == '__main__':
    main()
