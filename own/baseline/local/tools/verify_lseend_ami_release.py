"""Search all tracked LS-EEND revisions for the author's AMI resampling command or prepared waveforms."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen


base = Path(__file__).resolve().parents[1]
repo = (base / '.artifacts/src/lseend').resolve()


def git(*args):
    return subprocess.check_output(['git', '-C', repo, *args])


def main():
    assert git('rev-parse', '--is-shallow-repository').strip() == b'false'
    head = json.loads((base / 'locks/sources.json').read_bytes())['lseend']['commit']
    assert git('rev-parse', 'HEAD').decode().strip() == head
    revisions = git('rev-list', '--all').decode().splitlines()
    text = defaultdict(set)
    media = set()
    suffixes = {'.py', '.sh', '.pl', '.m', '.md', '.txt', '.yaml', '.yml', '.ipynb', '.json', '.csv'}
    for rev in revisions:
        for row in git('ls-tree', '-r', '-z', rev).decode().split('\0'):
            if not row:
                continue
            meta, name = row.split('\t', 1)
            path = Path(name)
            if path.suffix.lower() in suffixes or path.name in ('Makefile', 'wav.scp', 'segments', 'reco2dur'):
                text[meta.split()[2]].add(name)
            if path.suffix.lower() in ('.wav', '.flac', '.tar', '.gz', '.zip', '.scp'):
                media.add(name)
    terms = r'\b(?:resampl\w*|down[ -]?sampl\w*|ffmpeg|sox)\b|librosa\.load\('
    matcher = re.compile(terms, re.I)
    matches = []
    for blob, paths in sorted(text.items()):
        for n, line in enumerate(git('cat-file', 'blob', blob).decode(errors='replace').splitlines(), 1):
            if matcher.search(line):
                matches.append(dict(blob=blob, paths=sorted(paths), line=n,
                                    text_sha256=hashlib.sha256(line.strip().encode()).hexdigest()))
    comments = []
    for issue, identifier in [(16, 2567669220), (25, 3540744057)]:
        api = f'https://api.github.com/repos/Audio-WestlakeU/FS-EEND/issues/comments/{identifier}'
        with urlopen(api, timeout=40) as stream:
            post = json.load(stream)
        assert post['user']['login'] == 'DiLiangWU' and post['issue_url'].endswith('/' + str(issue))
        comments.append(dict(url=post['html_url'], updated=post['updated_at'],
                             body_sha256=hashlib.sha256(post['body'].encode()).hexdigest()))
    current = repo / 'LS-EEND/conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
    assert '/ami/mhs/data/test' in current.read_text() and 'sample_rate: 8000' in current.read_text()
    result = dict(source='https://github.com/Audio-WestlakeU/FS-EEND', commit=head,
                  commits=len(revisions), history_sha256=hashlib.sha256('\n'.join(revisions).encode()).hexdigest(),
                  text_blobs=len(text), searched_expression=terms, matching_lines=matches,
                  media_and_kaldi_manifest_paths=sorted(media), author_comments=comments,
                  config_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),
                  needed='8 kHz AMI headset mix WAVs or exact conversion command and software version, plus the '
                         'corresponding wav.scp and segments for the 18 dev and 16 test recordings.')
    (base / 'evidence/inputs/lseend-ami-release-history.json').write_text(json.dumps(result, indent=2) + '\n')
    print(len(revisions), len(text), sorted({p for hit in matches for p in hit['paths']}), sorted(media))


if __name__ == '__main__':
    main()
