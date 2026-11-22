"""Apply the frozen native RSL scorer to an immutable previously inferred roster."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from evaluation.io import digest
from experiments import rsl_test_localization as scorer
from scripts.serial_experiments import save


def main():
    folder=scorer.ROOT/'recovered_first60';complete=folder/'completion.json'
    cohort=json.loads(complete.read_text());roster=[]
    with tempfile.TemporaryDirectory(dir=folder) as workspace:
        root=Path(workspace)
        (root/'protocol.json').symlink_to((scorer.ROOT/'protocol.json').resolve())
        for name,sha in cohort['receipts'].items():
            d=scorer.ROOT/name
            if digest(d/'complete.json')!=sha:raise ValueError('Changed original inference')
            data=json.loads((d/'complete.json').read_text())
            roster.append(dict(path=data['input'],sha256=data['input_sha256']))
            (root/name).symlink_to(d.resolve(),target_is_directory=True)
        # Isolate the stock partial-summary output paths to retain earlier official-model results.
        with patch.object(scorer,'ROOT',root):scorer.summarize(roster,False)
        native=json.loads((root/'first_two.json').read_text())
        if native['recordings']!=len(roster) or native['source_archive_complete']:raise ValueError('Unexpected source roster')
        p=folder/'native_frames.csv.gz';(root/'first_two_frames.csv.gz').replace(p)
        if digest(p)!=native['records_sha256']:raise ValueError('Native frame scores changed')
        save(folder/'native_scores.json',dict(native,cohort_sha256=digest(complete),scorer_sha256=digest(scorer.__file__),
              scope='Original 60 released test files in archive order. The same original-project evaluation driver applies both frozen gain profiles. Signed angular decoding is locally specified, the exact author degree mapping and file selection remain unresolved.'))


if __name__=='__main__':main()
