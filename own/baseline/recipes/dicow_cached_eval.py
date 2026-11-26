"""Reuse a deterministic Whisper frontend result for consecutive speakers of the same evaluation cut."""
from pathlib import Path
import runpy
import sys


def install():
    from data.local_datasets import LhotseLongFormDataset
    original=LhotseLongFormDataset.get_features

    def features(dataset,cut):
        if dataset.musan_augment_prob or getattr(dataset.feature_extractor,'dither',None)!=0:
            return original(dataset,cut)
        saved=getattr(dataset,'_previous_whisper_cut',None)
        if saved is None or saved[0] is not cut:
            saved=(cut,original(dataset,cut))
            dataset._previous_whisper_cut=saved
        # Each speaker keeps its own tensor storage, as in the original dataset.
        return tuple(t.clone() for t in saved[1])

    LhotseLongFormDataset.get_features=features


if __name__=='__main__':
    script=Path(sys.argv.pop(1)).resolve()
    sys.argv[0]=str(script)
    sys.path[0]=str(script.parent)
    assert script.name=='main.py'
    install()
    runpy.run_path(str(script),run_name='__main__')
