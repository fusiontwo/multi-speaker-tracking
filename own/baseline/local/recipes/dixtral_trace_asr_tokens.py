"""Retain a copy of original ASR token IDs at the native scorer entry for one minibatch."""
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from utils import evaluation


def main():
    folder=Path(os.environ['EXPERIMENT_PATH'])
    arrays={}
    keys={}
    native=evaluation.process_session

    def observe(session_preds,tokenizer,spk_id,cut,*args,**kwargs):
        index=str(len(arrays))
        assert len(arrays)<2
        arrays[index]=session_preds.copy()
        keys[index]=dict(cut=cut.id,speaker=str(spk_id))
        return native(session_preds,tokenizer,spk_id,cut,*args,**kwargs)

    sys.argv=sys.argv[1:]
    with patch.object(evaluation,'process_session',observe):
        runpy.run_path(sys.argv[0],run_name='__main__')
    assert len(arrays)==2
    np.savez_compressed(folder/'asr-raw-tokens.npz',**arrays)
    (folder/'asr-token-keys.json').write_text(json.dumps(keys,indent=2)+'\n')


if __name__=='__main__':
    main()
