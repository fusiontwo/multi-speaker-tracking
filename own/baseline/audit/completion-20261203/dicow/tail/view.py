"""Leave the native sampler, cut content and models intact and select the final padded batch."""
import copy
import json
import os
from pathlib import Path
import runpy
import sys
from data import local_datasets

Full=local_datasets.LhotseLongFormDataset
expected=json.loads(os.environ["DICOW_BOUND_TAIL"])
class TailBatch(Full):
    def __len__(self):
        return 2

    def __getitem__(self,index):
        if index not in (0,1):
            raise IndexError(index)
        complete=copy.copy(self)
        complete.__class__=Full
        assert len(complete)==777
        item=complete[776 if index==0 else 0]
        assert item["transcript"]==",".join(expected[index])
        return item

local_datasets.LhotseLongFormDataset=TailBatch
entry=sys.argv.pop(1)
sys.argv[0]=entry
runpy.run_path(entry,run_name="__main__")
