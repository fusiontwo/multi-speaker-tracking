"""Preserve the exact registered optimizer step and its standalone inference weights."""
import json
import os
from pathlib import Path

import torch

from baselines.spatialnet.training import atomic_save
from evaluation.io import digest

RUN=Path('results/metrics/spatialnet_full_source_local')
OUT=Path('results/metrics/spatialnet_thousand_updates_libricss')


def main():
    OUT.mkdir(exist_ok=True)
    snapshot=OUT/'optimizer_state.pt'
    expected=json.loads(Path('configs/spatialnet_thousand_updates.json').read_text())['update']
    if not snapshot.is_file():
        temporary=OUT/f'capture.{os.getpid()}.pt'
        os.link(RUN/'latest.pt',temporary)
        try:
            candidate=torch.load(temporary,map_location='cpu',weights_only=True)
            if candidate['updates']!=expected or candidate['protocol_sha256']!=digest(RUN/'protocol.json'):
                raise ValueError('Run the capture while the requested checkpoint is current')
            try:os.link(temporary,snapshot)
            except FileExistsError:pass
        finally:temporary.unlink()
    state=torch.load(snapshot,map_location='cpu',weights_only=True)
    if state['updates']!=expected or state['protocol_sha256']!=digest(RUN/'protocol.json'):
        raise ValueError('Retained optimizer state is from a different protocol or update')
    model=OUT/'model.pt'
    config=json.loads((RUN/'protocol.json').read_text())['config']
    if not model.exists():
        atomic_save(dict(kind='spatialnet_full_source_partial_update',updates=expected,config=config,
                         state_dict=state['state_dict'],training_protocol_sha256=state['protocol_sha256']),model)
    saved=torch.load(model,map_location='cpu',weights_only=True)
    if (saved['updates']!=expected or saved['config']!=config or saved['training_protocol_sha256']!=state['protocol_sha256'] or
            set(saved['state_dict'])!=set(state['state_dict']) or
            any(not torch.equal(v,saved['state_dict'][k]) for k,v in state['state_dict'].items())):
        raise ValueError('Standalone weight tensors differ from native optimizer checkpoint')
    receipt=dict(updates=expected,parameters_and_buffers=len(state['state_dict']),all_tensors_equal=True,
                 optimizer_sha256=digest(snapshot),model_sha256=digest(model),training_protocol_sha256=state['protocol_sha256'])
    (OUT/'snapshot.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt)


if __name__=='__main__':main()
