"""Inspect saved optimizer and RNG snapshots independently of stale process status."""
import json
from pathlib import Path
import torch
from evaluation.io import digest
from scripts.serial_experiments import save

M=Path('results/metrics')


def main():
    output={}
    for name in ['spatialnet_full_source_local','patse_full_dialogue_pass']:
        root=M/name;p=root/'latest.pt'
        state=torch.load(p,map_location='cpu',weights_only=True)
        if not state['optimizer']['state'] or not state['rng'] or not state['state_dict']:
            raise ValueError('Incomplete optimizer or model state')
        summary=dict(checkpoint=str(p),sha256=digest(p),optimizer_states=len(state['optimizer']['state']),
            rng_fields=sorted(state['rng']),protocol_sha256=digest(root/'protocol.json'))
        if 'rooms' in state:
            summary['durable_rooms']=len(state['rooms'])
        else:
            if state['protocol_sha256']!=summary['protocol_sha256']:
                raise ValueError('Changed SpatialNet optimizer protocol')
            summary.update(epoch=state['epoch'],next_batch=state['next_batch'],updates=state['updates'])
        output[name]=summary
        del state
    save(Path('results/logs/host_incident_20261122/durable_checkpoints.json'),output)
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
