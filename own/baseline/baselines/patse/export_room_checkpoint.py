"""Export the original room trainer's signed optimizer checkpoint for session inference."""
import argparse
import json
from pathlib import Path
import torch

from evaluation.io import digest
from baselines.patse.training import atomic_save
from baselines.patse.supervised_inference import load_supervised


def export(source, protocol, receipt, output):
    proof=json.loads(receipt.read_text())
    settings=json.loads(protocol.read_text())
    if digest(source)!=proof['checkpoint_sha256'] or digest(protocol)!=proof['native_protocol']:
        raise ValueError('Room checkpoint or training protocol differs from milestone')
    ck=torch.load(source,weights_only=True,map_location='cpu')
    rooms=ck['rooms']
    if len(rooms)!=proof['rooms'] or rooms[-1]!=proof['last'] or len({(r['epoch'],r['session']) for r in rooms})!=len(rooms):
        raise ValueError('Incomplete or repeated room roster')
    info=dict(kind='patse_room_training_inference',config=settings['model'],protocol_sha256=digest(protocol),
              parent_sha256=digest(source),receipt_sha256=digest(receipt),rooms=len(rooms),
              training_updates=sum(r['windows'] for r in rooms if r['split']=='train'),dev_selected=False)
    if output.resolve()==source.resolve() or output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix('.verified.pt')
    atomic_save(dict(**info,state_dict=ck['state_dict']),temp)
    model,_=load_supervised(temp,'cpu')
    for key,value in model.state_dict().items():
        if not torch.equal(value.cpu(),ck['state_dict'][key]):raise ValueError('State mismatch '+key)
    temp.replace(output)
    return dict(**info,checkpoint_sha256=digest(output),verified_tensors=len(model.state_dict()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','protocol','receipt','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(export(**vars(args)),indent=2))


if __name__=='__main__':main()
