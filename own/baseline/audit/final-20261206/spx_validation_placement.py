"""Read the development generator's actual source and array coordinates before RIR synthesis."""
from unittest.mock import patch
import math

def record(f,config,manifest,path):
    if path.exists():
        return
    import pyroomacoustics as pra
    dataset=f.ds.LibriSpeechTSEDataset(**config,random_seed=42,return_source_components=True)
    dataset.set_epoch(0)
    rows=[]
    class Captured(Exception):
        pass
    class Room:
        def __init__(self,dims,**kwargs):
            self.dims=dims
            self.positions=[]
        def add_microphone_array(self,mics):
            self.array=mics.T.tolist()
        def add_source(self,point):
            self.positions.append(list(point))
        def compute_rir(self):
            raise Captured(self)
    sampler=dataset._sample_azimuths
    angles=[]
    def capture_angles(*args):
        result=sampler(*args)
        angles[:]=result
        return result
    with patch.object(pra,'ShoeBox',Room),patch.object(dataset,'_sample_azimuths',capture_angles):
        for fixture in manifest['sets']['validation']['rows']:
            try:
                dataset[fixture['i']]
            except Captured as stopped:
                room=stopped.args[0]
            else:
                raise RuntimeError('No room coordinates captured')
            centre=[v/2 for v in room.dims[:2]]
            actual=[math.degrees(math.atan2(x-centre[0],y-centre[1]))%360 for x,y,_ in room.positions]
            requested=fixture['azimuths']
            assert len(actual)==len(requested) and list(angles)==requested
            centroid=[sum(ch[axis] for ch in room.array)/len(room.array) for axis in (0,1)]
            at_mics=[math.degrees(math.atan2(x-centroid[0],y-centroid[1]))%360 for x,y,_ in room.positions]
            rows.append(dict(scene=fixture['i'],requested=requested,realized=actual,source_xyz=room.positions,
                             array_xyz=room.array,room_dim=room.dims,from_array_centroid=at_mics,error=[abs((u-v+180)%360-180) for u,v in zip(actual,requested)]))
    f.s.dump(path,dict(rows=rows,dataset_seed=42,epoch=0,dataset=str(f.ds.__file__)))
