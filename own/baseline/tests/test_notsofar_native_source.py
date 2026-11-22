import numpy as np
import pytest
import soundfile as sf

from experiments.notsofar_adaptation_synthesis import physical_pool


def test_synchronized_mic_order_and_sample_offsets(tmp_path):
    paths=[]
    for i in [5,0,4,2,6,3,1]:
        p=tmp_path/f'{i}.wav'
        sf.write(p,np.arange(i*100,i*100+30,dtype=np.int16),16000,subtype='PCM_16')
        paths.append(p)
    rec=dict(audio_paths=paths,sample_rate=16000,synchronization_evidence='release')
    selection=[dict(segment_id='one',start_sample=7,end_sample=13)]
    bank=physical_pool(rec,selection)
    reference=np.column_stack([np.arange(int(p.stem)*100+7,int(p.stem)*100+13) for p in paths])
    assert np.array_equal(bank['one']*32768,reference)
    with pytest.raises(ValueError,match='synchronized'):
        physical_pool(dict(rec,synchronization_evidence=None),selection)
    sf.write(paths[0],np.arange(29,dtype=np.int16),16000,subtype='PCM_16')
    with pytest.raises(ValueError,match='clock'):
        physical_pool(rec,selection)
