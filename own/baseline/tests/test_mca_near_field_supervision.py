import numpy as np
from experiments.mca_near_field_training_data import activity


def test_native_word_times_keep_unannotated_turn_gaps_ambiguous():
    src={'A0':dict(speaker_id='A',number_of_samples=7),'A1':dict(speaker_id='A',number_of_samples=4),
         'B0':dict(speaker_id='B',number_of_samples=2)}
    scene=dict(samples=11,inputs=[('A0',1),('A1',5),('B0',4)])
    tags=activity(scene,src,{'A0':[(1,5)],'A1':[(2,4)],'B0':[(0,2)]},['A','B'])
    np.testing.assert_array_equal(tags[:,0],[-1,0,1,1,1,1,0,1,1,-1,-1])
    np.testing.assert_array_equal(tags[:,1],[-1,-1,-1,-1,1,1,-1,-1,-1,-1,-1])
    assert (tags[:,2]==-1).all()


def test_native_ratio_mask_excludes_digital_silence_without_modifying_mixture(tmp_path):
    import torch
    from evaluation.io import digest
    from experiments.mca_joint_nf_comparison import native_room_window

    def stft(signal,cplx):
        frames=signal.unfold(-1,4,2)
        z=torch.fft.rfft(frames,dim=-1).transpose(-1,-2)
        return z.real,z.imag

    mixture=np.zeros((12,7),np.int16);mixture[5,:]=4096
    early=np.zeros((12,1,3),np.int16);early[:,0,0]=mixture[:,0]
    source=tmp_path/'source.npz';tags=np.full((12,3),-1,np.int8);tags[4:7,0]=1
    np.savez(source,mixture=mixture,gt_spk_direct_early_echoes=early,gt_spk_activity_scores=tags)
    np.savez(tmp_path/'features.npz',fbank=np.zeros((12,40),np.float32),
             ivectors=np.zeros((1,100),np.float32),enrolled_slots=np.array([0]))
    params=dict(mc_samples=12,hop_nsd_samples=1,stft_hop=2,stft_frame=4)
    batch,support=native_room_window(dict(arrays=source,arrays_sha256=digest(source)),tmp_path,stft,
                                      np.zeros((6,100),np.float32),np.random.default_rng(3),params)
    assert support==dict(frames=5,annotation_eligible=5,used=2,excluded_from_annotated=3,zero_tf_bins=9)
    assert batch['valid'].tolist()==[False,True,True,False,False]
    assert batch['mix'][0,0,~batch['valid']].abs().sum()==0
    assert (batch['ref'][0,0,:,batch['valid']]==1).all()
