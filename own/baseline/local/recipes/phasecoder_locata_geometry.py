"""Recover the active microphone coordinates from a hashed LOCATA array pose table."""
import hashlib

import numpy as np
from phasecoder_jax import phasecoder_model
from phasecoder_frames import LOCATA_NAO_EIGHT


def tracked_geometry(pose, expected_hash):
    assert hashlib.sha256(pose.read_bytes()).hexdigest() == expected_hash
    table = np.genfromtxt(pose, names=True)
    origin = np.column_stack([table[k] for k in 'xyz'])
    rotation = np.stack([table[f'rotation_{i}{j}'] for i in range(1,4) for j in range(1,4)], axis=-1).reshape(-1,3,3)
    world = np.stack([np.column_stack([table[f'mic{i}_{k}'] for k in 'xyz']) for i in range(1,9)], axis=1)
    local = np.einsum('tji,tmj->tmi', rotation, world - origin[:,None,:])
    valid = local[np.isfinite(local).all(axis=(1,2))]
    assert len(valid)>0
    coordinates = np.median(valid, axis=0)
    np.testing.assert_allclose(valid, np.broadcast_to(coordinates,valid.shape), rtol=0, atol=1e-9)
    embedded = phasecoder_model.arbitrary_mic_geometry_embeddings(coordinates)
    receipt = dict(pose_sha256=expected_hash, valid_pose_frames=len(valid), local_coordinates_m=coordinates.tolist(),
                   max_table_difference_m=float(np.max(np.abs(coordinates-LOCATA_NAO_EIGHT))),
                   embedding_sha256=hashlib.sha256(embedded.astype('<f8').tobytes()).hexdigest())
    return embedded, receipt
