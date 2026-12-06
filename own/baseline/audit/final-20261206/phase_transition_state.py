"""Publish the model, Adam and its matching sampler cursor in one atomic file."""
import json
import os
import zipfile

def read(folder):
    path=folder/'state.npz'
    if not path.exists():
        return None
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read('cursor.json'))

def write(folder,state,cursor,R):
    path=folder/'state.npz'
    temp=folder/'state.pending.npz'
    R.tree_save(temp,state)
    with zipfile.ZipFile(temp,'a') as archive:
        archive.writestr('cursor.json',json.dumps(cursor).encode())
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    temp.replace(path)
    R.write_json(folder/'cursor.json',cursor)
