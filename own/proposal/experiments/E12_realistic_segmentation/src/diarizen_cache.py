"""Persist only native neural batch outputs, identified by complete tensor inputs and model configuration."""
from contextlib import contextmanager
from unittest.mock import patch
import hashlib
import io
import json
import sqlite3
import numpy as np

@contextmanager
def cached_batches(model,database,signature):
    db=sqlite3.connect(database)
    db.execute('create table if not exists batches(key text primary key,stage text,tuple_result integer,value blob)')
    counts={'segmentation_hits':0,'segmentation_computed':0,'embedding_hits':0,'embedding_computed':0}
    original_seg=model._segmentation.infer
    embed_type=type(model._embedding)
    original_embed=embed_type.__call__
    def lookup(stage,inputs,flags,forward):
        h=hashlib.sha256(signature+stage.encode()+json.dumps(flags).encode())
        for t in inputs:
            if t is None:
                h.update(b'absent');continue
            a=t.detach().cpu().contiguous().numpy()
            h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'))
        key=h.hexdigest()
        saved=db.execute('select tuple_result,value from batches where key=?',(key,)).fetchone()
        if saved:
            counts[stage+'_hits']+=1
            with np.load(io.BytesIO(saved[1]),allow_pickle=False) as f:
                values=[f['arr_'+str(i)] for i in range(len(f.files))]
            return tuple(values) if saved[0] else values[0]
        result=forward();multi=isinstance(result,tuple)
        values=list(result) if multi else [result]
        assert all(isinstance(x,np.ndarray) and not x.dtype.hasobject for x in values)
        buf=io.BytesIO();np.savez(buf,*values)
        db.execute('insert into batches values(?,?,?,?)',(key,stage,int(multi),buf.getvalue()));db.commit()
        counts[stage+'_computed']+=1
        return result
    def segment(chunks,soft=False):
        return lookup('segmentation',[chunks],[soft],lambda:original_seg(chunks,soft=soft))
    def embed(instance,waveforms,masks=None):
        if instance is not model._embedding:return original_embed(instance,waveforms,masks=masks)
        return lookup('embedding',[waveforms,masks],[],lambda:original_embed(instance,waveforms,masks=masks))
    try:
        with patch.object(model._segmentation,'infer',side_effect=segment),patch.object(embed_type,'__call__',embed):
            yield counts
    finally:db.close()
