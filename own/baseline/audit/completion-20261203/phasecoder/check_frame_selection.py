"""Exercise restart, digest and frame binding on released local posterior archives."""
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('selector', HERE/'select_author_frames.py')
selector=importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)

def checks():
    base=selector.ARCHIVE/'A'
    loc=json.loads((base/'locata/recordings.json').read_bytes())['recordings'][0]
    rsl=json.loads((base/'rsl/rsl-test.json').read_bytes())['recordings'][0]
    fields=['dataset','split','recording','start_sample_16k','speech','audio_sha256','example_id']
    left=('locata','dev',loc['recording'],4000,'1',loc['files_sha256']['audio_array_benchmark2.wav'],'L')
    right=('rsl','test',rsl['member'],0,'0',rsl['raw_sha256'],'R')
    passed=[]
    def passed_when_rejected(name,fn):
        try:
            fn()
        except ValueError:
            passed.append(name)
        else:
            raise AssertionError(name)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        source=tmp/'diagnostic.csv'
        output=tmp/'diagnostic.npz'
        def put(rows):
            with source.open('w', newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(rows)
            return hashlib.sha256(source.read_bytes()).hexdigest()
        def run(selected=None, normal='raw', dst=output):
            if selected is None:
                selected=put([left,right])
            selector.select(source,selected,normal,dst)
        old=put([left,right])
        original_csv=source.read_bytes()
        original_publish=selector.publish
        def change_path_while_joining(dst,arrays):
            put([right])
            original_publish(dst,arrays)
        with patch.object(selector,'publish',side_effect=change_path_while_joining):
            run(old)
        assert source.read_bytes()!=original_csv
        with np.load(output) as data:
            assert data['manifest_csv'].tobytes()==original_csv and data['manifest_sha256'].item()==old
            for side in ('A','B'):
                folder=selector.ARCHIVE/side
                with np.load(folder/'locata'/(loc['tag']+'.npz')) as z:
                    assert np.array_equal(data[side][0],z['post__raw'][1])
                with np.load(folder/'rsl/rsl-test.npz') as z:
                    assert np.array_equal(data[side][1],z['post__raw'][0])
        passed+=['single-manifest-snapshot','both-real-native-posterior-rows']
        inode=output.stat().st_ino
        same_hash=hashlib.sha256(output.read_bytes()).hexdigest()
        run()
        assert output.stat().st_ino==inode and hashlib.sha256(output.read_bytes()).hexdigest()==same_hash
        passed.append('identical-restart-no-clobber')
        passed_when_rejected('wrong-external-digest',lambda:run('0'*64))
        passed_when_rejected('duplicate-frame',lambda:run(put([left,left])))
        passed_when_rejected('misaligned-frame',lambda:run(put([(*left[:3],1,*left[4:])])))
        passed_when_rejected('wrong-audio-hash',lambda:run(put([(*left[:5],'0'*64,left[6])])))
        passed_when_rejected('uncovered-frame',lambda:run(put([(*left[:3],4000*loc['frames'],*left[4:])])))
        passed_when_rejected('conflicting-published-normalization',lambda:run(normal='gain'))
        with np.load(output) as z:
            arrays={k:z[k] for k in z.files}
        arrays['B'][0,0] = 99
        np.savez(tmp/'mutated.npz',**arrays)
        passed_when_rejected('changed-posterior-on-restart',lambda:run(dst=tmp/'mutated.npz'))
        assert hashlib.sha256(output.read_bytes()).hexdigest()==same_hash
    return dict(checks=passed,passed=len(passed),recordings=[left[2],right[2]],
                selector_sha256=hashlib.sha256((HERE/'select_author_frames.py').read_bytes()).hexdigest(),
                scope='Generated diagnostic CSV, original LOCATA and RSL-test posteriors in A and B, no author masks or new metrics.')
if __name__=='__main__':
    print(json.dumps(checks(),ensure_ascii=False))
