"""Check incremental snapshots and their recovery with the existing per-member index format."""
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from evidence_layers import append_changes, sha256, write_json


class SnapshotTest(unittest.TestCase):
    def test_changes_and_resume(self):
        with TemporaryDirectory() as directory:
            dest=Path(directory)
            older={'member':'old','archived_sha256':'af','raw_sha256':'af'}
            source=dest/'run.log'
            source.write_bytes(b'first private=a')
            def redact(data):
                return data.split(b' private=')[0]
            entries=[('logs/run.log',source,True)]
            first,count=append_changes(dest,[older],entries,redact)
            self.assertEqual(count,1)
            row=next(r for r in first if r['member']=='logs/run.log')
            layer=dest/row['archive']
            self.assertEqual(layer.name,'execution-layer-'+sha256(layer)+'.tar.gz')
            with tarfile.open(layer) as tar:
                self.assertEqual(tar.extractfile('logs/run.log').read(),b'first')
            retry,_=append_changes(dest,[older],entries,redact)
            self.assertEqual(first,retry)
            source.write_bytes(b'first private=b')
            same,count=append_changes(dest,first,entries,redact)
            self.assertEqual(count,0)
            current=next(r for r in same if r['member']=='logs/run.log')
            self.assertEqual(current['archive'],layer.name)
            self.assertEqual(current['raw_sha256'],hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertNotEqual(current['raw_sha256'],row['raw_sha256'])
            source.write_bytes(b'second')
            changed,count=append_changes(dest,same,entries,redact)
            self.assertEqual(count,1)
            self.assertIn(older,changed)
            self.assertNotEqual(changed[0]['archive'],layer.name)
            self.assertTrue(layer.exists())
            with tarfile.open(dest/changed[0]['archive']) as tar:
                self.assertEqual(tar.extractfile('logs/run.log').read(),b'second')
            self.assertEqual(append_changes(dest,changed,[],redact),(changed,0))
            index=dest/'index.json'
            write_json(index,changed)
            self.assertEqual(json.loads(index.read_bytes()),changed)
            with self.assertRaises(FileNotFoundError):
                append_changes(dest,changed,[('missing',dest/'absent',False)],redact)
            self.assertEqual(json.loads(index.read_bytes()),changed)
            self.assertFalse((dest/'execution-layer.tar.gz.partial').exists())


if __name__=='__main__':
    unittest.main()
