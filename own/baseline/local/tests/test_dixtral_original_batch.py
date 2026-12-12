"""Use both real archived enrollment orders to check the reader of the raw replay."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'audit/completion-20261203/dixtral'))
import replay
import batch_cache


class OriginalBatch(unittest.TestCase):
    def test_resume_committed_native_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            owners=[[['cut','a'],['cut','b']],[['cut','c'],['cut','d']]]
            binding={'model':'verified test model'}
            store=batch_cache.Batches(p,binding,owners)
            pre={'state':41}
            def native():
                return 'native',[[1,10,2],[1,20,2]],{'state':42}
            def no_native():
                self.fail('Repeated native computation for already committed batch')
            def restored(ids,state):
                self.assertEqual(ids,[[1,10,2],[1,20,2]])
                self.assertEqual(state,{'state':42})
                return 'restored'
            value,evidence=store.resolve(owners[0],{'inputs':'first'},pre,native,restored)
            self.assertEqual((value,evidence['origin']),('native','native'))
            def interrupted():
                raise RuntimeError('lost worker before generation returned')
            with self.assertRaises(RuntimeError):
                store.resolve(owners[1],{'inputs':'second'},{'state':42},interrupted,restored)
            self.assertFalse(store.path(1).exists())
            store=batch_cache.Batches(p,binding,owners)
            for keys,inputs,rng in ((owners[1],{'inputs':'first'},pre),(owners[0],{'inputs':'changed'},pre),
                                    (owners[0],{'inputs':'first'},{'state':40})):
                with self.assertRaises(ValueError):
                    store.resolve(keys,inputs,rng,no_native,restored)
            value,record=store.resolve(owners[0],{'inputs':'first'},pre,no_native,restored)
            self.assertEqual((value,record['origin']),('restored','verified-cache'))
            self.assertEqual(record['receipt_sha256'],evidence['receipt_sha256'])
            store.resolve(owners[1],{'inputs':'second'},{'state':42},native,restored)
            f=store.path(0)
            payload=json.loads(f.read_bytes())
            payload['record']['token_ids'][0][-1]=17
            batch_cache.write(f,payload)
            with self.assertRaises(ValueError):
                batch_cache.Batches(p,binding,owners).resolve(owners[0],{'inputs':'first'},pre,no_native,restored)
            f.unlink()
            with self.assertRaises(ValueError):
                batch_cache.Batches(p,binding,owners)

    def test_reconcile_returned_tokens_inputs_and_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            batch=[('cut','a'),('cut','b')]
            owners=[list(k) for k in batch]
            store=batch_cache.Batches(p,{'bound':True},[owners])
            ids=[[3,5],[3,7]]
            _,origin=store.resolve(owners,{'x':1},{'state':1},lambda:(None,ids,{'state':2}),None)
            tensor=p/'x.npy'
            tensor.write_bytes(b'archived payload')
            witness=dict(path=tensor.name,file_sha256=replay.digest(tensor),bytes_sha256='row-hash',shape=[2,1],dtype='int64')
            obs=dict(origins=[origin],calls=[{'x':witness}],audio={'cut':witness},cache_binding=store.binding,native_batches=[owners])
            raw={k:{'returned':r,'inputs':{'x':dict(shape=[2,1],dtype='int64',sha256='row-hash')}} for k,r in zip(batch,ids)}
            def validate():
                replay.verify_origins(p,[batch],raw,obs,p)
            validate()
            raw[batch[1]]['returned']=[3,99]
            with self.assertRaises(AssertionError):
                validate()
            raw[batch[1]]['returned']=ids[1]
            tensor.write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                validate()

    def test_archived_cut_order_and_companions(self):
        for group,n in [(replay.NSF,6),(replay.AMI,4)]:
            with self.subTest(group=group), tempfile.TemporaryDirectory() as tmp:
                replay.ORIG=group
                batches=replay.batch_roster()
                keys=[key for batch in batches for key in batch]
                self.assertEqual(len(keys),n)
                if group==replay.NSF:
                    pair=batches[1]
                    self.assertNotEqual(pair[0][0],pair[1][0])
                    self.assertEqual([key[1] for key in pair],['Rachel','Beth'])
                rows=[dict(cut=c,speaker=s,batch=b) for b in batches for c,s in b]
                path=Path(tmp)/'rows.jsonl'
                def read(entries,generated=True):
                    path.write_text(''.join(json.dumps(r)+'\n' for r in entries))
                    return replay.read_streams(path,batches,generated)
                self.assertEqual(list(read(rows)),keys)
                self.assertEqual(set(read(rows[::-1],False)),set(keys))
                for bad in (rows+[rows[-1]], rows[:-1], rows[::-1],
                            [dict(rows[0],batch=batches[-1]),*rows[1:]]):
                    with self.assertRaises(ValueError):
                        read(bad)
                with self.assertRaises(ValueError):
                    read(rows+[rows[-1]],False)


if __name__=='__main__':
    unittest.main()
