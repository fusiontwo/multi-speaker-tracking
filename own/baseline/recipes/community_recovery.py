"""Recover Community-1's exact frame centers and typed speaker tracks from its own JSON."""
from itertools import groupby, islice

from pyannote.core import Annotation, Segment
from pyannote.core.utils.generators import string_generator


def annotation_from_release(uri, turns, frames):
    # Binarize uses SlidingWindow[i].middle. The checkpoint's frame spacing is
    # larger than a millisecond, so at most one frame center rounds to each stamp.
    if frames.start != 0.0 or frames.step <= 0.001:
        raise ValueError(f'Unexpected segmentation grid for {uri}')

    def center(stamp):
        index = frames.closest_frame(stamp)
        value = frames[index].middle
        if index < 0 or round(value, 3) != stamp:
            raise ValueError(f'{uri}: {stamp} does not identify a release frame')
        return value

    hypothesis = Annotation(uri=uri)
    tracks = string_generator()
    # The release gives each turn a unique string track, then itertracks orders
    # simultaneous turns lexically by track. Speaker labels retain their JSON type.
    for (start, stop), group in groupby(turns, key=lambda r: (r['start'], r['end'])):
        rows = list(group)
        segment = Segment(center(start), center(stop))
        for track, row in zip(sorted(islice(tracks, len(rows))), rows, strict=True):
            hypothesis[segment, track] = row['speaker']
    return hypothesis


def exact_segments(annotation):
    return [[s.start, s.end, track, label] for s, track, label in annotation.itertracks(yield_label=True)]


def archive_interrupted(dest, mode, executable, device, pilot, pilot_uri):
    """Keep an immutable sibling before the upstream benchmark creates its new directory."""
    import hashlib
    import json
    import os
    import time
    from pathlib import Path

    if not dest.exists():
        return
    assert dest.is_dir() and not dest.is_symlink() and not (dest/'score.json').exists()
    previous = dest/'protocol.json'
    if previous.is_file():
        config = json.loads(previous.read_bytes())
        # A repeat may continue on another device. Each attempt keeps its own device in protocol.json.
        assert (config['mode'],config['python'],config['pilot'],config.get('pilot_uri')) == (
            mode,executable,pilot,pilot_uri)
        assert config['device'] in ('cpu','cuda') and device in ('cpu','cuda')
        assert (dest/'command.json').is_file()
        assert hashlib.sha256((dest/'protocol/test.uem').read_bytes()).hexdigest()==config['uem_sha256']
        assert hashlib.sha256((dest/'protocol/database.yml').read_bytes()).hexdigest()==config['registry_sha256']
    elif list(dest.glob('*/rttm/*')) or list(dest.glob('*/json/*')):
        raise ValueError(f'Missing raw-run protocol in {dest}')
    files={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
           for pattern in ('command.json','protocol.json','raw-resumption.json','*/rttm/*.rttm','*/json/*.json','native-details/*.json')
           for p in sorted(dest.glob(pattern))}
    interrupted=dest/'interrupted.json'
    if interrupted.exists():
        assert json.loads(interrupted.read_bytes())['files']==files
    else:
        receipt=dict(reason='Unfinished native raw run',files=files,completed_rttms=sum(p.endswith('.rttm') for p in files),
                     resume_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),resume_pid=os.getpid())
        pending=interrupted.with_suffix('.pending')
        pending.write_text(json.dumps(receipt,indent=2)+'\n')
        pending.replace(interrupted)
    dest.rename(dest.with_name(dest.name+'-resume-'+str(time.time_ns())))


def resume_native(release, dest, config, records, proof, model_root):
    """Reassemble only raw results from the same verified run and independently infer its remainder."""
    import hashlib
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import patch

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    previous = [p for p in sorted(dest.parent.glob(dest.name+'-resume-*')) if (p/'protocol.json').exists()]
    if not previous:
        return nullcontext()
    by_uri = {r['uri']:r for r in records}
    accepted, rejected = {}, []
    report = dict(prior_attempts=[p.name for p in previous],previous_raw={},new_raw=[],unusable_exports=rejected,
                  grid_check_sha256=sha(proof),corpus_speed='Combined benchmark speed includes recovery and is not original inference throughput.')
    validation = json.loads(proof.read_bytes())
    assert sha(model_root/'segmentation/pytorch_model.bin')==validation['checkpoint_sha256']
    for older in previous:
        prior = json.loads((older/'protocol.json').read_bytes())
        for key in config.keys() | prior.keys():
            if key not in ('record_native_details','device'):
                assert prior.get(key)==config.get(key), (older,key)
        report.setdefault('attempt_devices',{})[older.name]=prior.get('device')
        report['resumed_device']=config.get('device')
        assert (older/'protocol/test.lst').read_bytes()==(dest/'protocol/test.lst').read_bytes()
        saved = json.loads((older/'interrupted.json').read_bytes())['files']
        assert saved['protocol.json']==sha(older/'protocol.json') and saved['command.json']==sha(older/'command.json')
        for export in sorted(older.glob('*.test/json/*.json')):
            uid=export.stem
            row=by_uri[uid]
            observation=export.parent.parent/'rttm'/(uid+'.rttm')
            if not observation.is_file():
                rejected.append(dict(attempt=older.name,uri=uid,reason='RTTM was not written'))
                continue
            assert all(sha(p)==saved[str(p.relative_to(older))] for p in (observation,export))
            source,=(older/'protocol/audio').glob(uid+'.*')
            ref=older/'protocol/truth'/(uid+'.rttm')
            assert sha(source)==row['input_sha256'] and sha(ref)==row['reference_sha256']
            detail=older/'native-details'/(uid+'.json')
            if detail.exists():
                assert sha(detail)==saved[str(detail.relative_to(older))]
            # Keep the first raw execution if a later interrupted scoring pass exported it again.
            accepted.setdefault(uid,(older,export,observation,detail))
    factory = release.Pipeline.from_pretrained
    receipt=dest/'raw-resumption.json'
    def save():
        pending=receipt.with_suffix('.pending')
        pending.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        pending.replace(receipt)
    save()
    class SameRun:
        def __init__(self,*args,**kwargs):
            self.pipeline=factory(*args,**kwargs)
            self.frames=self.pipeline._segmentation.model.receptive_field
            grid=validation['grid']
            assert all(getattr(self.frames,k)==v for k,v in grid.items())
        def to(self,device):
            self.pipeline.to(device)
        def __call__(self,file,**kwargs):
            uid=file['uri']
            if uid in accepted:
                older,export,observation,detail=accepted[uid]
                try:
                    data=json.loads(export.read_bytes())
                    annotation=annotation_from_release(uid,data['diarization'],self.frames)
                    if annotation.to_rttm().encode()!=observation.read_bytes():
                        raise ValueError('JSON and native RTTM disagree')
                    if detail.exists() and exact_segments(annotation)!=json.loads(detail.read_bytes())['segments']:
                        raise ValueError('Native trace differs from release JSON')
                except (KeyError,ValueError) as error:
                    rejected.append(dict(attempt=older.name,uri=uid,reason=str(error)))
                else:
                    report['previous_raw'][uid]=dict(attempt=older.name,release_json_sha256=sha(export),
                        rttm_sha256=sha(observation),native_trace_sha256=sha(detail) if detail.exists() else None,
                        source_sha256=by_uri[uid]['input_sha256'],reference_sha256=by_uri[uid]['reference_sha256'])
                    save()
                    return SimpleNamespace(serialize=lambda:data,speaker_diarization=annotation)
            result=self.pipeline(file,**kwargs)
            report['new_raw'].append(uid)
            save()
            return result
    return patch.object(release.Pipeline,'from_pretrained',side_effect=SameRun)
