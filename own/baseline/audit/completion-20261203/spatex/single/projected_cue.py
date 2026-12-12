"""Recover each native room geometry to compare the nominal cue and physical end-mic delays."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def recover_room(row, cfg):
    target, *others = row['requested']
    # MT19937.random uses the high 27 and 26 bits of successive words in CPython.
    rng = random.Random(row['sample_seed'])
    words = [rng.getrandbits(32) for _ in range(258)]
    offsets = [i for i in range(len(words)-1)
               if (((words[i] >> 5) * 67108864 + (words[i+1] >> 6)) / 2**53) * 360 == target]
    if len(offsets) != 1:
        raise ValueError(f'Cannot identify unique initial azimuth at seed {row["sample_seed"]}')
    rng.seed(row['sample_seed'])
    for _ in range(offsets[0]):
        rng.getrandbits(32)
    angles = [rng.uniform(0, 360)]
    for expected in others:
        for _ in range(100):
            trial = rng.uniform(0, 360)
            if all(abs(math.remainder(trial-v, 360)) >= cfg['min_angle_gap'] for v in angles):
                break
        assert trial == expected
        angles.append(trial)
    assert rng.choice(cfg['seen_geometry_types']) == 'linear'
    spacing = rng.uniform(*cfg['linear_spacing_range'])
    rng.uniform(*cfg['rt60_range'])
    length, width, _ = [rng.uniform(*cfg['room_dim_range'][dim]) for dim in ('length','width','height')]
    distance = rng.uniform(*cfg['source_distance_range'])
    points = []
    for angle in angles:
        a = math.radians(angle)
        x = max(.05, min(length-.05, length/2 + distance*math.sin(a))) - length/2
        y = max(.05, min(width-.05, width/2 + distance*math.cos(a))) - width/2
        points.append((x,y))
    assert all(abs(math.remainder(math.degrees(math.atan2(x,y))-stored, 360)) < 1e-8
               for (x,y),stored in zip(points, row['physical'], strict=True))
    f32 = lambda v: struct.unpack('f', struct.pack('f', v))[0]
    return points, distance, f32(f32(spacing) * 1.5)

def signature(angle, distance, half, kind):
    theta = math.radians(angle)
    if kind == 'plane':
        return math.sin(theta)
    x, y = distance*math.sin(theta), distance*math.cos(theta)
    return math.hypot(x+half,y) - math.hypot(x-half,y)

def compare(values, cue):
    distances = [abs(v-cue) for v in values]
    gap = min(distances[1:]) - distances[0]
    state = 'target' if gap > 1e-10 else ('interferer' if gap < -1e-10 else 'tie')
    return gap, state

def main():
    for kind in ('plane','sphere'):
        fn = lambda a: signature(a, 2, .06, kind)
        assert abs(fn(30)-fn(150)) < 1e-12 and fn(90) > 0 > fn(270)
        assert compare([fn(32),fn(150),fn(270)],fn(30))[1]=='interferer'
        assert compare([fn(30),fn(150),fn(270)],fn(30))[1]=='tie'
    config = ROOT/'.artifacts/outputs/spatex-fixed4-retrain-20261202/run/config.json'
    cfg = json.loads(config.read_bytes())['train_data']
    assert cfg['n_mics']==4 and not cfg['variable_n_mics'] and cfg['sensor_position_error_std']==0
    assert cfg['linear_spacing_range']==[.04,.04] and cfg['geometry_split']=='seen'
    db = HERE/'population.sqlite'
    prior = json.loads((HERE/'verified.json').read_bytes())
    assert sha(db)==prior['db_sha256'] and prior['verified']
    strata, total = defaultdict(Counter), defaultdict(Counter)
    strongest, seeds = {}, set()
    max_replay_error = 0
    n = clipped = 0
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as connection:
        for sequence,payload in connection.execute('select pos,data from checks order by pos'):
            assert sequence==n
            row = json.loads(payload)
            assert row['source_ok'] and row['binding_ok'] and row['mask_ok']
            points, radius, half = recover_room(row,cfg)
            bearings = row['physical']
            ranges = [math.hypot(x,y) for x,y in points]
            errors = [abs(math.remainder(math.degrees(math.atan2(x,y))-v,360)) for (x,y),v in zip(points,bearings)]
            max_replay_error = max(max_replay_error,max(errors))
            clipped_target = row['physical_error'][0] > 1e-8
            clipped += clipped_target
            n += 1
            seeds.add(row['sample_seed'])
            for kind in ('plane','sphere'):
                values = [signature(a,d,half,kind) for a,d in zip(bearings,ranges)]
                if kind=='sphere':
                    direct = [math.dist((x,y),(-half,0))-math.dist((x,y),(half,0)) for x,y in points]
                    assert max(abs(a-b) for a,b in zip(values,direct)) < 1e-12
                for mode,angle,r in [('requested_raw', row['requested'][0],radius),
                                     ('official_integer', round(row['requested'][0])%360,radius),
                                     ('physical_integer', round(bearings[0])%360,ranges[0]),
                                     ('physical_raw', bearings[0],ranges[0])]:
                    cue = signature(angle,r,half,kind)
                    gap,state = compare(values,cue)
                    total[kind,mode][state] += 1
                    strata[kind,mode,clipped_target,row['target_rank']][state] += 1
                    if state == 'interferer' and gap < strongest.get((kind,mode),{}).get('gap',0):
                        strongest[kind,mode] = dict(gap=gap,position=sequence,seed=row['sample_seed'],
                            angles=row['requested'],physical=bearings,rank=row['target_rank'],cue=cue,
                            sources=values,ranges_m=ranges,nominal_radius_m=radius,source_xy_m=points)
    assert n==len(seeds)==prior['scenes']['scenes']==6000 and clipped==prior['scenes']['requested_target_clipped']
    assert all(sum(v.values())==n for v in total.values())
    assert all(total[k,'physical_raw']['interferer']==0 for k in ('plane','sphere'))
    out = dict(presentations=n,distinct_seeds=len(seeds),clipped_targets=clipped,
               max_geometry_replay_error_deg=max_replay_error,db_sha256=sha(db),config_sha256=sha(config),
               script_sha256=sha(Path(__file__)),registration_sha256=sha(HERE/'projection-registration.md'),
               units={'plane':'signed x component of unit direction','sphere':'left-minus-right path difference in metres'},
               total={kind:{mode:counts for (k,mode),counts in total.items() if k==kind} for kind in ('plane','sphere')},
               strata=[dict(kind=k,mode=m,target_clipped=c,loudness_rank=r,**counts)
                       for (k,m,c,r),counts in sorted(strata.items())],
               strongest={k:{m:row for (kk,m),row in strongest.items() if kk==k} for k in ('plane','sphere')})
    path = HERE/'projected-cue.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=1)+'\n')
    tmp.replace(path)
    print(json.dumps(out['total']), 'geometry max error', max_replay_error)
if __name__=='__main__':
    main()
