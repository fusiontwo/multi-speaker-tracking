"""Estimate a single physical array orientation from speaker-disjoint replay calibration."""
import json
from itertools import combinations,permutations
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from evaluation.io import digest

BASE=Path('results/metrics/patse_replay_transfer')
OUT=Path('results/metrics/replay_array_pose')
PAIRS=list(combinations(range(4),2))


def steering(xy,angles):
    theta=np.deg2rad(angles)
    direction=np.column_stack((np.cos(theta),np.sin(theta)))
    delays=-(direction@xy.T)*16000/343.
    return np.stack([delays[:,a]-delays[:,b] for a,b in PAIRS],axis=1)


def rotate(xy,angle):
    return xy@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])


def fit(board,angles,delays):
    solutions=[]
    for perm in permutations(range(4)):
        xy=board[list(perm)]
        def loss(theta):
            delta=steering(rotate(xy,theta),angles)-delays
            return float(np.square(delta).mean())
        grid=np.linspace(-np.pi,np.pi,73)
        best=grid[np.argmin([loss(x) for x in grid])]
        opt=minimize_scalar(loss,bounds=(best-.09,best+.09),method='bounded')
        result=rotate(xy,opt.x)
        solutions.append(dict(permutation=list(perm),angle_deg=float(np.rad2deg(opt.x)),mse=opt.fun,positions_m=result.tolist()))
    return sorted(solutions,key=lambda s:s['mse'])


def main():
    OUT.mkdir(exist_ok=True)
    board_path=Path('results/metrics/respeaker_geometry/protocol.json')
    board=np.asarray(json.loads(board_path.read_text())['physical_xyz_m'])[:,:2]
    rows=json.loads((BASE/'calibration.json').read_text())['measurements']
    sessions=np.array([r['session'] for r in rows])
    ang=np.array([int(r['location'].removeprefix('doa_').split('-')[int(r['speaker'][3:])]) for r in rows])
    measurements=np.array([r['relative_samples'] for r in rows])
    lags=np.stack([measurements[:,i]-measurements[:,j] for i,j in PAIRS],axis=1)
    plan=dict(physical_board=digest(board_path),calibration_sha256=digest(BASE/'calibration.json'),
        fit='Search all 24 PCB-label permutations and a single proper planar rotation using squared pair-delay residuals. For a symmetric square board orientation and label shifts are nearly redundant. Report effective positions and delay predictions. Only the three original calibration dialogues, at four orientations and three labelled target slots, enter this fit.',
        heldout='Leave each complete calibration dialogue out. Accept for transfer if all three median absolute errors are <=1 sample at 16 kHz and the full fit is physically consistent with the original board. Report 95th percentile and worst errors; estimates are not surveyed microphone positions.',
        downstream='Use Appendix/the paper far-field geometric phase with supplied nominal target angle, c=343 m/s. Transfer evaluation shares zero calibration speakers. Prior physical-location conditions already examined in the separately registered empirical-delay experiment.',
        source=digest(__file__))
    lock=OUT/'protocol.json'
    lock.write_text(json.dumps(plan,indent=2)+'\n')
    fold=[]
    for sid in sorted(set(sessions)):
        keep=sessions!=sid
        sol=fit(board,ang[keep],lags[keep])[0]
        score=np.abs(steering(np.array(sol['positions_m']),ang[~keep])-lags[~keep])
        fold.append(dict(held_out_session=sid,training_dialogues=2,held_out_pairs=int(score.size),
                         median_abs_samples=float(np.median(score)),p95_abs_samples=float(np.quantile(score,.95)),
                         max_abs_samples=float(score.max()),pose=sol))
    solutions=fit(board,ang,lags)
    best=solutions[0]
    near=[r for r in solutions if r['mse']-best['mse']<=.01]
    grid=np.arange(360)
    predictions=np.array([steering(np.array(s['positions_m']),grid) for s in near])
    out=dict(accepted=all(r['median_abs_samples']<=1 for r in fold),solutions=solutions,folds=fold,best=best,
        near_equivalent_solutions=len(near),max_between_equivalent_delay_samples=float(np.ptp(predictions,axis=0).max()),
        protocol_sha256=digest(lock),scope='Factory PCB coordinates with estimated recording pose and channel correspondence, conditional on labelled nominal directions and far-field propagation. Internal PCB orientation and case index cannot be uniquely established on a nearly square board.')
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Accepted',out['accepted'],'held-out median absolute errors (16 kHz samples)',[f['median_abs_samples'] for f in fold],flush=True)


if __name__=='__main__':main()
