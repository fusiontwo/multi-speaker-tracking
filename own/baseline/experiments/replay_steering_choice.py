"""Integer assignment used by the preserved PATSE regression test."""

import numpy as np


def choose(cost,gain,capacity):
    """Multiple-choice integer knapsack with a no-op and one traceback byte per state."""
    cost=np.asarray(cost,dtype=int);gain=np.asarray(gain,dtype=int)
    if cost.shape!=gain.shape or cost.ndim!=2 or np.any(cost<=0) or capacity<0 or cost.shape[1]>254:
        raise ValueError('Positive costs and matched two-dimensional inputs required')
    old=np.zeros(capacity+1,dtype=np.int64)
    trace=[]
    for fees,rewards in zip(cost,gain):
        new=old.copy();options=np.zeros(capacity+1,dtype=np.uint8)
        for col,(fee,reward) in enumerate(zip(fees,rewards)):
            if fee>capacity or reward<=0:continue
            proposed=old[:-fee]+reward;better=proposed>new[fee:]
            new[fee:][better]=proposed[better];options[fee:][better]=col+1
        trace.append(options);old=new
    picks=[]
    for i in range(len(trace)-1,-1,-1):
        code=int(trace[i][capacity])
        if code:
            picks.append((i,code-1));capacity-=cost[i,code-1]
    return picks
