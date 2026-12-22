#ifndef OBS4_SPATIAL_H
#define OBS4_SPATIAL_H
#include <stdint.h>
#define OBS4_CHANNELS 16
#define OBS4_BINS 161
typedef struct {float re,im;} obs_complex;
typedef struct {
    obs_complex cov[OBS4_BINS][OBS4_CHANNELS][OBS4_CHANNELS];
    int bins, channels;
} obs_state;
typedef struct {float cos_ipd,sin_ipd,coherence;} obs_pair;
int obs_reset(obs_state *s,int bins,int channels);
/* x, pair contiguous [bins][channels], reference 0. Steering [K][bins][channels].
   All buffers disjoint and caller-owned. 0 <= decay < 1. K <= 36.
   Valid x and all steering magnitudes must be finite and <= 1e18. */
int obs_step(obs_state *s,const obs_complex *x,uint16_t valid,float decay,
             const obs_complex *steer,int k,obs_pair *pair,float *score);
#endif
