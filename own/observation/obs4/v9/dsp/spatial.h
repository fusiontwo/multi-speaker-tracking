#ifndef OBS4_SPATIAL_H
#define OBS4_SPATIAL_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
enum { OBS4_SLOTS=8, OBS4_FRAMES=3, OBS4_PAIRS=6, OBS4_FEATURES=12 };
/* One 240 ms block, one group. All tensors contiguous, row-major, non-overlapping.
 * F is 5 (preview) or 20 (selected detail). Complex components are interleaved.
 * x[3,F,6,2], mem[8,F,6,2], out[3,8,12]. top is the zero-based slot.
 * Inputs finite in [-1,1]. Signed integer encodings use scales 1/127 or 1/32767.
 * Output is float32. Returns -1 on invalid pointer, frequency count or slot.
 * Caller ensures correct allocation, alignment, valid values and tensor lengths. */
int obs4_spatial_f32(const float *x, const float *mem, unsigned top, unsigned f, float *out);
int obs4_spatial_i16(const int16_t *x, const int16_t *mem, unsigned top, unsigned f, float *out);
int obs4_spatial_i8(const int8_t *x, const int8_t *mem, unsigned top, unsigned f, float *out);
#ifdef __cplusplus
}
#endif
#endif
