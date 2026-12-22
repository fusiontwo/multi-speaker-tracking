#ifndef OBS4_SCOUT_H
#define OBS4_SCOUT_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
enum { SCOUT_F32 = 0, SCOUT_Q15 = 1, SCOUT_Q7 = 2 };
/* Coefficients can be shared by multiple streams after initialization. */
typedef union {
    float fp[7][256][2];
    int16_t q[7][256][2];
} scout_bank;

typedef struct {
    float score[4];
    uint8_t mic[4], winner, candidates;
} scout_result;

/* Caller owns storage. Use a matching bank, format and naturally aligned
 * interleaved buffer. Q15 and Q7 use signed int16_t and int8_t PCM. */
/* Optional per-block common gain before quantization. The workspace dst must
 * hold 3840 x channels samples in format Q15 or Q7. Returns log2 gain. */
int scout_scale(const float *in, void *dst, int channels, int format);
int scout_init(scout_bank *bank, int format);
/* Return policy statistics for the first two groups. Output layout is [2][9].
 * Pass the exponent returned by scout_scale(), or 0 for unscaled PCM. */
int scout_features(const scout_bank *bank, int format, const void *pcm,
                   size_t frames, int channels, int exp, float features[18]);
int scout_block(const scout_bank *bank, int format, const void *pcm,
                size_t frames, int channels, scout_result *result);
/* Submit exactly 160 time frames (10 ms). Supply a reusable caller-owned,
 * 3840 x channels int16 buffer with *cursor=0 initially. Returns 1 if
 * decision ready, 0 if still collecting PCM, -1 on invalid arguments. */
int scout_push10(const scout_bank *bank, const int16_t *chunk, int channels,
                 int16_t *ring, unsigned *cursor, scout_result *result);
size_t scout_result_bytes(void);
size_t scout_bank_bytes(void);
#ifdef __cplusplus
}
#endif
#endif
