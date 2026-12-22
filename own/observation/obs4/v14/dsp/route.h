#ifndef OBS4_ROUTE_H
#define OBS4_ROUTE_H
#include <stdint.h>
/* One packet = 240ms. Caller retains all memory. m[h] is the exported
 * [mu64,sd64,w1,b1,w2,b2,w3,b3,threshold] for h=single, reserve.
 * x[head][group][subframe][feature]. l and v use head/subframe/time. */
#define OBS4_WORDS (128+5164+1)
int obs4_route(const float m[2][OBS4_WORDS], const float x[2][2][3][64],
               const float l[2][3][8], const uint8_t v[2][3][8],float u[2]);
#endif
