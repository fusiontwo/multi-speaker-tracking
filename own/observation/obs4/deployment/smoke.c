#include "scout.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    static float pcm[3840*16];
    static int16_t fixed[3840*16], ring[3840*16];
    scout_result r;
    unsigned cursor=0;
    scout_bank b;
    float feat[18];
    const int counts[3]={7,8,16};
    for (int k=0;k<3;k++) {
        int m=counts[k];
        for (int t=0;t<3840*m;t++) pcm[t]=(t%3==0)?1.f:-1.f;
        for (int fmt=0;fmt<=2;fmt++) {
            assert(!scout_init(&b,fmt));
            const void *x=(const void *)pcm;
            if (fmt!=0) {
                assert(scout_scale(pcm,fixed,m,fmt)==0);
                x=(const void *)fixed;
            }
            assert(!scout_block(&b,fmt,x,3840,m,&r));
            assert(!scout_features(&b,fmt,x,3840,m,0,feat));
            for (int i=0;i<18;i++) assert(isfinite(feat[i]));
            for (int i=0;i<4;i++) assert(r.mic[i]<m);
            if (fmt==1) {
                for (int i=0;i<24;i++)
                    assert(scout_push10(&b,fixed+i*160*m,m,ring,&cursor,&r)==(i==23));
                assert(!memcmp(ring,fixed,3840*m*sizeof(int16_t)));
            }
        }
    }
    assert(scout_init(&b,-1)<0);
    assert(scout_block(&b,0,pcm,3840,17,&r)<0);
    assert(scout_features(&b,0,pcm,3840,16,21,feat)<0);
    return 0;
}
