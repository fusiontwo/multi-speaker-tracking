/* Build later using the generated golden.h. Host-only numeric parity check. */
#include "spatial.h"
#include "golden.h"
#include <math.h>
#include <string.h>
static obs_state state;
static int differs(float a,float b){return !(fabsf(a-b)<2e-5f);}
int main(void){
    obs_complex x[12],h[12];obs_pair p[6];float scores[2];
    memcpy(x,golden_x,sizeof(x));memcpy(h,golden_h,sizeof(h));
    if(obs_reset(&state,2,3))return 1;
    for(int t=0;t<2;t++){
        uint16_t valid=0;
        for(int i=0;i<3;i++) if(golden_valid[t*3+i])valid|=1u<<i;
        if(obs_step(&state,x+6*t,valid,.75f,h,2,p,scores))return 2;
        for(int i=0;i<2;i++) if(differs(scores[i],golden_score[t*2+i]))return 3;
        for(int i=0;i<6;i++){
            const float *v=golden_pair+18*t+3*i;
            if(differs(p[i].cos_ipd,v[0])||differs(p[i].sin_ipd,v[1])||differs(p[i].coherence,v[2]))return 4;
            for(int j=0;j<3;j++){
                obs_complex z=state.cov[i/3][i%3][j];
                const float *r=golden_cov+36*t+6*i+2*j;
                if(differs(z.re,r[0])||differs(z.im,r[1]))return 5;
            }
        }
    }
    return 0;
}
