#include "spatial.h"
#include <math.h>
#include <string.h>
static obs_complex product(obs_complex a,obs_complex b){
    return (obs_complex){a.re*b.re+a.im*b.im,a.im*b.re-a.re*b.im};
}
static float energy(obs_complex a){return a.re*a.re+a.im*a.im;}
static float magnitude(obs_complex a){return hypotf(a.re,a.im);}
int obs_reset(obs_state *s,int f,int m){
    if(!s||f<1||f>OBS4_BINS||m<2||m>OBS4_CHANNELS)return -1;
    memset(s,0,sizeof(*s)); s->bins=f; s->channels=m; return 0;
}
int obs_step(obs_state *s,const obs_complex *x,uint16_t valid,float decay,
             const obs_complex *steer,int k,obs_pair *pair,float *score){
    if(!s||!x||!steer||!pair||!score||k<1||k>36||!(decay>=0&&decay<1))return -1;
    int f=s->bins,m=s->channels;
    if(f<1||f>OBS4_BINS||m<2||m>OBS4_CHANNELS)return -1;
    for(int i=0;i<f*m;i++) if((valid>>(i%m))&1){
        if(!(magnitude(x[i])<=1e18f))return -2;
    }
    for(int i=0;i<k*f*m;i++)if(!(magnitude(steer[i])<=1e18f))return -2;
    memset(pair,0,sizeof(*pair)*f*m);
    memset(score,0,sizeof(float)*k);
    for(int b=0;b<f;b++){
        int offset=b*m;
        for(int i=0;i<m;i++)for(int j=0;j<m;j++){
            obs_complex *r=&s->cov[b][i][j];
            if(!((valid>>i)&(valid>>j)&1)){*r=(obs_complex){0,0};continue;}
            obs_complex z=product(x[offset+i],x[offset+j]);
            r->re=decay*r->re+(1-decay)*z.re;
            r->im=decay*r->im+(1-decay)*z.im;
        }
        for(int i=0;i<m;i++)if((valid>>i)&valid&1){
            obs_complex z=product(x[offset+i],x[offset]);
            float scale=1/(magnitude(z)+1e-9f);
            float norm=sqrtf(s->cov[b][0][0].re)*sqrtf(s->cov[b][i][i].re);
            float denom=hypotf(norm,1e-6f);
            pair[offset+i]=(obs_pair){z.re*scale,z.im*scale,magnitude(s->cov[b][i][0])/denom};
        }
        for(int a=0;a<k;a++){
            obs_complex sum={0,0};int count=0;
            for(int i=0;i<m;i++)if((valid>>i)&1){
                int t=offset+i;
                obs_complex z=product(x[t],steer[a*f*m+t]);
                float scale=1/(magnitude(z)+1e-9f);
                sum.re+=z.re*scale;sum.im+=z.im*scale;count++;
            }
            if(count>=2)score[a]+=energy(sum)/(count*count*f);
        }
    }
    return 0;
}
