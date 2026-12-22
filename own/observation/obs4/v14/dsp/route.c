#include "route.h"
#include <math.h>
static float logistic(float x) {
    if(x<0.f){float t=expf(x);return t/(1.f+t);}
    return 1.f/(1.f+expf(-x));
}
static const float* layer(const float *w, const float *x, float *out, int n, int k, int act) {
    const float *b=w+n*k;
    for(int j=0;j<k;j++){
        float z=b[j];
        for(int i=0;i<n;i++)z+=w[j*n+i]*x[i];
        out[j]=act?z*logistic(z):z;
    }
    return b+k;
}
int obs4_route(const float m[2][OBS4_WORDS],const float x[2][2][3][64],
               const float l[2][3][8],const uint8_t v[2][3][8],float u[2]){
    float z[80]={0},a[48],b[24],c[4];
    z[79]=1.f;
    for(int j=0;j<2;j++){
        u[j]=0.f;
        for(int h=0;h<2;h++){
            float s=0.f;
            for(int q=0;q<3;q++){
                for(int i=0;i<64;i++){
                    float t=(x[h][j][q][i]-m[h][i])/m[h][64+i];
                    z[i]=t>6.f?6.f:(t< -6.f?-6.f:t);
                }
                const float *p=layer(m[h]+128,z,a,80,48,1);
                p=layer(p,a,b,48,24,1);
                p=layer(p,b,c,24,4,0);
                float pg=.03f+1.5f*logistic(c[2]),pe=.03f+1.5f*logistic(c[3]);
                for(int f=0;f<8;f++)if(v[h][q][f]){
                    float t=l[h][q][f];
                    float g=logistic(c[0]+pg*t),e=logistic(c[1]-pe*t);
                    float r=g-.35f*(1.f-g)-.65f*e-*p;
                    if(r>0.f)s+=r;
                }
            }
            u[j]+=s;
        }
    }
    return u[1]>u[0];
}
