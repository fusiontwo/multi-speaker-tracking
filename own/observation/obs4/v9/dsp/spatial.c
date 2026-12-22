#include "spatial.h"
#include <math.h>

_Static_assert(sizeof(float)==4, "requires 32-bit float");
enum { D=OBS4_PAIRS*2, FMAX=20 };

static inline float dot(const float *a, const float *b) {
    float sum = 0.f;
    for (unsigned i=0; i<D; i+=2)
        sum += a[i]*b[i]+a[i+1]*b[i+1];
    return sum / OBS4_PAIRS;
}

static inline void residual(const float *v, const float *a, float scale, float *dst) {
    for (unsigned i=0; i<D; i++) dst[i] = v[i] - scale*a[i];
}

static inline float stdev(const float *v, unsigned n, float mean) {
    float sum = 0.f;
    for (unsigned i=0; i<n; i++) {
        float d=v[i]-mean;
        sum+=d*d;
    }
    return sqrtf(sum/n);
}

/* Convert a single bin at a time. Keep the selected slot outermost so both
 * its direction and anchor projection can be reused for all three frames. */
static inline const float *read_bin(const void *src, unsigned index, unsigned bytes, float *buf) {
    unsigned pos=index*D;
    if (bytes==4) return (const float *)src+pos;
    if (bytes==2) {
        for (unsigned j=0; j<D; j++) buf[j]=((const int16_t *)src)[pos+j]/32767.f;
    } else {
        for (unsigned j=0; j<D; j++) buf[j]=((const int8_t *)src)[pos+j]/127.f;
    }
    return buf;
}

static inline int spatial(const void *x, const void *m, unsigned top, unsigned f,
                          float *out, unsigned bytes) {
    if (!x || !m || !out || top>=OBS4_SLOTS || (f!=5 && f!=20)) return -1;
    for (unsigned s=0; s<OBS4_SLOTS; s++) {
        float corr[OBS4_FRAMES][FMAX], strength[OBS4_FRAMES][FMAX];
        float stats[OBS4_FRAMES][OBS4_FEATURES]={{0.f}};
        for (unsigned i=0; i<f; i++) {
            float av[D], tv[D], dir[D];
            const float *a=read_bin(m,top*f+i,bytes,av);
            const float *t=read_bin(m,s*f+i,bytes,tv);
            float den=dot(a,a);
            if (den<1e-6f) den=1e-6f;
            residual(t,a,dot(t,a)/den,dir);
            float sep=dot(dir,dir), norm=dot(t,t);
            for (unsigned k=0; k<OBS4_FRAMES; k++) {
                float xv[D], r[D];
                const float *v=read_bin(x,k*f+i,bytes,xv);
                float xa=dot(v,a), energy=dot(v,v);
                residual(v,a,xa/den,r);
                float err=dot(r,r);
                float g=(energy>1e-6f && norm>1e-6f) ? dot(r,dir)/(.08f+sep) : 0.f;
                float projected=g>0.f ? g*g*sep : 0.f;
                strength[k][i]=g;
                corr[k][i]=dot(v,t);
                float *o=stats[k];
                o[0]+=corr[k][i];
                o[2]+=energy;
                o[3]+=norm;
                o[4]+=xa;
                o[5]+=err;
                o[6]+=sep;
                o[7]+=g;
                o[9]+=projected;
                o[10]+=projected/(.04f+err);
                o[11]+=g>.35f;
            }
        }
        for (unsigned k=0; k<OBS4_FRAMES; k++) {
            float *o=out+(k*OBS4_SLOTS+s)*OBS4_FEATURES;
            for (unsigned j=0; j<OBS4_FEATURES; j++) o[j]=stats[k][j]/f;
            o[1]=stdev(corr[k],f,o[0]);
            o[8]=stdev(strength[k],f,o[7]);
        }
    }
    return 0;
}

int obs4_spatial_f32(const float *x, const float *m, unsigned top, unsigned f, float *out) {
    return spatial(x,m,top,f,out,4);
}
int obs4_spatial_i16(const int16_t *x, const int16_t *m, unsigned top, unsigned f, float *out) {
    return spatial(x,m,top,f,out,2);
}
int obs4_spatial_i8(const int8_t *x, const int8_t *m, unsigned top, unsigned f, float *out) {
    return spatial(x,m,top,f,out,1);
}
