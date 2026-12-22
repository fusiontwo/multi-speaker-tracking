#include "scout.h"
#include <math.h>
#include <string.h>

static const uint8_t group[3][4][4] = {
    {{0,1,3,5}, {0,2,4,6}},
    {{0,2,4,6}, {1,3,5,7}},
    {{1,7,8,14}, {0,5,9,12}, {3,6,10,15}, {2,4,11,13}}
};
static const int window[4] = {1,6,9,13};

size_t scout_result_bytes(void) { return sizeof(scout_result); }
size_t scout_bank_bytes(void) { return sizeof(scout_bank); }

int scout_init(scout_bank *bank, int format) {
    if (!bank || format<0 || format>2) return -1;
    const double tau=6.283185307179586476925286766559;
    for (int k=0;k<7;k++) {
        for (int t=0;t<256;t++) {
            const double a=tau*(5+9*k)*t/256.0;
            const double w=.5-.5*cos(tau*t/255.0);
            const double v[2]={w*cos(a),-w*sin(a)};
            for (int j=0;j<2;j++) {
                if (format==SCOUT_F32) bank->fp[k][t][j]=(float)v[j];
                else bank->q[k][t][j]=(int16_t)lround(v[j]*(format==SCOUT_Q15?32767:127));
            }
        }
    }
    return 0;
}

static void sparse_dft(const scout_bank *bank, int format, const void *pcm,
                       int m, int k, int offset, float *re, float *im) {
    if (format==SCOUT_F32) {
        const float *x=(const float *)pcm+offset;
        for (int t=0;t<256;t++) {
            float c=bank->fp[k][t][0], s=bank->fp[k][t][1];
            for (int i=0;i<m;i++) {
                re[i]+=c*x[t*m+i];
                im[i]+=s*x[t*m+i];
            }
        }
        return;
    }
    /* 256 Q15 x Q15 products need 39 signed bits including sign.
     * Q7 products fit in int32_t but share this reference accumulator. */
    int64_t a[16]={0}, b[16]={0};
    for (int t=0;t<256;t++) {
        int c=bank->q[k][t][0],s=bank->q[k][t][1];
        for (int i=0;i<m;i++) {
            int idx=offset+t*m+i;
            int32_t sample=format==SCOUT_Q15?((const int16_t *)pcm)[idx]:((const int8_t *)pcm)[idx];
            a[i]+=(int64_t)c*sample;
            b[i]+=(int64_t)s*sample;
        }
    }
    float scale=format==SCOUT_Q15?1.0f/(32767.f*32768.f):1.0f/(127.f*128.f);
    for (int i=0;i<m;i++) {
        re[i]=(float)a[i]*scale;
        im[i]=(float)b[i]*scale;
    }
}

static int analyze(const scout_bank *bank, int format, const void *pcm,
                   size_t frames, int m, scout_result *out, int exp, float *features) {
    int row=m==7?0:m==8?1:m==16?2:-1;
    if (!bank || !pcm || !out || frames!=3840 || row<0 || format<0 || format>2) return -1;
    memset(out,0,sizeof(*out));
    out->candidates=(!features && m==16?4:2);
    const float scale2=ldexpf(1.f,2*exp);
    if (features) memset(features,0,18*sizeof(*features));
    for (int k=0;k<7;k++) {
        float re[4][16]={{0}}, im[4][16]={{0}}, log_power[16];
        for (int j=0;j<4;j++)
            sparse_dft(bank,format,pcm,m,k,window[j]*256*m,re[j],im[j]);
        for (int i=0;i<m;i++) {
            float e=0.f;
            for (int j=0;j<4;j++) e+=re[j][i]*re[j][i]+im[j][i]*im[j][i];
            if (features) log_power[i]=logf(e/scale2+1e-12f);
            float inv=1.f/sqrtf(e+1e-13f*scale2);
            for (int j=0;j<4;j++) { re[j][i]*=inv; im[j][i]*=inv; }
        }
        for (int g=0;g<out->candidates;g++) {
            for (int i=0;i<4;i++) {
                int a=group[row][g][i], b=group[row][g][(i+3)%4];
                float u=0.f,v=0.f;
                for (int j=0;j<4;j++) {
                    u+=re[j][a]*re[j][b]+im[j][a]*im[j][b];
                    v+=im[j][a]*re[j][b]-re[j][a]*im[j][b];
                }
                float rho=fminf(1.f,u*u+v*v);
                out->score[g]+=rho*(1.f-rho);
                if (features) {
                    float *feat=features+9*g;
                    float e=log_power[a];
                    feat[0]+=e;
                    feat[1]+=e*e;
                    feat[2]+=rho;
                    feat[3]+=rho*(1.f-rho);
                    feat[4]+=u;
                    feat[5]+=fabsf(v);
                    feat[k<3?6:7]+=rho;
                    if (k<3) feat[8]+=e;
                    if (k>=4) feat[8]-=e;
                }
            }
        }
    }
    for (int g=0;g<out->candidates;g++) {
        out->score[g]/=28.f;
        if (features) {
            for (int i=0;i<9;i++) features[9*g+i]/=(i<6?28.f:i==7?16.f:12.f);
        }
        if (out->score[g]>out->score[out->winner]) out->winner=(uint8_t)g;
    }
    memcpy(out->mic,group[row][out->winner],4);
    return 0;
}

int scout_block(const scout_bank *bank, int format, const void *pcm,
                size_t frames, int m, scout_result *out) {
    return analyze(bank,format,pcm,frames,m,out,0,NULL);
}

int scout_features(const scout_bank *bank, int format, const void *pcm,
                   size_t frames, int m, int exp, float features[18]) {
    if (!features || exp<0 || exp>20) return -1;
    scout_result tmp;
    return analyze(bank,format,pcm,frames,m,&tmp,exp,features);
}

int scout_push10(const scout_bank *bank, const int16_t *chunk, int m,
                 int16_t *ring, unsigned *cursor, scout_result *out) {
    if (!bank || !chunk || !ring || !cursor || !out || *cursor>=24 ||
        (m!=7 && m!=8 && m!=16)) return -1;
    memcpy(ring+(*cursor)*160*m, chunk, 160*m*sizeof(*chunk));
    (*cursor)++;
    if (*cursor<24) return 0;
    *cursor=0;
    return scout_block(bank, SCOUT_Q15, ring, 3840, m, out)==0?1:-1;
}

int scout_scale(const float *in, void *dst, int m, int format) {
    if (!in || !dst || (m!=7 && m!=8 && m!=16) ||
        (format!=SCOUT_Q15 && format!=SCOUT_Q7)) return -1;
    float peak=0;
    for (int i=0;i<3840*m;i++) {
        float v=fabsf(in[i]);
        if (!isfinite(v)) return -1;
        if (v>peak) peak=v;
    }
    int exp=0;
    while (peak>0.f && peak<=.5f && exp<20) { peak*=2.f; exp++; }
    int max=format==SCOUT_Q15?32768:128;
    float gain=(float)(1U<<exp)*max;
    for (int i=0;i<3840*m;i++) {
        float v=in[i]*gain;
        int q=v>=max?max-1:v<=-max?-max:(int)lrintf(v);
        if (q>=max) q=max-1;
        if (format==SCOUT_Q15) ((int16_t *)dst)[i]=(int16_t)q;
        else ((int8_t *)dst)[i]=(int8_t)q;
    }
    return exp;
}
