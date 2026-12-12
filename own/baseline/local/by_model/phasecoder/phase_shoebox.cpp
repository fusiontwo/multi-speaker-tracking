// Scalar-wall omnidirectional shoebox specialization of the image-source and
// fractional-delay algorithms in pyroomacoustics (MIT, see phase_shoebox.LICENSE).
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Accumulate in pyroomacoustics image order. The two packed tables make the
// per-image fractional-delay interpolation contiguous over the 81 output taps.
extern "C" int shoebox(const float *dims, const float *source, const double *mic,
                       const float *absorption, int order, int fs, double speed,
                       int taps, int granularity, float *out, int capacity) {
    if (order < 0 || taps < 1 || taps % 2 == 0 || granularity <= 0) return -1;
    const float pi = 3.14159265358979323846f;
    const int half = taps / 2;
    std::vector<float> sinc((taps + 2) * granularity);
    float phase = -float(half) - 1;
    for (float &value : sinc) {
        value = phase == 0 ? 1.0f : std::sin(pi * phase) / (pi * phase);
        phase += 1.0f / granularity;
    }
    std::vector<float> hann(taps), lo((granularity+1)*taps), diff(lo.size());
    for (int k = 0; k < taps; ++k) {
        hann[k] = .5f - .5f * std::cos(pi * float(2*k) / float(taps-1));
        for (int g = 0; g <= granularity; ++g) {
            int ix = k*granularity + g;
            lo[g*taps+k] = sinc[ix];
            diff[g*taps+k] = sinc[ix+1] - sinc[ix];
        }
    }

    std::vector<std::array<float,6>> powers(order+1);
    powers[0].fill(1);
    for (int n=1; n<=order; ++n)
        for (int w=0; w<6; ++w)
            powers[n][w] = powers[n-1][w] * std::sqrt(1.f-absorption[w]);
    struct Axis { double squared_distance; int left, right; };
    std::array<std::vector<Axis>,3> axes;
    for (int d=0; d<3; ++d) {
        for (int i=-order; i<=order; ++i) {
            int n = std::abs(i);
            float base = n % 2 ? dims[d]-source[d] : source[d];
            double offset = double(i*dims[d] + base) - mic[d];
            axes[d].push_back({offset*offset, (n+(i<0))/2, (n+(i>0))/2});
        }
    }
    double last = 0;
    for (int z=-order; z<=order; ++z) {
        const int by = order-std::abs(z);
        for (int y=-by; y<=by; ++y) {
            int bx = by-std::abs(y);
            for (int x=-bx; x<=bx; ++x) {
                const Axis &a = axes[0][x+order], &b = axes[1][y+order], &c = axes[2][z+order];
                float attenuation = powers[a.left][0] * powers[a.right][1];
                attenuation *= powers[b.left][2];
                attenuation *= powers[b.right][3];
                attenuation *= powers[c.left][4];
                attenuation *= powers[c.right][5];
                double distance = std::sqrt(a.squared_distance + b.squared_distance + c.squared_distance);
                double t = distance / speed + double(half) / fs;
                last = std::max(last, t);
                float amplitude = float(attenuation/distance);
                float sample = fs * float(t);
                int index = int(std::floor(sample));
                float fraction = sample - float(index);
                float pos = float((1.0-double(fraction))*granularity);
                int g = int(pos);
                float weight = pos-g;
                int start = index-half;
                if (start<0 || start+taps>capacity) return -1;
                const float *l = lo.data()+g*taps, *delta = diff.data()+g*taps;
                for (int k=0; k<taps; ++k)
                    out[start+k] += (amplitude*hann[k]) * (l[k] + weight*delta[k]);
            }
        }
    }
    return int(std::ceil(last*fs + half + 1)) + 1;
}
