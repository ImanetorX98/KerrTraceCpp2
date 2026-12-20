#pragma once
#include "ray_inline.hpp"
#include <cmath>
#include <cstddef>

namespace kt {
struct SkyGrid {
    int w, h;
    bool mirror;
    struct Taps { int u0, u1, v0, v1; double fu, fv; };
    static KT_RAY_INLINE int edge(int i, int n) {
        return i < 0 ? 0 : (i >= n ? n-1 : i);
    }

    // Crossing a pole reflects latitude and shifts longitude by half a turn.
    static KT_RAY_INLINE void wrap(double& theta, double& phi) {
        constexpr double pi = 3.14159265358979323846;
        theta = ::fmod(theta, 2*pi);
        if (theta < 0) theta += 2*pi;
        if (theta > pi) { theta = 2*pi-theta; phi += pi; }
    }

    KT_RAY_INLINE Taps taps(double theta, double phi) const {
        constexpr double pi = 3.14159265358979323846;
        wrap(theta,phi);
        double pw = ::fmod(phi, 2*pi);
        if (pw < 0) pw += 2*pi;
        double u = pw / (2*pi);
        if (mirror) u = u < .5 ? 2*u : 2-2*u;
        // Texel centres, not endpoints: repeat in u, clamp in v.
        const double x = u*w-.5, y = theta/pi*h-.5;
        const double ix = ::floor(x), iy = ::floor(y);
        int a = int(ix), b = a+1;
        if (mirror) { a = edge(a,w); b = edge(b,w); }
        else { a %= w; if (a < 0) a += w; b = (a+1)%w; }
        return {a,b,int(iy),int(iy)+1,x-ix,y-iy};
    }

    template<class T>
    KT_RAY_INLINE void sample(const T* data, double theta, double phi, double out[3]) const {
        const auto t = taps(theta,phi);
        auto at = [&](int u, int v) { return data+3*(std::size_t(edge(v,h))*w+u); };
        auto mix = [](double a, double b, double f) { return a+f*(b-a); };
        for (int k=0; k<3; ++k)
            out[k] = mix(mix(at(t.u0,t.v0)[k],at(t.u1,t.v0)[k],t.fu),
                         mix(at(t.u0,t.v1)[k],at(t.u1,t.v1)[k],t.fu),t.fv);
    }
};
} // namespace kt
