#pragma once
#include "ray_inline.hpp"
#include <cmath>

namespace kt {
/// A camera moving at v (units of c, in an orthonormal frame at rest). n is the
/// direction a pixel looks in: the camera's on entry, the frame's at rest on exit
/// (aberration). Returns the frequency the camera sees over the one at rest.
KT_RAY_INLINE double camera_boost(const double* v, double* n) {
    const double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    if (!(v2 > 0)) return 1;
    const double gamma = 1/::sqrt(1-v2);
    const double along = v[0]*n[0] + v[1]*n[1] + v[2]*n[2];
    const double doppler = 1/(gamma*(1-along));
    const double k = gamma*gamma/(gamma+1)*along - gamma;
    for (int i=0;i<3;++i) n[i] = (n[i] + k*v[i])*doppler;
    return doppler;
}
}
