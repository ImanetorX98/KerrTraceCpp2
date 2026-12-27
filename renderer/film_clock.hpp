#pragma once
// The time of the scene in an animation (--time-scale): one clock for the disks, the
// stars of universe B and the speed of the camera.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "frame.hpp"
#include "pixel_tracers.hpp"
#include <array>
#include <cmath>
#include <functional>
#include <vector>

/// Space and time beside the camera, for the observer whose velocities --camera-velocity
/// counts: at rest at a black hole, of zero angular momentum at a wormhole.
struct CameraRest {
    double scale[3]{1,1,1};   // proper length per unit of r, theta and phi
    double lapse = 1;         // its own time per unit of the scene's
    double shift = 0;         // change of the lapse, relative, per unit of dphi/dt
    bool exists = true;       // no observer is at rest in the ergosphere

    explicit CameraRest(const FrameParams& fp, double M = 1, double Q = 0, double Lam = 0) {
        const double theta = fp.theta*M_PI/180;
        if (fp.spacetime == Spacetime::DNEG_WORMHOLE) {
            const DnegParams p = wormhole_params(fp);
            double areal = dneg_profile(fp.r_obs,p).r;
            if (p.teo) {
                areal = teo_profile(fp.r_obs,p.rho).r;
                lapse = teo_fields(areal,theta,p).N;
                areal *= lapse;
            } else lapse = dneg_lapse(areal,p);
            scale[1] = areal; scale[2] = areal*std::sin(theta);
        } else {
            double g[4][4];
            KNdSMetric(M,fp.a,Q,Lam,fp.disk_sense).covariant_BL(fp.r_obs,theta,g);
            exists = g[0][0] < 0;
            if (!exists) return;
            scale[0] = std::sqrt(g[1][1]); scale[1] = std::sqrt(g[2][2]);
            scale[2] = std::sqrt(g[3][3]-g[0][3]*g[0][3]/g[0][0]);
            lapse = std::sqrt(-g[0][0]);
            // The rays run in the time-reversed world, where g_tphi has the other sign.
            shift = -g[0][3]/g[0][0];
        }
    }
    /// Velocity, units of c, for the coordinate speeds dr/dt, dtheta/dt, dphi/dt.
    std::array<double,3> velocity(const std::array<double,3>& rate) const {
        const double time = lapse*(1+shift*rate[2]);
        return {scale[0]*rate[0]/time, scale[1]*rate[1]/time, scale[2]*rate[2]/time};
    }
};

/// Angular speed at which space turns beside the camera, and far away in B.
static double wormhole_drag_at(const FrameParams& fp) {
    if (fp.spacetime != Spacetime::DNEG_WORMHOLE || fp.wh_spin == 0) return 0;
    const DnegParams p = wormhole_params(fp);
    if (p.teo) return teo_fields(teo_profile(fp.r_obs,p.rho).r,fp.theta*M_PI/180,p).omega;
    return p.drag->at(fp.r_obs);
}
static double wormhole_drag_far_b(const FrameParams& fp) {
    if (fp.spacetime != Spacetime::DNEG_WORMHOLE || fp.wh_teo || fp.wh_spin == 0) return 0;
    return wormhole_params(fp).drag->far_b;
}

/// Sets the scene to the time t (units of M). The azimuth of a frame is the one asked
/// for; near a turning wormhole space carries the camera along with it, as it does the
/// observers its velocity is counted from. A camera held at a fixed azimuth of A would
/// move faster than light among the stars of B.
struct FilmClock {
    double end = 0;               // the film's length, units of M
    double far_b = 0;
    double first = 0, last = 0;   // dragging before the first and after the last frame
    std::vector<double> carried;  // radians, evenly spaced in time from 0 to end

    FilmClock() = default;
    /// at(x): the scene at the fraction x of the film.
    FilmClock(double length, const std::function<FrameParams(double)>& at) : end(length) {
        const FrameParams start = at(0);
        far_b = wormhole_drag_far_b(start);
        if (start.spacetime != Spacetime::DNEG_WORMHOLE || start.wh_spin == 0) return;
        const int n = 4096;
        carried.assign(size_t(n)+1,0);
        double before = first = wormhole_drag_at(start);
        for (int i=1;i<=n;++i) {
            const double middle = wormhole_drag_at(at((i-.5)/n)), after = wormhole_drag_at(at(double(i)/n));
            carried[size_t(i)] = carried[size_t(i)-1]+(before+4*middle+after)/6*end/n;
            before = after;
        }
        last = before;
    }
    double turned(double t) const {
        if (carried.empty()) return 0;
        if (t <= 0 || end <= 0) return first*t;
        if (t >= end) return carried.back()+last*(t-end);
        const double x = t/end*double(carried.size()-1);
        const size_t i = std::min(size_t(x),carried.size()-2);
        return carried[i]+(x-double(i))*(carried[i+1]-carried[i]);
    }
    void set(FrameParams& fp, double t) const {
        fp.wh_time = t;
        fp.phi += turned(t)*180/M_PI;
        fp.wh_turn_b = -far_b*t;
    }
};
