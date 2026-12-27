#pragma once
// How far the picture moves while the shutter is open (--motion-blur auto).
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "camera_boost.hpp"
#include "frame.hpp"
#include "pixel_tracers.hpp"
#include <algorithm>
#include <array>
#include <cmath>

/// Areal radius at the camera: the distance over which its own displacement shifts
/// the hole, the throat and what is near them.
static double camera_areal_radius(const FrameParams& fp) {
    if (fp.spacetime != Spacetime::DNEG_WORMHOLE) return std::fabs(fp.r_obs);
    return fp.wh_teo ? teo_profile(fp.r_obs, fp.wh_rho).r : dneg_profile(fp.r_obs, wormhole_params(fp)).r;
}

/// Angle by which what moves by itself crosses the picture between two instants: the
/// disks at their inner speed, and the sky beyond the throat, which with spin turns on
/// the throat's image.
static double scene_turn(const FrameParams& from, const FrameParams& to, double near) {
    if (from.spacetime != Spacetime::DNEG_WORMHOLE) return 0;
    const DnegParams p = wormhole_params(from);
    double turn = 0;
    for (const auto& d : from.wh_disks)
        if (d.enabled) turn = std::max(turn, std::fabs(d.speed*(to.wh_time-from.wh_time))/std::max(near, d.inner));
    const double image = p.teo ? p.rho : p.rho*dneg_lapse(near, p)/dneg_lapse(p.rho, p);
    return std::max(turn, std::fabs(to.wh_turn_b-from.wh_turn_b)*std::min(1.0, image/near));
}

// The direction a pixel looks in, on axes that stay put: those of the sky far away.
// Same convention as RayCamera and WormholeCamera, aberration included.
static std::array<double,3> camera_look(const FrameParams& fp, double x, double y, int W, int H,
                                        const double* shift = nullptr, bool among_b = false) {
    const double rad = M_PI/180, scale = fp.fov*rad/std::max(1, W-1);
    const double look = fp.spacetime == Spacetime::DNEG_WORMHOLE ? fp.wh_look_deg*rad : 0;
    // Past the throat a camera that was not carried through faces the other way.
    const double side = fp.spacetime == Spacetime::DNEG_WORMHOLE && fp.r_obs < 0 && !fp.wh_carried ? 1 : -1;
    const double alpha = scale*(x - 0.5*(W-1)) + look, beta = scale*(0.5*(H-1) - y);
    double n[3]{side*std::cos(alpha)*std::cos(beta), -std::sin(beta), -std::sin(alpha)*std::cos(beta)};
    kt::camera_boost(fp.camera_beta, n);
    if (shift) for (int i = 0; i < 3; ++i) n[i] += shift[i];
    const double size = std::hypot(n[0], n[1], n[2]);
    const double st = std::sin(fp.theta*rad), ct = std::cos(fp.theta*rad);
    const double phi = fp.phi*rad + (among_b ? fp.wh_turn_b : 0);
    const double sp = std::sin(phi), cp = std::cos(phi);
    return {(n[0]*st*cp + n[1]*ct*cp - n[2]*sp)/size,
            (n[0]*st*sp + n[1]*ct*sp + n[2]*cp)/size,
            (n[0]*ct - n[1]*st)/size};
}

/// The longest way, in pixels, that anything in the picture goes between the scenes
/// at(open) and at(close). Two kinds of thing are followed, from a grid of
/// pixels: the sky, which only turns with the camera, and what is as near as the hole,
/// which the camera's own displacement shifts too, and which may turn by itself. The bending of light is not
/// followed: a turn moves a lensed picture rigidly, the rest is an estimate.
template<class At>
static double camera_sweep(At at, double open, double close, int W, int H) {
    constexpr int grid = 5, pieces = 4;
    const double rad = M_PI/180;
    const auto apart = [](const std::array<double,3>& a, const std::array<double,3>& b) {
        return std::hypot(a[0]-b[0], a[1]-b[1], a[2]-b[2]);
    };
    double way[grid][grid][2]{};
    FrameParams from = at(open);
    for (int k = 1; k <= pieces; ++k) {
        const FrameParams to = at(open + (close-open)*k/pieces);
        // The displacement over the distance, along the local r, theta and phi.
        const double near = std::max(1e-6, 0.5*(camera_areal_radius(from) + camera_areal_radius(to)));
        // The camera's own stars: with spin those of B turn against A's.
        const bool among_b = from.spacetime == Spacetime::DNEG_WORMHOLE && from.r_obs < 0;
        const double own = scene_turn(from, to, near);
        const double shift[3]{(to.r_obs-from.r_obs)/near, (to.theta-from.theta)*rad,
                              (to.phi-from.phi)*rad*std::sin(to.theta*rad)};
        for (int i = 0; i < grid; ++i) for (int j = 0; j < grid; ++j) {
            const double x = (W-1)*double(i)/(grid-1), y = (H-1)*double(j)/(grid-1);
            const auto before = camera_look(from, x, y, W, H, nullptr, among_b);
            const double pixel = std::max(1e-12, apart(before, camera_look(from, x+1, y, W, H, nullptr, among_b)));
            way[i][j][0] += apart(before, camera_look(to, x, y, W, H, nullptr, among_b))/pixel;
            way[i][j][1] += (apart(before, camera_look(to, x, y, W, H, shift, among_b)) + own)/pixel;
        }
        from = to;
    }
    double longest = 0;
    for (const auto& row : way) for (const auto& w : row) longest = std::max({longest, w[0], w[1]});
    return longest;
}
