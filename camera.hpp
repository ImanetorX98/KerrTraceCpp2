#pragma once
// ============================================================
//  Camera and initial conditions (backwards ray-tracing)
//
//  Observer at (r_obs, θ_obs, φ=0) in BL coordinates,
//  looking toward the black hole (−r direction).
//
//  For each pixel (px, py):
//    1. Compute angular offsets (α, β) from FOV.
//    2. Build initial contravariant 4-momentum in the
//       approximately-flat frame at large r.
//    3. Convert to covariant p_μ via g_μν.
//    4. Enforce the null condition H=0 exactly by solving
//       a quadratic for p_t (keeping the future-directed root).
// ============================================================
#include "knds_metric.hpp"
#include "geodesic.hpp"
#include "renderer/ray_frame.hpp"
#include <cmath>

class Camera {
public:
    double r_obs;        ///< BL radial position  (should be ≫ M)
    double theta_obs;    ///< BL polar angle  (radians)
    double phi_obs;      ///< BL azimuthal angle (radians) — sets initial phi of each ray
    double fov_h;        ///< horizontal field-of-view  (radians)
    int    width, height;
    double velocity[3]{};   ///< see kt::RayCamera::velocity
    double roll = 0;        ///< see kt::RayCamera::roll

    /// @param r_         observer radius (e.g. 500 M)
    /// @param theta_deg  inclination in degrees (90° = equatorial)
    /// @param phi_deg    azimuth in degrees (0° default)
    /// @param fov_deg    horizontal FOV in degrees
    Camera(double r_, double theta_deg, double phi_deg, double fov_deg, int w, int h)
        : r_obs(r_), theta_obs(theta_deg * M_PI / 180.0),
          phi_obs(phi_deg * M_PI / 180.0),
          fov_h(fov_deg * M_PI / 180.0), width(w), height(h) {}

    // ── pixel → initial geodesic state ───────────────────────
    kt::RayCamera ray_camera() const {
        return {r_obs, theta_obs, phi_obs, fov_h, width, height, {velocity[0], velocity[1], velocity[2]}, roll};
    }

    GeodesicState pixel_ray(int px, int py, const KNdSMetric& g,
                            double pixel_offset_x = 0.0,
                            double pixel_offset_y = 0.0) const {
        return ray_camera().pixel_ray(px, py, {g.M, g.a, g.Q, g.Lambda}, pixel_offset_x, pixel_offset_y);
    }

    GeodesicState angle_ray(double alpha, double beta,
                            const KNdSMetric& g) const {
        return ray_camera().angle_ray(alpha, beta, {g.M, g.a, g.Q, g.Lambda});
    }
};
