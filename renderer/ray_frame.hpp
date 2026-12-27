#pragma once
#include "camera_boost.hpp"
#include "metric_math.hpp"
#include "ray_types.hpp"
#include <type_traits>

#if defined(KT_USE_KOKKOS)
#define KT_FRAME_INLINE KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
#define KT_FRAME_INLINE __host__ __device__ inline
#else
#define KT_FRAME_INLINE inline
#endif

namespace kt {
struct RayCamera {
    double r_obs, theta_obs, phi_obs, fov_h; // angles in radians
    int width, height;
    // Units of c, along r, theta and phi of the local static observer. Zero: at rest.
    // It is the velocity in the picture: the rays run forwards in time from the
    // camera, a time-reversed world in which the camera and the disk move the other way.
    double velocity[3]{};
    double roll = 0;   // radians: the picture turned anticlockwise

    KT_FRAME_INLINE static bool finite_value(double x) {
#ifdef KT_USE_KOKKOS
        return Kokkos::isfinite(x);
#else
        return std::isfinite(x);
#endif
    }

    KT_FRAME_INLINE GeodesicState pixel_ray(int px, int py, const MetricMath& g,
                            double pixel_offset_x = 0.0,
                            double pixel_offset_y = 0.0) const {
        double alpha, beta;
        pixel_angles(px + pixel_offset_x, py + pixel_offset_y, alpha, beta);
        return angle_ray(alpha, beta, g);
    }

    KT_FRAME_INLINE void pixel_angles(double x, double y, double& alpha, double& beta) const {
        const int span = (width > 1) ? (width - 1) : 1;
        alpha = fov_h * (x - 0.5*(width-1))  / span;
        beta  = fov_h * (0.5*(height-1) - y) / span;
        if (roll != 0) {
            const double c = ::cos(roll), s = ::sin(roll), a = alpha;
            alpha = c*a + s*beta;
            beta  = c*beta - s*a;
        }
    }

    /// Frequency the camera sees over that of the static observer, at a pixel.
    KT_FRAME_INLINE double doppler(double x, double y) const {
        double alpha, beta;
        pixel_angles(x, y, alpha, beta);
        double n[3]{-::cos(alpha)*::cos(beta), -::sin(beta), -::sin(alpha)*::cos(beta)};
        return camera_boost(velocity, n);
    }

    // ── angle → initial state  (used by ray bundles) ─────────
    KT_FRAME_INLINE GeodesicState angle_ray(double alpha, double beta,
                            const MetricMath& g) const {
        const double r0  = r_obs;
        const double th0 = theta_obs;
        double gLL[4][4];
        g.covariant_BL(r0, th0, gLL);

        const double ca = ::cos(alpha), sa = ::sin(alpha);
        const double cb = ::cos(beta),  sb = ::sin(beta);

        const double gtt   = gLL[0][0];
        const double gtphi = gLL[0][3];
        const double grr   = gLL[1][1];
        const double gthth = gLL[2][2];
        const double gphph = gLL[3][3];

        const double sqrt_grr   = ::sqrt(::fabs(grr));
        const double sqrt_gthth = ::sqrt(::fabs(gthth));
        const double denom_phi  = gphph - (gtphi*gtphi)/gtt;

        // Local static-observer tetrad (exact for stationary axisymmetric metrics):
        // u = (1/sqrt(-g_tt), 0,0,0),
        // e_(phi) = A (∂_phi - (g_tphi/g_tt) ∂_t), A = 1/sqrt(g_phiphi - g_tphi^2/g_tt).
        // Fallback to the old approximation if the local frame degenerates.
        const bool tetrad_ok =
            (gtt < -1e-14) &&
            finite_value(denom_phi) && (denom_phi > 1e-14) &&
            finite_value(sqrt_grr)   && (sqrt_grr > 1e-14) &&
            finite_value(sqrt_gthth) && (sqrt_gthth > 1e-14);

        double pUt = 1.0;
        double pUr = -ca*cb / ::fmax(sqrt_grr, 1e-14);
        double pUth= -sb    / ::fmax(sqrt_gthth, 1e-14);
        // Screen convention used by the UI/reference shots:
        // +alpha maps toward -phi (horizontal mirror of the previous convention).
        double pUphi = -sa*cb / ::sqrt(::fmax(::fabs(gphph), 1e-14));

        if (tetrad_ok) {
            const double ut     = 1.0 / ::sqrt(-gtt);
            const double ephi_p = 1.0 / ::sqrt(denom_phi);
            const double ephi_t = -gtphi/gtt * ephi_p;

            double n[3]{-ca * cb, -sb, -sa * cb};
            camera_boost(velocity, n);
            const double n_r = n[0], n_th = n[1], n_ph = n[2];

            pUt   = ut + n_ph * ephi_t;
            pUr   = n_r  / sqrt_grr;
            pUth  = n_th / sqrt_gthth;
            pUphi = n_ph * ephi_p;
        }

        // Covariant momenta p_μ = g_μν p^ν.
        double pt   = gtt* pUt + gtphi*pUphi;
        double pr   = grr* pUr;
        double pth  = gthth*pUth;
        double pphi = gtphi*pUt + gphph*pUphi;

        // ── Enforce null condition: solve  2H = 0  for p_t ───
        // 2H = g^tt p_t² + 2 g^tφ p_t p_φ + C = 0
        // where C = g^rr p_r² + g^θθ p_θ² + g^φφ p_φ²
        double gUU[4][4];
        g.contravariant_BL(r0, th0, gUU);

        const double A_coeff = gUU[0][0];
        const double B_coeff = 2.0 * gUU[0][3] * pphi;
        const double C_coeff = gUU[1][1]*pr*pr
                             + gUU[2][2]*pth*pth
                             + gUU[3][3]*pphi*pphi;

        const double disc = B_coeff*B_coeff - 4.0*A_coeff*C_coeff;
        if (disc >= 0.0 && ::fabs(A_coeff) > 1e-15) {
            const double sq = ::sqrt(disc);
            // Two roots: pick the future-directed one  (p_t < 0 means E>0)
            const double pt1 = (-B_coeff - sq) / (2.0*A_coeff);
            const double pt2 = (-B_coeff + sq) / (2.0*A_coeff);
            pt = (pt1 < 0.0) ? pt1 : pt2;
            if (pt > 0.0) pt = ::fmin(pt1, pt2);  // force negative
        }

        return {r0, th0, phi_obs, pr, pth, pt, pphi};
    }
};

// Single-ray geometry only. No host references, palettes or progress callbacks.
struct KsFrame {
    RayCamera camera;
    MetricMath metric;
    double r_disk_in, r_disk_out, r_escape;
    double offset_x, offset_y;
    IntegratorControls controls;
    Integrator integrator;

    KT_FRAME_INLINE GeodesicState initial_ray(int px, int py) const {
        return camera.pixel_ray(px, py, metric, offset_x, offset_y);
    }
};
static_assert(std::is_trivially_copyable_v<KsFrame> && std::is_standard_layout_v<KsFrame>);

// Hamiltonian at fixed covariant momentum for the Cartesian finite differences.
struct KsHamiltonian {
    MetricMath metric;
    double p[4];
    bool ingoing;

    KT_FRAME_INLINE double operator()(double x, double y, double z) const {
        return metric.hamiltonian_KS(0.0, x, y, z, p, ingoing);
    }

#if defined(__CUDACC__) && !defined(KT_USE_KOKKOS)
    __device__ inline
#else
    KT_FRAME_INLINE
#endif
    void rhs(double x, double y, double z,
                             double& dx, double& dy, double& dz,
                             double& dpx, double& dpy, double& dpz) const {
        double g[4][4];
        metric.contravariant_KS(0.0, x, y, z, ingoing, g);
        rhs_KS(g, x, y, z, p[0], p[1], p[2], p[3], *this, dx, dy, dz, dpx, dpy, dpz);
    }
};
} // namespace kt
#undef KT_FRAME_INLINE
