#pragma once
// --verify: the tracers of this very binary against results known without them.
//
// Every reference is computed here from a closed formula, or a one-dimensional
// integral, written independently of the metric and integrator code it judges.
// The rays go through the functions the pictures use, at the default tolerance.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "render.hpp"
#include "parallel.hpp"
#include "pixel_tracers.hpp"
#include <functional>

#ifndef KERRTRACE_VERSION
#define KERRTRACE_VERSION "unknown"
#endif
#ifndef KERRTRACE_SOURCE_REV
#define KERRTRACE_SOURCE_REV "unknown"
#endif

namespace verify {

enum class Status { PASS, FAIL, SKIPPED };

struct Check {
    std::string id;         ///< stable name: the interface translates it
    std::string scene;      ///< the case, in symbols
    std::string quantity;   ///< what is compared
    std::string unit;
    std::string reference;  ///< where the expected value comes from
    double measured = 0, expected = 0, error = 0, tolerance = 0;
    Status status = Status::PASS;
    std::string note;
};

inline const char* status_name(Status s) {
    return s == Status::PASS ? "pass" : s == Status::FAIL ? "fail" : "skipped";
}

/// Traced spacetimes have their masses and throats multiplied by `scale`, the
/// references do not: anything but 1 must make the checks fail (tests/verify_regression.cpp).
struct Suite {
    double scale = 1;
    std::vector<Check> checks;

    void add(std::string id, std::string scene, std::string quantity, std::string unit,
             std::string reference, double measured, double expected, double tolerance) {
        Check c;
        c.id = std::move(id);
        c.scene = std::move(scene);
        c.quantity = std::move(quantity);
        c.unit = std::move(unit);
        c.reference = std::move(reference);
        c.measured = measured;
        c.expected = expected;
        c.error = std::abs(measured - expected);
        c.tolerance = tolerance;
        c.status = c.error <= tolerance ? Status::PASS : Status::FAIL;   // NaN fails
        checks.push_back(std::move(c));
    }
    bool passed() const {
        for (const auto& c : checks) if (c.status == Status::FAIL) return false;
        return !checks.empty();
    }
};

template<class F>
double bisect(double lo, double hi, F above) {   // above(lo) false, above(hi) true
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        (above(mid) ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

// ── Edge of the shadow ───────────────────────────────────────
inline Outcome fate(const GeodesicState& ray, const KNdSMetric& g, bool ks) {
    const double escape = 1.05 * ray.r;
    // No disk: its inner edge beyond its outer one.
    return ks ? trace_single_ks(ray, g, 1e9, 0, escape, Integrator::RK4_DOUBLING, IntegratorControls{}, nullptr).out
              : trace_single(ray, g, 1e9, 0, escape).out;
}

/// Angle from the centre, between `inside` and `outside`, where rays stop falling in.
inline double shadow_edge(const Camera& cam, const KNdSMetric& g, bool ks, double inside, double outside) {
    return bisect(inside, outside, [&](double alpha) {
        return fate(cam.angle_ray(alpha, 0, g), g, ks) != Outcome::HORIZON;
    });
}

inline void static_shadows(Suite& s) {
    struct Case { const char *scene, *reference; double Q, Lambda, r_obs, b; };
    const double Q = 0.8, L = 1e-3;
    const double r_ph = 0.5 * (3 + std::sqrt(9 - 8 * Q * Q));
    const Case cases[] = {
        {"Schwarzschild", "Synge 1966: b = sqrt(27) M", 0, 0, 1000, std::sqrt(27.0)},
        {"Reissner-Nordstrom, Q = 0.8", "photon sphere r = (3 + sqrt(9 - 8Q^2))/2", Q, 0, 1000,
         r_ph / std::sqrt(1 - 2 / r_ph + Q * Q / (r_ph * r_ph))},
        {"Schwarzschild-de Sitter, Lambda = 0.001", "Kottler: b = sqrt(27/(1 - 9 Lambda)) M", 0, L, 20,
         std::sqrt(27 / (1 - 9 * L))},
    };
    for (const auto& c : cases) for (int ks = 0; ks < 2; ++ks) {
        if (ks && c.Lambda != 0) continue;   // that chart has no Lambda
        const KNdSMetric g(s.scale, 0, c.Q, c.Lambda);
        const Camera cam(c.r_obs, 90, 0, 1, 2, 2);
        // The angle the observer sees, turned into an impact parameter by hand.
        const double r = c.r_obs, f = 1 - 2 / r + c.Q * c.Q / (r * r) - c.Lambda * r * r / 3;
        const double alpha = shadow_edge(cam, g, ks, 0, std::asin(std::min(1.0, 2 * c.b * std::sqrt(f) / r)));
        s.add("shadow_static", std::string(c.scene) + (ks ? " (KS)" : " (BL)"), "radius of the shadow", "M",
              c.reference, std::sin(alpha) * r / std::sqrt(f), c.b, 1e-4);
    }
}

inline void kerr_shadow_edges(Suite& s) {
    const double a = 0.9;
    const KNdSMetric g(s.scale, a, 0, 0);
    const Camera cam(1000, 90, 0, 1, 2, 2);
    for (int side = 0; side < 2; ++side) for (int ks = 0; ks < 2; ++ks) {
        // Circular photon orbits on the equator (Bardeen, Press & Teukolsky 1972).
        const double r_ph = 2 * (1 + std::cos(2.0 / 3 * std::acos(side ? a : -a)));
        const double b = 3 * std::sqrt(r_ph) + (side ? a : -a);
        const double edge = shadow_edge(cam, g, ks, 0.001, side ? 0.02 : -0.02);
        const auto ray = cam.angle_ray(edge, 0, g);
        s.add("shadow_kerr", std::string("a = 0.9, ") + (side ? "retrograde" : "prograde") + " side" + (ks ? " (KS)" : " (BL)"),
              "impact parameter of the edge", "M", "Bardeen, Press & Teukolsky 1972: 3 sqrt(M r_ph) -+ a",
              std::abs(ray.pphi / ray.pt), b, 1e-4);
    }
}

/// Minimum of the radial potential R(r)/r^4 outside the horizon: positive if the ray falls in.
inline double min_radial_potential(double xi, double eta, double a, double r_obs) {
    const double r_plus = 1 + std::sqrt(1 - a * a);
    const auto R = [&](double r) {
        const double A = r * r + a * a - a * xi;
        return (A * A - (r * r - 2 * r + a * a) * (eta + (xi - a) * (xi - a))) / (r * r * r * r);
    };
    const int N = 1000;
    const double ratio = std::pow(r_obs / r_plus, 1.0 / N);
    double best = 1e300, at = r_plus, r = r_plus;
    for (int i = 1; i < N; ++i) {
        r *= ratio;
        if (R(r) < best) { best = R(r); at = r; }
    }
    double lo = at / ratio, hi = at * ratio;
    for (int i = 0; i < 60; ++i) {
        const double m1 = lo + 0.382 * (hi - lo), m2 = lo + 0.618 * (hi - lo);
        if (R(m1) < R(m2)) hi = m2; else lo = m1;
    }
    return std::min(best, R(0.5 * (lo + hi)));
}

inline void kerr_shadow_image(Suite& s) {
    const double a = 0.998, r_obs = 1000;
    const int N = 120;
    const KNdSMetric g(s.scale, a, 0, 0);
    for (int incl : {17, 60, 90}) for (int ks = 0; ks < 2; ++ks) {
        const Camera cam(r_obs, incl, 0, 0.8, N, N);
        std::atomic<int> wrong{0}, rays{0};
        parallel_rows(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                const auto ray = cam.pixel_ray(x, y, g);
                const double c = std::cos(ray.theta), sn = std::sin(ray.theta);
                const double xi = -ray.pphi / ray.pt, pth = ray.ptheta / ray.pt;
                const double m = min_radial_potential(xi, pth * pth + c * c * (xi * xi / (sn * sn) - a * a), a, r_obs);
                if (std::abs(m) < 1e-6) continue;   // on the critical curve itself
                ++rays;
                if ((fate(ray, g, ks) == Outcome::HORIZON) != (m > 0)) ++wrong;
            }
        });
        s.add("shadow_pixels", "a = 0.998, i = " + std::to_string(incl) + " deg, " + std::to_string(rays.load()) + (ks ? " rays (KS)" : " rays (BL)"),
              "pixels on the wrong side", "", "critical curve, Bardeen 1973",
              wrong, 0, 0);
    }
}

// ── Inner edge of the disk ───────────────────────────────────
inline void isco(Suite& s) {
    for (double a : {0.0, 0.9, -0.9, 0.998}) {
        // Marginal stability: r^2 - 6r + 8a sqrt(r) - 3a^2 = 0, a < 0 retrograde.
        const double root = bisect(1 + std::sqrt(1 - a * a), 12, [&](double r) {
            return r * r - 6 * r + 8 * a * std::sqrt(r) - 3 * a * a > 0;
        });
        const KNdSMetric g(s.scale, std::abs(a), 0, 0, a < 0 ? -1 : 1);
        char scene[64];
        std::snprintf(scene, sizeof scene, "a = %g%s", std::abs(a), a == 0 ? "" : a < 0 ? ", retrograde" : ", prograde");
        s.add("isco", scene, "last stable orbit", "M", "Bardeen, Press & Teukolsky 1972: r^2 - 6Mr + 8a sqrt(Mr) - 3a^2 = 0",
              g.r_isco(), root, 1e-8);
    }
    const double Q2 = 0.64;
    const double charged = bisect(3, 7, [&](double r) { return r * (r * (r - 6) + 9 * Q2) - 4 * Q2 * Q2 > 0; });
    s.add("isco", "Q = 0.8", "last stable orbit", "M", "Reissner-Nordstrom: r^3 - 6Mr^2 + 9Q^2 r - 4Q^4/M = 0",
          KNdSMetric(s.scale, 0, 0.8, 0).r_isco(), charged, 1e-3);
}

// ── Bending of light in Schwarzschild ────────────────────────
/// Azimuth swept between u = 0 and 1/r on the way in, with b above critical:
/// u = u_m (1 - s^2) takes the turning point's singularity away.
inline double swept_from_turn(double r, double u_m) {
    const int n = 2000;
    const double S = std::sqrt(std::max(0.0, 1 - 1 / (r * u_m)));
    const auto f = [&](double x) {
        const double u = u_m * (1 - x * x);
        return 2 * std::sqrt(u_m) / std::sqrt(u_m + u - 2 * (u_m * u_m + u_m * u + u * u));
    };
    double sum = f(0) + f(S);
    for (int i = 1; i < n; ++i) sum += (i % 2 ? 4 : 2) * f(S * i / n);
    return sum * S / n / 3;
}
/// The same for a ray that falls in (b below critical), from r0 to r.
inline double swept_falling(double r0, double r, double b) {
    const int n = 400;
    const double u0 = 1 / r0, h = (1 / r - u0) / n;
    const auto f = [&](double u) { return 1 / std::sqrt(1 / (b * b) + u * u * (2 * u - 1)); };
    double sum = f(u0) + f(u0 + n * h);
    for (int i = 1; i < n; ++i) sum += (i % 2 ? 4 : 2) * f(u0 + i * h);
    return sum * h / 3;
}

inline void light_bending(Suite& s) {
    const KNdSMetric g(s.scale, 0, 0, 0);
    const kt::MetricMath metric{g.M, 0, 0, 0};
    const double r0 = 1000, tol = IntegratorControls{}.tol, deg = 180 / M_PI;
    const Camera cam(r0, 90, 0, 1, 2, 2);
    for (double b : {5.3, 6.0, 10.0, 50.0}) for (int ks = 0; ks < 2; ++ks) {
        const double alpha = std::asin(b * std::sqrt(1 - 2 / r0) / r0);
        GeodesicState ray = cam.angle_ray(-alpha, 0, g);
        double swept = 0, r = r0, h = 1;
        int steps = 0;
        if (ks) {
            KSState k{};
            init_ks_state(ray, g, k);
            while (steps++ < 100000) {
                const KSState before = k;
                if (!kt::rk4_adaptive_ks(metric, k, h, tol)) continue;
                swept += std::atan2(before.X * k.Y - before.Y * k.X, before.X * k.X + before.Y * k.Y);
                r = std::hypot(k.X, k.Y);
                if (r > r0 || r < 2.1) break;
            }
        } else {
            while (steps++ < 100000) {
                if (!rk4_adaptive(g, ray, h, tol)) continue;
                r = ray.r;
                if (r > r0 || r < 2.1) break;
            }
            swept = ray.phi;
        }
        const double u_m = bisect(0, 1.0 / 3, [&](double u) { return u * u * (1 - 2 * u) > 1 / (b * b); });
        const double expected = r > r0 ? swept_from_turn(r0, u_m) + swept_from_turn(r, u_m)
                                       : std::numeric_limits<double>::quiet_NaN();
        char scene[32];
        std::snprintf(scene, sizeof scene, "b = %g M (%s)", b, ks ? "KS" : "BL");
        s.add("bending", scene, "angle swept around the hole", "deg", "exact Schwarzschild integral (Darwin 1959)",
              std::abs(swept) * deg, expected * deg, 1e-3);
    }
}

// ── The image of the disk ────────────────────────────────────
inline void disk_image(Suite& s) {
    const int N = 120;
    const double r_obs = 1000;
    for (double a : {0.0, 0.9}) {
        const KNdSMetric g(s.scale, a, 0, 0, 1);
        const double r_in = a == 0 ? 6 : 2.4, incl = 70 * M_PI / 180;
        const Camera cam(r_obs, 70, 0, 2.2, N, N);
        std::vector<double> shift(N, 0), place(N, 0);
        std::atomic<int> hits{0}, placed{0};
        parallel_rows(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                const auto ray = cam.pixel_ray(x, y, g);
                const auto hit = trace_single_ks(ray, g, r_in, 20, 1.05 * r_obs, Integrator::RK4_DOUBLING,
                                                 IntegratorControls{}, nullptr);
                if (hit.out != Outcome::DISK_HIT) continue;
                ++hits;
                const double r = hit.r, c = std::cos(incl), xi = -ray.pphi / ray.pt;
                const double w = 1 / (r * std::sqrt(r));
                const double u_t = (1 + a * w) / std::sqrt(1 - 3 / r + 2 * a * w);
                const double rate = std::sqrt(1 - 2 * r_obs / (r_obs * r_obs + a * a * c * c));
                const double expected = 1 / (rate * u_t * (1 - xi * w / (1 + a * w)));
                shift[y] = std::max(shift[y], std::abs(hit.redshift - expected));
                // Where the ray lands: in Schwarzschild it stays in a plane, and one that
                // falls in only gets closer, so the angle it swept tells the radius.
                const double b2 = ray.ptheta * ray.ptheta / (ray.pt * ray.pt) + xi * xi / std::pow(std::sin(incl), 2);
                if (a != 0 || b2 > 26 || b2 < 1) continue;
                ++placed;
                const double seen = std::acos(clamp(std::sin(incl) * std::cos(hit.phi_disk), -1.0, 1.0));
                const double swept = std::acos(std::cos(swept_falling(r_obs, r, std::sqrt(b2))));
                place[y] = std::max(place[y], std::abs(seen - swept) * 180 / M_PI);
            }
        });
        if (a == 0)
            s.add("disk_position", "Schwarzschild, i = 70 deg, " + std::to_string(placed.load()) + " rays",
                  "largest error in where a ray lands", "deg", "exact Schwarzschild integral (Darwin 1959)",
                  placed ? *std::max_element(place.begin(), place.end()) : NAN, 0, 1e-3);
        s.add("disk_redshift", std::string(a == 0 ? "Schwarzschild" : "a = 0.9") + ", i = 70 deg, " + std::to_string(hits.load()) + " rays",
              "largest error of the frequency shift g", "", "circular orbits, Bardeen, Press & Teukolsky 1972",
              hits ? *std::max_element(shift.begin(), shift.end()) : NAN, 0, 1e-4);
    }
}

// ── What a light ray must keep ───────────────────────────────
inline void conserved(Suite& s) {
    const double a = 0.9, r_obs = 60, tol = IntegratorControls{}.tol;
    const KNdSMetric g(s.scale, a, 0, 0);
    const kt::MetricMath metric{g.M, a, 0, 0};
    const int N = 48;
    const Camera cam(r_obs, 70, 0, 20, N, N);
    for (int ks = 0; ks < 2; ++ks) {
        std::vector<double> carter(N, 0), null(N, 0), spin(N, 0);
        parallel_rows(N, [&](int y) {
            for (int x = 0; x < N; ++x) {
                GeodesicState ray = cam.pixel_ray(x, y, g);
                const double E = -ray.pt, L = ray.pphi;
                const auto Q = [&](double theta, double pth, double l) {
                    const double c = std::cos(theta), sn = std::sin(theta);
                    return pth * pth + c * c * (l * l / (sn * sn) - a * a * E * E);
                };
                const double Q0 = Q(ray.theta, ray.ptheta, L), size = std::abs(Q0) + L * L + a * a * E * E;
                KSState k{};
                if (ks) init_ks_state(ray, g, k);
                double h = 1, r = r_obs;
                for (int i = 0; i < 100000; ++i) {
                    if (ks ? !kt::rk4_adaptive_ks(metric, k, h, tol) : !rk4_adaptive(g, ray, h, tol)) continue;
                    double l = L;
                    if (ks) {
                        double theta, phi;
                        KNdSMetric::KS_to_BL_spatial(k.X, k.Y, k.Z, a, r, theta, phi);
                        const auto p = ks_covector_to_bl(r, theta, phi, a, k.pX, k.pY, k.pZ);
                        ray.theta = theta;
                        ray.ptheta = p[1];
                        l = k.X * k.pY - k.Y * k.pX;
                    } else r = ray.r;
                    if (r > 1.05 * r_obs || r < 1.03 * g.r_horizon()) break;
                    const double H = ks ? g.hamiltonian_KS(0, k.X, k.Y, k.Z, std::array<double, 4>{k.pT, k.pX, k.pY, k.pZ}.data(), true)
                                        : g.hamiltonian(ray.r, ray.theta, ray.pr, ray.ptheta, ray.pt, L);
                    carter[y] = std::max(carter[y], std::abs(Q(ray.theta, ray.ptheta, l) - Q0) / size);
                    null[y] = std::max(null[y], std::abs(H) / (E * E));
                    spin[y] = std::max(spin[y], std::abs(l - L) / std::sqrt(size));
                }
            }
        });
        const std::string scene = "a = 0.9, i = 70 deg, " + std::to_string(N * N) + (ks ? " rays (KS)" : " rays (BL)");
        const auto worst = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
        s.add("carter", scene, "largest relative drift", "", "Carter 1968: constant along the ray", worst(carter), 0, 1e-4);
        s.add("null", scene, "largest g(p,p)/2E^2", "", "zero for light", worst(null), 0, 1e-4);
        // Boyer-Lindquist keeps p_phi by construction: there is nothing to check.
        if (ks) s.add("angular_momentum", scene, "largest relative drift", "", "axial symmetry", worst(spin), 0, 1e-4);
    }
}

// ── Wormhole ─────────────────────────────────────────────────
inline void wormhole_throat(Suite& s) {
    // Without a potential light goes through if its impact parameter is below the throat's radius.
    DnegParams p;
    p.rho = s.scale;
    p.a = 0.5;
    p.M_lens = 0.5;
    const double l = 50, x = 2 * (l - 0.5) / (M_PI * 0.5);
    const double r = 1 + 0.5 * (x * std::atan(x) - 0.5 * std::log(1 + x * x));
    WormholeCamera cam(l, 90, 0, 1, 1, 1);
    const double alpha = bisect(0, 2 / r, [&](double angle) {
        cam.boresight_angle = angle;
        return trace_single_wormhole(cam.pixel_ray(0, 0, p), p, 1e4).out != Outcome::ESCAPED_B;
    });
    s.add("wormhole", "DNEG, rho = 1, a = 0.5, W = 0.5", "radius of the mouth", "rho",
          "James et al. 2015: b = rho", std::sin(alpha) * r, 1, 1e-4);
}

// ── CPU against GPU ──────────────────────────────────────────
inline void gpu_geometry(Suite& s) {
    Check c;
    c.id = "gpu";
    c.scene = "a = 0.9, i = 80 deg";
    c.quantity = "pixels that meet something else";
    c.unit = "%";
    c.reference = "the CPU tracer, in double precision";
    c.tolerance = 0.5;
#if defined(USE_METAL)
    const int W = 320, H = 180;
    FrameParams fp;
    fp.a = 0.9; fp.theta = 80; fp.r_obs = 60; fp.disk_out = 12; fp.fov = 30;
    RenderOptions options;
    options.cp.gpu_geometry = true;
    std::vector<GeoPixel> geo;
    options.geo_out = &geo;
    auto* const log = std::cerr.rdbuf(nullptr);   // no progress bar among the results
    try {
        render_image(W, H, fp, BackgroundImage{}, options);
    } catch (...) {
        std::cerr.rdbuf(log);
        throw;
    }
    std::cerr.rdbuf(log);
    std::cerr.clear();   // writing to no buffer set its error flag
    if (std::string(last_render_backend) != "gpu-metal-geo" || geo.size() != size_t(W * H)) {
        c.status = Status::SKIPPED;
        c.note = "Metal is not available on this machine";
    } else {
        const KNdSMetric g(s.scale, fp.a, 0, 0);
        const Camera cam(fp.r_obs, fp.theta, 0, fp.fov, W, H);
        const double r_in = g.r_isco();
        std::atomic<int> differ{0};
        std::vector<std::vector<double>> radius(H);
        parallel_rows(H, [&](int y) {
            for (int x = 0; x < W; ++x) {
                const auto t = trace_single_ks(cam.pixel_ray(x, y, g), g, r_in, fp.disk_out, 1.05 * fp.r_obs,
                                               Integrator::RK4_DOUBLING, IntegratorControls{}, nullptr);
                const GeoPixel& pix = geo[size_t(y) * W + x];
                if (pix.outcome != uint8_t(t.out)) ++differ;
                else if (t.out == Outcome::DISK_HIT) radius[y].push_back(std::abs(pix.r / t.r - 1));
            }
        });
        std::vector<double> all;
        for (const auto& row : radius) all.insert(all.end(), row.begin(), row.end());
        c.measured = c.error = 100.0 * differ / (W * H);
        c.status = c.error <= c.tolerance ? Status::PASS : Status::FAIL;
        s.checks.push_back(c);
        double median = NAN;
        if (!all.empty()) {
            std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
            median = all[all.size() / 2];
        }
        s.add("gpu_radius", c.scene, "median relative error of the disk radius", "", c.reference, median, 0, 1e-4);
        return;
    }
#else
    c.status = Status::SKIPPED;
    c.note = "this program has no Metal backend";
#endif
    s.checks.push_back(c);
}

inline Suite run(double scale = 1) {
    Suite s;
    s.scale = scale;
    static_shadows(s);
    kerr_shadow_edges(s);
    kerr_shadow_image(s);
    isco(s);
    light_bending(s);
    disk_image(s);
    conserved(s);
    wormhole_throat(s);
    gpu_geometry(s);
    return s;
}

// ── Reports ──────────────────────────────────────────────────
inline void print(const Suite& s, double seconds, std::ostream& out) {
    out << "KerrTrace " << KERRTRACE_VERSION << " (" << KERRTRACE_SOURCE_REV << "): physics checks\n";
    std::string group;
    int count[3]{};
    for (const auto& c : s.checks) {
        ++count[int(c.status)];
        if (c.id + c.reference != group) {
            group = c.id + c.reference;
            out << "\n" << c.id << ": " << c.quantity << "  [" << c.reference << "]\n";
        }
        char line[256];
        if (c.status == Status::SKIPPED)
            std::snprintf(line, sizeof line, "  %-4s %-44s %s", "SKIP", c.scene.c_str(), c.note.c_str());
        else
            std::snprintf(line, sizeof line, "  %-4s %-44s %12.8g  expected %-12.8g  off by %.1e (limit %.0e) %s",
                          c.status == Status::PASS ? "OK" : "FAIL", c.scene.c_str(), c.measured, c.expected,
                          c.error, c.tolerance, c.unit.c_str());
        out << line << "\n";
    }
    char total[128];
    std::snprintf(total, sizeof total, "\n%d passed, %d failed, %d skipped in %.1f s\n", count[0], count[1], count[2], seconds);
    out << total;
}

inline void write_json(const Suite& s, double seconds, std::ostream& out) {
    // The strings are the literals above: no quotes, backslashes or control characters.
    const auto number = [](double x) {
        char text[40];
        std::snprintf(text, sizeof text, "%.12g", x);
        return std::isfinite(x) ? std::string(text) : std::string("null");
    };
    out << "{\n  \"program\": \"KerrTrace\",\n  \"version\": \"" << KERRTRACE_VERSION
        << "\",\n  \"source_rev\": \"" << KERRTRACE_SOURCE_REV
        << "\",\n  \"passed\": " << (s.passed() ? "true" : "false")
        << ",\n  \"seconds\": " << number(seconds) << ",\n  \"checks\": [";
    const char* comma = "";
    for (const auto& c : s.checks) {
        out << comma << "\n    {\"id\": \"" << c.id << "\", \"scene\": \"" << c.scene << "\", \"quantity\": \"" << c.quantity
            << "\", \"unit\": \"" << c.unit << "\", \"reference\": \"" << c.reference << "\", \"status\": \"" << status_name(c.status)
            << "\", \"measured\": " << (c.status == Status::SKIPPED ? "null" : number(c.measured))
            << ", \"expected\": " << number(c.expected)
            << ", \"error\": " << (c.status == Status::SKIPPED ? "null" : number(c.error))
            << ", \"tolerance\": " << number(c.tolerance) << ", \"note\": \"" << c.note << "\"}";
        comma = ",";
    }
    out << "\n  ]\n}\n";
}

/// `kerr_tracer --verify [--verify-json FILE|-]`: 0 if every check passed.
inline int command(int argc, char** argv) {
    std::string json;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify") continue;
        if (arg == "--verify-json" && i + 1 < argc) { json = argv[++i]; continue; }
        throw std::runtime_error("--verify runs a fixed set of checks and takes only --verify-json FILE; got " + arg);
    }
    const double t0 = get_time();
    const Suite s = run();
    const double seconds = get_time() - t0;
    if (json == "-") write_json(s, seconds, std::cout);
    else {
        print(s, seconds, std::cout);
        if (!json.empty()) {
            std::ofstream file(json);
            write_json(s, seconds, file);
            file.close();
            if (!file) throw std::runtime_error("Cannot write " + json);
            std::cout << "Saved: " << json << "\n";
        }
    }
    return s.passed() ? 0 : 1;
}

inline bool requested(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify" || arg == "--verify-json") return true;
    }
    return false;
}

} // namespace verify
