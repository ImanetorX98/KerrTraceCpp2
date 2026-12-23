// Rays through the polar axis in Boyer-Lindquist (L_z = 0 exactly).
//
// For a = 0 the centre column of an odd-width frame has L_z = 0: the ray goes
// over a pole and its theta leaves [0, pi]. The disk was only looked for at
// theta = pi/2, not at -pi/2 or 3 pi/2, so the disk above the shadow was
// missing from that column and showed the sky. Kerr-Schild has no axis there.
//   1. the centre column in BL matches KS: outcome, r, redshift, disk azimuth,
//      ring order, and the second hit behind a translucent disk; from above and
//      from below the plane (both poles), RK4 and DOPRI5;
//   2. ray bundles too, with a footprint like the neighbouring column's;
//   3. rays that stay inside [0, pi] search the same plane as before, exactly.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"

namespace {
int failures = 0;
void check(bool ok, const std::string& description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}
double angle_diff(double a, double b) { return std::abs(std::remainder(a - b, 2 * M_PI)); }
}

int main() {
    constexpr int W = 33, H = 61, C = W / 2;
    for (double inclination : {60.0, 85.0, 110.0}) {
        FrameParams fp; fp.a = 0; fp.theta = inclination; fp.phi = 15;
        fp.r_obs = 40; fp.fov = 40; fp.disk_out = 20;
        ColorParams cp; cp.disk_opacity = 0.5; cp.disk_layers = 2;
        IntegratorControls ctl; ctl.tol = 1e-9;
        KGeoMeta meta;
        auto trace = [&](CoordinateChart chart, Integrator intg, bool bundles) {
            ColorParams used = cp;
            if (bundles) used.disk_layers = 1;
            return trace_geodesics(W, H, fp, bundles, RaySolverMode::STANDARD, chart, intg,
                                   ctl, 0, 0, 1, 0, 0, &used, &meta);
        };
        const auto ks = trace(CoordinateChart::KS, Integrator::DOPRI5, false);
        const std::string where = " at " + std::to_string(int(inclination)) + " deg";
        struct Case { const char* name; Integrator intg; bool bundles; };
        for (const Case& c : {Case{"RK4", Integrator::RK4_DOUBLING, false},
                              Case{"DOPRI5", Integrator::DOPRI5, false},
                              Case{"bundles", Integrator::RK4_DOUBLING, true}}) {
            const auto bl = trace(CoordinateChart::BL, c.intg, c.bundles);
            int wrong = 0, hits = 0, seconds = 0;
            double r_err = 0, g_err = 0, phi_err = 0, footprint = 0;
            for (int y = 0; y < H; ++y) {
                const GeoPixel& p = bl[y * W + C];
                const GeoPixel& q = ks[y * W + C];
                if (p.outcome != q.outcome) { ++wrong; continue; }
                if (q.outcome != 1) continue;
                ++hits;
                wrong += p.ring_order != q.ring_order;
                r_err = std::max(r_err, double(std::abs(p.r - q.r) / q.r));
                g_err = std::max(g_err, double(std::abs(p.redshift - q.redshift)));
                phi_err = std::max(phi_err, angle_diff(p.phi_disk, q.phi_disk));
                if (c.bundles) {
                    const GeoPixel& n = bl[y * W + C - 1];
                    if (n.outcome == 1 && n.ring_order == p.ring_order && p.ring_order == 0)
                        footprint = std::max(footprint, double(std::abs(std::log(p.magnif / n.magnif))));
                } else {
                    wrong += p.second_hit != q.second_hit || p._pad[1] != q._pad[1];
                    if (p.second_hit && q.second_hit) {
                        ++seconds;
                        wrong += p.second_ring_order != q.second_ring_order;
                        r_err = std::max(r_err, double(std::abs(p.second_r - q.second_r) / q.second_r));
                        phi_err = std::max(phi_err, angle_diff(p.second_phi, q.second_phi));
                    }
                }
            }
            std::cout << "  " << c.name << where << ": " << hits << " hits, " << seconds
                      << " second hits, " << wrong << " wrong; |dr|/r " << r_err << ", |dg| " << g_err
                      << ", |dphi| " << phi_err << ", footprint vs neighbour (log) " << footprint << '\n';
            check(hits > 5 && wrong == 0 && r_err < 1e-3 && g_err < 1e-3 && phi_err < 1e-3,
                  std::string(c.name) + where + ": the centre column matches KS");
            if (c.bundles)
                check(footprint < 0.2, std::string(c.name) + where + ": footprint like the next column's");
        }
    }

    bool same = true;
    for (int i = 0; i <= 1000; ++i) for (int j = 0; j <= 10; ++j) {
        const double t0 = M_PI * i / 1000, t1 = std::min(M_PI, t0 + 0.03 * j);
        if (t0 == M_PI) continue;
        const EquatorPlane plane = nearest_equator(t0, t1);
        same = same && plane.theta == M_PI / 2.0 && plane.phi_shift == 0.0 &&
               equator_side(t0) == t0 - M_PI / 2.0;
    }
    check(same, "inside [0, pi] the plane is exactly pi/2 and the azimuth is untouched");

    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
