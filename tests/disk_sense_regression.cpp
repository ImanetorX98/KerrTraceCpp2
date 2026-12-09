// Sense of the disk's rotation, independent of the sign of the spin (audit C2).
// sigma = +1 orbits towards +phi, -1 towards -phi, 0 (legacy) corotates with
// the hole (sigma = sign a). With sigma fixed, sweeping a through 0 takes the
// disk from retrograde to prograde without flipping it. ISCO, Omega, the
// emission profile and the redshift all follow the same branch:
//   1. ISCO: prograde 2.32 M and retrograde 8.72 M at |a| = 0.9, 6 M at a = 0,
//      continuous through a = 0 at fixed sigma;
//   2. Omega = sigma sqrt(M) / (r^3/2 + sigma a sqrt(M)), also on the
//      general (numerical) branch;
//   3. legacy sigma = 0 is bit for bit sigma = sign(a);
//   4. (a, sigma) is the left-right mirror image of (-a, -sigma);
//   5. at fixed sigma the redshift map changes little from a = -0.02 to +0.02,
//      while the legacy disk turns round;
//   6. the relativistic flux profile uses the orbit spin sigma a.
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

void isco_and_omega() {
    const double pro = KNdSMetric(1, 0.9, 0, 0, +1).r_isco();
    const double retro = KNdSMetric(1, 0.9, 0, 0, -1).r_isco();
    const double retro_neg = KNdSMetric(1, -0.9, 0, 0, +1).r_isco();
    std::cout << "  ISCO a=0.9: prograde " << pro << ", retrograde " << retro
              << "; a=-0.9 with sigma=+1: " << retro_neg << '\n';
    check(std::abs(pro - 2.3209) < 1e-3 && std::abs(retro - 8.7174) < 1e-3,
          "ISCO is 2.32 M prograde and 8.72 M retrograde at |a| = 0.9");
    check(std::abs(retro_neg - retro) < 1e-9, "a = -0.9 orbiting +phi is the retrograde orbit");
    double jump = 0, prev = KNdSMetric(1, -0.05, 0, 0, +1).r_isco();
    for (int i = -49; i <= 50; ++i) {
        const double r = KNdSMetric(1, 0.001 * i, 0, 0, +1).r_isco();
        jump = std::max(jump, std::abs(r - prev));
        prev = r;
    }
    check(jump < 0.01, "at fixed sigma the ISCO is continuous through a = 0");
    check(std::abs(KNdSMetric(1, 0, 0, 0, -1).r_isco() - 6) < 1e-9, "ISCO is 6 M at a = 0 for either sense");

    int bad = 0, bad_general = 0;
    for (double a : {-0.9, -0.3, 0.0, 0.3, 0.9}) for (int s : {-1, 1}) for (double r : {3.0, 9.0, 20.0}) {
        const double want = s / (r * std::sqrt(r) + s * a);
        // keplerian_omega returns -Omega (the redshift's convention).
        bad += std::abs(-KNdSMetric(1, a, 0, 0, s).keplerian_omega(r) - want) > 1e-12;
        // Tiny charge: the general branch, by finite differences.
        bad_general += std::abs(-KNdSMetric(1, a, 1e-4, 0, s).keplerian_omega(r) - want) > 1e-5 * std::abs(want);
    }
    check(bad == 0, "Omega = sigma sqrt(M) / (r^3/2 + sigma a sqrt(M))");
    check(bad_general == 0, "the general KNdS branch picks the same orbit");
    int legacy = 0;
    for (double a : {-0.9, -0.3, 0.3, 0.9}) {
        const int s = a < 0 ? -1 : 1;
        legacy += KNdSMetric(1, a, 0, 0, 0).r_isco() != KNdSMetric(1, a, 0, 0, s).r_isco();
        legacy += KNdSMetric(1, a, 0, 0, 0).keplerian_omega(7.0) != KNdSMetric(1, a, 0, 0, s).keplerian_omega(7.0);
    }
    check(legacy == 0, "legacy sense 0 is sigma = sign(a)");
}

std::vector<GeoPixel> frame(double a, int sense, int W, int H) {
    FrameParams fp; fp.a = a; fp.disk_sense = sense; fp.theta = 80; fp.phi = 0;
    fp.r_obs = 40; fp.fov = 40; fp.disk_out = 14;
    IntegratorControls ctl;
    ColorParams cp;
    return trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                           Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &cp, nullptr);
}

void mirror_symmetry() {
    const int W = 96, H = 54;
    const auto p = frame(0.7, -1, W, H), q = frame(-0.7, +1, W, H);
    int n = 0, outcome = 0, far = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const GeoPixel& u = p[y * W + x];
        const GeoPixel& v = q[y * W + (W - 1 - x)];
        outcome += u.outcome != v.outcome;
        if (u.outcome != 1 || v.outcome != 1) continue;
        ++n;
        far += std::abs(u.r - v.r) > 1e-3 * u.r || std::abs(u.redshift - v.redshift) > 1e-3;
    }
    std::cout << "  mirror (0.7, -1) vs (-0.7, +1): " << n << " disk pixels, outcome differs on "
              << outcome << ", r or g differs on " << far << '\n';
    check(n > 500 && outcome <= 2 && far <= n / 200, "(a, sigma) is the mirror image of (-a, -sigma)");
}

void continuity_through_zero() {
    const int W = 96, H = 54;
    auto change = [&](int sense) {
        const auto lo = frame(-0.02, sense, W, H), hi = frame(0.02, sense, W, H);
        double sum = 0; int n = 0;
        for (int i = 0; i < W * H; ++i)
            if (lo[i].outcome == 1 && hi[i].outcome == 1) { sum += std::abs(lo[i].redshift - hi[i].redshift); ++n; }
        return sum / std::max(n, 1);
    };
    const double fixed = change(+1), legacy = change(0);
    std::cout << "  mean |g(a=+0.02) - g(a=-0.02)|: sigma=+1 " << fixed << ", legacy " << legacy << '\n';
    check(fixed < 0.01, "at fixed sigma the redshift barely changes through a = 0");
    check(legacy > 10 * fixed, "the legacy disk turns round at a = 0 (what C2 removes)");
}

void flux_profile() {
    ColorParams cp; cp.radial_profile = DiskRadialProfile::PHYSICAL_NT;
    // Retrograde orbit spin: the NT B and C terms change sign with sigma a.
    const double pro = physical_nt_flux_proxy_raw(12, 8.7174, 0.9, cp);
    const double retro = physical_nt_flux_proxy_raw(12, 8.7174, -0.9, cp);
    check(pro != retro, "the NT flux profile depends on the sign of the orbit spin");
    // And the colour phase hands it sigma a.
    check(std::abs(disk_orbit_spin(-0.9, +1) + 0.9) < 1e-15 && std::abs(disk_orbit_spin(-0.9, 0) - 0.9) < 1e-15,
          "orbit spin is sigma a, and |a| in legacy mode");
}
} // namespace

int main() {
    isco_and_omega();
    mirror_symmetry();
    continuity_through_zero();
    flux_profile();
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
