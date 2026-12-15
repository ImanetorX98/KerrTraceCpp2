// White hole (--white-hole). Outside the horizon a white hole is the same
// spacetime as a black hole; a ray that, traced back, reaches the horizon comes
// out of the past horizon instead of ending in the dark. The source is matter
// flowing out of the white hole: the time reverse of Doran's raindrop (E = 1,
// L = 0, falling from rest at infinity). Its energy for a photon (E, L, Q)
// leaving the past horizon has the closed form
//     -k.u = [ (r+^2 + a^2) K / (2P) + P/2 - a (a E sin^2 th - L) ] / Sigma,
//     P = 2 M r+ E - a L,  K = Q + (L - a E)^2,
// and in Schwarzschild, for a static camera at r_obs, g = 2 / (sqrt(f) (1 + b^2/4M^2)).
//   1. Schwarzschild: every shadow pixel's g is that, in BL and in KS;
//   2. Kerr: the closed form is the limit of the full expression at the horizon,
//      and BL and KS agree;
//   3. without --white-hole the shadow stays black;
//   4. with it the shadow shines, bluer and brighter at the centre than at the edge.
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
struct Constants { double E, L, Q; };
Constants constants(const GeodesicState& s, double a) {
    const double E = -s.pt, L = s.pphi, c = std::cos(s.theta), sn = std::sin(s.theta);
    return {E, L, s.ptheta * s.ptheta + c * c * (L * L / (sn * sn) - a * a * E * E)};
}
}

int main() {
    const int W = 64, H = 36;
    IntegratorControls ctl;

    // 1. Schwarzschild.
    {
        FrameParams fp; fp.a = 0; fp.theta = 80; fp.r_obs = 30; fp.fov = 40; fp.disk_out = 0.5;  // no disk
        ColorParams cp; cp.white_hole = true;
        KNdSMetric g(1, 0, 0, 0);
        Camera cam(fp.r_obs, fp.theta, fp.phi, fp.fov, W, H);
        const double f = 1 - 2 / fp.r_obs;
        for (auto chart : {CoordinateChart::BL, CoordinateChart::KS}) {
            KGeoMeta meta;
            const auto geo = trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, chart,
                                             Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &cp, &meta);
            int n = 0; double worst = 0, gmin = 1e9, gmax = 0;
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
                const GeoPixel& p = geo[y * W + x];
                if (p.outcome != 2) continue;
                const Constants k = constants(cam.pixel_ray(x, y, g), 0);
                const double b2 = (k.Q + k.L * k.L) / (k.E * k.E);
                const double want = 2 / (std::sqrt(f) * (1 + b2 / 4));
                worst = std::max(worst, std::abs(p.redshift - want) / want);
                gmin = std::min(gmin, double(p.redshift)); gmax = std::max(gmax, double(p.redshift));
                ++n;
            }
            const std::string name = chart == CoordinateChart::BL ? "BL" : "KS";
            std::cout << "  " << name << ": " << n << " shadow pixels, g from " << gmin << " to " << gmax
                      << ", worst error " << worst << '\n';
            check(n > 100 && worst < 1e-5, name + ": Schwarzschild white hole g = 2 / (sqrt(f) (1 + b^2/4))");
        }
    }

    // 2. Kerr a = 0.9.
    {
        const double M = 1, a = 0.9, rp = 1 + std::sqrt(1 - a * a);
        double worst = 0;
        for (double th : {0.3, 1.0, 1.57}) for (double L : {-4.0, -1.0, 0.0, 1.0, 2.0}) for (double Q : {0.0, 5.0, 20.0}) {
            const double closed = white_hole_emitter_energy(1.0, L, Q, th, M, a);
            const double full = white_hole_emitter_energy_at(1.0, L, Q, th, M, a, rp * (1 + 1e-7));
            if (2 * M * rp - a * L <= 0) continue;   // cannot cross the horizon
            worst = std::max(worst, std::abs(closed - full) / closed);
        }
        std::cout << "  Kerr: closed form vs full expression at r+(1 + 1e-7): worst " << worst << '\n';
        check(worst < 1e-5, "Kerr: the closed form is the full expression's limit at the horizon");

        FrameParams fp; fp.a = a; fp.theta = 80; fp.r_obs = 30; fp.fov = 40; fp.disk_out = 0.5;
        ColorParams cp; cp.white_hole = true;
        KGeoMeta meta;
        const auto bl = trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, CoordinateChart::BL,
                                        Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &cp, &meta);
        const auto ks = trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                        Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &cp, &meta);
        int n = 0, bad = 0; double diff = 0;
        for (size_t i = 0; i < bl.size(); ++i) {
            if (bl[i].outcome != 2 || ks[i].outcome != 2) continue;
            ++n;
            bad += !(std::isfinite(bl[i].redshift) && bl[i].redshift > 0);
            diff = std::max(diff, double(std::abs(bl[i].redshift - ks[i].redshift) / bl[i].redshift));
        }
        std::cout << "  Kerr a=0.9: " << n << " shadow pixels, BL vs KS g differ by at most " << diff << '\n';
        check(n > 100 && bad == 0 && diff < 1e-2, "Kerr: g finite and positive, BL and KS agree");
    }

    // 3 and 4. Colour.
    {
        FrameParams fp; fp.a = 0; fp.theta = 80; fp.r_obs = 30; fp.fov = 40; fp.disk_out = 0.5;
        BackgroundImage sky;
        KGeoMeta meta;
        ColorParams off;
        const auto geo_off = trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                             Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &off, &meta);
        const auto img_off = colorize_buffer(geo_off, W, H, off, sky, 1, 0, meta.r_isco, meta.r_disk_in, meta.r_disk_out);
        ColorParams on; on.white_hole = true;
        const auto geo_on = trace_geodesics(W, H, fp, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                            Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &on, &meta);
        const auto img_on = colorize_buffer(geo_on, W, H, on, sky, 1, 0, meta.r_isco, meta.r_disk_in, meta.r_disk_out);
        on.radiance = true;
        const auto light = colorize_light(geo_on, W, H, on, sky, 1, 0, meta.r_isco, meta.r_disk_in, meta.r_disk_out);
        bool black = true, redshift_zero = true;
        for (int i = 0; i < W * H; ++i) if (geo_off[i].outcome == 2) {
            black = black && img_off[i].r == 0 && img_off[i].g == 0 && img_off[i].b == 0;
            redshift_zero = redshift_zero && geo_off[i].redshift == 0.0f;
        }
        check(black && redshift_zero, "without --white-hole the shadow is black, as before");

        const int c = (H / 2) * W + W / 2;   // the shadow's centre (camera aimed at the hole)
        // Near the edge: the shadow pixel on the centre row farthest from the centre.
        int e = c;
        for (int x = W / 2; x < W && geo_on[(H / 2) * W + x].outcome == 2; ++x) e = (H / 2) * W + x;
        const RGB pc = img_on[c], pe = img_on[e];
        std::cout << "  centre " << int(pc.r) << "," << int(pc.g) << "," << int(pc.b) << "  edge "
                  << int(pe.r) << "," << int(pe.g) << "," << int(pe.b) << '\n';
        const double lum_c = pc.r + pc.g + pc.b, lum_e = pe.r + pe.g + pe.b;
        check(geo_on[c].outcome == 2 && lum_c > 0 && lum_c > lum_e,
              "with --white-hole the shadow shines, brightest at the centre");
        check(double(pc.b) / std::max(1, int(pc.r)) > double(pe.b) / std::max(1, int(pe.r)),
              "the centre is bluer than the edge");
        check(light[c].disk.r + light[c].disk.g + light[c].disk.b > 0, "the radiance path carries its light");
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
