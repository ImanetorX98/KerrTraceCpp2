// A camera moving near a black hole (--camera-velocity): the Doppler factor against
// the four-vectors, and the same picture from every CPU tracer.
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

constexpr int W = 64, H = 36;

void four_vectors() {
    double energy = 0, null = 0, disk = 0;
    for (double a : {0.0, 0.9, -0.6}) for (int sense : {-1, 1}) {
        const KNdSMetric g(1, a, 0, 0, sense);
        const kt::MetricMath m{1, a, 0, 0};
        const double r = 11;
        double lo[4][4], up[4][4];
        m.covariant_BL(r, M_PI/2, lo);
        m.contravariant_BL(r, M_PI/2, up);
        const double e_phi = std::sqrt(lo[3][3]-lo[0][3]*lo[0][3]/lo[0][0]), lapse = std::sqrt(-lo[0][0]);
        // The disk's speed for the observer at rest, in the world the rays run in.
        const double Omega = -g.keplerian_omega(r);
        const double v = e_phi*Omega/(lapse*(1+lo[0][3]/lo[0][0]*Omega));
        for (int rider : {0, 1}) {
            Camera cam(r, 90, 0, 80, W, H);
            const double beta[3]{rider ? 0 : -.4, rider ? 0 : .3, rider ? -v : .5};
            std::copy_n(beta, 3, cam.velocity);
            const double gamma = 1/std::sqrt(1-beta[0]*beta[0]-beta[1]*beta[1]-beta[2]*beta[2]);
            for (int y = 0; y < H; y += 5) for (int x = 0; x < W; x += 7) {
                const auto s = cam.pixel_ray(x, y, g);
                const double p[4]{s.pt, s.pr, s.ptheta, s.pphi};
                double h = 0;
                for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) h += up[i][j]*p[i]*p[j];
                null = std::max(null, std::abs(h));
                // The rays run forwards in time, so the camera there moves at -beta.
                const double at_rest = -s.pt/lapse;
                const double e3 = (s.pphi-lo[0][3]/lo[0][0]*s.pt)/e_phi;
                const double seen = gamma*(at_rest + beta[0]*s.pr/std::sqrt(lo[1][1])
                                           + beta[1]*s.ptheta/std::sqrt(lo[2][2]) + beta[2]*e3);
                const double doppler = cam.ray_camera().doppler(x, y);
                energy = std::max(energy, std::abs(seen/at_rest/doppler-1));
                if (rider) disk = std::max(disk, std::abs(
                    doppler*g.disk_frequency_shift(r, s.pt, s.pphi, at_rest)-1));
            }
        }
    }
    std::cout << "  energy " << energy << ", null " << null << ", disk " << disk << '\n';
    check(energy < 1e-12, "the Doppler factor is the photon's energy for the camera's four-velocity");
    check(null < 1e-12, "the moving camera's rays are null");
    check(disk < 1e-12, "a camera riding the disk sees the light beside it unshifted, either sense and spin");
}

std::vector<GeoPixel> trace(const FrameParams& fp, bool bundles, RaySolverMode mode, CoordinateChart chart) {
    return trace_geodesics(W, H, fp, bundles, mode, chart, Integrator::RK4_DOUBLING, {200000, 1, 1e-8}, 0, 0, 1, 0, 0);
}

void tracers_agree() {
    FrameParams fp;
    fp.a = .8; fp.theta = 75; fp.r_obs = 20; fp.fov = 70; fp.disk_out = 12;
    const auto rest = trace(fp, false, RaySolverMode::STANDARD, CoordinateChart::BL);
    check(std::all_of(rest.begin(), rest.end(), [](const GeoPixel& p) { return !p._pad2[0] && !p._pad2[1]; }),
          "a camera at rest leaves no Doppler factor in the buffer");
    fp.camera_beta[0] = -.4; fp.camera_beta[1] = .1; fp.camera_beta[2] = .3;
    const auto ref = trace(fp, false, RaySolverMode::STANDARD, CoordinateChart::BL);
    const auto count = [](const std::vector<GeoPixel>& g) {
        return std::count_if(g.begin(), g.end(), [](const GeoPixel& p) { return p.outcome == 1; });
    };
    std::cout << "  disk pixels: at rest " << count(rest) << ", heading for the hole " << count(ref) << '\n';
    check(count(ref) > 50 && count(ref) < .7*count(rest), "heading for the hole makes it look smaller");
    struct { const char* name; bool bundles; RaySolverMode mode; CoordinateChart chart; } const cases[]{
        {"Kerr-Schild", false, RaySolverMode::STANDARD, CoordinateChart::KS},
        {"separable", false, RaySolverMode::SEMI_ANALYTIC, CoordinateChart::BL},
        {"elliptic", false, RaySolverMode::ELLIPTIC_CLOSED, CoordinateChart::BL},
        {"bundles", true, RaySolverMode::STANDARD, CoordinateChart::BL}};
    for (const auto& c : cases) {
        const auto geo = trace(fp, c.bundles, c.mode, c.chart);
        int differ = 0; double shift = 0;
        for (size_t i = 0; i < geo.size(); ++i) {
            if (geo[i].outcome != ref[i].outcome) { ++differ; continue; }
            if (geo[i].outcome == 1 && std::abs(geo[i].r-ref[i].r) < .05)
                shift = std::max(shift, double(std::abs(geo[i].redshift/ref[i].redshift-1)));
        }
        std::cout << "  " << c.name << ": " << differ << " outcomes differ, redshift within " << shift << '\n';
        check(differ <= W*H/200 && shift < .02, std::string(c.name) + " sees what Boyer-Lindquist does");
    }
}

void doppler_code() {
    double worst = 0;
    for (double d = .0709; d < 14.1; d *= 1.003) {
        GeoPixel p{};
        set_camera_doppler(p, d);
        worst = std::max(worst, std::abs(camera_doppler(p)/d-1));
    }
    check(worst < 6e-5 && camera_doppler(GeoPixel{}) == 1, "the Doppler factor survives its 16 bits");
}

void sky() {
    // A uniform grey sky and no tracing: only the shift shows.
    BackgroundImage bg;
    bg.w = 4; bg.h = 2; bg.px.assign(24, 100);
    std::vector<GeoPixel> geo(3);
    for (auto& p : geo) p.theta_esc = 1;
    set_camera_doppler(geo[1], 1.3); set_camera_doppler(geo[2], 1/1.3);
    ColorParams cp;
    for (bool radiance : {false, true}) {
        std::vector<RGB> c;
        if (radiance) for (const auto& l : colorize_light(geo, 3, 1, cp, bg, 1, 0, 6, 6, 12)) c.push_back(display_light(l, cp));
        else c = colorize_buffer(geo, 3, 1, cp, bg, 1, 0, 6, 6, 12, false);
        check(c[0].r == 100 && c[0].b == 100 && c[1].r > 100 && c[1].b > c[1].r && c[2].r < 100 && c[2].b < c[2].r,
              std::string("the sky ahead is brighter and bluer, behind dimmer and redder") + (radiance ? " (radiance)" : ""));
    }
}
}

int main() {
    four_vectors();
    doppler_code();
    sky();
    tracers_agree();
    return failures != 0;
}
