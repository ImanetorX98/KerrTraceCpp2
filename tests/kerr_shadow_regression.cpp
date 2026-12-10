// Kerr shadow against the analytic critical curve (Bardeen 1973). A photon's
// fate depends only on its constants of motion, xi = L/E and eta = Q/E^2,
// read exactly from the camera's initial state. Coming in from r_obs it is
// captured iff the radial potential
//     R(r) = (r^2 + a^2 - a xi)^2 - Delta (eta + (xi - a)^2)
// stays positive from r_+ to r_obs (no turning point), which is the same as
// its celestial coordinates (alpha, beta) lying inside Bardeen's critical
// curve. For every pixel of a frame without a disk, the tracers' outcome
// (horizon or escape) must match; only rays whose minimum of R is within a
// hair of zero -- on the critical curve itself -- are left out.
// Spin 0.998, inclinations 17, 60 and 90 degrees, camera at 1000 M; BL and KS.
// With --dump <dir> it writes the points for the comparison figure.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"
#include <fstream>

namespace {
int failures = 0;
void check(bool ok, const std::string& description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}

struct Constants { double xi, eta; };
Constants constants(const GeodesicState& s, double a) {
    const double E = -s.pt, L = s.pphi;
    const double c = std::cos(s.theta), sn = std::sin(s.theta);
    const double Q = s.ptheta * s.ptheta + c * c * (-a * a * E * E + L * L / (sn * sn));
    return {L / E, Q / (E * E)};
}

// Minimum of R(r)/r^4 on (r_+, r_obs): > 0 captured, < 0 turned back.
double min_potential(const Constants& k, double a, double r_plus, double r_obs) {
    auto R = [&](double r) {
        const double D = r * r - 2 * r + a * a;
        const double A = r * r + a * a - a * k.xi;
        return (A * A - D * (k.eta + (k.xi - a) * (k.xi - a))) / (r * r * r * r);
    };
    double best = 1e300, rb = r_plus;
    const int N = 4000;
    for (int i = 1; i < N; ++i) {
        const double r = r_plus * std::pow(r_obs / r_plus, double(i) / N);
        const double v = R(r);
        if (v < best) { best = v; rb = r; }
    }
    // Refine around the minimum by golden section.
    double lo = rb / std::pow(r_obs / r_plus, 1.0 / N), hi = rb * std::pow(r_obs / r_plus, 1.0 / N);
    for (int it = 0; it < 100; ++it) {
        const double m1 = lo + 0.382 * (hi - lo), m2 = lo + 0.618 * (hi - lo);
        if (R(m1) < R(m2)) hi = m2; else lo = m1;
    }
    return std::min(best, R(0.5 * (lo + hi)));
}
} // namespace

int main(int argc, char** argv) {
    const std::string dump = (argc > 2 && std::string(argv[1]) == "--dump") ? argv[2] : "";
    const double a = 0.998, r_obs = 1000;
    KNdSMetric g(1, a, 0, 0);
    const double r_plus = g.r_horizon();
    const int N = 160;
    for (double incl : {17.0, 60.0, 90.0}) {
        // Field of view: the shadow is about 10 M across, 0.57 deg at 1000 M.
        Camera cam(r_obs, incl, 0, 0.8, N, N);
        for (int chart = 0; chart < 2; ++chart) {
            int compared = 0, ambiguous = 0, wrong = 0, captured = 0;
            std::ofstream out;
            if (!dump.empty() && chart == 0)
                out.open(dump + "/shadow_" + std::to_string(int(incl)) + ".txt");
            for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) {
                const auto s = cam.pixel_ray(x, y, g);
                const Constants k = constants(s, a);
                const double m = min_potential(k, a, r_plus, r_obs);
                const bool predicted_capture = m > 0;
                if (std::abs(m) < 1e-6) { ++ambiguous; continue; }
                // No disk: its inner edge beyond its outer one.
                const TraceResult t = chart == 0
                    ? trace_single(s, g, 1e9, 0, 1.05 * r_obs)
                    : trace_single_ks(s, g, 1e9, 0, 1.05 * r_obs, Integrator::RK4_DOUBLING,
                                      IntegratorControls{}, nullptr);
                const bool traced_capture = t.out == Outcome::HORIZON;
                ++compared;
                captured += traced_capture;
                wrong += traced_capture != predicted_capture;
                if (out) {
                    const double so = std::sin(incl * M_PI / 180), co = std::cos(incl * M_PI / 180);
                    const double b2 = k.eta + a * a * co * co - k.xi * k.xi * co * co / (so * so);
                    const double alpha = -k.xi / so;
                    const double beta = (s.ptheta > 0 ? 1 : -1) * std::sqrt(std::max(0.0, b2));
                    out << alpha << ' ' << beta << ' ' << int(traced_capture) << ' ' << int(predicted_capture) << '\n';
                }
            }
            std::cout << "  a=0.998 i=" << incl << " " << (chart ? "KS" : "BL") << ": " << compared
                      << " rays, " << captured << " captured, " << ambiguous
                      << " on the critical curve, disagree with Bardeen: " << wrong << '\n';
            check(captured > 1000 && wrong == 0,
                  std::string(chart ? "KS" : "BL") + " shadow at i=" + std::to_string(int(incl)) +
                  " is the analytic one");
        }
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
