// Ring order of a disk hit (audit C4): the n-th image comes from the (n+1)-th
// crossing of the equatorial plane (Gralla, Lupsasca & Marrone 2020).
//   1. EquatorCrossings counts each crossing once, also exactly on the plane;
//   2. in Schwarzschild the tracers agree ray by ray with an independent
//      prediction: orbits are planar, so the Binet equation u'' = -u + 3u^2
//      (u = 1/r, M = 1) in the swept angle psi gives r at the angles where the
//      orbit plane meets the equator, without the Hamiltonian tracer;
//   3. on a tilted Kerr frame BL, KS, semi-analytic and bundles agree.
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

void counter_cases() {
    auto run = [](std::initializer_list<double> qs) {
        auto it = qs.begin();
        EquatorCrossings c(*it);
        for (++it; it != qs.end(); ++it) c.advance(*it);
        return c.count;
    };
    check(run({1, 0.5, -0.5}) == 1, "one sign change is one crossing");
    check(run({1, 0, -1}) == 1, "a step ending on the plane and the next leaving it count once");
    check(run({1, 0, 1}) == 0, "touching the plane and returning is not a crossing");
    check(run({0, -1, 1, -1}) == 2, "a ray starting on the plane takes the side it moves to");
    check(run({1, -1, 1, -1, 1}) == 4, "every crossing counts");
}

struct Prediction { Outcome out; int order; double r; double margin; };

// Schwarzschild prediction for one ray, independent of the tracers.
Prediction binet(const GeodesicState& s, double r_in, double r_out, double r_esc, double r_cut) {
    const double st = std::sin(s.theta), ct = std::cos(s.theta);
    const double E = -s.pt;
    const double L = std::sqrt(s.ptheta * s.ptheta + s.pphi * s.pphi / (st * st));
    const double b = L / E;
    // Orbit plane: observer direction n0 and the unit tangent t of the motion.
    const double cp = std::cos(s.phi), sp = std::sin(s.phi);
    const double n0[3] = {st * cp, st * sp, ct};
    const double eth[3] = {ct * cp, ct * sp, -st}, eph[3] = {-sp, cp, 0};
    const double dth = s.ptheta / (s.r * s.r), dph = s.pphi / (s.r * s.r * st * st);
    double t[3];
    for (int k = 0; k < 3; ++k) t[k] = eth[k] * dth + eph[k] * st * dph;
    const double tn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    for (double& v : t) v /= tn;
    // n(psi) = n0 cos psi + t sin psi crosses the equator where its z vanishes.
    double psi0 = std::atan2(-n0[2], t[2]);
    while (psi0 <= 0) psi0 += M_PI;

    double u = 1 / s.r, w = std::sqrt(std::max(0.0, 1 / (b * b) - u * u * (1 - 2 * u)));
    if (s.pr > 0) w = -w;   // moving outward
    auto rhs = [](double uu, double ww, double& du, double& dw) { du = ww; dw = -uu + 3 * uu * uu; };
    double psi = 0;
    const double h = 2e-4;
    for (int k = 0; k < 8; ++k) {
        const double target = psi0 + k * M_PI;
        while (psi < target) {
            const double step = std::min(h, target - psi);
            double k1u, k1w, k2u, k2w, k3u, k3w, k4u, k4w;
            rhs(u, w, k1u, k1w);
            rhs(u + .5 * step * k1u, w + .5 * step * k1w, k2u, k2w);
            rhs(u + .5 * step * k2u, w + .5 * step * k2w, k3u, k3w);
            rhs(u + step * k3u, w + step * k3w, k4u, k4w);
            u += step / 6 * (k1u + 2 * k2u + 2 * k3u + k4u);
            w += step / 6 * (k1w + 2 * k2w + 2 * k3w + k4w);
            psi += step;
            if (u >= 1 / r_cut) return {Outcome::HORIZON, k, 0, 0};
            if (u <= 1 / r_esc && w < 0) return {Outcome::ESCAPED, k, 0, 0};
        }
        const double r = 1 / u;
        // Distance of this crossing from a disk edge: a ray that close to one
        // may land either side of it in a tracer.
        const double margin = std::min(std::abs(r - r_in), std::abs(r - r_out));
        if (r >= r_in && r <= r_out) return {Outcome::DISK_HIT, k, r, margin};
    }
    return {Outcome::ESCAPED, 8, 0, 0};
}

void schwarzschild_against_binet() {
    KNdSMetric g(1, 0, 0, 0);
    const double r_in = 6, r_out = 20, r_esc = 63, r_cut = 1.03 * g.r_horizon();
    // Near face-on, so the n = 1 ring is a full annulus: the middle row and
    // column of a wide view, and of a narrow one that resolves the thin ring.
    // The size is even so no pixel centre has L_z = 0 exactly: such a ray goes
    // through the axis, where BL theta turns negative (see OPEN-ISSUES).
    const Camera cams[] = {Camera(60, 1.0, 0, 60, 402, 402), Camera(60, 1.0, 0, 14, 402, 402)};
    int rays = 0, compared = 0, outcome_mismatch = 0, order_mismatch = 0, r_far = 0;
    int by_order[3] = {0, 0, 0};
    for (const Camera& cam : cams)
    for (int i = 0; i < 402; ++i) for (int axis = 0; axis < 2; ++axis) {
        const int x = axis ? 200 : i, y = axis ? i : 200;
        const auto s = cam.pixel_ray(x, y, g);
        const Prediction p = binet(s, r_in, r_out, r_esc, r_cut);
        const TraceResult t = trace_single(s, g, r_in, r_out, r_esc);
        ++rays;
        if (p.out == Outcome::DISK_HIT && p.margin < 0.05) continue;
        ++compared;
        if (t.out != p.out) { ++outcome_mismatch; continue; }
        if (p.out != Outcome::DISK_HIT) continue;
        ++by_order[std::min(p.order, 2)];
        if (t.ring_order != p.order) ++order_mismatch;
        if (std::abs(t.r - p.r) > 1e-3 * p.r) ++r_far;
    }
    std::cout << "  " << rays << " rays, " << compared << " compared; predicted disk hits n=0 "
              << by_order[0] << ", n=1 " << by_order[1] << ", n>=2 " << by_order[2]
              << "; mismatches: outcome " << outcome_mismatch << ", order " << order_mismatch
              << ", r " << r_far << '\n';
    check(by_order[0] > 0 && by_order[1] > 0, "the sample covers direct images and the first ring");
    check(outcome_mismatch <= 2, "BL outcome matches the Binet prediction");
    check(order_mismatch == 0, "BL ring order matches the Binet prediction");
    check(r_far <= 2, "BL hit radius matches the Binet prediction");
}

void tracers_agree_on_kerr() {
    KNdSMetric g(1, 0.9, 0, 0);
    const double r_in = g.r_isco(), r_out = 12, r_esc = 63;
    Camera cam(60, 82, 0, 30, 160, 90);
    int both = 0, ks_diff = 0, sep_diff = 0, bundle_diff = 0, rings = 0;
    for (int y = 0; y < 90; ++y) for (int x = 0; x < 160; ++x) {
        const auto s = cam.pixel_ray(x, y, g);
        const TraceResult bl = trace_single(s, g, r_in, r_out, r_esc);
        if (bl.out != Outcome::DISK_HIT) continue;
        const TraceResult ks = trace_single_ks(s, g, r_in, r_out, r_esc, Integrator::RK4_DOUBLING);
        const TraceResult sep = trace_single_separable_kerr(s, g, r_in, r_out, r_esc);
        const BundleResult bu = trace_bundle(x, y, cam, g, r_in, r_out, r_esc,
                                             500000, 1.0, 1e-7, 0.0, 0.0);
        ++both;
        rings += bl.ring_order > 0;
        ks_diff += ks.out == Outcome::DISK_HIT && ks.ring_order != bl.ring_order;
        sep_diff += sep.out == Outcome::DISK_HIT && sep.ring_order != bl.ring_order;
        bundle_diff += bu.disk_hit && bu.ring_order != bl.ring_order;
    }
    std::cout << "  " << both << " BL disk hits (" << rings << " with n >= 1); different order: KS "
              << ks_diff << ", semi-analytic " << sep_diff << ", bundle " << bundle_diff << '\n';
    check(rings > 0, "the tilted frame has ring images");
    check(ks_diff <= both / 500 && sep_diff <= both / 500 && bundle_diff <= both / 500,
          "KS, semi-analytic and bundle tracers give BL's ring order");
}
} // namespace

int main() {
    counter_cases();
    schwarzschild_against_binet();
    tracers_agree_on_kerr();
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
