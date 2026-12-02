// The background is at infinity: an escaping ray must look it up by its
// direction of travel. Until 2026-12-02 every tracer used its position on the
// escape sphere r = 1.05 r_obs, which is centred on the hole, not on the
// camera: 11 deg off in the median, 16 deg at most (audit D8).
//   1. each CPU tracer's escape direction at r = 63 agrees with the same ray
//      followed to r = 1e5, where position and direction coincide;
//   2. the bundle's sky footprint matches the change of escape direction
//      between neighbouring pixels;
//   3. the sampler brings directions past a pole back onto the sphere, and
//      --bg-mirror removes the seam of a photo that is not a 360 panorama.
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

std::array<double, 3> unit(double th, double ph) {
    return {std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
}
double angle_deg(double t1, double p1, double t2, double p2) {
    const auto a = unit(t1, p1), b = unit(t2, p2);
    return std::acos(std::min(1.0, a[0]*b[0] + a[1]*b[1] + a[2]*b[2])) * 180 / M_PI;
}

void directions_at_infinity() {
    KNdSMetric g(1, 0.9, 0, 0);
    const double r_in = g.r_isco(), r_out = 12, r_esc = 63;
    Camera cam(60, 82, 0, 30, 96, 54);
    IntegratorControls far;
    far.max_steps = 2000000;
    double worst[4] = {0, 0, 0, 0};
    int rays = 0;
    for (int y = 0; y < 54; y += 2) for (int x = 0; x < 96; x += 2) {
        const auto s = cam.pixel_ray(x, y, g);
        const TraceResult ref = trace_single(s, g, r_in, r_out, 1e5, Integrator::RK4_DOUBLING, far);
        if (ref.out != Outcome::ESCAPED) continue;
        const TraceResult bl = trace_single(s, g, r_in, r_out, r_esc);
        const TraceResult ks = trace_single_ks(s, g, r_in, r_out, r_esc, Integrator::RK4_DOUBLING);
        const TraceResult sep = trace_single_separable_kerr(s, g, r_in, r_out, r_esc);
        const BundleResult bu = trace_bundle(x, y, cam, g, r_in, r_out, r_esc);
        if (bl.out != Outcome::ESCAPED || ks.out != Outcome::ESCAPED ||
            sep.out != Outcome::ESCAPED || bu.disk_hit || bu.horizon) continue;
        ++rays;
        worst[0] = std::max(worst[0], angle_deg(bl.theta_esc, bl.phi_esc, ref.theta_esc, ref.phi_esc));
        worst[1] = std::max(worst[1], angle_deg(ks.theta_esc, ks.phi_esc, ref.theta_esc, ref.phi_esc));
        worst[2] = std::max(worst[2], angle_deg(sep.theta_esc, sep.phi_esc, ref.theta_esc, ref.phi_esc));
        worst[3] = std::max(worst[3], angle_deg(bu.theta_esc, bu.phi_esc, ref.theta_esc, ref.phi_esc));
    }
    std::cout << "  " << rays << " escaping rays; worst angle from the direction at r = 1e5 (deg): BL "
              << worst[0] << ", KS " << worst[1] << ", semi-analytic " << worst[2]
              << ", bundle " << worst[3] << '\n';
    check(rays > 100, "the sample has escaping rays");
    const char* names[4] = {"BL", "KS", "semi-analytic", "bundle"};
    for (int i = 0; i < 4; ++i)
        check(worst[i] < 0.1, std::string(names[i]) + " looks the sky up by direction of travel");
}

// The footprint's first column is the change of escape direction for one
// pixel step in x: compare it with the next pixel's escape direction.
void footprint_matches_neighbours() {
    KNdSMetric g(1, 0.9, 0, 0);
    const double r_in = g.r_isco(), r_out = 12, r_esc = 63;
    Camera cam(60, 82, 0, 30, 96, 54);
    int n = 0, off = 0;
    for (int y = 2; y < 52; y += 4) for (int x = 2; x < 92; x += 4) {
        const BundleResult a = trace_bundle(x, y, cam, g, r_in, r_out, r_esc);
        const BundleResult b = trace_bundle(x + 1, y, cam, g, r_in, r_out, r_esc);
        if (a.disk_hit || a.horizon || b.disk_hit || b.horizon) continue;
        const double dth = b.theta_esc - a.theta_esc;
        const double dph = std::remainder(b.phi_esc - a.phi_esc, 2 * M_PI);
        const double step = std::hypot(dth, std::sin(a.theta_esc) * dph);
        const double fp = std::hypot(a.sky_dth_a, std::sin(a.theta_esc) * a.sky_dph_a);
        if (!(step > 0)) continue;
        ++n;
        off += std::abs(fp / step - 1) > 0.25;
    }
    std::cout << "  " << n << " sky pixels; footprint off the neighbour step by >25%: " << off << '\n';
    check(n > 50 && off <= n / 20, "the bundle's sky footprint follows the escape direction");
}

// The sampler: a direction past a pole lands on the sphere, longitude wraps,
// and --bg-mirror makes any image continuous around the sky.
void sampler_on_the_sphere() {
    BackgroundImage img;          // asymmetric test pattern
    img.w = 64; img.h = 32; img.px.resize(size_t(img.w) * img.h * 3);
    for (int v = 0; v < img.h; ++v) for (int u = 0; u < img.w; ++u)
        for (int k = 0; k < 3; ++k)
            img.px[(size_t(v)*img.w + u)*3 + k] = uint8_t((u*37 + v*91 + k*53) % 251);
    auto same = [](RGB a, RGB b) { return a.r == b.r && a.g == b.g && a.b == b.b; };
    int bad_north = 0, bad_south = 0, bad_wrap = 0, n = 0;
    for (double th : {0.05, 0.3, 1.2, 2.0, 3.0}) for (double ph : {0.1, 1.7, 3.0, 4.4, 6.0}) {
        ++n;
        bad_north += !same(img.sample(-th, ph), img.sample(th, ph + M_PI));
        bad_south += !same(img.sample(2*M_PI - th, ph), img.sample(th, ph + M_PI));
        bad_wrap  += !same(img.sample(th, ph + 2*M_PI), img.sample(th, ph));
    }
    check(bad_north == 0, "past the north pole: theta -> -theta, phi -> phi + pi");
    check(bad_south == 0, "past the south pole: theta -> 2 pi - theta, phi -> phi + pi");
    check(bad_wrap == 0, "longitude wraps with period 2 pi");

    img.mirror = true;
    int asym = 0;
    for (double th : {0.3, 1.2, 2.0}) for (double ph : {0.01, 0.7, 2.0, 3.1})
        asym += !same(img.sample(th, ph), img.sample(th, -ph));
    check(asym == 0, "--bg-mirror is symmetric about phi = 0 and phi = pi");

    // A real asset: the jump across phi = 0 against the step between two
    // samples the same distance apart elsewhere.
    BackgroundImage photo;
    if (!photo.load(KERRTRACE_SOURCE_DIR "/assets/backgrounds/sfondo4.jpg")) {
        check(false, "sfondo4.jpg loads");
        return;
    }
    auto jump = [&](double ph0) {
        const double d = 0.5 * 2 * M_PI / photo.w;   // half a texel each side
        double acc = 0; int m = 0;
        for (int v = 1; v < 100; ++v) {
            const double th = v * M_PI / 100;
            const RGB a = photo.sample(th, ph0 - d), b = photo.sample(th, ph0 + d);
            acc += (std::abs(a.r - b.r) + std::abs(a.g - b.g) + std::abs(a.b - b.b)) / 3.0; ++m;
        }
        return acc / m;
    };
    const double seam = jump(0.0), inside = jump(1.3);
    photo.mirror = true;
    const double seam_m = jump(0.0), turn_m = jump(M_PI);
    std::cout << "  sfondo4 jump across phi = 0: " << seam << " levels (" << inside
              << " elsewhere); with --bg-mirror " << seam_m << " at 0, " << turn_m << " at pi\n";
    check(seam > 3 * inside, "sfondo4 has a seam at phi = 0 without --bg-mirror");
    check(seam_m < 0.5 && turn_m < 0.5, "--bg-mirror removes it, at phi = 0 and at phi = pi");
}
} // namespace

int main() {
    directions_at_infinity();
    footprint_matches_neighbours();
    sampler_on_the_sphere();
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
