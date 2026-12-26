// Second disk hit behind a semi-transparent disk (audit C4c). With
// --disk-opacity alpha < 1 a ray goes on after its first disk hit; until
// 2026-12 it then ignored the disk and composited the sky, so the photon
// ring behind the disk was replaced by the background. Now it records the
// next disk hit too (.kgeo v7, GeoPixel 80 bytes) and composites
//     alpha c1 + (1 - alpha) (alpha c2 + (1 - alpha) sky).
//   1. format: v7 round trip of the second hit; v6 files (64-byte records)
//      still load, with no second hit and provenance saying so;
//   2. in Schwarzschild the second hit is the next equator crossing inside
//      the disk that the Binet equation predicts (order and radius), on BL
//      and KS, and its redshift is the analytic one for the camera's own
//      frequency, not the frequency at the point the ray restarts from;
//   3. the colour is the two-layer composite; --disk-layers 1 is the old
//      single layer over the sky (its sky lookup restarts just past the
//      plane now, on the side the ray heads to: KS used to step back);
//   4. an opaque disk is unchanged, and one layer is the default (two are
//      opt-in, --disk-layers 2, for images).
//   5. --disk-edge: the rims' opacity falls to zero, what lies behind them is
//      the same Binet crossing, and --disk-temperature colours by the flux.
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

void format() {
    check(sizeof(GeoPixel) == 80, "GeoPixel is 80 bytes");
    const auto dir = std::filesystem::temp_directory_path() / "kerrtrace-multi-hit";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "f.kgeo").string();
    KGeoMeta meta{2, 1, 1, 0, 0, 0, 6, 6, 12, 80, 0, 40};
    std::vector<GeoPixel> px(2);
    px[0].outcome = 1; px[0].r = 9; px[0].second_hit = 1; px[0].second_r = 7.5f;
    px[0].second_redshift = 1.2f; px[0].second_phi = 2.5f; px[0].second_ring_order = 1;
    KGeoProvenance p; p.complete = true;
    save_kgeo(path.c_str(), px, meta, p);
    std::vector<GeoPixel> back; KGeoMeta m{}; KGeoProvenance got;
    check(load_kgeo(path.c_str(), back, m, &got) && back.size() == 2 && back[0].second_hit == 1
          && back[0].second_r == 7.5f && back[0].second_ring_order == 1
          && got.find("kgeo_version") && *got.find("kgeo_version") == "7",
          ".kgeo v7 keeps the second hit");

    // A version 6 file: the first 64 bytes of each record, the v6 schema.
    std::string all;
    { std::ifstream f(path, std::ios::binary); all.assign(std::istreambuf_iterator<char>(f), {}); }
    uint32_t hdr = 0, json_len = 0;
    std::memcpy(&hdr, &all[12], 4); std::memcpy(&json_len, &all[112], 4);
    std::string json = all.substr(116, json_len);
    const std::string schema7 = kgeo_geopixel_schema();
    const std::string schema6 = schema7.substr(0, schema7.find(",second_r"));
    json.replace(json.find(schema7), schema7.size(), schema6);
    json.replace(json.find("\"kgeo_version\": 7"), 17, "\"kgeo_version\": 6");
    json.replace(json.find("\"record_size\": 80"), 17, "\"record_size\": 64");
    std::string v6 = all.substr(0, 112);
    const uint32_t ver = 6, rec = 64, jl = uint32_t(json.size()), h = 116 + jl;
    std::memcpy(&v6[4], &ver, 4); std::memcpy(&v6[12], &h, 4); std::memcpy(&v6[16], &rec, 4);
    v6.append(reinterpret_cast<const char*>(&jl), 4);
    v6 += json;
    for (const GeoPixel& g : px) v6.append(reinterpret_cast<const char*>(&g), 64);
    { std::ofstream f(path, std::ios::binary); f.write(v6.data(), std::streamsize(v6.size())); }
    KGeoProvenance p6;
    check(load_kgeo(path.c_str(), back, m, &p6) && back.size() == 2 && back[0].r == 9
          && back[0].second_hit == 0 && back[0].second_r == 0
          && p6.find("second_hit_recorded") && *p6.find("second_hit_recorded") == "false",
          ".kgeo v6 still loads, with no second hit and provenance saying so");
    std::filesystem::remove_all(dir);
}

// Schwarzschild, M = 1: the orbit is planar, u'' = -u + 3u^2 in the swept angle
// psi (u = 1/r) gives r where the orbit plane meets the equator. Returns the
// first two crossings inside [r_in, r_out] with their order, or fewer.
struct Crossing { int order; double r; double margin; };
std::vector<Crossing> binet_disk_crossings(const GeodesicState& s, double r_in, double r_out,
                                           double r_esc, double r_cut) {
    const double st = std::sin(s.theta), ct = std::cos(s.theta);
    const double E = -s.pt;
    const double L = std::sqrt(s.ptheta * s.ptheta + s.pphi * s.pphi / (st * st));
    const double b = L / E;
    const double cp = std::cos(s.phi), sp = std::sin(s.phi);
    const double n0[3] = {st * cp, st * sp, ct};
    const double eth[3] = {ct * cp, ct * sp, -st}, eph[3] = {-sp, cp, 0};
    const double dth = s.ptheta / (s.r * s.r), dph = s.pphi / (s.r * s.r * st * st);
    double t[3];
    for (int k = 0; k < 3; ++k) t[k] = eth[k] * dth + eph[k] * st * dph;
    const double tn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    for (double& v : t) v /= tn;
    double psi0 = std::atan2(-n0[2], t[2]);
    while (psi0 <= 0) psi0 += M_PI;
    double u = 1 / s.r, w = std::sqrt(std::max(0.0, 1 / (b * b) - u * u * (1 - 2 * u)));
    if (s.pr > 0) w = -w;
    auto rhs = [](double uu, double ww, double& du, double& dw) { du = ww; dw = -uu + 3 * uu * uu; };
    double psi = 0;
    const double h = 2e-4;
    std::vector<Crossing> out;
    for (int k = 0; k < 8 && out.size() < 2; ++k) {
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
            if (u >= 1 / r_cut || (u <= 1 / r_esc && w < 0)) return out;
        }
        const double r = 1 / u;
        if (r >= r_in && r <= r_out)
            out.push_back({k, r, std::min(std::abs(r - r_in), std::abs(r - r_out))});
    }
    return out;
}

void second_hit_against_binet(double edge) {
    KNdSMetric g(1, 0, 0, 0);
    const double r_in = 6, r_out = 20, r_esc = 63, r_cut = 1.03 * g.r_horizon(), r_obs = 60;
    ColorParams cp; cp.palette = DiskPalette::BLACKBODY; cp.disk_opacity = edge > 0 ? 1.0 : 0.5;
    // Rims that meet in the middle: translucent all over. The edge asks for two layers.
    cp.disk_layers = edge > 0 ? 1 : 2; cp.disk_edge = edge;
    const double margin = edge > 0 ? 0.2 : 0.05;   // an invisible rim is a gap
    // A ray goes through the disk and on to it again where the disk's direct
    // image covers the ring: on an inclined disk, the near side in front of
    // the far side's image (face-on, the ring is seen through the hole instead).
    const Camera cams[] = {Camera(r_obs, 70.0, 0, 40, 402, 226), Camera(r_obs, 80.0, 0, 40, 402, 226)};
    for (int chart = 0; chart < 2; ++chart) {
        int compared = 0, with_second = 0, order_bad = 0, r_bad = 0, g_bad = 0, missing = 0, extra = 0;
        for (const Camera& cam : cams)
        for (int y = 1; y < cam.height; y += 5) for (int x = 1; x < cam.width; x += 3) {
            const auto s = cam.pixel_ray(x, y, g);
            const auto pred = binet_disk_crossings(s, r_in, r_out, r_esc, r_cut);
            if (pred.empty() || pred[0].margin < margin || (pred.size() > 1 && pred[1].margin < margin)) continue;
            const TraceResult t = chart == 0
                ? trace_single(s, g, r_in, r_out, r_esc, Integrator::RK4_DOUBLING, IntegratorControls{}, &cp)
                : trace_single_ks(s, g, r_in, r_out, r_esc, Integrator::RK4_DOUBLING, IntegratorControls{}, &cp);
            if (t.out != Outcome::DISK_HIT) continue;
            ++compared;
            if (pred.size() < 2) { extra += t.second_hit; continue; }
            if (!t.second_hit) { ++missing; continue; }
            ++with_second;
            order_bad += t.second_ring_order != pred[1].order;
            if (std::abs(t.second_r - pred[1].r) > 1e-3 * pred[1].r) {
                ++r_bad;
                std::cout << "    r2 " << t.second_r << " vs Binet " << pred[1].r << " (order "
                          << pred[1].order << ", first " << t.r << " vs " << pred[0].r << ")\n";
            }
            // Schwarzschild disk redshift seen by the static camera at r_obs:
            // g = sqrt(1 - 3/r) E / (sqrt(1 - 2/r_obs) (E - Omega p_phi)).
            const double r2 = t.second_r, Om = 1 / (r2 * std::sqrt(r2)), E = -s.pt;
            const double g_exp = std::sqrt(1 - 3 / r2) * E / (std::sqrt(1 - 2 / r_obs) * (E - Om * s.pphi));
            g_bad += std::abs(t.second_redshift - g_exp) > 1e-4;
        }
        std::cout << "  " << (chart ? "KS" : "BL") << ": " << compared << " disk hits, " << with_second
                  << " with a second hit; wrong order " << order_bad << ", radius " << r_bad
                  << ", redshift " << g_bad << "; missing " << missing << ", spurious " << extra << '\n';
        const std::string c = std::string(chart ? "KS" : "BL") + (edge > 0 ? ", fading rims" : "");
        check(with_second > 50, c + ": rays through the disk find the ring behind it");
        check(missing <= 1 && extra <= 1, c + ": a second hit exactly where Binet predicts one");
        check(order_bad == 0 && r_bad == 0, c + ": second hit at Binet's next disk crossing");
        check(g_bad == 0, c + ": second-hit redshift is the analytic one for the camera's frequency");
    }
}

void compositing() {
    ColorParams cp; cp.palette = DiskPalette::BLACKBODY; cp.disk_opacity = 0.4;
    BackgroundImage sky; sky.w = 4; sky.h = 2; sky.px.assign(4 * 2 * 3, 200);
    GeoPixel p{};
    p.outcome = 1; p.r = 9; p.redshift = 1.1f; p.coverage = 1; p.magnif = 1;
    p.second_hit = 1; p.second_r = 7; p.second_redshift = 0.9f; p.second_ring_order = 1;
    p.theta_esc = 1.2f; p.phi_esc = 0.3f;
    const double r_isco = 6, r_out = 20;
    const double flux_ref = disk_flux_reference(r_isco, r_out, 0, cp);
    const RGB c1 = disk_colour(9, 1.1f, 1, 0, r_isco, r_out, cp, flux_ref);
    const RGB c2 = disk_colour(7, 0.9f, 1, 0, r_isco, r_out, cp, flux_ref);
    const RGB s = sky.sample(1.2f, 0.3f);
    auto mix = [&](int i) {
        const double a = 0.4;
        const double v1 = i == 0 ? c1.r : i == 1 ? c1.g : c1.b;
        const double v2 = i == 0 ? c2.r : i == 1 ? c2.g : c2.b;
        const double vs = i == 0 ? s.r : i == 1 ? s.g : s.b;
        return a * v1 + (1 - a) * (a * v2 + (1 - a) * vs);
    };
    const RGB got = colorize_buffer({p}, 1, 1, cp, sky, 1, 0, r_isco, r_isco, r_out)[0];
    check(std::abs(got.r - mix(0)) <= 1 && std::abs(got.g - mix(1)) <= 1 && std::abs(got.b - mix(2)) <= 1,
          "colour is alpha c1 + (1 - alpha)(alpha c2 + (1 - alpha) sky)");
    GeoPixel q = p; q.second_hit = 0;
    const RGB one = colorize_buffer({q}, 1, 1, cp, sky, 1, 0, r_isco, r_isco, r_out)[0];
    auto old = [&](double v1, double vs) { return uint8_t(clamp(0.4 * v1 + 0.6 * vs, 0.0, 255.0)); };
    check(one.r == old(c1.r, s.r) && one.g == old(c1.g, s.g) && one.b == old(c1.b, s.b),
          "without a second hit: the single layer over the sky, as before");
}

void layers_flag_and_opaque() {
    FrameParams fp; fp.a = 0.6; fp.theta = 60; fp.r_obs = 40; fp.fov = 40; fp.disk_out = 14;
    IntegratorControls ctl;
    auto trace = [&](double opacity, int layers) {
        ColorParams cp; cp.palette = DiskPalette::BLACKBODY; cp.disk_opacity = opacity; cp.disk_layers = layers;
        return trace_geodesics(96, 54, fp, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                               Integrator::RK4_DOUBLING, ctl, 0, 0, 1, 0, 0, &cp, nullptr);
    };
    const auto one = trace(0.5, 1), two = trace(0.5, 2);
    int seconds_one = 0, seconds_two = 0, first_differs = 0;
    for (size_t i = 0; i < one.size(); ++i) {
        seconds_one += one[i].second_hit;
        seconds_two += two[i].second_hit;
        first_differs += one[i].outcome != two[i].outcome || one[i].r != two[i].r
                      || one[i].redshift != two[i].redshift;
    }
    std::cout << "  96x54, opacity 0.5: second hits with --disk-layers 1: " << seconds_one
              << ", with 2: " << seconds_two << '\n';
    check(seconds_one == 0 && seconds_two > 0 && first_differs == 0,
          "--disk-layers 1 records no second hit and the first hit is the same");
    const auto opaque = trace(1.0, 2);
    int any = 0;
    for (const GeoPixel& p : opaque) any += p.second_hit;
    check(any == 0, "an opaque disk has no second hit");
    check(ColorParams{}.disk_layers == 1 && ColorParams{}.disk_opacity == 1.0,
          "the default disk is opaque, one layer");
}

void fading_rims() {
    ColorParams cp; cp.palette = DiskPalette::INTERSTELLAR; cp.disk_edge = 0.25; cp.disk_opacity = 0.8;
    const double in = 6, out = 14;   // fades over 2 at each rim
    auto at = [&](double r) { return kt::disk_alpha(r, in, out, cp); };
    check(at(6) == 0 && at(14) == 0 && std::abs(at(7) - 0.4) < 1e-12 && std::abs(at(13) - 0.4) < 1e-12
          && at(8) == 0.8 && at(12) == 0.8, "the opacity falls to zero at both rims, over the asked width");
    cp.disk_opacity = 1;

    FrameParams fp; fp.a = 0.3; fp.theta = 80; fp.r_obs = 40; fp.fov = 40; fp.disk_out = 14;
    auto trace = [&](double edge, CoordinateChart chart, RaySolverMode mode) {
        ColorParams c = cp; c.disk_edge = edge;
        return trace_geodesics(96, 54, fp, false, mode, chart, Integrator::RK4_DOUBLING,
                               IntegratorControls{}, 0, 0, 1, 0, 0, &c, nullptr);
    };
    const double isco = KNdSMetric(1, 0.3, 0, 0).r_isco();
    for (auto chart : {CoordinateChart::KS, CoordinateChart::BL}) {
        const auto sharp = trace(0, chart, RaySolverMode::STANDARD), soft = trace(0.25, chart, RaySolverMode::STANDARD);
        int body = 0, body_bad = 0, rims = 0, sky = 0, second = 0;
        for (size_t i = 0; i < sharp.size(); ++i) {
            const GeoPixel& a = sharp[i]; const GeoPixel& b = soft[i];
            if (b.outcome != 1) continue;
            if (kt::disk_alpha(b.r, isco, fp.disk_out, cp) >= 1) {
                ++body;
                // Through an invisible rim the ray may reach the middle later on.
                const bool past_rim = a.outcome == 1 && kt::disk_alpha(a.r, isco, fp.disk_out, cp) < 1.1e-3;
                body_bad += b.second_hit || (!past_rim && (a.outcome != 1 || a.r != b.r));
            } else { ++rims; sky += b._pad[1] == 0; second += b.second_hit; }
        }
        std::cout << "  middle " << body << " (" << body_bad << " wrong), rims " << rims << ", sky behind "
                  << sky << ", second hits " << second << '\n';
        check(body > 100 && !body_bad && rims > 50 && sky > 10 && second > 10,
              std::string(chart == CoordinateChart::KS ? "KS" : "BL") +
              ": the opaque middle is unchanged, the rims show the sky or the disk behind");
    }
    // The solvers that cannot go on behind the disk hand over to the one that can.
    const auto numeric = trace(0.25, CoordinateChart::BL, RaySolverMode::STANDARD);
    for (auto mode : {RaySolverMode::SEMI_ANALYTIC, RaySolverMode::ELLIPTIC_CLOSED}) {
        const auto other = trace(0.25, CoordinateChart::BL, mode);
        int bad = 0;
        for (size_t i = 0; i < other.size(); ++i)
            bad += other[i].outcome != numeric[i].outcome || other[i].second_hit != numeric[i].second_hit
                || std::abs(other[i].r - numeric[i].r) > 1e-4;
        check(bad == 0, "semi-analytic and elliptic frames have the same rims as the numerical one");
    }

    // A rim at half opacity over a uniform sky, in display and in linear light.
    BackgroundImage sky; sky.w = 4; sky.h = 2; sky.px.assign(4 * 2 * 3, 200);
    GeoPixel p{}; p.outcome = 1; p.r = 7; p.redshift = 1; p.coverage = 1; p.theta_esc = 1.2f;
    const double ref = disk_flux_reference(in, out, 0, cp);
    const RGB c = disk_colour_interstellar(7, 0, 1, in, out, 1, 0, in, cp, ref);
    const RGB got = colorize_buffer({p}, 1, 1, cp, sky, 1, 0, in, in, out)[0];
    check(std::abs(got.r - (c.r + 200) / 2.) <= 1 && std::abs(got.b - (c.b + 200) / 2.) <= 1,
          "a rim blends with the sky by its own opacity");
    const LightSample s = colorize_light({p}, 1, 1, cp, sky, 1, 0, in, in, out)[0];
    check(std::abs(s.sky[0] - 0.5 * sky_linear(200, cp.gamma)) < 1e-12, "and so does its light with --radiance");

    ColorParams hot = cp; hot.disk_temperature = 7000;
    const double r = 12;
    const double F = disk_flux_raw(r, in, 0, hot) / ref;
    const RGB tint = blackbody(7000 * std::pow(F, 0.25) * 0.8);
    const Light plain = kt::palette_light(r, 1, 0.8, in, out, 1, 0, in, cp, ref);
    const Light warm = kt::palette_light(r, 1, 0.8, in, out, 1, 0, in, hot, ref);
    check(std::abs(warm.r - plain.r * tint.r / 255.) < 1e-12 && std::abs(warm.g - plain.g * tint.g / 255.) < 1e-12
          && std::abs(warm.b - plain.b * tint.b / 255.) < 1e-12,
          "--disk-temperature tints by T_peak (F/F_peak)^(1/4) g");
    hot.palette = DiskPalette::BLACKBODY;
    const Light bb = kt::palette_light(r, 1, 0.8, in, out, 1, 0, in, hot, ref);
    check(std::abs(bb.g / bb.r - double(tint.g) / tint.r) < 1e-12, "and it is the Blackbody palette's temperature");
}
} // namespace

int main() {
    format();
    second_hit_against_binet(0);
    second_hit_against_binet(0.5);
    fading_rims();
    compositing();
    layers_flag_and_opaque();
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
