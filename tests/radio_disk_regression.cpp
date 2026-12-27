// The black hole's striped disk and its millimetre-wave light (--disk-time,
// --disk-flow, --disk-radio, --beam, --camera-roll), the model compared with M87*.
//   1. the texture turns the way the gas does: towards the camera on the side
//      whose light is blueshifted, for both senses of the disk and of the spin;
//   2. at the speed of the circular orbits of the metric, and it is carried, not
//      changed: at a time t it is the one of time 0 turned by Omega(r) t;
//   3. RIGID turns as one piece, RENEW keeps the mean light;
//   4. the radio light goes as r^-p g^(3+alpha); two crossings add up and the
//      sky behind them is not dimmed;
//   5. without --disk-time and --disk-flow the clock changes nothing;
//   6. the beam keeps the flux and has the width asked for;
//   7. --camera-roll turns the picture anticlockwise.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << '\n';
    if (!ok) ++failures;
}
double close(double a, double b) { return std::fabs(a - b) / std::max(1e-300, std::max(std::fabs(a), std::fabs(b))); }

Light at(double r, double phi, double g, double a, const ColorParams& cp) {
    return kt::palette_light(r, phi, g, 4, 30, 1, a, 4, cp, 1);
}

void direction() {
    for (const double a : {0.7, -0.7}) for (const int sense : {1, -1}) {
        FrameParams fp;
        fp.a = a; fp.theta = 80; fp.phi = 0; fp.r_obs = 60; fp.fov = 40; fp.disk_out = 20; fp.disk_sense = sense;
        RenderOptions options;
        std::vector<GeoPixel> geo;
        options.geo_out = &geo;
        options.cp.disk_sense = sense;
        render_image(60, 34, fp, BackgroundImage{}, options);
        double left = 0, right = 0; int nl = 0, nr = 0;
        for (const GeoPixel& t : geo) {
            if (t.outcome != 1 || t.r < 8 || t.ring_order != 0) continue;
            const double s = std::sin(t.phi_disk);
            if (s > 0.7) { left += t.redshift; ++nl; } else if (s < -0.7) { right += t.redshift; ++nr; }
        }
        ColorParams cp; cp.disk_sense = sense;
        // At phi = +90 deg the camera, at phi = 0, lies towards decreasing phi.
        const double turn = disk_texture_turn(10, 4, 30, 1, disk_orbit_spin(a, sense), 1, cp);
        const bool blue_at_plus = nl && nr && left / nl > right / nr;
        check(nl > 5 && nr > 5 && (turn < 0) == blue_at_plus,
              "the texture approaches on the blueshifted side, a=" + std::to_string(a) + " sense=" + std::to_string(sense));
    }
}

void shear() {
    double pace = 0, carried = 0;
    for (const double a : {0.0, 0.7, -0.7}) for (const int sense : {1, -1}) {
        const KNdSMetric g(1, a, 0, 0, sense);
        const double orbit = disk_orbit_spin(a, sense);
        ColorParams cp; cp.disk_sense = sense; cp.disk_moves = true;
        for (const double r : {9.0, 12.0, 20.0}) {
            pace = std::max(pace, close(disk_orbit_pace(r, 1, orbit), std::fabs(g.keplerian_omega(r))));
            for (const auto palette : {DiskPalette::RADIO, DiskPalette::INTERSTELLAR, DiskPalette::INTERSTELLAR_NASA})
            for (const double phi : {0.3, 2.0, 5.0}) {
                cp.palette = palette;
                cp.disk_time = 100;
                const double now = at(r, phi, 1.1, orbit, cp).r;
                const double turn = disk_texture_turn(r, 4, 30, 1, orbit, 100, cp);
                cp.disk_time = 0;
                carried = std::max(carried, close(now, at(r, phi - turn, 1.1, orbit, cp).r));
            }
        }
    }
    check(pace < 1e-12, "the texture turns at the metric's orbital speed (" + std::to_string(pace) + ")");
    check(carried < 1e-6, "it is carried round without changing (" + std::to_string(carried) + ")");
}

void flows() {
    ColorParams cp; cp.disk_sense = 1; cp.disk_flow = DiskFlow::RIGID;
    check(disk_texture_turn(5, 4, 30, 1, 0.7, 80, cp) == disk_texture_turn(25, 4, 30, 1, 0.7, 80, cp),
          "a rigid texture turns by the same angle at every radius");
    cp.palette = DiskPalette::RADIO; cp.disk_moves = true; cp.disk_flow = DiskFlow::RENEW;
    cp.interstellar_turbulence_strength = 0;
    double off = 0;
    ColorParams still = cp; still.disk_moves = false;
    for (const double t : {0.0, 13.0, 77.0, 1e4}) { cp.disk_time = t; off = std::max(off, close(at(8, 1, 1, 0.7, cp).r, at(8, 1, 1, 0.7, still).r)); }
    check(off < 1e-12, "renewed patches keep the mean light");
    ColorParams a; a.palette = DiskPalette::INTERSTELLAR; ColorParams b = a; b.disk_time = 100;
    check(at(8, 1, 1, 0.7, a).r == at(8, 1, 1, 0.7, b).r, "without --disk-time or --disk-flow the clock changes nothing");
}

void radio() {
    ColorParams cp; cp.palette = DiskPalette::RADIO; cp.radiance = true; cp.interstellar_turbulence_strength = 0;
    cp.radio_p = 5; cp.radio_alpha = 0.5;
    const double law = std::pow(2, -5) * std::pow(1.3 / 0.8, 3.5);
    check(close(at(16, 0, 1.3, 0, cp).r / at(8, 0, 0.8, 0, cp).r, law) < 1e-12, "the light goes as r^-p g^(3+alpha)");

    GeoPixel p{};
    p.outcome = 1; p.r = 8; p.phi_disk = 1; p.redshift = 1.2f; p.second_hit = 1;
    p.second_r = 6; p.second_phi = 4; p.second_redshift = 0.7f; p.theta_esc = 1; p.phi_esc = 1; p.coverage = 1;
    BackgroundImage sky; sky.w = 2; sky.h = 2; sky.px.assign(12, 200);
    const auto light = colorize_light({p}, 1, 1, cp, sky, 1, 0, 4, 4, 30)[0];
    const double sum = at(p.r, 1, p.redshift, 0, cp).r + at(p.second_r, 4, p.second_redshift, 0, cp).r;
    GeoPixel empty{}; empty.outcome = 0; empty.theta_esc = 1; empty.phi_esc = 1;
    const auto bare = colorize_light({empty}, 1, 1, cp, sky, 1, 0, 4, 4, 30)[0];
    check(close(light.disk.r, sum) < 1e-9, "two crossings add up");
    check(bare.sky[0] > 0 && close(light.sky[0], bare.sky[0]) < 1e-9, "the sky behind the gas is not dimmed");
}

void beam() {
    const int W = 101, H = 81;
    std::vector<LightSample> light(W * H);
    light[40 * W + 50].disk.r = 1;
    blur_light(light, W, H, 12);
    double sum = 0;
    for (const auto& s : light) sum += s.disk.r;
    const double peak = light[40 * W + 50].disk.r;
    check(close(sum, 1) < 1e-3, "the beam keeps the flux");
    check(close(light[40 * W + 56].disk.r, peak / 2) < 1e-9 && close(light[46 * W + 50].disk.r, peak / 2) < 1e-9,
          "at half its width from the centre it is at half height");
}

void roll() {
    Camera cam(60, 80, 0, 30, 101, 101);
    double a0, b0, a1, b1;
    cam.ray_camera().pixel_angles(50, 10, a0, b0);   // above the centre
    cam.roll = M_PI / 2;
    cam.ray_camera().pixel_angles(10, 50, a1, b1);   // left of the centre
    check(b0 > 0 && std::fabs(a0 - a1) < 1e-12 && std::fabs(b0 - b1) < 1e-12,
          "a quarter turn brings the top of the picture to its left");
}
}

int main() {
    direction(); shear(); flows(); radio(); beam(); roll();
    std::cout << (failures ? "FAILED\n" : "OK\n");
    return failures != 0;
}
