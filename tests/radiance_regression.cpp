// The radiance pipeline (--radiance, audit E2): averages and composites light
// before the tone map instead of tone-mapped colours.
//   1. a frame without averaging (one ray per pixel, opaque disk) is the
//      normal frame, bit for bit; a sky colour survives the round trip;
//   2. a pixel half on a bright ring and half on black keeps the ring's
//      tone-mapped brightness (the colour average halves it);
//   3. on a frame, --camera-spp 4 and --ring-refine 4 in radiance come close
//      to the radiance reference (8 x 8 rays averaged in light), and the
//      averaged pixels are brighter than with the colour average, never darker
//      on the disk.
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
double luma(RGB c) { return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b; }
}

int main() {
    ColorParams cp; cp.palette = DiskPalette::INTERSTELLAR;

    // 2. half a bright ring, half black.
    {
        LightSample ring; ring.disk = {40.0, 30.0, 20.0};
        LightSample half; half.add(ring, 0.5);
        const RGB full = display_light(ring, cp), mixed = display_light(half, cp);
        const double g = cp.gamma;
        auto colour_avg = [&](uint8_t v) { return 255.0 * std::pow(0.5 * std::pow(v / 255.0, g), 1 / g); };
        std::cout << "  ring " << int(full.r) << "," << int(full.g) << "," << int(full.b)
                  << "; half pixel: radiance " << int(mixed.r) << "," << int(mixed.g) << "," << int(mixed.b)
                  << ", colour average " << int(colour_avg(full.r)) << "," << int(colour_avg(full.g)) << ","
                  << int(colour_avg(full.b)) << '\n';
        check(mixed.r > colour_avg(full.r) + 40 && mixed.r >= full.r - 10,
              "half a bright ring keeps the ring's brightness in radiance, not half of it");
        bool sky_ok = true;
        for (int v = 0; v < 256; ++v) {
            LightSample s; s.sky[0] = s.sky[1] = s.sky[2] = sky_linear(uint8_t(v), cp.gamma);
            sky_ok = sky_ok && display_light(s, cp).r == v;
        }
        check(sky_ok, "every sky level survives the round trip through light");
    }

    const int W = 192, H = 108;
    FrameParams fp; fp.a = 0.9; fp.theta = 80; fp.r_obs = 40; fp.fov = 16; fp.disk_out = 14;
    BackgroundImage bg;
    if (!bg.load(KERRTRACE_SOURCE_DIR "/assets/backgrounds/sfondo3.jpg")) { std::cout << "[FAIL] sky\n"; return 1; }
    IntegratorControls ctl;
    auto render = [&](bool radiance, int spp, int refine) {
        ColorParams c = cp; c.radiance = radiance; c.ring_refine = refine;
        return render_image(W, H, fp, bg, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                            Integrator::RK4_DOUBLING, ctl, spp, 1, 0, 0, IntersectionMode::HERMITE,
                            0, false, false, false, c);
    };
    // 1. no averaging: identical.
    {
        const auto a = render(false, 1, 1), b = render(true, 1, 1);
        int differ = 0;
        for (size_t i = 0; i < a.size(); ++i) differ += a[i].r != b[i].r || a[i].g != b[i].g || a[i].b != b[i].b;
        check(differ == 0, "one ray per pixel: the radiance frame is the normal frame, bit for bit");
    }
    // 3. against the radiance reference.
    ColorParams cr = cp; cr.radiance = true;
    const auto ref = render_reference_grid(8, W, H, fp, bg, RaySolverMode::STANDARD, CoordinateChart::KS,
                                           Integrator::RK4_DOUBLING, ctl, 1, 0, 0, cr);
    auto err = [&](const std::vector<RGB>& img) {
        double e = 0;
        for (size_t i = 0; i < img.size(); ++i)
            e += (std::abs(img[i].r - ref[i].r) + std::abs(img[i].g - ref[i].g) + std::abs(img[i].b - ref[i].b)) / 3.0;
        return e / img.size();
    };
    const auto one = render(true, 1, 1), spp4 = render(true, 4, 1), refine = render(true, 1, 4);
    const auto spp4_colour = render(false, 4, 1);
    std::cout << "  against the radiance reference: 1 ray " << err(one) << ", --camera-spp 4 " << err(spp4)
              << ", --ring-refine 4 " << err(refine) << " levels\n";
    check(err(spp4) < 0.5 * err(one) && err(refine) < err(one),
          "radiance --camera-spp 4 and --ring-refine 4 come close to the radiance reference");
    int brighter = 0, darker = 0, compared = 0;
    for (size_t i = 0; i < spp4.size(); ++i) {
        const double d = luma(spp4[i]) - luma(spp4_colour[i]);
        if (std::abs(d) < 1) continue;
        ++compared;
        brighter += d > 0;
        darker += d < 0;
    }
    std::cout << "  --camera-spp 4, radiance against colour average: " << compared << " pixels differ, "
              << brighter << " brighter, " << darker << " darker\n";
    check(compared > 50 && brighter > 4 * darker, "averaged in light, thin bright features stay brighter");
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
