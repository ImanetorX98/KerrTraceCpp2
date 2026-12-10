// HDR skies (Radiance .hdr, e.g. the NASA SVS Deep Star Maps): the sky is
// light like the disk's, scaled by --sky-exposure and tone mapped with it,
// instead of a display-referred photo.
//   1. a .hdr loads as HDR, its light kept within the format's precision;
//   2. colour path: a sky pixel is the tone map of sky_exposure x its light;
//   3. radiance: a bright star averaged with black keeps its tone-mapped
//      brightness, as a bright ring does (the star is light, not a colour);
//   4. a photo sky is untouched by any of this.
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
}

int main() {
    // A 64 x 32 sky: dim background 0.002, one bright column ("star") 4.0.
    const int W = 64, H = 32;
    std::vector<float> img(size_t(W) * H * 3, 0.002f);
    for (int y = 0; y < H; ++y) for (int k = 0; k < 3; ++k) img[3 * (y * W + 20) + k] = 4.0f;
    const auto dir = std::filesystem::temp_directory_path() / "kerrtrace-hdr-sky";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "sky.hdr").string();
    stbi_write_hdr(path.c_str(), W, H, 3, img.data());

    BackgroundImage sky;
    check(sky.load(path.c_str()) && sky.hdr && sky.w == W && sky.h == H, "a .hdr loads as an HDR sky");
    double worst = 0;
    for (size_t i = 0; i < img.size(); ++i) worst = std::max(worst, double(std::abs(sky.light[i] - img[i]) / img[i]));
    check(worst < 0.01, "its light survives the round trip within 1%");

    // Sample at the centre of texel (u, v).
    auto dir_of = [&](int u, int v, double& th, double& ph) {
        th = (v + 0.5) / H * M_PI; ph = (u + 0.5) / W * 2 * M_PI;
    };
    double th, ph;
    dir_of(20, 16, th, ph);
    ColorParams cp;
    GeoPixel p{}; p.outcome = 0; p.theta_esc = float(th); p.phi_esc = float(ph);
    auto colour = [&](double exposure) {
        sky.sky_exposure = exposure;
        return colorize_buffer({p}, 1, 1, cp, sky, 1, 0, 6, 6, 12)[0];
    };
    const RGB c1 = colour(1.0), c05 = colour(0.05);
    double l[3]; sky.sky_exposure = 0.05; sky.sample_light(th, ph, l);
    const RGB want = light_to_display(Light{l[0], l[1], l[2]}, cp);
    std::cout << "  star at exposure 1: " << int(c1.r) << ", at 0.05: " << int(c05.r)
              << " (tone map of " << l[0] << " is " << int(want.r) << ")\n";
    check(c05.r == want.r && c1.r > c05.r, "colour path: the sky pixel is the tone map of exposure x light");

    // 3. radiance: half star, half black.
    sky.sky_exposure = 1.0;
    cp.radiance = true;
    const auto L = colorize_light({p}, 1, 1, cp, sky, 1, 0, 6, 6, 12)[0];
    LightSample half; half.add(L, 0.5);
    const RGB full = display_light(L, cp), mixed = display_light(half, cp);
    const double colour_avg = 255.0 * std::pow(0.5 * std::pow(full.r / 255.0, cp.gamma), 1 / cp.gamma);
    std::cout << "  star " << int(full.r) << "; half pixel in radiance " << int(mixed.r)
              << ", colour average " << colour_avg << '\n';
    check(L.disk.r > 3.9 && L.sky[0] == 0.0, "radiance: an HDR star is light, counted with the disk");
    check(mixed.r > colour_avg + 30, "radiance: half a bright star keeps its brightness");

    // 4. a photo sky: unchanged.
    BackgroundImage photo;
    photo.w = 4; photo.h = 2; photo.px.assign(4 * 2 * 3, 90);
    const RGB ph_c = colorize_buffer({p}, 1, 1, ColorParams{}, photo, 1, 0, 6, 6, 12)[0];
    check(!photo.hdr && ph_c.r == 90, "a photo sky keeps its own colour");
    std::filesystem::remove_all(dir);
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
