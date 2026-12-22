#define KERRTRACE_NO_MAIN
#define OUT_DIR "."
#include "../main.cpp"
#include <thread>
#include <atomic>

static RGB sample_disk(int rings) {
    ColorParams cp{};
    cp.bundle_filter = true;
    cp.bundle_filter_rings = rings;
    cp.bundle_filter_sigma = 0.2 * rings;
    GeoPixel pixel{};
    pixel.outcome = 1;
    pixel.r = 8;
    pixel.redshift = 1;
    pixel.coverage = 1;
    pixel.fp_dr_a = 2;
    pixel.fp_dphi_b = 0.2;
    return colorize_buffer({pixel}, 1, 1, cp, BackgroundImage{}, 1, 0, 6, 6, 14)[0];
}

int main() {
    std::atomic<bool> failed{false};
    RGB reference[4];
    for (int i = 0; i < 4; ++i) reference[i] = sample_disk(i + 1);
    std::vector<std::thread> workers;
    for (int rings = 1; rings <= 4; ++rings) {
        const RGB expected = reference[rings - 1];
        workers.emplace_back([rings, expected, &failed] {
            for (int i = 0; i < 500; ++i) {
                const RGB got = sample_disk(rings);
                if (got.r != expected.r || got.g != expected.g || got.b != expected.b)
                    failed = true;
            }
        });
    }
    for (auto& worker : workers) worker.join();
    // A single row takes the serial path. Repeat it across parallel rows.
    constexpr int width = 128, height = 40;
    ColorParams cp{};
    cp.bundle_filter = true;
    cp.bundle_filter_rings = 2;
    cp.white_hole = true;
    std::vector<GeoPixel> geo(width * height);
    for (int i = 0; i < width * height; ++i) {
        auto& p = geo[i];
        p.outcome = i % 4;
        p.r = 7 + (i % width) * 0.04;
        p.redshift = 1;
        p.magnif = 1;
        p.coverage = 1;
        p.fp_dr_a = 0.2;
        p.fp_dphi_b = 0.1;
    }
    const BackgroundImage sky{};
    const auto rgb = [&](int h) { return colorize_buffer(geo, width, h, cp, sky, 1, 0, 6, 6, 14); };
    const auto light = [&](int h) { return colorize_light(geo, width, h, cp, sky, 1, 0, 6, 6, 14); };
    const auto row = rgb(1), image = rgb(height);
    const auto ref = light(1), samples = light(height);
    for (int i = 0; i < width * height; ++i) {
        const int x = i % width;
        const auto& a = samples[i].disk;
        const auto& b = ref[x].disk;
        if (image[i].r != row[x].r || image[i].g != row[x].g || image[i].b != row[x].b ||
            a.r != b.r || a.g != b.g || a.b != b.b) return 1;
        for (int k = 0; k < 3; ++k)
            if (samples[i].sky[k] != ref[x].sky[k]) return 1;
    }
    return failed.load() ? 1 : 0;
}
