#pragma once
// Motion blur (--motion-blur N): the mean of N instants while the shutter is open.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "camera_sweep.hpp"
#include "render.hpp"

// --motion-blur auto: one instant for every BLUR_STEP pixels that the picture moves
// while the shutter is open. The fewest keep the edges smooth when the camera rests.
static constexpr double BLUR_STEP = 1;
static constexpr int BLUR_FEWEST = 8, BLUR_MOST = 256;
static int blur_instants(double sweep) {
    return int(std::clamp(std::ceil(sweep/BLUR_STEP), double(BLUR_FEWEST), double(BLUR_MOST)));
}

// `at(x)` is the scene at the time x, in frames. The shutter is open for `shutter`
// frames around `frame`. Every instant looks through its own point of the pixel, so
// the N rays smooth the edges as well. As --camera-spp does, the mean is taken in
// linear light: after the tone map, or before it with --radiance.
template<class At>
static std::vector<RGB> render_open_shutter(int samples, double shutter, double frame, At at,
                                            int W, int H, const BackgroundImage& bg,
                                            const RenderOptions& options) {
    if (samples <= 1) return render_image(W, H, at(frame), bg, options);
    const size_t n = size_t(W)*size_t(H);
    const ColorParams& cp = options.cp;
    const double gamma = std::max(cp.gamma, 1e-6);
    double linear[256];
    for (int v = 0; v < 256; ++v) linear[v] = std::pow(v/255.0, gamma);
    std::vector<LightSample> light, light_sum(cp.radiance ? n : 0);
    std::vector<double> sum(n*3);
    bool have_light = cp.radiance;
    for (int k = 0; k < samples; ++k) {
        RenderOptions pass = options;
        pass.geo_out = nullptr;
        pass.light_out = have_light ? &light : nullptr;
        // Low-discrepancy points of the pixel (Roberts' R2), centred.
        const auto spread = [&](double step) { const double x = 0.5 + step*(k + 0.5); return x - std::floor(x) - 0.5; };
        pass.pixel_offset_x += spread(0.7548776662466927);
        pass.pixel_offset_y += spread(0.5698402909980532);
        light.clear();
        const auto image = render_image(W, H, at(frame + shutter*((k + 0.5)/samples - 0.5)), bg, pass);
        have_light = have_light && light.size() == n;   // a diagnostic view has no light
        for (size_t i = 0; i < n; ++i) {
            if (have_light) light_sum[i].add(light[i], 1.0/samples);
            sum[3*i] += linear[image[i].r]; sum[3*i+1] += linear[image[i].g]; sum[3*i+2] += linear[image[i].b];
        }
    }
    std::vector<RGB> out(n);
    const auto display = [&](double x) {
        return uint8_t(std::lround(255.0*std::pow(clamp(x/samples, 0.0, 1.0), 1.0/gamma)));
    };
    for (size_t i = 0; i < n; ++i)
        out[i] = have_light ? display_light(light_sum[i], cp)
                            : RGB{display(sum[3*i]), display(sum[3*i+1]), display(sum[3*i+2])};
    return out;
}
