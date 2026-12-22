#pragma once
// Celestial-sphere background image and footprint resampling.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "color_params.hpp"
#include "util.hpp"
#include "sky_math.hpp"

// One sample of the pixel's footprint, in footprint coordinates (s, t) inside
// [-1,1]^2 with a truncated-Gaussian weight. Declared here because both the
// background sampler and the disk shading use the same pattern.
struct FootprintSample { double s, t, w; };

// ── Background HDRI ───────────────────────────────────────────
struct BackgroundImage {
    int w = 0, h = 0;
    std::vector<uint8_t> px;
    // --bg-mirror: the image covers half the sky in longitude and is repeated
    // mirrored over the other half, so its left and right edges always meet.
    // For photos that are not seamless 360-degree panoramas.
    bool mirror = false;
    // An HDR sky (Radiance .hdr): its linear radiance in `light`, scaled by
    // sky_exposure on lookup. Such a sky is light like the disk's and goes
    // through the same tone map (sample_light; see colorize). `px` then holds
    // a display version (Reinhard, gamma 2.2) for whatever reads 8-bit colour.
    bool hdr = false;
    std::vector<float> light;
    double sky_exposure = 1.0;

    bool load(const char* path) {
        int c;
        if (stbi_is_hdr(path)) {
            float* data = stbi_loadf(path, &w, &h, &c, 3);
            if (!data) return false;
            light.assign(data, data + (size_t)w*h*3);
            stbi_image_free(data);
            hdr = true;
            refresh_display();
            return true;
        }
        uint8_t* data = stbi_load(path, &w, &h, &c, 3);
        if (!data) return false;
        px.assign(data, data + (size_t)w*h*3);
        stbi_image_free(data);
        hdr = false;
        light.clear();
        return true;
    }

    // The 8-bit display version of an HDR sky at the current sky_exposure.
    void refresh_display() {
        if (!hdr) return;
        px.resize(light.size());
        for (size_t i = 0; i < light.size(); ++i) {
            double x = std::max(0.0, double(light[i]) * sky_exposure);
            x = x / (1.0 + x);
            px[i] = (uint8_t)(255.0 * std::pow(x, 1.0 / 2.2));
        }
    }

    kt::SkyGrid grid() const { return {w,h,mirror}; }
    using Taps = kt::SkyGrid::Taps;
    Taps taps(double theta, double phi) const { return grid().taps(theta,phi); }

    void sample_light(double theta, double phi, double out[3]) const {
        out[0] = out[1] = out[2] = 0.0;
        if (light.empty()) return;
        grid().sample(light.data(),theta,phi,out);
        for (int k=0; k<3; ++k) out[k] *= sky_exposure;
    }
    void sample_light_footprint(double theta, double phi, double dth_a, double dph_a,
                                double dth_b, double dph_b,
                                const std::vector<FootprintSample>& pat, double out[3]) const {
        out[0] = out[1] = out[2] = 0.0;
        for (const FootprintSample& fs : pat) {
            double l[3];
            sample_light(theta + fs.s*0.5*dth_a + fs.t*0.5*dth_b,
                         phi + fs.s*0.5*dph_a + fs.t*0.5*dph_b, l);
            for (int k = 0; k < 3; ++k) out[k] += fs.w * l[k];
        }
    }

    // A direction past a pole (theta outside [0, pi], from a footprint sample or
    // a ray through the axis) back onto the sphere: across the north pole
    // theta -> -theta, across the south theta -> 2 pi - theta, and in both
    // cases the longitude turns by pi. Clamping theta instead smeared the
    // image's top or bottom row over it.
    static void sphere_wrap(double& theta, double& phi) { kt::SkyGrid::wrap(theta,phi); }

    // Averages the lookup over the beam's footprint on the celestial sphere.
    // The background is a resolved texture, so what the bundle gives it is a
    // resampling kernel: A.3.1 minimises moire on extended structures "by
    // adapting the resampling filter according to the shape of the beam". With
    // a single bilinear tap the star field aliases badly wherever the lensing
    // stretches or compresses the sky -- measured at twice the reference's
    // high-frequency energy, and 3181 of the 3546 pixels still off the 16-spp
    // reference after the disk work of P1.
    RGB sample_footprint(double theta, double phi,
                         double dth_a, double dph_a,
                         double dth_b, double dph_b,
                         const std::vector<FootprintSample>& pat) const {
        if (px.empty()) return {0,0,0};
        const double ha_t = 0.5*dth_a, ha_p = 0.5*dph_a;
        const double hb_t = 0.5*dth_b, hb_p = 0.5*dph_b;
        double ar = 0.0, ag = 0.0, ab = 0.0;
        for (const FootprintSample& fs : pat) {
            const RGB c = sample(theta + fs.s*ha_t + fs.t*hb_t,
                                 phi   + fs.s*ha_p + fs.t*hb_p);
            ar += fs.w * c.r; ag += fs.w * c.g; ab += fs.w * c.b;
        }
        return { (uint8_t)clamp(ar + 0.5, 0.0, 255.0),
                 (uint8_t)clamp(ag + 0.5, 0.0, 255.0),
                 (uint8_t)clamp(ab + 0.5, 0.0, 255.0) };
    }

    RGB sample(double theta, double phi) const {
        if (px.empty()) return {0,0,0};
        double out[3];
        grid().sample(px.data(),theta,phi,out);
        return {uint8_t(out[0]),uint8_t(out[1]),uint8_t(out[2])};
    }
};
