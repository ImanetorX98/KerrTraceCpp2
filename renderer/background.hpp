#pragma once
// Celestial-sphere background image and footprint resampling.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "color_params.hpp"
#include "util.hpp"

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

    // Bilinear taps for a direction: corners (u0, u1) x (v0, v1) and weights.
    struct Taps { int u0, u1, v0, v1; double fu, fv; };
    Taps taps(double theta, double phi) const {
        sphere_wrap(theta, phi);
        double pw = std::fmod(phi, 2.0*M_PI);
        if (pw < 0) pw += 2.0*M_PI;
        double u = pw / (2.0*M_PI);
        if (mirror) u = (u < 0.5) ? 2.0*u : 2.0 - 2.0*u;
        const double uf = u * w - 0.5;
        const double vf = clamp(theta / M_PI, 0.0, 1.0) * h - 0.5;
        const double uf0 = std::floor(uf), vf0 = std::floor(vf);
        int u0 = int(uf0), u1 = u0 + 1;
        if (mirror) { u0 = clamp(u0, 0, w - 1); u1 = clamp(u1, 0, w - 1); }
        else { u0 %= w; if (u0 < 0) u0 += w; u1 = (w > 1) ? ((u0 + 1) % w) : 0; }
        return {u0, u1, int(vf0), int(vf0) + 1, uf - uf0, vf - vf0};
    }

    // HDR sky: linear radiance times sky_exposure, bilinear like sample().
    void sample_light(double theta, double phi, double out[3]) const {
        out[0] = out[1] = out[2] = 0.0;
        if (light.empty()) return;
        const Taps t = taps(theta, phi);
        auto at = [&](int u, int v) { return light.data() + 3*(size_t(clamp(v,0,h-1))*w + clamp(u,0,w-1)); };
        auto lp = [](double a, double b, double f) { return a + f*(b-a); };
        for (int k = 0; k < 3; ++k)
            out[k] = sky_exposure * lp(lp(at(t.u0,t.v0)[k], at(t.u1,t.v0)[k], t.fu),
                                       lp(at(t.u0,t.v1)[k], at(t.u1,t.v1)[k], t.fu), t.fv);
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
    static void sphere_wrap(double& theta, double& phi) {
        theta = std::fmod(theta, 2.0*M_PI);
        if (theta < 0.0) theta += 2.0*M_PI;
        if (theta > M_PI) { theta = 2.0*M_PI - theta; phi += M_PI; }
    }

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
        sphere_wrap(theta, phi);
        double pw = std::fmod(phi, 2.0*M_PI);
        if (pw < 0) pw += 2.0*M_PI;
        // Texel i covers [i, i+1)/w with its centre at (i + 0.5)/w: the convention
        // of the Metal sampler (repeat in u, clamp in v). Scaling by (w-1) instead
        // put CPU and GPU up to half a texel apart across the sky and left a
        // one-texel jump at phi = 2pi.
        double u = pw / (2.0*M_PI);
        if (mirror) u = (u < 0.5) ? 2.0*u : 2.0 - 2.0*u;   // 0 -> 1 -> 0 around the sky
        const double uf = u * w - 0.5;
        const double vf = clamp(theta / M_PI, 0.0, 1.0) * h - 0.5;
        const double uf0 = std::floor(uf), vf0 = std::floor(vf);
        int u0 = int(uf0), u1 = u0 + 1;
        if (mirror) {   // the turning points meet themselves, not the other edge
            u0 = clamp(u0, 0, w - 1); u1 = clamp(u1, 0, w - 1);
        } else {
            u0 %= w; if (u0 < 0) u0 += w;
            u1 = (w > 1) ? ((u0 + 1) % w) : 0;
        }
        const int v0 = int(vf0), v1 = v0 + 1;   // at() clamps v to the edge rows
        const double fu = uf - uf0, fv = vf - vf0;
        auto at=[&](int u,int v)->const uint8_t*{
            return px.data()+3*(clamp(v,0,h-1)*w+clamp(u,0,w-1));
        };
        auto lp=[](double a,double b,double t){return a+t*(b-a);};
        double R=lp(lp(at(u0,v0)[0],at(u1,v0)[0],fu),lp(at(u0,v1)[0],at(u1,v1)[0],fu),fv);
        double G=lp(lp(at(u0,v0)[1],at(u1,v0)[1],fu),lp(at(u0,v1)[1],at(u1,v1)[1],fu),fv);
        double B=lp(lp(at(u0,v0)[2],at(u1,v0)[2],fu),lp(at(u0,v1)[2],at(u1,v1)[2],fu),fv);
        return {(uint8_t)R,(uint8_t)G,(uint8_t)B};
    }
};
