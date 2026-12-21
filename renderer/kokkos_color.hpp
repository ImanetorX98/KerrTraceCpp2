#pragma once
#include "colorize.hpp"

namespace kt {

struct SkySample {
    RGB photo{};
    Light hdr{};
};

// Borrow host storage until the final fence, or own one device copy per pass.
template<class Exec, class T>
inline auto sky_storage(const std::vector<T>& data, size_t count) {
    auto src = host_view(data.data(), count);
    if constexpr (Kokkos::SpaceAccessibility<Exec,Kokkos::HostSpace>::accessible) {
        return src;
    } else {
        Kokkos::View<T*,typename Exec::memory_space> dst(
            Kokkos::view_alloc(Kokkos::WithoutInitializing,"KS sky"),count);
        if (count) Kokkos::deep_copy(dst,src);
        return dst;
    }
}

struct SkyTexture {
    SkyGrid grid;
    const uint8_t* photo;
    const float* hdr;
    double exposure;

    KOKKOS_INLINE_FUNCTION SkySample lookup(const GeoPixel& p, double opacity) const {
        if ((!photo && !hdr) || !(p.outcome == 0 || p.outcome == 3 ||
            (p.outcome == 1 && p._pad[1] == 0 && opacity < 1.-1e-9))) return {};
        if (!Kokkos::isfinite(p.theta_esc) || !Kokkos::isfinite(p.phi_esc)) return {};
        double c[3];
        if (hdr) {
            grid.sample(hdr,p.theta_esc,p.phi_esc,c);
            return {{},{exposure*c[0],exposure*c[1],exposure*c[2]}};
        }
        grid.sample(photo,p.theta_esc,p.phi_esc,c);
        return {{uint8_t(c[0]),uint8_t(c[1]),uint8_t(c[2])},{}};
    }
};

struct KsShading {
    ColorParams cp;
    double mass, spin, isco, rin, rout, flux;
    bool hdr;

    KOKKOS_INLINE_FUNCTION Light shade(const GeoPixel& p, bool second) const {
        return palette_light(second ? p.second_r : p.r, second ? p.second_phi : p.phi_disk,
            second ? p.second_redshift : p.redshift, p.magnif, rin, rout, mass, spin, isco, cp, flux);
    }

    KOKKOS_INLINE_FUNCTION RGB colour(const GeoPixel& p, bool second) const {
        const RGB c = light_to_display(shade(p,second), cp);
        return cp.ring_tint ? ring_tint_colour(c, second ? p.second_ring_order : p.ring_order) : c;
    }

    // Legacy rendering composites display bytes, not linear radiance.
    KOKKOS_INLINE_FUNCTION RGB display(const GeoPixel& p, const SkySample& sky) const {
        const auto status = p.outcome == 1 ? p._pad[1] : p.outcome;
        if (status >= GEO_STEP_LIMIT) return failure_color(status);
        if (p.outcome == 2 && cp.white_hole)
            return light_to_display(white_hole_light(p.redshift,cp),cp);
        const RGB bg = hdr ? light_to_display(sky.hdr, cp) : sky.photo;
        if (p.outcome != 1) return bg;
        const double a = palette_clamp(cp.disk_opacity, 0., 1.);
        const RGB first = colour(p,false);
        if (a >= 1.-1e-9) return first;
        const RGB second = p.second_hit ? colour(p,true) : RGB{};
        auto channel = [&](double f, double s, double b) {
            if (p.second_hit) b = a*s + (1.-a)*b;
            return uint8_t(palette_clamp(a*f + (1.-a)*b, 0., 255.));
        };
        return {channel(first.r,second.r,bg.r), channel(first.g,second.g,bg.g),
                channel(first.b,second.b,bg.b)};
    }

    KOKKOS_INLINE_FUNCTION LightSample radiance(const GeoPixel& p, const SkySample& sky) const {
        LightSample sample{};
        const auto status = p.outcome == 1 ? p._pad[1] : p.outcome;
        if (status >= GEO_STEP_LIMIT) {
            sample.sky[0] = 1.;
            sample.sky[2] = status == GEO_STEP_LIMIT ? 1. : 0.;
            return sample;
        }
        if (p.outcome == 2 && cp.white_hole) {
            sample.disk = white_hole_light(p.redshift,cp);
            return sample;
        }
        double weight = 1.;
        if (p.outcome == 1) {
            const double a = palette_clamp(cp.disk_opacity, 0., 1.);
            const Light f = shade(p,false);
            sample.disk = {a*f.r,a*f.g,a*f.b};
            if (a >= 1.-1e-9) return sample;
            weight = 1.-a;
            if (p.second_hit) {
                const Light s = shade(p,true);
                sample.disk.r += weight*a*s.r;
                sample.disk.g += weight*a*s.g;
                sample.disk.b += weight*a*s.b;
                weight *= 1.-a;
            }
        }
        if (hdr) {
            sample.disk.r += weight*sky.hdr.r;
            sample.disk.g += weight*sky.hdr.g;
            sample.disk.b += weight*sky.hdr.b;
        } else {
            const double gamma = palette_max(cp.gamma,1e-6);
            sample.sky[0] = weight*sky_linear(sky.photo.r,gamma);
            sample.sky[1] = weight*sky_linear(sky.photo.g,gamma);
            sample.sky[2] = weight*sky_linear(sky.photo.b,gamma);
        }
        return sample;
    }
};

// Single rays have unit coverage and no footprint.
inline std::vector<RGB> colorize_ks(const std::vector<GeoPixel>& geo, int w, int h,
                                   const ColorParams& cp, const BackgroundImage& bg,
                                   const KGeoMeta& meta, std::vector<LightSample>* light_out,
                                   const BackgroundImage* bg_b = nullptr) {
    using Exec = Kokkos::DefaultExecutionSpace;
    if (w <= 0 || h <= 0 || geo.size() != size_t(w)*h)
        throw std::invalid_argument("Invalid KS shading geometry");
    const double spin = disk_orbit_spin(meta.a_bh, cp.disk_sense);
    const KsShading shader{cp,meta.M_bh,spin,meta.r_isco,meta.r_disk_in,meta.r_disk_out,
        disk_flux_reference(meta.r_isco,meta.r_disk_out,spin,cp),bg.hdr};
    const bool linear = cp.radiance && !cp.ring_tint;
    const bool retain = linear && light_out;
    if (retain) light_out->resize(geo.size());
    std::vector<RGB> image(geo.size());
    const size_t capacity = size_t(w)*std::min(h,64);
    Kokkos::View<GeoPixel*> rays("KS geometry",capacity);
    // Keep owning views alive until the last tile has completed. With no
    // secondary sky, reuse A without copying or uploading it twice.
    const auto validate = [](const BackgroundImage& sky) {
        const size_t count = sky.hdr ? sky.light.size() : sky.px.size();
        if (count && (sky.w <= 0 || sky.h <= 0 || count != size_t(sky.w)*sky.h*3))
            throw std::invalid_argument("Invalid background dimensions");
        return count;
    };
    const bool separate = bg_b && !bg_b->px.empty();
    const auto& b = separate ? *bg_b : bg;
    const size_t count = validate(bg), count_b = separate ? validate(b) : 0;
    const auto photo = sky_storage<Exec>(bg.px,bg.hdr ? 0 : count);
    const auto hdr = sky_storage<Exec>(bg.light,bg.hdr ? count : 0);
    const auto photo_b = sky_storage<Exec>(b.px,b.hdr ? 0 : count_b);
    const auto hdr_b = sky_storage<Exec>(b.light,b.hdr ? count_b : 0);
    const SkyTexture texture{bg.grid(),photo.size() ? photo.data() : nullptr,
                             hdr.size() ? hdr.data() : nullptr,bg.sky_exposure};
    const SkyTexture texture_b{b.grid(),photo_b.size() ? photo_b.data() : nullptr,
                               hdr_b.size() ? hdr_b.data() : nullptr,b.sky_exposure};
    Kokkos::View<RGB*> rgb("KS RGB",capacity);
    Kokkos::View<LightSample*> light("KS radiance",retain ? capacity : 0);
    Exec exec;
    std::cerr << "Kokkos phase 2: " << Exec::name() << (linear ? " radiance" : " RGB") << "\n";
    for (size_t base=0; base<geo.size(); base+=capacity) {
        const size_t n = std::min(capacity,geo.size()-base);
        const auto range = std::make_pair(size_t(0),n);
        Kokkos::deep_copy(exec,Kokkos::subview(rays,range),host_view(geo.data()+base,n));
        Kokkos::parallel_for("KS shading",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(int i) {
            const auto& source = separate && rays(i).outcome == 3 ? texture_b : texture;
            const SkySample sky = source.lookup(rays(i),shader.cp.disk_opacity);
            auto active = shader;
            active.hdr = source.hdr != nullptr;
            if (linear) {
                const LightSample s = active.radiance(rays(i),sky);
                rgb(i) = display_light(s,shader.cp);
                if (retain) light(i) = s;
            } else rgb(i) = active.display(rays(i),sky);
        });
        Kokkos::deep_copy(exec,host_view(image.data()+base,n),Kokkos::subview(rgb,range));
        if (retain)
            Kokkos::deep_copy(exec,host_view(light_out->data()+base,n),Kokkos::subview(light,range));
        exec.fence();
    }
    return image;
}
} // namespace kt
