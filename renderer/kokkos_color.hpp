#pragma once
#include "colorize.hpp"
#include <functional>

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

struct BeamFilter {
    const FootprintSample* taps;
    size_t count;

    KOKKOS_INLINE_FUNCTION bool valid(float a, float b, float c, float d) const {
        return count && (a || b || c || d) && Kokkos::isfinite(a) && Kokkos::isfinite(b)
            && Kokkos::isfinite(c) && Kokkos::isfinite(d);
    }

    KOKKOS_INLINE_FUNCTION double opacity(const GeoPixel& p, double opacity) const {
        return count && Kokkos::isfinite(p.coverage)
            ? opacity * palette_clamp(p.coverage,0.,1.) : opacity;
    }

    KOKKOS_INLINE_FUNCTION static RGB rounded(Light c) {
        return {uint8_t(palette_clamp(c.r+.5,0.,255.)), uint8_t(palette_clamp(c.g+.5,0.,255.)),
                uint8_t(palette_clamp(c.b+.5,0.,255.))};
    }

    template<class Sample>
    KOKKOS_INLINE_FUNCTION Light average(double x, double y, double ax, double ay,
                                          double bx, double by, Sample sample) const {
        Light sum{};
        for (size_t i=0; i<count; ++i) {
            const auto t = taps[i];
            const auto c = sample(x + t.s*.5*ax + t.t*.5*bx, y + t.s*.5*ay + t.t*.5*by);
            sum.r += t.w*c.r;
            sum.g += t.w*c.g;
            sum.b += t.w*c.b;
        }
        return sum;
    }
};

struct SkyTexture {
    SkyGrid grid;
    const uint8_t* photo;
    const float* hdr;
    double exposure;

    KOKKOS_INLINE_FUNCTION SkySample sample(double theta, double phi) const {
        double c[3];
        if (hdr) {
            grid.sample(hdr,theta,phi,c);
            return {{},{exposure*c[0],exposure*c[1],exposure*c[2]}};
        }
        grid.sample(photo,theta,phi,c);
        return {{uint8_t(c[0]),uint8_t(c[1]),uint8_t(c[2])},{}};
    }

    KOKKOS_INLINE_FUNCTION SkySample lookup(const GeoPixel& p, double opacity, BeamFilter filter) const {
        if ((!photo && !hdr) || !(p.outcome == 0 || p.outcome == 3 ||
            (p.outcome == 1 && p._pad[1] == 0 && opacity < 1.-1e-9))) return {};
        if (!Kokkos::isfinite(p.theta_esc) || !Kokkos::isfinite(p.phi_esc)) return {};
        if (!filter.valid(p.sky_dth_a,p.sky_dph_a,p.sky_dth_b,p.sky_dph_b))
            return sample(p.theta_esc,p.phi_esc);
        const Light sum = filter.average(p.theta_esc,p.phi_esc,p.sky_dth_a,p.sky_dph_a,
            p.sky_dth_b,p.sky_dph_b,[&](double theta, double phi) {
                const auto c = sample(theta,phi);
                return hdr ? c.hdr : Light{double(c.photo.r),double(c.photo.g),double(c.photo.b)};
            });
        return hdr ? SkySample{{},sum} : SkySample{BeamFilter::rounded(sum),{}};
    }
};

struct KsShading {
    ColorParams cp;
    double mass, spin, isco, rin, rout, flux;
    bool hdr;
    BeamFilter filter;

    KOKKOS_INLINE_FUNCTION Light shade(const GeoPixel& p, bool second) const {
        return palette_light(second ? p.second_r : p.r, second ? p.second_phi : p.phi_disk,
            second ? p.second_redshift : p.redshift, p.magnif, rin, rout, mass, spin, isco, cp, flux);
    }

    // Legacy RGB averages display bytes; radiance averages before tone mapping.
    KOKKOS_INLINE_FUNCTION Light filtered(const GeoPixel& p, bool bytes) const {
        return filter.average(p.r,p.phi_disk,p.fp_dr_a,p.fp_dphi_a,p.fp_dr_b,p.fp_dphi_b,
            [&](double r, double phi) {
                const Light l = palette_light(r,phi,p.redshift,p.magnif,rin,rout,mass,spin,isco,cp,flux);
                if (!bytes) return l;
                const RGB c = light_to_display(l,cp);
                return Light{double(c.r),double(c.g),double(c.b)};
            });
    }

    KOKKOS_INLINE_FUNCTION RGB colour(const GeoPixel& p, bool second) const {
        const RGB c = !second && filter.valid(p.fp_dr_a,p.fp_dphi_a,p.fp_dr_b,p.fp_dphi_b)
            ? BeamFilter::rounded(filtered(p,true)) : light_to_display(shade(p,second), cp);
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
        const double a = filter.opacity(p,palette_clamp(cp.disk_opacity, 0., 1.));
        const RGB first = colour(p,false);
        if (a >= 1.-1e-9) return first;
        const RGB second = p.second_hit ? colour(p,true) : RGB{};
        auto channel = [&](double f, double s, double b) {
            if (p.second_hit) {
                const double a2 = palette_clamp(cp.disk_opacity,0.,1.);
                b = a2*s + (1.-a2)*b;
            }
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
            const double a = filter.opacity(p,palette_clamp(cp.disk_opacity, 0., 1.));
            const Light f = filter.valid(p.fp_dr_a,p.fp_dphi_a,p.fp_dr_b,p.fp_dphi_b)
                ? filtered(p,false) : shade(p,false);
            sample.disk = {a*f.r,a*f.g,a*f.b};
            if (a >= 1.-1e-9) return sample;
            weight = 1.-a;
            if (p.second_hit) {
                const Light s = shade(p,true);
                const double a2 = palette_clamp(cp.disk_opacity,0.,1.);
                sample.disk.r += weight*a2*s.r;
                sample.disk.g += weight*a2*s.g;
                sample.disk.b += weight*a2*s.b;
                weight *= 1.-a2;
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

// The tap storage remains alive until the last device fence.
// Keep local host callback types out of the enclosing CUDA kernel template.
using RefineCallback = std::function<void(const KsShading&, const SkyTexture&, std::vector<RGB>&)>;
inline std::vector<RGB> colorize_ks(const std::vector<GeoPixel>& geo, int w, int h,
                                   const ColorParams& cp, const BackgroundImage& bg,
                                   const KGeoMeta& meta, std::vector<LightSample>* light_out,
                                   const BackgroundImage* bg_b = nullptr, bool bundles = false,
                                   const RefineCallback& refine = {}) {
    using Exec = Kokkos::DefaultExecutionSpace;
    if (w <= 0 || h <= 0 || geo.size() != size_t(w)*h)
        throw std::invalid_argument("Invalid KS shading geometry");
    const double spin = disk_orbit_spin(meta.a_bh, cp.disk_sense);
    const auto pattern = bundles && cp.bundle_filter
        ? make_footprint_pattern(cp.bundle_filter_rings,cp.bundle_filter_sigma)
        : std::vector<FootprintSample>{};
    const auto taps = sky_storage<Exec>(pattern,pattern.size());
    const KsShading shader{cp,meta.M_bh,spin,meta.r_isco,meta.r_disk_in,meta.r_disk_out,
        disk_flux_reference(meta.r_isco,meta.r_disk_out,spin,cp),bg.hdr,{taps.data(),taps.size()}};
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
            const SkySample sky = source.lookup(rays(i),
                shader.filter.opacity(rays(i),shader.cp.disk_opacity),shader.filter);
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
    // Refine while the texture and filter views still own their device storage.
    if (refine) refine(shader,texture,image);
    return image;
}
// Keep one accumulator per boundary pixel. No K*K geometry buffer or
// intermediate sub-ray transfers; samples follow the CPU summation order.
template<RaySolverMode Mode, class Tracer>
inline void refine_boundary_samples(const std::vector<uint32_t>& boundary, int width, int k,
        const Tracer& tracer, const KsShading& shading, const SkyTexture& sky,
        std::vector<RGB>& image, std::vector<LightSample>* light_out) {
    using Exec = Kokkos::DefaultExecutionSpace;
    const auto ids = sky_storage<Exec>(boundary,boundary.size());
    const bool linear = shading.cp.radiance && !shading.cp.ring_tint;
    const bool retain = linear && light_out;
    if (boundary.empty()) return;
    Kokkos::View<RGB*> rgb("Ring colour",boundary.size());
    Kokkos::View<LightSample*> light("Ring light",retain ? boundary.size() : 0);
    Kokkos::parallel_for("Boundary refinement", Kokkos::RangePolicy<Exec>(0,boundary.size()),
        KOKKOS_LAMBDA(int n) {
            const int x = ids(n)%width, y = ids(n)/width;
            LightSample sum{};
            const double gamma = palette_max(shading.cp.gamma,1e-6);
            for (int j=0; j<k; ++j) for (int i=0; i<k; ++i) {
                auto ray = tracer;
                GeoPixel pixel{};
                if constexpr (std::is_same_v<Tracer,BundlePixelTracer>) {
                    ray.ox = ray.ox + (i+.5)/k - .5;
                    ray.oy = ray.oy + (j+.5)/k - .5;
                    ray(x,y,pixel);
                } else {
                    ray.frame.offset_x = ray.frame.offset_x + (i+.5)/k - .5;
                    ray.frame.offset_y = ray.frame.offset_y + (j+.5)/k - .5;
                    pixel = ray.template trace<Mode>(x,y);
                }
                const auto background = sky.lookup(pixel,
                    shading.filter.opacity(pixel,shading.cp.disk_opacity),shading.filter);
                if (linear) {
                    sum.add(shading.radiance(pixel,background),1.0/(k*k));
                } else {
                    const auto c = shading.display(pixel,background);
                    sum.sky[0] += sky_linear(c.r,gamma);
                    sum.sky[1] += sky_linear(c.g,gamma);
                    sum.sky[2] += sky_linear(c.b,gamma);
                }
            }
            if (!linear)
                for (int c=0;c<3;++c) sum.sky[c] /= k*k;
            rgb(n) = display_light(sum,shading.cp);
            if (retain) light(n) = sum;
        });
    const auto colors = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},rgb);
    const auto samples = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},light);
    for (size_t n=0; n<boundary.size(); ++n) {
        image[boundary[n]] = colors(n);
        if (retain) (*light_out)[boundary[n]] = samples(n);
    }
}

inline void refine_boundaries(const std::vector<uint32_t>& boundary, const KndsFrameSetup& setup,
        CoordinateChart chart, RaySolverMode mode, Integrator method, bool bundles,
        const KsShading& shading, const SkyTexture& sky, int k, bool rings,
        std::vector<RGB>& image, std::vector<LightSample>* light_out) {
    if (boundary.empty()) return;
    using Exec = Kokkos::DefaultExecutionSpace;
    const auto& cp = *setup.cp_ptr;
    const auto& g = setup.g;
    const auto& cam = setup.cam;
    std::cerr << (rings ? "Kokkos ring refinement: " : "Kokkos beam refinement: ")
              << Exec::name() << " " << boundary.size() << " pixels, " << k << "x" << k << "\n";
    if (bundles) {
        const BundlePixelTracer beam{setup,{cp,setup.r_disk_in,setup.r_disk_out}};
        return refine_boundary_samples<RaySolverMode::STANDARD>(boundary,cam.width,k,beam,shading,sky,image,light_out);
    }
    const KsPixelTracer tracer{setup,mode == RaySolverMode::SEMI_ANALYTIC ? Integrator::RK4_DOUBLING : method};
    const KerrRayKernel kernel{tracer.frame,g.r_horizon()*1.03,g.static_observer_ut(cam.r_obs,cam.theta_obs),
        g.orbit_sign(),cp,resolve_runtime_chart_cpu(chart,g.Lambda,false)==CoordinateChart::BL};
    if (mode == RaySolverMode::SEMI_ANALYTIC)
        return refine_boundary_samples<RaySolverMode::SEMI_ANALYTIC>(boundary,cam.width,k,kernel,shading,sky,image,light_out);
    if (mode == RaySolverMode::ELLIPTIC_CLOSED)
        return refine_boundary_samples<RaySolverMode::ELLIPTIC_CLOSED>(boundary,cam.width,k,kernel,shading,sky,image,light_out);
    refine_boundary_samples<RaySolverMode::STANDARD>(boundary,cam.width,k,kernel,shading,sky,image,light_out);
}
} // namespace kt
