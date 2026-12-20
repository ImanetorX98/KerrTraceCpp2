#pragma once
#include "ks_steps.hpp"
#include "../render_data.hpp"

namespace kt {
inline bool needs_host_palette(const ColorParams& cp) {
    return cp.palette != DiskPalette::BLACKBODY || cp.disk_opacity < 1;
}

struct KerrRayKernel {
    KsFrame frame;
    double horizon_cut, observer_ut, orbit_sign;

    // Host-only palette callbacks are never captured by the device launch.
    KOKKOS_INLINE_FUNCTION GeoPixel trace(int px, int py,
                                         const KsPixelTracer* palette = nullptr) const {
        const auto ray = frame.initial_ray(px, py);
        const auto& g = frame.metric;
        GeoPixel out{};
        out.magnif = out.coverage = 1;
        out.outcome = GEO_NUMERIC_FAILURE;
        KSState s{};
        if (!init_ks_state(ray, g, s)) return out;
        const double frequency = -ray.pt * observer_ut;
        const auto& ctl = frame.controls;
        double h = ::fmax(ctl.step_init, 1e-10);
        double r = ks_radius(s.X,s.Y,s.Z,g.a);
        EquatorCrossings crossings(s.Z);
        KSRate fsal{};
        for (int step = 0; step < ctl.max_steps; ++step) {
            const KSState before = s;
            double used;
            int rejects = 0;
            while (true) {
                used = h;
                const bool accepted = frame.integrator == Integrator::DOPRI5
                    ? dopri5_step(g,s,h,fsal,ctl.tol)
                    : rk4_adaptive_ks(g,s,h,ctl.tol);
                if (accepted) break;
                if (!Kokkos::isfinite(h) || ++rejects > 64) {
                    out.r = float(r);
                    return out;
                }
            }
            const double next = ks_radius(s.X,s.Y,s.Z,g.a);
            if (!Kokkos::isfinite(next)) return out;
            DiskCrossing hit{};
            bool disk = disk_crossing(before,s,g,used,frame.r_disk_in,frame.r_disk_out,hit);
            KOKKOS_IF_ON_HOST((
                if (disk && palette && ks_disk_gap(hit, frame.r_disk_in, frame.r_disk_out,
                                                   palette->palette)) disk = false;
            ))
            double alpha;
            const auto event = first_ks_event(r,next,horizon_cut,frame.r_escape,
                                              disk ? hit.alpha : 2.0,alpha);
            if (event == StepEvent::DISK) {
                KOKKOS_IF_ON_HOST((
                    if (palette) {
                        store_single_ray(ks_disk_result(hit, crossings.count, before, s, used,
                            alpha, palette->metric, frequency, frame.r_disk_in, frame.r_disk_out,
                            frame.r_escape, frame.integrator, ctl, palette->palette), out);
                        return out;
                    }
                ))
                const double sq = ::sqrt(g.M);
                const double den = hit.r*::sqrt(hit.r) + orbit_sign*g.a*sq;
                const double omega = ::fabs(den) < 1e-14 ? 0.0 : orbit_sign*sq/den;
                out.outcome = 1;
                out._pad[1] = 2;
                out.r = float(hit.r);
                out.phi_disk = float(hit.phi);
                out.ring_order = uint8_t(crossings.count > 255 ? 255 : crossings.count);
                out.redshift = float(g.frequency_shift(hit.r,hit.pt,hit.pphi,frequency,omega));
                return out;
            }
            if (event == StepEvent::HORIZON) {
                out.outcome = 2;
                out.r = float(r + alpha*(next-r));
                return out;
            }
            if (event == StepEvent::ESCAPE) {
                double theta, phi;
                ks_sky_direction(g,s,theta,phi);
                out.outcome = 0;
                out.redshift = 1;
                out.theta_esc = float(theta);
                out.phi_esc = float(phi);
                out.r = float(ks_radius(before.X + alpha*(s.X-before.X),
                                        before.Y + alpha*(s.Y-before.Y),
                                        before.Z + alpha*(s.Z-before.Z),g.a));
                return out;
            }
            r = next;
            crossings.advance(s.Z);
        }
        out.outcome = GEO_STEP_LIMIT;
        out.r = float(r);
        return out;
    }
};

// Same KS loop, with host visibility and BL continuation at disk crossings.
inline std::vector<GeoPixel> launch_palette_rays(KerrRayKernel kernel, const KsPixelTracer& tracer) {
    using Host = Kokkos::DefaultHostExecutionSpace;
    const int width = kernel.frame.camera.width, height = kernel.frame.camera.height;
    std::vector<GeoPixel> output(size_t(width)*height);
    auto pixels = host_view(output.data(), output.size());
    Host host;
    const double start = get_time();
    for (int y = 0; y < height; y += 64) {
        const int end = std::min(y + 64, height);
        Kokkos::parallel_for("Kerr KS palette rays", Kokkos::RangePolicy<Host>(host,y*width,end*width),
            [=](int i) { pixels(i) = kernel.trace(i%width, i/width, &tracer); });
        host.fence();
        print_progress(end,height,get_time()-start);
    }
    std::cerr << "\n";
    return output;
}

inline std::vector<GeoPixel> launch_rays(KerrRayKernel kernel) {
    using Exec = Kokkos::DefaultExecutionSpace;
    const int width = kernel.frame.camera.width, height = kernel.frame.camera.height;
    const int rows = std::min(64, height);
    std::vector<GeoPixel> output(size_t(width)*height);
    Kokkos::View<GeoPixel*, typename Exec::memory_space> tile("KS rays", size_t(width)*rows);
    Exec exec;
    const double start = get_time();
    for (int y = 0; y < height; y += rows) {
        const int nrows = std::min(rows, height-y);
        const size_t count = size_t(nrows)*width;
        Kokkos::parallel_for("Kerr KS rays", Kokkos::RangePolicy<Exec>(exec,0,count),
            KOKKOS_LAMBDA(int i) {
                tile(i) = kernel.trace(i%width, y+i/width);
            });
        auto target = host_view(output.data()+size_t(y)*width, count);
        Kokkos::deep_copy(exec,target,Kokkos::subview(tile,std::make_pair(size_t(0),count)));
        exec.fence();
        print_progress(y+nrows,height,get_time()-start);
    }
    std::cerr << "\n";
    return output;
}
} // namespace kt
