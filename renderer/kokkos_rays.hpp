#pragma once
#include "ks_steps.hpp"
#include "ks_restart.hpp"
#include "../render_data.hpp"

namespace kt {
struct KerrRayKernel {
    KsFrame frame;
    double horizon_cut, observer_ut, orbit_sign;
    ColorParams colors;
    bool use_bl;

    KOKKOS_INLINE_FUNCTION double shift(double r, double pt, double pp, double frequency) const {
        const auto& g = frame.metric;
        const double omega = -g.keplerian_omega(r, orbit_sign);
        return g.frequency_shift(r,pt,pp,frequency,omega);
    }

    KOKKOS_INLINE_FUNCTION bool opaque(double r) const {
        return disk_alpha(r,frame.r_disk_in,frame.r_disk_out,colors) >= 1.-1e-9;
    }

    // BL primary rays and disk continuations share an iterative state machine.
    KOKKOS_INLINE_FUNCTION void trace_bl(GeoPixel& out, GeodesicState ray,
            double h, double frequency, bool primary) const {
        const auto& g = frame.metric;
        bool search = primary || disk_layer_count(colors) >= 2;
        bool skip = !primary && search;
        EquatorCrossings crossings(equator_side(ray.theta));
        Vec4d cache{};
        const auto& ctl = frame.controls;
        int remaining = ctl.max_steps;
        while (remaining-- > 0) {
            const auto prev = ray;
            int rejects = 0;
            double used;
            do {
                used = h;
                if (::adaptive_step(g,ray,h,frame.integrator,cache,ctl.tol)) break;
                if (!Kokkos::isfinite(h) || ++rejects > 64) {
                    if (primary) {
                        out.outcome = GEO_NUMERIC_FAILURE;
                        out.r = float(prev.r);
                    } else out._pad[1] = GEO_NUMERIC_FAILURE;
                    return;
                }
            } while (true);

            double disk_alpha = 2., radius = 0., phi = 0.;
            const auto plane = nearest_equator(prev.theta,ray.theta);
            const double q0 = prev.theta-plane.theta, q1 = ray.theta-plane.theta;
            if (search && (sign_change(q0,q1) || ::fmin(::fabs(q0),::fabs(q1)) < .35)) {
                double dr0,dt0,dr1,dt1,dp,dq,u;
                g.rhs_BL(prev.r,prev.theta,prev.pr,prev.ptheta,prev.pt,prev.pphi,dr0,dt0,dp,dq);
                g.rhs_BL(ray.r,ray.theta,ray.pr,ray.ptheta,ray.pt,ray.pphi,dr1,dt1,dp,dq);
                if (first_event_alpha_hermite(prev.theta,ray.theta,dt0,dt1,used,plane.theta,u,8,8)) {
                    if (skip) skip = false;
                    else {
                        radius = hermite_interp_scalar(prev.r,ray.r,dr0,dr1,used,u);
                        phi = prev.phi + u*(ray.phi-prev.phi) + plane.phi_shift;
                        if (radius >= frame.r_disk_in && radius <= frame.r_disk_out &&
                            !disk_gap(radius,phi,frame.r_disk_in,frame.r_disk_out,colors))
                            disk_alpha = u;
                    }
                }
            }
            double u;
            const auto event = first_ks_event(prev.r,ray.r,horizon_cut,frame.r_escape,disk_alpha,u);
            if (event == StepEvent::HORIZON) {
                if (primary) {
                    out.outcome = 2;
                    out.r = float(prev.r + u*(ray.r-prev.r));
                    if (colors.white_hole)
                        out.redshift = float(white_hole_redshift(prev,
                            prev.theta + u*(ray.theta-prev.theta), g, frequency));
                } else out._pad[1] = 2;
                return;
            }
            if (event == StepEvent::ESCAPE) {
                double theta, azimuth;
                ::sky_direction(g,ray,theta,azimuth);
                if (primary) {
                    out.outcome = 0;
                    out.r = float(frame.r_escape);
                    out.redshift = 1;
                } else out._pad[1] = 0;
                out.theta_esc = float(theta);
                out.phi_esc = float(azimuth);
                return;
            }
            if (event == StepEvent::DISK) {
                if (primary) {
                    out.outcome = 1;
                    out._pad[1] = 2;
                    out.r = float(radius);
                    out.phi_disk = float(phi);
                    out.redshift = float(shift(radius,ray.pt,ray.pphi,frequency));
                    out.ring_order = uint8_t(crossings.count > 255 ? 255 : crossings.count);
                    if (opaque(radius)) return;
                    primary = false;
                    if (disk_layer_count(colors) >= 2) {
                        ray = prev;
                        h = ::fmax(1e-10,used);
                        cache = Vec4d{};
                        crossings = EquatorCrossings(equator_side(prev.theta));
                        skip = true;
                        remaining = ctl.max_steps;
                        continue;
                    }
                } else {
                    out.second_hit = 1;
                    out.second_r = float(radius);
                    out.second_phi = float(phi);
                    out.second_redshift = float(shift(radius,ray.pt,ray.pphi,frequency));
                    const int order = out.ring_order + crossings.count;
                    out.second_ring_order = uint8_t(order > 255 ? 255 : order);
                    if (opaque(radius)) {
                        out._pad[1] = 2;
                        return;
                    }
                }
                // Restart beyond the final disk hit. Invalidate FSAL after interpolation.
                ray.r = prev.r + u*(ray.r-prev.r);
                ray.phi = phi - plane.phi_shift;
                ray.theta = plane.theta + (ray.theta >= prev.theta ? 1e-6 : -1e-6);
                ray.pr = prev.pr + u*(ray.pr-prev.pr);
                ray.ptheta = prev.ptheta + u*(ray.ptheta-prev.ptheta);
                h = ::fmax(1e-10,used*::fmax(1e-3,1.-u));
                cache = Vec4d{};
                search = false;
                remaining = ctl.max_steps;
            } else if (search) crossings.advance(equator_side(ray.theta));
        }
        if (primary) {
            out.outcome = GEO_STEP_LIMIT;
            out.r = float(ray.r);
        } else out._pad[1] = GEO_STEP_LIMIT;
    }

    template<RaySolverMode Mode>
    KOKKOS_INLINE_FUNCTION GeoPixel trace(int px, int py) const {
        if constexpr (Mode == RaySolverMode::STANDARD) return numerical(px,py);
        const auto ray = frame.initial_ray(px,py);
        const auto& g = frame.metric;
        const double frequency = -ray.pt*observer_ut;
        if constexpr (Mode == RaySolverMode::SEMI_ANALYTIC) {
            bool retry;
            double theta = 0.;
            auto result = try_separable(ray,g,frame.r_disk_in,frame.r_disk_out,frame.r_escape,
                frame.controls,&colors,frequency,orbit_sign,horizon_cut,retry,theta);
            if (retry) return numerical(px,py);
            if (colors.white_hole && result.out == Outcome::HORIZON)
                result.redshift = white_hole_redshift(ray, theta, g, frequency);
            GeoPixel pixel{};
            store_single_ray(result,pixel);
            return pixel;
        }
        double r = 0.;
        auto reason = elliptic_candidate(ray,g,horizon_cut,frame.r_disk_in,frame.r_disk_out,
                                          frame.r_escape,r);
        auto pixel = numerical(px,py);
        if (reason == EllipticFallbackReason::NONE && (pixel.outcome == 0 || pixel.outcome == 1)) {
            if (colors.palette == DiskPalette::BLACKBODY && !disk_translucent(colors)) {
                store_single_ray({Outcome::DISK_HIT,r,shift(r,ray.pt,ray.pphi,frequency)},pixel);
            } else reason = EllipticFallbackReason::DIRECT_OUTSIDE_DISK;
        }
        pixel._pad[0] = static_cast<uint8_t>(reason);
        return pixel;
    }

    KOKKOS_INLINE_FUNCTION GeoPixel numerical(int px, int py) const {
        const auto ray = frame.initial_ray(px, py);
        const auto& g = frame.metric;
        GeoPixel out{};
        out.magnif = out.coverage = 1;
        out.outcome = GEO_NUMERIC_FAILURE;
        if (use_bl) {
            trace_bl(out, ray, ::fmax(1e-10,frame.controls.step_init), -ray.pt*observer_ut, true);
            return out;
        }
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
            if (disk && disk_gap(hit.r, hit.phi, frame.r_disk_in, frame.r_disk_out, colors))
                disk = false;
            double alpha;
            const auto event = first_ks_event(r,next,horizon_cut,frame.r_escape,
                                              disk ? hit.alpha : 2.0,alpha);
            if (event == StepEvent::DISK) {
                out.outcome = 1;
                out._pad[1] = 2;
                out.r = float(hit.r);
                out.phi_disk = float(hit.phi);
                out.ring_order = uint8_t(crossings.count > 255 ? 255 : crossings.count);
                out.redshift = float(shift(hit.r,hit.pt,hit.pphi,frequency));
                if (!opaque(hit.r)) {
                    const bool search = disk_layer_count(colors) >= 2;
                    const double u = clamp01(alpha);
                    const double h = search ? used : used*::fmax(1e-3,1.-u);
                    trace_bl(out,disk_restart(g,before,s,u,search),::fmax(1e-10,h),frequency,false);
                }
                return out;
            }
            if (event == StepEvent::HORIZON) {
                out.outcome = 2;
                out.r = float(r + alpha*(next-r));
                if (colors.white_hole) {
                    double rb, theta, phi;
                    KS_to_BL_spatial(before.X + alpha*(s.X-before.X),
                                     before.Y + alpha*(s.Y-before.Y),
                                     before.Z + alpha*(s.Z-before.Z), g.a, rb, theta, phi);
                    out.redshift = float(white_hole_redshift(ray, theta, g, frequency));
                }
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

template<class Trace>
inline std::vector<GeoPixel> trace_tiles(int width, int height, const char* label, Trace trace) {
    using Exec = Kokkos::DefaultExecutionSpace;
    const int rows = std::min(64, height);
    std::vector<GeoPixel> output(size_t(width)*height);
    Kokkos::View<GeoPixel*, typename Exec::memory_space> tile("Ray geometry", size_t(width)*rows);
    Exec exec;
    const double start = get_time();
    for (int y = 0; y < height; y += rows) {
        const int nrows = std::min(rows, height-y);
        const size_t count = size_t(nrows)*width;
        Kokkos::parallel_for(label, Kokkos::RangePolicy<Exec>(exec,0,count),
            KOKKOS_LAMBDA(int i) {
                GeoPixel pixel{};
                trace(i%width, y+i/width, pixel);
                tile(i) = pixel;
            });
        auto target = host_view(output.data()+size_t(y)*width, count);
        Kokkos::deep_copy(exec,target,Kokkos::subview(tile,std::make_pair(size_t(0),count)));
        exec.fence();
        print_progress(y+nrows,height,get_time()-start);
    }
    std::cerr << "\n";
    return output;
}

// Boundary refinement needs only the selected pixels, in caller order.
template<class Trace>
inline std::vector<GeoPixel> trace_selected(int width, const std::vector<uint32_t>& indices, Trace trace) {
    using Exec = Kokkos::DefaultExecutionSpace;
    std::vector<GeoPixel> result(indices.size());
    if (indices.empty()) return result;
    const size_t capacity = std::min(indices.size(), size_t(width)*64);
    Kokkos::View<uint32_t*,typename Exec::memory_space> ids("Edge indices",capacity);
    Kokkos::View<GeoPixel*,typename Exec::memory_space> pixels("Edge rays",capacity);
    Exec exec;
    for (size_t base=0; base<indices.size(); base+=capacity) {
        const size_t n = std::min(capacity,indices.size()-base);
        const auto range = std::make_pair(size_t(0),n);
        Kokkos::deep_copy(exec,Kokkos::subview(ids,range),host_view(indices.data()+base,n));
        Kokkos::parallel_for("Selected rays", Kokkos::RangePolicy<Exec>(exec,0,n),
            KOKKOS_LAMBDA(int i) {
                GeoPixel pixel{};
                trace(ids(i)%width, ids(i)/width, pixel);
                pixels(i) = pixel;
            });
        Kokkos::deep_copy(exec,host_view(result.data()+base,n),Kokkos::subview(pixels,range));
        exec.fence();
    }
    return result;
}

template<RaySolverMode Mode>
inline std::vector<GeoPixel> launch_rays(KerrRayKernel kernel) {
    return trace_tiles(kernel.frame.camera.width, kernel.frame.camera.height,
        kernel.use_bl ? "KNdS BL rays" : "KNdS KS rays",
        KOKKOS_LAMBDA(int x, int y, GeoPixel& pixel) { pixel = kernel.trace<Mode>(x,y); });
}

inline std::vector<GeoPixel> launch_rays(KerrRayKernel kernel, RaySolverMode mode) {
    switch (mode) {
        case RaySolverMode::SEMI_ANALYTIC: return launch_rays<RaySolverMode::SEMI_ANALYTIC>(kernel);
        case RaySolverMode::ELLIPTIC_CLOSED: return launch_rays<RaySolverMode::ELLIPTIC_CLOSED>(kernel);
        default: return launch_rays<RaySolverMode::STANDARD>(kernel);
    }
}
} // namespace kt
