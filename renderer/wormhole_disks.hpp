#pragma once
#include "tracer_wormhole.hpp"
#include "colorize.hpp"
#include "pixel_tracers.hpp"

// Thin emitters in a plane through the centre, the equator unless tilted.
// Speeds are prescribed relative to local ZAMOs, not Kerr circular orbits.
// Without spin a tilted disk is the equatorial one, rotated. With spin it is a
// snapshot: frame dragging would make it precess, which is not modelled.

// Photon energy seen by a disk element at `hit`, per unit energy at the camera:
// u = gamma [e_0 + v t], e_0 the ZAMO and t = n x x the tangent to the orbit
// about the disk's normal n. p is past-directed, hence positive for a real hit.
static KT_RAY_INLINE double wormhole_emitter_energy(const WormholeState& hit, const DnegParams& p,
                                                    const WormholeRotation& plane, double v) {
    const double r = p.teo ? teo_profile(hit.l,p.rho).r : dneg_profile(hit.l,p).r;
    // Teo has K = N; DNEG has K = 1 and, with a mass, its own lapse.
    const TeoPotentials f = p.teo ? teo_fields(r,hit.theta,p) : TeoPotentials{dneg_lapse(r,p),p.drag ? p.drag->at(hit.l) : 0.,0};
    const double R = p.teo ? r*f.N : r;
    const double st = ::sin(hit.theta), ct = ::cos(hit.theta),
                 sp = ::sin(hit.phi),   cp = ::cos(hit.phi);
    const double nx = plane.m[2], ny = plane.m[5], nz = plane.m[8];
    // n x x along e_theta and e_phi.
    const double t_theta = ny*cp - nx*sp;
    const double t_phi = nz*st - ct*(nx*cp + ny*sp);
    const double s = ::fabs(st) > 1e-10 ? st : (st < 0 ? -1e-10 : 1e-10);
    // DNEG without spin stores E > 0, unlike the signed E of the rotating ones.
    const double zamo = ((p.teo || p.drag ? -hit.E : hit.E) + f.omega*hit.L)/f.N;
    return (zamo + v*(t_theta*hit.p_theta + t_phi*hit.L/s)/R)/::sqrt(1-v*v);
}

// Flux of a steady thin disk on the circular orbits of DNEG with a mass (Page &
// Thorne 1974, for ds^2 = -N^2 dt^2 + dl^2 + r^2 dphi^2, zero torque at r_in):
//   F = Mdot/(4 pi N r) (-dOmega/dl)/(E - Omega L)^2 int_in (E - Omega L) dL,
// with Omega = N sqrt(m/r^3), E - Omega L = N sqrt(1 - m/r), L^2 = m r^2/(r - m).
// Returned for Mdot = 1. The integral does not depend on r(l) and is tabulated;
// r' = dr/dl enters as a factor, the annulus being longer than dr.
// l > 0 at areal radius r (r >= rho).
static double dneg_l(double r, const DnegParams& p) {
    double lo = std::fabs(p.a), hi = lo+p.rho;
    while (dneg_profile(hi,p).r < r) hi = 2*hi+r;
    for (int k=0;k<100;++k) {
        const double mid = (lo+hi)/2;
        (dneg_profile(mid,p).r < r ? lo : hi) = mid;
    }
    return (lo+hi)/2;
}

// A circular orbit at l, for an observer at rest far away on its own side.
struct DnegOrbit {
    double v, Omega, E, L;
    DnegOrbit(double l, double sense, const DnegParams& p) {
        const auto [r,rp] = dneg_profile(l,p);
        const double N = dneg_lapse(r,p), w = p.drag ? p.drag->local(l) : 0;
        v = dneg_orbit_speed(r,rp,sense,p);
        const double gamma = 1/std::sqrt(1-v*v);   // NaN: no timelike orbit
        Omega = w+N*v/r;
        L = gamma*v*r;
        E = gamma*(N+w*v*r);
    }
};

// Inner edge of the stable orbits, or the throat if they reach it: the largest
// radius where |L| stops falling inwards or the orbit is no longer timelike.
static double dneg_stable_edge(int side, double sense, const DnegParams& p) {
    if (!p.drag) return std::max(dneg_isco(p),p.rho);
    const double sign = side ? -1 : 1;
    const auto stable = [&](double r) {
        const double h = 1e-5*r;
        const double in = std::fabs(DnegOrbit(sign*dneg_l(std::max(r-h,p.rho*(1+1e-12)),p),sense,p).L);
        const double out = std::fabs(DnegOrbit(sign*dneg_l(r+h,p),sense,p).L);
        return out > in;   // false for NaN
    };
    const int n = 4000;
    const double top = 40*(p.rho+p.mass)*(1+std::fabs(p.drag->J)), step = std::log(top/p.rho)/n;
    double good = top;
    for (int i=n-1;i>=1;--i) {
        const double r = p.rho*std::exp(i*step);
        if (stable(r)) { good = r; continue; }
        double bad = r;
        for (int k=0;k<40;++k) { const double mid = (good+bad)/2; (stable(mid) ? good : bad) = mid; }
        return good;
    }
    return p.rho;
}

struct WormholeFlux {
    double m = 0, inner = 1, log_step = 1, peak = 1;
    bool spinning = false;           // `integral` then holds the flux itself
    std::vector<double> integral;

    // With spin nothing is in closed form: the same expression from the orbits
    // themselves, midpoint rule for int (E - Omega L) dL and central differences.
    void build_spinning(const DnegParams& p, int side, double sense) {
        const int n = int(integral.size())-1;
        const double sign = side ? -1 : 1;
        spinning = true;
        peak = 0;
        double sum = 0;
        for (int i=1;i<=n;++i) {
            const double l0 = dneg_l(inner*std::exp((i-1)*log_step),p), l1 = dneg_l(inner*std::exp(i*log_step),p);
            const int parts = 4;
            for (int k=0;k<parts;++k) {
                const double u0 = l0+(l1-l0)*k/parts, u1 = l0+(l1-l0)*(k+1)/parts;
                const DnegOrbit mid(sign*(u0+u1)/2,sense,p);
                sum += (mid.E-mid.Omega*mid.L)*(DnegOrbit(sign*u1,sense,p).L-DnegOrbit(sign*u0,sense,p).L);
            }
            const double h = std::min(1e-4*l1,0.25*(l1-dneg_l(inner,p)));
            const double slope = (DnegOrbit(sign*(l1+h),sense,p).Omega-DnegOrbit(sign*(l1-h),sense,p).Omega)/(2*h);
            const DnegOrbit at(sign*l1,sense,p);
            const double r = dneg_profile(l1,p).r, free = at.E-at.Omega*at.L;
            const double F = -slope*sum/(4*M_PI*dneg_lapse(r,p)*r*free*free);
            integral[size_t(i)] = std::isfinite(F) && F>0 ? F : 0;
            peak = std::max(peak,integral[size_t(i)]);
        }
        if (!(peak>0)) peak = 1;
    }

    WormholeFlux() = default;
    WormholeFlux(const DnegParams& p, double r_in, double r_out, int side = 0, double sense = 1)
        : m(p.mass), inner(r_in), integral(4097) {
        const int n = int(integral.size())-1;
        log_step = std::log(r_out/r_in)/n;
        if (p.drag) { build_spinning(p,side,sense); return; }
        const auto f = [&](double r) {   // (E - Omega L) dL/dr
            return 0.5*std::sqrt(m/r)*std::exp(-m/r)*(r-2*m)/(r-m);
        };
        peak = 0;
        double l = std::fabs(p.a);
        for (int i=0;i<=n;++i) {
            const double r = r_in*std::exp(i*log_step);
            if (i>0) {   // Simpson in log r
                const double a = r_in*std::exp((i-1)*log_step), c = r_in*std::exp((i-.5)*log_step);
                integral[i] = integral[i-1] + log_step/6*(a*f(a)+4*c*f(c)+r*f(r));
            }
            // l(r) by bisection from the previous radius; r grows with l.
            double lo = l, hi = l+1;
            while (dneg_profile(hi,p).r < r) hi += hi-l;
            for (int k=0;k<60;++k) {
                const double mid = (lo+hi)/2;
                (dneg_profile(mid,p).r < r ? lo : hi) = mid;
            }
            l = lo;
            peak = std::max(peak,(*this)(r,dneg_profile(l,p).r_prime));
        }
    }
    double operator()(double r, double r_prime) const {
        const double x = std::log(r/inner)/log_step;
        if (!(x>0)) return 0;
        const size_t i = std::min(size_t(x),integral.size()-2);
        const double w = std::min(x-double(i),1.0);
        const double sum = integral[i]+w*(integral[i+1]-integral[i]);
        if (spinning) return sum;
        const double lapse = std::exp(-m/r);
        return std::fabs(r_prime)*std::sqrt(m/r)/(r*r)*(1.5/r-m/(r*r))
               /(4*M_PI*lapse*lapse*(1-m/r))*sum;
    }
};

/// Angular speed of a disk's gas about its own normal, for an observer at rest far away
/// on its side; `tilt` is the cosine of the tilt.
static KT_RAY_INLINE double wormhole_disk_omega(double r, double v, double drag, double tilt, const DnegParams& p) {
    return drag*tilt+(p.teo ? 1. : dneg_lapse(r,p))*v/r;
}

// DiskFlow::RENEW: three copies of the texture, each sheared for one lifetime about the
// middle of it, when it is whole, and seen with the weight (1+cos)/3, zero when it is
// replaced by another turned at random. Three weights a third of a life apart add up
// to 1, and their squares to 1/2: neither the light nor the contrast pulsates.
struct DiskPatch { double weight, age, turn; };
static KT_RAY_INLINE DiskPatch disk_patch(int k, double time, double life) {
    const double x = time/life+k/3., birth = ::floor(x), t = x-birth-0.5;
    const double seed = ::sin(12.9898*birth+78.233*k)*43758.5453;
    return {(1+::cos(2*M_PI*t))/3, t*life, 2*M_PI*(seed-::floor(seed))};
}

struct WormholeMaterial {
    WormholeDisk disk;
    double life = 1;        // RENEW: of a patch, one turn of the inner edge
    double rigid = 0;       // RIGID: angular speed, that of the middle of the disk
    ColorParams cp;
    double flux;
    WormholeRotation plane;
    WormholeFlux orbit_flux;
    explicit WormholeMaterial(const WormholeDisk& d, const DnegParams& p = DnegParams{}, int side = 0)
        : disk(d), cp{}, flux(1), plane(wormhole_tilt(d.tilt,d.tilt_azimuth)) {
        cp.palette = d.palette;
        cp.temp_scale = d.temperature / 6500.;
        cp.disk_brightness = d.brightness;
        cp.disk_rings = d.rings;
        cp.disk_sectors = d.sectors;
        cp.disk_sigma = d.sigma;
        // The mean of RENEW's patches has 1/sqrt(2) of the contrast of one.
        cp.interstellar_turbulence_strength = d.turbulence*(d.flow==DiskFlow::RENEW ? std::sqrt(2.) : 1.);
        cp.interstellar_physical_profile = false;
        cp.interstellar_omega0 = 0;
        cp.interstellar_edge_transparency = 0.02;
        if (d.enabled && d.derived_flux) {
            // The palettes keep their texture; their own radial profile becomes 1.
            orbit_flux = WormholeFlux(p,d.inner,d.outer,side,d.speed);
            cp.interstellar_physical_profile = true;
            cp.radial_term_zero_torque = cp.radial_term_r3_decay = false;
            cp.interstellar_inner_taper_scale = 0;
        }
        if (d.enabled) flux = disk_flux_reference(d.inner,d.outer,0,cp);
        if (d.enabled && d.flow!=DiskFlow::WIND) {
            const auto turning = [&](double r) {
                const double sign = side ? -1 : 1, l = p.teo ? 0 : sign*dneg_l(std::max(r,p.rho*(1+1e-9)),p);
                const double drag = p.teo ? 2*p.spin*p.rho*p.rho/(r*r*r) : p.drag ? p.drag->local(l) : 0;
                const double v = d.circular && p.drag ? dneg_orbit_speed(r,dneg_profile(l,p).r_prime,d.speed,p)
                                                      : d.speed*std::sqrt(d.inner/r);
                return wormhole_disk_omega(r,v,drag,plane.m[8],p);
            };
            rigid = turning(std::sqrt(d.inner*d.outer));
            life = 2*M_PI/std::max(1e-9,std::fabs(turning(d.inner)));
        }
    }
};

// Circular geodesics instead of a chosen speed: v = sqrt(m/r), so the disk's own
// v = speed sqrt(inner/r) with speed = sqrt(m/inner), keeping the sense of `speed`.
// The inner edge is the ISCO, r = 2m, unless the disk is asked to start farther out.
// With spin the speed is not of that form: `speed` then only reports its value at the
// edge, and each hit asks dneg_orbit_speed.
static void wormhole_circular_orbits(WormholeDisk& d, const DnegParams& p, int side = 0) {
    d.circular = true;
    if (!p.drag) {
        d.inner = std::max(d.inner, dneg_isco(p));
        d.speed = std::copysign(std::sqrt(p.mass/d.inner), d.speed);
        return;
    }
    d.inner = std::max(d.inner, dneg_stable_edge(side,d.speed,p));
    if (d.inner > p.rho) d.speed = DnegOrbit((side ? -1 : 1)*dneg_l(d.inner,p),d.speed,p).v;
}

struct WormholeLayers {
    const WormholeMaterial* sides;
    double time;
    Light light{};
    double remaining = 1;
    double doppler = 1;   // of the camera's own motion, see WormholeCamera::velocity

    KT_RAY_INLINE void reset() { light = {}; remaining = 1; }

    // Height over the disk's plane, over r.
    static KT_RAY_INLINE double height(const WormholeState& s, const WormholeRotation& plane) {
        const double z = ::cos(s.theta);
        if (plane.identity) return z;
        return ::sin(s.theta)*(plane.m[2]*::cos(s.phi)+plane.m[5]*::sin(s.phi)) + plane.m[8]*z;
    }

    KT_RAY_INLINE bool active() const { return sides[0].disk.enabled || sides[1].disk.enabled; }

    // The two disks lie in different planes: a step through the throat can cross
    // both, and the ray meets the side it comes from first.
    KT_RAY_INLINE bool cross(const WormholeState& from, const WormholeState& to,
                             double step, const DnegParams& p) {
        const int first = from.l<0 ? 1 : 0;
        return cross_side(first,from,to,step,p) || cross_side(1-first,from,to,step,p);
    }
    /// The same between the fractions a and b of a DNEG step.
    KT_RAY_INLINE bool cross(DnegStep& step, const WormholeState& from, double a,
                             const WormholeState& to, double b, const DnegParams& p) {
        const int first = from.l<0 ? 1 : 0;
        return cross_side(first,step,from,a,to,b,p) || cross_side(1-first,step,from,a,to,b,p);
    }

    KT_RAY_INLINE bool cross_side(int side, DnegStep& step, const WormholeState& from, double a,
                                  const WormholeState& to, double b, const DnegParams& p) {
        const auto& m = sides[side];
        if (!m.disk.enabled || m.disk.opacity<=0 || (side ? from.l>=0 && to.l>=0 : from.l<0 && to.l<0))
            return false;
        // B's disk lives in B's frame. phi enters no equation of motion, so from
        // here on it can simply be B's azimuth.
        const auto own = [&](WormholeState s) {
            if (side==1 && p.drag) s.phi = s.phi_b;
            return s;
        };
        const auto above = [&](const WormholeState& s) { return height(own(s),m.plane); };
        const double z0 = above(from), z1 = above(to);
        if ((z0<0)==(z1<0) || ::fabs(z0-z1)<1e-14) return false;
        return shade(side,own(step.state(step.root(a,z0,b,z1,above))),p);
    }

    // Between the ends of an RK4 step: Teo.
    KT_RAY_INLINE bool cross_side(int side, const WormholeState& from, const WormholeState& to,
                                  double step, const DnegParams& p) {
        const auto& m = sides[side];
        if (!m.disk.enabled || m.disk.opacity<=0) return false;
        const double z0 = height(from,m.plane), z1 = height(to,m.plane);
        if ((z0<0)==(z1<0) || ::fabs(z0-z1)<1e-14) return false;
        // Refine from the accepted step's start, not a linear interpolation
        // of phi near the poles. Match the integrator's two half steps.
        double lo = 0, hi = step;
        WormholeState hit = from;
        for (int i=0;i<22;++i) {
            double mid = (lo+hi)*0.5;
            hit = from;
            rk4_step_wormhole(p,hit,mid*0.5);
            rk4_step_wormhole(p,hit,mid*0.5);
            if ((height(hit,m.plane)<0)==(z0<0)) lo=mid;
            else hi=mid;
        }
        return shade(side,hit,p);
    }

    /// The disk's light at radius r and phase phi of the texture; false in a gap of it.
    static KT_RAY_INLINE bool texture(const WormholeMaterial& m, const WormholeState& hit, double r,
                                      double phi, double g, const DnegParams& p, Light& c) {
        const auto& d = m.disk;
        if (kt::disk_gap(r,phi,d.inner,d.outer,m.cp)) return false;
        if (d.derived_flux) {
            // Bolometric g^4 F; T = T_peak (F/F_peak)^(1/4), so `temperature` is the hottest ring's.
            const double F = m.orbit_flux(r,dneg_profile(hit.l,p).r_prime)/m.orbit_flux.peak;
            const RGB tint = blackbody(d.temperature*::sqrt(::sqrt(F))*g);
            const double I = F*(d.palette==DiskPalette::BLACKBODY ? d.brightness*g*g*g*g : 1.);
            c = d.palette==DiskPalette::BLACKBODY ? Light{1,1,1}
                : kt::palette_light(r,phi,g,d.inner,d.outer,d.inner/6.,0,d.inner,m.cp,m.flux);
            c.r *= I*tint.r/255.; c.g *= I*tint.g/255.; c.b *= I*tint.b/255.;
        } else c = kt::palette_light(r,phi,g,d.inner,d.outer,d.inner/6.,0,d.inner,m.cp,m.flux);
        if (!d.derived_flux && d.palette!=DiskPalette::BLACKBODY) {
            const RGB tint = blackbody(d.temperature*g);
            c.r *= tint.r/255.; c.g *= tint.g/255.; c.b *= tint.b/255.;
        }
        return true;
    }

    /// The light of the disk of `side` where the ray meets its plane.
    KT_RAY_INLINE bool shade(int side, const WormholeState& hit, const DnegParams& p) {
        const auto& m = sides[side];
        const auto& d = m.disk;
        if ((hit.l<0 ? 1 : 0)!=side) return false;
        const double r = p.teo ? teo_profile(hit.l,p.rho).r : dneg_profile(hit.l,p).r;
        if (!(r>=d.inner && r<=d.outer)) return false;
        const double omega = p.teo ? 2*p.spin*p.rho*p.rho/(r*r*r) : p.drag ? p.drag->local(hit.l) : 0;
        const double v = d.circular && p.drag
            ? dneg_orbit_speed(r,dneg_profile(hit.l,p).r_prime,d.speed,p) : d.speed*::sqrt(d.inner/r);
        double angle = hit.phi;
        if (!m.plane.identity) {
            const double st = ::sin(hit.theta);
            const double x[]{st*::cos(hit.phi), st*::sin(hit.phi), ::cos(hit.theta)};
            double q[3];
            m.plane.apply_transposed(x,q);
            angle = ::atan2(q[1],q[0]);
        }
        const double energy = wormhole_emitter_energy(hit,p,m.plane,v);
        if (!(energy>0)) return false;
        const double g = doppler/energy;
        // Texture phase; of the dragging, a tilted disk keeps the part about its normal.
        const double turning = wormhole_disk_omega(r,v,omega,m.plane.m[8],p);
        Light c{};
        double filled = 1;   // part of the texture that is not a gap
        if (d.flow==DiskFlow::RENEW) {
            filled = 0;
            for (int k=0;k<3;++k) {
                const DiskPatch patch = disk_patch(k,time,m.life);
                Light one;
                if (!texture(m,hit,r,angle-turning*patch.age-patch.turn,g,p,one)) continue;
                filled += patch.weight;
                c.r += patch.weight*one.r; c.g += patch.weight*one.g; c.b += patch.weight*one.b;
            }
            if (!(filled>0)) return false;
            c.r /= filled; c.g /= filled; c.b /= filled;
        } else if (!texture(m,hit,r,angle-(d.flow==DiskFlow::RIGID ? m.rigid : turning)*time,g,p,c)) return false;
        // A rim that no longer shines but still blocks the light behind it draws
        // dark sheets with hard edges over the higher-order images.
        const double opacity = filled*d.opacity*kt::disk_rim_fade(r,d.inner,d.outer,d.edge);
        const double w = remaining*opacity;
        light.r += w*c.r; light.g += w*c.g; light.b += w*c.b;
        remaining *= 1-opacity;
        return remaining < 1e-6;
    }
};

// A disk of the frame as the tracer sees it: turned like the spin, see
// make_wormhole_tracer.
static WormholeMaterial wormhole_screen_material(const FrameParams& fp, const DnegParams& p, int side) {
    WormholeDisk d = fp.wh_disks[side];
    d.speed = -d.speed;
    return WormholeMaterial(d,p,side);
}

#if defined(USE_METAL)
// The rays of a DNEG frame on the GPU, a band of rows at a time. It reports where
// each ray met a disk and where it ended; the colours stay here.
struct WormholeGpu {
    static constexpr int band_pixels = 1 << 18;   // a command well inside the GPU watchdog
    WormholeParams_C params{};
    std::vector<float> drag;
    std::vector<WormholeStart_C> starts;
    const WormholePath_C* paths = nullptr;

    WormholeGpu(const WormholePixelTracer& t, const WormholeMaterial* sides) {
        const DnegParams& p = t.dp;
        params = {float(p.rho), float(p.a), float(p.M_lens), float(p.mass), 0, 0, 1, 1, 0,
                  float(t.cam.l_obs), float(t.escape_radius),
                  // FP32 cannot do better than 1e-6; the CPU traces a ray that takes too long.
                  float(std::max(1e-6,t.ctl.tol)), float(std::max(1e-6,t.ctl.step_init)),
                  t.ctl.max_steps>0 ? std::min(t.ctl.max_steps,2000) : 2000, {}};
        if (p.drag) {
            params.J = float(p.drag->J); params.far_b = float(p.drag->far_b);
            params.scale = float(p.drag->scale); params.dx = float(p.drag->dx);
            params.drag_n = p.drag->n;
            for (int i=0;i<=p.drag->n;++i) {
                drag.push_back(float(p.drag->w[i]));
                drag.push_back(float(p.drag->dw[i]));
            }
        }
        for (int side=0;side<2;++side) {
            const auto& m = sides[side];
            // Through the gaps of a texture the ray goes on: only the CPU knows them.
            const bool gaps = m.disk.palette!=DiskPalette::BLACKBODY;
            params.disk[side] = {float(m.disk.inner), float(m.disk.outer), float(m.disk.edge),
                                 gaps ? 0.f : float(m.disk.opacity), float(m.plane.m[2]), float(m.plane.m[5]),
                                 float(m.plane.m[8]), m.disk.enabled && m.disk.opacity>0};
        }
    }
    void set(size_t i, const WormholeState& s, const DnegParams& p) {
        const DnegRay ray(s,p);
        starts[i] = {float(s.p_l), float(ray.E), float(ray.L), float(ray.phi0), float(ray.st), float(ray.ct),
                     float(ray.K), float(ray.q), float(ray.e_theta), float(ray.e_phi)};
    }
    /// Shades the path of ray i as trace_dneg_path does; false: the CPU must trace it.
    bool follow(size_t i, const WormholeState& start, const DnegParams& p,
                WormholeLayers& layers, TraceResult& result) const {
        const WormholePath_C& path = paths[i];
        if (path.outcome==3) return false;
        const double turn_b = p.drag ? start.phi_b-start.phi : 0;
        for (int k=0;k<path.hits;++k) {
            const auto& h = path.hit[k];
            const double phi = h.l<0 ? h.phi+turn_b : h.phi;   // each side's own azimuth
            const WormholeState at{h.l,h.theta,phi,0,h.p_theta,start.E,start.L,phi};
            if (layers.shade(h.l<0,at,p)) { result = {Outcome::DISK_HIT,std::fabs(at.l),1.0}; return true; }
        }
        if (path.outcome==2) return false;
        result = {path.outcome==1 ? Outcome::ESCAPED_B : Outcome::ESCAPED, 0, 1.0, 0.0, path.theta, path.phi};
        if (path.outcome==1 && turn_b!=0) {
            result.phi_esc = ::fmod(path.phi+turn_b,2*M_PI);
            if (result.phi_esc<0) result.phi_esc += 2*M_PI;
        }
        return true;
    }
};
#endif

static std::vector<RGB> render_wormhole_disks(int W,int H,const FrameParams& fp,
    const IntegratorControls& ctl,double ox,double oy,const BackgroundImage& bg,
    const BackgroundImage* bg_b,const ColorParams& cp,std::vector<LightSample>* output,bool gpu=false) {
    const auto tracer = make_wormhole_tracer(W,H,fp,ctl,ox,oy,nullptr);
    const WormholeMaterial sides[]{wormhole_screen_material(fp,tracer.dp,0),wormhole_screen_material(fp,tracer.dp,1)};
    std::vector<RGB> image(size_t(W)*H);
    if (output) output->resize(image.size());
    std::atomic<int> done{0},failed{0},retraced{0};
    std::mutex progress;
    const double start=get_time();
    int band=H;
#if defined(USE_METAL)
    std::unique_ptr<WormholeGpu> metal;
    if (gpu) {
        metal=std::make_unique<WormholeGpu>(tracer,sides);
        band=std::max(1,WormholeGpu::band_pixels/W);
    }
#else
    (void)gpu;
#endif
    for (int first=0;first<H;first+=band) {
    const int rows=std::min(band,H-first);
#if defined(USE_METAL)
    if (metal) {
        metal->starts.resize(size_t(rows)*W);
        parallel_rows(rows,[&](int row) {
            for (int x=0;x<W;++x)
                metal->set(size_t(row)*W+x,tracer.cam.pixel_ray(x,first+row,tracer.dp,ox,oy),tracer.dp);
        });
        metal->paths=metal_trace_wormhole(metal->params,metal->drag,metal->starts);
    }
#endif
    parallel_rows(rows,[&](int row) {
        const int y=first+row;
        for (int x=0;x<W;++x) {
            WormholeLayers layers{sides,fp.wh_time};
            const auto ray=tracer.cam.pixel_ray(x,y,tracer.dp,ox,oy,&layers.doppler);
            TraceResult hit{};
            bool traced=false;
#if defined(USE_METAL)
            if (metal) {
                traced=metal->follow(size_t(row)*W+x,ray,tracer.dp,layers,hit);
                if (!traced) { layers.reset(); ++retraced; }
            }
#endif
            if (!traced) hit=trace_wormhole_path(ray,tracer.dp,tracer.escape_radius,ctl,layers);
            LightSample sample{};
            sample.disk=layers.light;
            const double w=layers.remaining;
            if (hit.out==Outcome::ESCAPED || hit.out==Outcome::ESCAPED_B) {
                const auto& sky=hit.out==Outcome::ESCAPED_B && bg_b && bg_b->w>0 ? *bg_b : bg;
                double th=hit.theta_esc, ph=hit.phi_esc;
                if (hit.out==Outcome::ESCAPED_B) tracer.mouth_b.apply_angles(th,ph);
                double gain[3];
                sky_doppler_gain(layers.doppler,gain);
                if (sky.hdr && !sky.light.empty()) {
                    double rgb[3];
                    sky.sample_light(th,ph,rgb);
                    sample.disk.r+=w*gain[0]*rgb[0]; sample.disk.g+=w*gain[1]*rgb[1]; sample.disk.b+=w*gain[2]*rgb[2];
                } else if (!sky.px.empty()) {
                    const auto c=sky.sample(th,ph);
                    sample.sky[0]=w*gain[0]*sky_linear(c.r,cp.gamma);
                    sample.sky[1]=w*gain[1]*sky_linear(c.g,cp.gamma);
                    sample.sky[2]=w*gain[2]*sky_linear(c.b,cp.gamma);
                }
            } else if (hit.out!=Outcome::DISK_HIT) {
                ++failed;
                sample.sky[0]=w;
                sample.sky[2]=hit.out==Outcome::MAX_STEPS_REACHED ? w : 0;
            }
            const auto i=size_t(y)*W+x;
            if (output) (*output)[i]=sample;
            image[i]=display_light(sample,cp);
        }
        const int n=++done;
        if (n%4==0 || n==H) {
            std::lock_guard<std::mutex> lock(progress);
            print_progress(n,H,get_time()-start);
        }
    });
    }
    std::cerr<<"\nWormhole disks: A="<<fp.wh_disks[0].enabled<<" B="<<fp.wh_disks[1].enabled
             <<" unresolved="<<failed.load();
    if (gpu) std::cerr<<" traced again on the CPU="<<retraced.load();
    std::cerr<<"\n";
    return image;
}
