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
    const TeoPotentials f = p.teo ? teo_fields(r,hit.theta,p) : TeoPotentials{dneg_lapse(r,p),0,0};
    const double R = p.teo ? r*f.N : r;
    const double st = ::sin(hit.theta), ct = ::cos(hit.theta),
                 sp = ::sin(hit.phi),   cp = ::cos(hit.phi);
    const double nx = plane.m[2], ny = plane.m[5], nz = plane.m[8];
    // n x x along e_theta and e_phi.
    const double t_theta = ny*cp - nx*sp;
    const double t_phi = nz*st - ct*(nx*cp + ny*sp);
    const double s = ::fabs(st) > 1e-10 ? st : (st < 0 ? -1e-10 : 1e-10);
    // DNEG stores E > 0, unlike the signed Teo E.
    const double zamo = ((p.teo ? -hit.E : hit.E) + f.omega*hit.L)/f.N;
    return (zamo + v*(t_theta*hit.p_theta + t_phi*hit.L/s)/R)/::sqrt(1-v*v);
}

struct WormholeMaterial {
    WormholeDisk disk;
    ColorParams cp;
    double flux;
    WormholeRotation plane;
    explicit WormholeMaterial(const WormholeDisk& d)
        : disk(d), cp{}, flux(1), plane(wormhole_tilt(d.tilt,d.tilt_azimuth)) {
        cp.palette = d.palette;
        cp.temp_scale = d.temperature / 6500.;
        cp.disk_brightness = d.brightness;
        cp.disk_rings = d.rings;
        cp.disk_sectors = d.sectors;
        cp.disk_sigma = d.sigma;
        cp.interstellar_turbulence_strength = d.turbulence;
        cp.interstellar_physical_profile = false;
        cp.interstellar_omega0 = 0;
        cp.interstellar_edge_transparency = 0.02;
        if (d.enabled) flux = disk_flux_reference(d.inner,d.outer,0,cp);
    }
};

// Circular geodesics instead of a chosen speed: v = sqrt(m/r), so the disk's own
// v = speed sqrt(inner/r) with speed = sqrt(m/inner), keeping the sense of `speed`.
// The inner edge is the ISCO, r = 2m, unless the disk is asked to start farther out.
static void wormhole_circular_orbits(WormholeDisk& d, const DnegParams& p) {
    d.inner = std::max(d.inner, dneg_isco(p));
    d.speed = std::copysign(std::sqrt(p.mass/d.inner), d.speed);
}

struct WormholeLayers {
    const WormholeMaterial* sides;
    double time;
    Light light{};
    double remaining = 1;

    KT_RAY_INLINE void reset() { light = {}; remaining = 1; }

    // Height over the disk's plane, over r.
    static KT_RAY_INLINE double height(const WormholeState& s, const WormholeRotation& plane) {
        const double z = ::cos(s.theta);
        if (plane.identity) return z;
        return ::sin(s.theta)*(plane.m[2]*::cos(s.phi)+plane.m[5]*::sin(s.phi)) + plane.m[8]*z;
    }

    KT_RAY_INLINE bool cross(const WormholeState& from, const WormholeState& to,
                             double step, const DnegParams& p) {
        // The two disks lie in different planes: a step through the throat can
        // cross both, and the ray meets the side it comes from first.
        const int first = from.l<0 ? 1 : 0;
        if (cross_side(first,from,to,step,p)) return true;
        return cross_side(1-first,from,to,step,p);
    }

    KT_RAY_INLINE bool cross_side(int side, const WormholeState& from, const WormholeState& to,
                                  double step, const DnegParams& p) {
        const auto& m = sides[side];
        const auto& d = m.disk;
        if (!d.enabled || d.opacity<=0) return false;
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
        if ((hit.l<0 ? 1 : 0)!=side) return false;
        const double r = p.teo ? teo_profile(hit.l,p.rho).r : dneg_profile(hit.l,p).r;
        if (!(r>=d.inner && r<=d.outer)) return false;
        const double omega = p.teo ? 2*p.spin*p.rho*p.rho/(r*r*r) : 0;
        const double v = d.speed*::sqrt(d.inner/r);
        double angle = hit.phi;
        if (!m.plane.identity) {
            const double st = ::sin(hit.theta);
            const double x[]{st*::cos(hit.phi), st*::sin(hit.phi), ::cos(hit.theta)};
            double q[3];
            m.plane.apply_transposed(x,q);
            angle = ::atan2(q[1],q[0]);
        }
        // Texture phase; of the dragging, a tilted disk keeps the part about its normal.
        const double phi = angle-(omega*m.plane.m[8]+(p.teo ? 1. : dneg_lapse(r,p))*v/r)*time;
        if (kt::disk_gap(r,phi,d.inner,d.outer,m.cp)) return false;
        const double energy = wormhole_emitter_energy(hit,p,m.plane,v);
        if (!(energy>0)) return false;
        const double g = 1/energy;
        Light c = kt::palette_light(r,phi,g,d.inner,d.outer,d.inner/6.,0,d.inner,m.cp,m.flux);
        if (d.palette!=DiskPalette::BLACKBODY) {
            const RGB tint = blackbody(d.temperature*g);
            c.r *= tint.r/255.; c.g *= tint.g/255.; c.b *= tint.b/255.;
        }
        const double w = remaining*d.opacity;
        light.r += w*c.r; light.g += w*c.g; light.b += w*c.b;
        remaining *= 1-d.opacity;
        return remaining < 1e-6;
    }
};

static std::vector<RGB> render_wormhole_disks(int W,int H,const FrameParams& fp,
    const IntegratorControls& ctl,double ox,double oy,const BackgroundImage& bg,
    const BackgroundImage* bg_b,const ColorParams& cp,std::vector<LightSample>* output) {
    const auto tracer = make_wormhole_tracer(W,H,fp,ctl,ox,oy,nullptr);
    const WormholeMaterial sides[]{WormholeMaterial(fp.wh_disks[0]),WormholeMaterial(fp.wh_disks[1])};
    std::vector<RGB> image(size_t(W)*H);
    if (output) output->resize(image.size());
    std::atomic<int> done{0},failed{0};
    std::mutex progress;
    const double start=get_time();
    parallel_rows(H,[&](int y) {
        for (int x=0;x<W;++x) {
            WormholeLayers layers{sides,fp.wh_time};
            const auto ray=tracer.cam.pixel_ray(x,y,tracer.dp,ox,oy);
            const auto hit=trace_wormhole_path(ray,tracer.dp,tracer.escape_radius,ctl,layers);
            LightSample sample{};
            sample.disk=layers.light;
            const double w=layers.remaining;
            if (hit.out==Outcome::ESCAPED || hit.out==Outcome::ESCAPED_B) {
                const auto& sky=hit.out==Outcome::ESCAPED_B && bg_b && bg_b->w>0 ? *bg_b : bg;
                double th=hit.theta_esc, ph=hit.phi_esc;
                if (hit.out==Outcome::ESCAPED_B) tracer.mouth_b.apply_angles(th,ph);
                if (sky.hdr && !sky.light.empty()) {
                    double rgb[3];
                    sky.sample_light(th,ph,rgb);
                    sample.disk.r+=w*rgb[0]; sample.disk.g+=w*rgb[1]; sample.disk.b+=w*rgb[2];
                } else if (!sky.px.empty()) {
                    const auto c=sky.sample(th,ph);
                    sample.sky[0]=w*sky_linear(c.r,cp.gamma);
                    sample.sky[1]=w*sky_linear(c.g,cp.gamma);
                    sample.sky[2]=w*sky_linear(c.b,cp.gamma);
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
    std::cerr<<"\nWormhole disks: A="<<fp.wh_disks[0].enabled<<" B="<<fp.wh_disks[1].enabled
             <<" unresolved="<<failed.load()<<"\n";
    return image;
}
