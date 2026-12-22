#pragma once
#include "tracer_wormhole.hpp"
#include "colorize.hpp"
#include "pixel_tracers.hpp"

// Thin equatorial emitters. Speeds are prescribed relative to local ZAMOs,
// not Kerr circular orbits. Both Teo profiles have N=K=1 at the equator.
struct WormholeMaterial {
    WormholeDisk disk;
    ColorParams cp;
    double flux;
    explicit WormholeMaterial(const WormholeDisk& d) : disk(d), cp{}, flux(1) {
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

struct WormholeLayers {
    const WormholeMaterial* sides;
    double time;
    Light light{};
    double remaining = 1;

    KT_RAY_INLINE void reset() { light = {}; remaining = 1; }

    KT_RAY_INLINE bool cross(const WormholeState& from, const WormholeState& to,
                             double step, const DnegParams& p) {
        const double z0 = ::cos(from.theta), z1 = ::cos(to.theta);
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
            if ((::cos(hit.theta)<0)==(z0<0)) lo=mid;
            else hi=mid;
        }
        const auto& m = sides[hit.l<0 ? 1 : 0];
        const auto& d = m.disk;
        if (!d.enabled || d.opacity<=0) return false;
        const double r = p.teo ? teo_profile(hit.l,p.rho).r : dneg_profile(hit.l,p).r;
        if (!(r>=d.inner && r<=d.outer)) return false;
        const double omega = p.teo ? 2*p.spin*p.rho*p.rho/(r*r*r) : 0;
        const double v = d.speed*::sqrt(d.inner/r);
        const double phi = hit.phi-(omega+v/r)*time;
        if (kt::disk_gap(r,phi,d.inner,d.outer,m.cp)) return false;
        // Past-directed photon, unit frequency at the camera. DNEG uses
        // E=+1 as a legacy placeholder, unlike the signed Teo E.
        const double energy = (p.teo ? -hit.E : 1.) + (omega+v/r)*hit.L;
        if (!(energy>0)) return false;
        const double g = ::sqrt(1-v*v)/energy;
        Light c = kt::palette_light(r,phi,g,1,d.inner,d.outer,d.inner/6.,0,d.inner,m.cp,m.flux);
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
                if (sky.hdr && !sky.light.empty()) {
                    double rgb[3];
                    sky.sample_light(hit.theta_esc,hit.phi_esc,rgb);
                    sample.disk.r+=w*rgb[0]; sample.disk.g+=w*rgb[1]; sample.disk.b+=w*rgb[2];
                } else if (!sky.px.empty()) {
                    const auto c=sky.sample(hit.theta_esc,hit.phi_esc);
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
