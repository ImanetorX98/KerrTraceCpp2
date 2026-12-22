#include "renderer/separable_steps.hpp"
#include "wormhole_metric.hpp"
#include "renderer/palette_math.hpp"
#include "renderer/ks_events.hpp"
#include "renderer/ray_frame.hpp"
#include "renderer/rk4.hpp"
#include "renderer/host_buffer.hpp"
#include "renderer/metric_math.hpp"
#include "renderer/ks_radius.hpp"
#include <cmath>
#include <iostream>

struct Oscillator {
    KOKKOS_INLINE_FUNCTION
    void operator()(const double* x, double* k) const {
        k[0] = x[1];
        k[1] = -x[0];
    }
};

struct PaletteSample {
    Light light;
    bool gap;
};

static KT_RAY_INLINE PaletteSample sample_palette(int i, const ColorParams& cp) {
    const double r = 3.0 + 9.0 * i / 127.0;
    const double phi = (i - 64) * .17;
    return {kt::palette_light(r, phi, .7 + .01*i, 1., 3., 12., 1., .7, 3., cp, .001),
            kt::disk_gap(r, phi, 3., 12., cp)};
}

static bool check_palettes() {
    Kokkos::View<PaletteSample*> results("palette samples", 128);
    for (auto mode : {DiskPalette::BLACKBODY, DiskPalette::STRATIFIED,
                      DiskPalette::INTERSTELLAR, DiskPalette::INTERSTELLAR_NASA}) {
        ColorParams cp;
        cp.palette = mode;
        cp.disk_sigma = .15;
        cp.interstellar_time = 1.25;
        cp.planck_emission = true;
        cp.radial_profile = DiskRadialProfile::PHYSICAL_NT;
        Kokkos::parallel_for("palette parity", 128, KOKKOS_LAMBDA(int i) {
            results(i) = sample_palette(i, cp);
        });
        Kokkos::fence();
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, results);
        int gaps = 0, lit = 0;
        for (int i=0; i<128; ++i) {
            const auto ref = sample_palette(i, cp);
            const auto got = host(i);
            auto equal = [](double x, double y) {
                return std::abs(x-y) <= 1e-8*(1+std::abs(y));
            };
            if (ref.gap != got.gap || !equal(got.light.r,ref.light.r) ||
                !equal(got.light.g,ref.light.g) || !equal(got.light.b,ref.light.b)) {
                std::cerr << "Palette " << int(mode) << " mismatch at " << i << "\n";
                return false;
            }
            gaps += got.gap;
            lit += got.light.r > 0;
        }
        if (!lit || (mode != DiskPalette::BLACKBODY && !gaps)) return false;
    }
    return true;
}

int main() {
    Kokkos::ScopeGuard guard;
    // Instantiate both adaptive callback chains in the selected execution space.
    int bad_steps = 0;
    Kokkos::parallel_reduce("RK4 chart callbacks", 16, KOKKOS_LAMBDA(int i, int& bad) {
        const double l = (i - 8) * .5;
        WormholeState wh{l,1.,0.,1.,0.,1.,0.};
        double h = .01;
        if (!rk4_adaptive_wormhole(DnegParams{},wh,h) ||
            !(Kokkos::abs(wh.l - (l+.01)) < 1e-12 && wh.p_l == 1.)) ++bad;
        // Schwarzschild circular photon orbit: E=1, Lz=sqrt(27), r=3M.
        const double L = Kokkos::sqrt(27.);
        const SeparableKerrConsts c{1.,0.,1.,L,0.};
        SeparableState ray{3.,1.5707963267948966,0.,0.,0.};
        h = .001*(i+1);
        const double phi = h*L;
        if (!rk4_adaptive_separable_kerr(c,ray,h) ||
            !(Kokkos::abs(ray.r-3.) < 1e-12 && Kokkos::abs(ray.phi-phi) < 1e-12)) ++bad;
        ray.phi = INFINITY;
        h = .01;
        if (rk4_adaptive_separable_kerr(c,ray,h) || h != .005) ++bad;
    }, bad_steps);
    if (bad_steps) {
        std::cerr << "Invalid wormhole or separable RK4 steps: " << bad_steps << "\n";
        return 1;
    }
    if (!check_palettes()) return 1;
    for (size_t size : {0u, 1u, 257u, 4096u}) {
        std::vector<double> storage(size, 3.0);
        const auto output = kt::host_view(storage.data(), size);
        const auto input = kt::host_view(static_cast<const double*>(storage.data()), size);
        auto scratch = kt::host_scratch<double>("Test accumulator", size);
        if (input.data() != storage.data() || output.extent(0) != size) return 1;
        using Host = Kokkos::DefaultHostExecutionSpace;
        Kokkos::parallel_for("Buffer aliasing", Kokkos::RangePolicy<Host>(0, size),
            [=](int i) {
                scratch[i] += input[i];
                output[i] = scratch[i] + i;
            });
        Kokkos::fence();
        for (size_t i = 0; i < size; ++i)
            if (storage[i] != 3.0 + i) return 1;
    }
    // Invert the oblate spheroidal coordinate transform at known radii.
    constexpr int count = 4096;
    Kokkos::View<double*> values("KS radii", count);
    Kokkos::parallel_for("KS inverse", count, KOKKOS_LAMBDA(int i) {
        const double r = 0.1 + (i % 256) * 0.25;
        const double a = (i / 256 - 8) / 8.0;
        const double theta = (i % 33) * 0.098174770424681;
        values(i) = kt::ks_radius(r*Kokkos::sin(theta), a*Kokkos::sin(theta),
                                  r*Kokkos::cos(theta), a);
    });
    Kokkos::fence();
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
    for (int i = 0; i < count; ++i) {
        const double expected = 0.1 + (i % 256) * 0.25;
        if (!(std::abs(host(i) - expected) < 1e-11)) {
            std::cerr << "Invalid KS radius at " << i << ": " << host(i) << '\n';
            return 1;
        }
    }

    int errors = 0;
    const kt::KsFrame frame{{40, 1.4, .25, .75, 64, 64}, {1, .998, 0, 0},
                            1.24, 12, 42, .25, -.25, {60000, 1, 1e-9}, Integrator::DOPRI5};
    Kokkos::parallel_reduce("Camera and KS dynamics", 64*64, KOKKOS_LAMBDA(int i, int& failures) {
        const auto s = frame.initial_ray(i%64, i/64);
        const double H = frame.metric.hamiltonian(s.r, s.theta, s.pr, s.ptheta, s.pt, s.pphi);
        if (!(s.pt < 0 && s.pr < 0 && Kokkos::abs(H) < 1e-12)) ++failures;

        // Minkowski space: a Cartesian null ray keeps its momentum.
        const kt::KsHamiltonian flat{{0,0,0,0}, {-1,.6,0,.8}, true};
        double x = 1.0 + i/128.0;
        double dx, dy, dz, dpx, dpy, dpz;
        flat.rhs(x, 2, 1, dx, dy, dz, dpx, dpy, dpz);
        if (!(Kokkos::abs(flat(x,2,1)) < 1e-12 && dx == .6 && dy == 0 && dz == .8 &&
              dpx == 0 && dpy == 0 && dpz == 0)) ++failures;

        // Schwarzschild ingoing radial null covector: H = 0 on the positive X axis.
        const kt::KsHamiltonian radial{{1,0,0,0}, {-1,-1,0,0}, true};
        radial.rhs(x, 0, 0, dx, dy, dz, dpx, dpy, dpz);
        if (!(Kokkos::abs(radial(x,0,0)) < 1e-12 && Kokkos::abs(dx+1) < 1e-12 &&
              Kokkos::abs(dpx) < 1e-9 && dpy == 0 && dpz == 0)) ++failures;
    }, errors);
    if (errors) {
        std::cerr << "Invalid camera or KS dynamics: " << errors << '\n';
        return 1;
    }
    // Independent analytic reference for coupled states and both step signs.
    Kokkos::parallel_reduce("KS transform and events", count, KOKKOS_LAMBDA(int i, int& failures) {
        auto cfg = frame;
        cfg.metric.a = (i%5 - 2)*.499;
        cfg.metric.Q = (i%2)*.02;
        if (i%8 == 0) cfg.camera.theta_obs = .01;
        const auto ray = cfg.initial_ray(i%64,i/64);
        kt::KSState ks{};
        if (!kt::init_ks_state(ray, cfg.metric, ks)) { ++failures; return; }
        double r, th, ph;
        kt::KS_to_BL_spatial(ks.X,ks.Y,ks.Z,cfg.metric.a,r,th,ph);
        const auto p = kt::ks_covector_to_bl(r,th,ph,cfg.metric.a,ks.pX,ks.pY,ks.pZ);
        const double pr = p[0] - kt::ks_radial_covector_shift(r,cfg.metric.a,1,cfg.metric.Q,ks.pT,p[2]);
        ph -= kt::ks_azimuth_twist(r,cfg.metric.a,1,cfg.metric.Q);
        const kt::KsHamiltonian H{cfg.metric,{ks.pT,ks.pX,ks.pY,ks.pZ},true};
        if (!(Kokkos::abs(r-ray.r)<1e-10 && Kokkos::abs(th-ray.theta)<1e-10 &&
              Kokkos::abs(ph-ray.phi)<1e-10 && Kokkos::abs(ks.pT-ray.pt)<1e-7 &&
              Kokkos::abs(pr-ray.pr)<1e-7 && Kokkos::abs(p[1]-ray.ptheta)<1e-7 &&
              Kokkos::abs(p[2]-ray.pphi)<1e-7 && Kokkos::abs(H(ks.X,ks.Y,ks.Z))<1e-10))
            ++failures;

        double alpha;
        using kt::StepEvent;
        if (kt::first_ks_event(3,1,2,10,.75,alpha)!=StepEvent::HORIZON || alpha!=.5 ||
            kt::first_ks_event(3,1,2,10,.5,alpha)!=StepEvent::DISK ||
            kt::first_ks_event(9,11,2,10,.25,alpha)!=StepEvent::DISK ||
            kt::first_ks_event(9,11,2,10,2,alpha)!=StepEvent::ESCAPE || alpha!=.5 ||
            kt::first_ks_event(6,7,2,10,2,alpha)!=StepEvent::NONE) ++failures;
        kt::DiskCrossing hit{};
        const kt::KSState from{6,0,1,0,0,-1,-1}, to{6,0,-1,0,0,-1,-1};
        if (!kt::disk_crossing(from,to,{0,0,0,0},2,4,8,hit) || hit.alpha!=.5 ||
            hit.r!=6 || kt::disk_crossing(from,to,{0,0,0,0},2,7,8,hit)) ++failures;

        // Flat space: Z reaches zero at 1/3 of the step, X = 7.
        const kt::KSState a0{6,0,1,1,0,-1,-1.4142135623730951};
        const kt::KSState a1{9,0,-2,1,0,-1,-1.4142135623730951};
        if (!kt::disk_crossing(a0,a1,{0,0,0,0},3,4,7+1e-9,hit) ||
            ::fabs(hit.r-7)>1e-10 ||
            kt::disk_crossing(a0,a1,{0,0,0,0},3,4,7-1e-9,hit)) ++failures;
    }, errors);
    if (errors) {
        std::cerr << "Invalid KS transforms or crossings: " << errors << '\n';
        return 1;
    }
    Kokkos::parallel_reduce("RK4 oscillator", count, KOKKOS_LAMBDA(int i, int& failures) {
        const double t = (i - 2048) / 2048.0;
        double y[] = {1.0, 0.0};
        for (int j = 0; j < 64; ++j) kt::rk4_advance(y, t / 64, Oscillator{});
        if (!(Kokkos::abs(y[0] - Kokkos::cos(t)) < 6e-10 &&
              Kokkos::abs(y[1] + Kokkos::sin(t)) < 6e-10)) ++failures;
    }, errors);
    if (errors) {
        std::cerr << "Invalid RK4 trajectories: " << errors << '\n';
        return 1;
    }
    Kokkos::parallel_reduce("BL inverse", count, KOKKOS_LAMBDA(int i, int& failures) {
        const kt::MetricMath metric{1.0, (i / 256 - 8) / 8.0, 0.1, 1e-5};
        const double r = 3.0 + (i % 256) * 0.25;
        const double theta = 0.05 + (i % 31) * 0.1;
        double g[4][4], inverse[4][4];
        metric.covariant_BL(r, theta, g);
        metric.contravariant_BL(r, theta, inverse);
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                double sum = 0;
                for (int l = 0; l < 4; ++l) sum += g[j][l] * inverse[l][k];
                if (!(Kokkos::abs(sum - (j == k)) < 1e-11)) ++failures;
            }
        }
    }, errors);
    if (errors) {
        std::cerr << "Invalid BL inverse entries: " << errors << '\n';
        return 1;
    }
}
