#include "renderer/tracer_wormhole.hpp"
#include <stdexcept>
#include <initializer_list>

static void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

static WormholeState outgoing(const DnegParams& p, double side, bool capped, int& count) {
    WormholeState s{side*500,1.3,0.2,side,2,-1,3};
    // Solve the null constraint for the outward radial momentum.
    s.p_l = side*std::sqrt(1-2*wormhole_hamiltonian(s,p));
    double h = 50;
    for (count=0; count<1000; ++count) {
        const double left = 10000-std::abs(s.l);
        if (left < 1e-8) return s;
        if (capped) h = std::fmin(h,50.);
        h = std::fmin(h,left/std::abs(s.p_l));
        rk4_adaptive_wormhole(p,s,h,2e-5);
    }
    throw std::runtime_error("sky not reached");
}

int main() {
    for (bool spherical : {true,false}) {
        const DnegParams p{1.,0.,1.,true,.5,spherical};
        const auto cam = WormholeCamera(15,90,0,30,1280,720);
        const auto ray = cam.pixel_ray(spherical ? 252 : 211,spherical ? 148 : 38,p);
        // The production budget (--max-steps default). These rays wind round
        // the unstable orbit: 26k steps with fused multiply-add, 140k without
        // (x86 Linux CI), outcome unchanged.
        const auto hit = trace_single_wormhole(ray,p,1e4,{500000,1,2e-5});
        const auto ref = trace_single_wormhole(ray,p,1e4,{500000,1,1e-11});
        check(hit.out==ref.out && (hit.out==Outcome::ESCAPED_B || hit.out==Outcome::ESCAPED),
              "critical ray exhausted its budget");
        check(trace_single_wormhole(ray,p,1e4,{10,1,2e-5}).out==Outcome::MAX_STEPS_REACHED,
              "budget ignored");
    }
    for (double side : {-1.,1.}) for (bool spherical : {true,false}) {
        const DnegParams p{1.,0.,1.,true,.5,spherical};
        int slow, fast;
        const auto ref = outgoing(p,side,true,slow);
        const auto ray = outgoing(p,side,false,fast);
        check(fast < slow/2,"no far-field speedup");
        check(std::hypot(ref.theta-ray.theta,ref.phi-ray.phi)<1e-7,"sky angle drift");
        check(std::abs(wormhole_hamiltonian(ray,p))<1e-8,"far-field Hamiltonian");
    }
    for (double rho : {0.25, 1., 3.}) {
        for (double y : {-100., -1., -1e-8, 0., 1e-8, 1., 100.}) {
            const auto v = teo_profile(y*rho,rho);
            const double x = v.r_prime*std::sqrt(v.r/rho);
            check(std::abs(x*std::sqrt(1+x*x)+std::asinh(x)-y)<1e-11,"proper distance");
        }
        for (bool spherical : {true,false}) for (double j : {-1., -.5, 0., .5, 1.}) {
            const DnegParams p{rho,0,1,true,j,spherical};
            const WormholeCamera cam(3*rho,72,0,40,101,51);
            auto s = cam.pixel_ray(54,22,p);
            check(std::abs(wormhole_hamiltonian(s,p))<1e-13,"null tetrad");
            for (int i=0;i<500;i++) {
                rk4_step_wormhole(p,s,.002*rho);
                check(std::abs(wormhole_hamiltonian(s,p))<1e-9,"Hamiltonian drift");
            }
            auto radial = WormholeCamera(3*rho,90,0,40,101,51).pixel_ray(50,25,p);
            for (int i=0;i<1200;i++) rk4_step_wormhole(p,radial,.005*rho);
            check(std::abs(radial.l+3*rho)<1e-10,"throat crossing");
            check(j==0 ? radial.phi==0 : radial.phi*j<0,"past-directed dragging");
        }
    }
}
