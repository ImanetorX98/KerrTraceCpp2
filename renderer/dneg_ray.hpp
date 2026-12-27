#pragma once
// A light ray of the DNEG wormhole, with or without potential and spin.
//
// K = p_theta^2 + L^2/sin^2(theta) is conserved, since the angular part of H is
// K/(2 r^2) and the dragging adds only a turn about the axis. The ray therefore runs
// along a great circle, by an angle psi with dpsi/dlambda = sqrt(K)/r^2, turned
// about the axis by d(turn)/dlambda = omega (E - omega L)/N^2. Theta and phi follow
// in closed form, and nothing is singular on the axis.

#include "../wormhole_metric.hpp"
#include "dop853.hpp"

struct DnegRay {
    // y = l, p_l, psi, turn, turn in the frame at rest far away in B
    static constexpr int size = 5;
    const DnegParams& p;
    double E, L, phi0, turn_b, st, ct, K, q, e_theta = 0, e_phi = 0;

    KT_RAY_INLINE DnegRay(const WormholeState& s, const DnegParams& params)
        : p(params), E(s.E), L(s.L), phi0(s.phi), turn_b(params.drag ? s.phi_b-s.phi : 0), st(::fmax(1e-10,::fabs(::sin(s.theta)))),
          ct(::cos(s.theta)), K(s.p_theta*s.p_theta+s.L*s.L/(st*st)), q(::sqrt(K)) {
        if (q > 0) { e_theta = s.p_theta/q; e_phi = s.L/(st*q); }
    }

    KT_RAY_INLINE void operator()(const double* y, double* d) const {
        const DnegProfile f = dneg_profile(y[0],p);
        const double r2 = f.r*f.r, N = dneg_lapse(f.r,p);
        const double omega = p.drag ? p.drag->at(y[0]) : 0, u = (E-omega*L)/N;
        d[0] = y[1];
        d[1] = f.r_prime*(K/f.r-u*u*p.mass)/r2;
        d[2] = q/r2;
        d[3] = d[4] = 0;
        if (p.drag) {
            d[1] += 6*p.drag->J*u*L/(r2*r2);     // -u omega' L/N
            d[3] = omega*u/N;
            d[4] = (omega-p.drag->far_b)*u/N;
        }
    }

    KT_RAY_INLINE WormholeState state(const double* y) const {
        const double c = ::cos(y[2]), s = ::sin(y[2]);
        const double x = st*c+ct*e_theta*s, w = e_phi*s, z = ct*c-st*e_theta*s;
        const double rho = ::sqrt(x*x+w*w), phi = phi0+::atan2(w,x);
        // p_theta = sqrt(K) dtheta/dpsi
        const double slope = (ct*s+st*e_theta*c)/::fmax(1e-10,rho);
        return {y[0], ::atan2(rho,z), phi+y[3], y[1], q*slope, E, L, phi+turn_b+y[4]};
    }
};

/// An accepted step of a DnegRay, and the ray anywhere inside it.
struct DnegStep {
    const DnegRay& ray;
    double h, from[DnegRay::size], to[DnegRay::size], k[16][DnegRay::size];
    kt::Dop853Dense<DnegRay::size> dense;
    bool built;

    KT_RAY_INLINE void at(double s, double (&y)[DnegRay::size]) {
        if (!built) dense.build(from,to,h,k,ray);
        built = true;
        dense.at(s,y);
    }
    KT_RAY_INLINE WormholeState state(double s) {
        double y[DnegRay::size];
        at(s,y);
        return ray.state(y);
    }
    /// Where f(state) vanishes between the fractions a and b, given its values of
    /// opposite sign there: false position, Illinois variant.
    template<class F>
    KT_RAY_INLINE double root(double a, double fa, double b, double fb, F f) {
        double s = b;
        int kept = 0;
        for (int i=0;i<60 && ::fabs(b-a)>1e-14;++i) {
            s = (a*fb-b*fa)/(fb-fa);
            if (!(s>::fmin(a,b) && s<::fmax(a,b))) s = 0.5*(a+b);
            const double fs = f(state(s));
            if (::fabs(fs)<1e-15) break;
            if ((fs<0)==(fa<0)) { a = s; fa = fs; if (kept==1) fb *= 0.5; kept = 1; }
            else                { b = s; fb = fs; if (kept==2) fa *= 0.5; kept = 2; }
        }
        return s;
    }
};
