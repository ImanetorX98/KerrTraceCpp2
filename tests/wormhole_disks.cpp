#include "stb_image.h"
#include "renderer/wormhole_disks.hpp"
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("wormhole disk regression");
}

// u.p and u.u from the full metric, against wormhole_emitter_energy.
static void emitter_against_metric() {
    double worst=0, norm=0, plane_err=0;
    int n=0;
    const DnegParams still{1,.01,1,false,0,false,.8};
    for (int model=0;model<5;++model) for (double tilt : {0.,25.,70.,140.}) for (double az : {0.,50.,200.})
    for (double l : {-4.,-1.5,1.5,6.}) for (double psi=0.1;psi<6.2;psi+=0.7) for (double v : {-.6,.3}) {
        DnegParams p{1,.01,1,model==1||model==2,.3,model==1,model>=3?.8:0};
        if (model==4) p.drag=dneg_drag(still,.3);
        const auto q=wormhole_tilt(tilt,az);
        const double in[]{std::cos(psi),std::sin(psi),0}, dn[]{-std::sin(psi),std::cos(psi),0};
        double x[3],t[3];
        q.apply(in,x); q.apply(dn,t);                       // position and orbital direction
        const double th=std::acos(x[2]), ph=std::atan2(x[1],x[0]);
        const double st=std::sin(th), ct=std::cos(th);
        const double r=p.teo?teo_profile(l,1).r:dneg_profile(l,p).r;
        const auto f=p.teo?teo_fields(r,th,p):TeoPotentials{std::exp(-p.mass/r),p.drag?p.drag->at(l):0.,0};
        const double gam=1/std::sqrt(1-v*v), R=p.teo?r*f.N:r;       // Teo K = N, DNEG K = 1
        const double ut=gam/f.N;
        const double uth=gam*v*(t[0]*ct*std::cos(ph)+t[1]*ct*std::sin(ph)-t[2]*st)/R;
        const double uph=gam*v*(-t[0]*std::sin(ph)+t[1]*std::cos(ph))/(R*st)+f.omega*ut;
        norm=std::max(norm,std::abs(-f.N*f.N*ut*ut+R*R*uth*uth+R*R*st*st*(uph-f.omega*ut)*(uph-f.omega*ut)+1));
        // Camera-normalised photon into the past: p_t = -E (Teo E is signed; DNEG means p_t = 1).
        const bool signed_E=p.teo||p.drag;
        const double E=signed_E?-1.05:1, L=.4*r, pth=.3*r;
        const double pt=signed_E?-E:1;
        const WormholeState hit{l,th,ph,0,pth,E,L};
        const double exact=ut*pt+uth*pth+uph*L;
        worst=std::max(worst,std::abs(wormhole_emitter_energy(hit,p,q,v)-exact));
        plane_err=std::max(plane_err,std::abs(WormholeLayers::height(hit,q)));
        ++n;
    }
    std::cout<<n<<" emitters: |u.p| error "<<worst<<", u.u+1 "<<norm<<", height "<<plane_err<<'\n';
    check(n>1000 && worst<1e-12 && norm<1e-12 && plane_err<1e-12);
}

// Without spin, a disk tilted towards the camera is the equatorial disk seen
// from closer to its axis: same light, same transparency, ray by ray.
static void tilt_is_a_rotation() {
    for (bool teo : {false,true}) for (double tilt : {30.,75.}) for (double side : {1.,-1.}) {
        const DnegParams p{1,.01,1,teo,0,true};
        WormholeDisk d;
        d.enabled=true; d.opacity=.6; d.palette=DiskPalette::BLACKBODY; d.temperature=5000;
        const WormholeMaterial flat[]{WormholeMaterial(d),WormholeMaterial(d)};
        d.tilt=tilt; d.tilt_azimuth=40;
        const WormholeMaterial tilted[]{WormholeMaterial(d),WormholeMaterial(d)};
        const int W=49,H=33;
        const WormholeCamera here(15*side,80,40,40,W,H), there(15*side,80-tilt,40,40,W,H);
        int hits=0,wrong=0; double worst=0;
        for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
            WormholeLayers a{tilted,0},b{flat,0};
            trace_wormhole_path(here.pixel_ray(x,y,p,.3,.2),p,100,{20000,1,1e-10},a);
            trace_wormhole_path(there.pixel_ray(x,y,p,.3,.2),p,100,{20000,1,1e-10},b);
            if (std::abs(a.remaining-b.remaining)>1e-12) { ++wrong; continue; }
            if (b.remaining==1) continue;
            ++hits;
            worst=std::max(worst,std::abs(a.light.g-b.light.g)/(1e-3+b.light.g));
        }
        std::cout<<(teo?"Teo J=0":"DNEG")<<" tilt "<<tilt<<" side "<<side<<": "<<hits
                 <<" hits, "<<wrong<<" differ, light within "<<worst<<'\n';
        check(hits>150 && wrong<=2 && worst<1e-3);
    }
}

// Phi = -m/r in DNEG, each closed form against something computed another way.
static void potential() {
    const DnegParams p{1,.3,.7,false,0,false,1.5};
    const auto N=[&](double r) { return std::exp(-p.mass/r); };
    // Force: central difference of the Hamiltonian.
    double force=0;
    for (double l : {-6.,-2.,-.5,.8,1.7,9.}) for (double th : {.4,1.3,2.5}) {
        const WormholeState s{l,th,.2,.3,.9,.7,-1.1};
        auto hi=s, lo=s;
        const double h=1e-5;
        hi.l+=h; lo.l-=h;
        double a,b,c,dp,e;
        geodesic_rhs_wormhole(s,p,a,b,c,dp,e);
        force=std::max(force,std::abs(dp+(wormhole_hamiltonian(hi,p)-wormhole_hamiltonian(lo,p))/(2*h)));
    }
    // Circular orbits: extremum of N^2(1+L^2/r^2) at L^2 = m r^2/(r-m), minimum outside 2m.
    double slope=0;
    bool stable=true;
    for (double r : {1.9,2.5,2.9,3.1,4.,8.}) {
        const double L2=p.mass*r*r/(r-p.mass), h=1e-3;
        const auto V=[&](double x) { return N(x)*N(x)*(1+L2/(x*x)); };
        slope=std::max(slope,std::abs(V(r+h)-V(r-h))/(2*h));
        stable=stable && ((V(r+h)+V(r-h)-2*V(r)>0)==(r>dneg_isco(p)));
        // The speed behind that L: v gamma r = L.
        const double v=std::sqrt(p.mass/r);
        slope=std::max(slope,std::abs(v*v/(1-v*v)*r*r-L2));
    }
    // Shadow edge: rays with b = L/E below e m go through, above come back.
    IntegratorControls c; c.tol=1e-11;
    const double l0=40, r0=dneg_profile(l0,p).r;
    const auto ray=[&](double b) {
        const double E=N(r0), L=b*E;
        return trace_single_wormhole({l0,M_PI/2,0,-std::sqrt(1-L*L/(r0*r0)),0,E,L},p,2000,c);
    };
    double lo=1, hi=10;
    for (int i=0;i<36;++i) {
        const double b=(lo+hi)/2;
        (ray(b).out==Outcome::ESCAPED_B ? lo : hi)=b;
    }
    const double edge=std::abs(lo-std::exp(1.)*p.mass);
    // Deflection: dphi/dl = (b/r^2)/sqrt(1/N^2-b^2/r^2) by quadrature, l = l_t + s^2.
    const double b=7;
    double a=0, z=l0;
    const auto pl2=[&](double l) { const double r=dneg_profile(l,p).r; return 1/(N(r)*N(r))-b*b/(r*r); };
    for (int i=0;i<200;++i) { const double m=(a+z)/2; (pl2(m)<0 ? a : z)=m; }
    const auto leg=[&](double end) {
        const int n=400000; const double S=std::sqrt(end-z); double sum=0;
        for (int i=0;i<n;++i) {
            const double s=(i+.5)*S/n, l=z+s*s, r=dneg_profile(l,p).r;
            sum+=2*s*b/(r*r)/std::sqrt(pl2(l));
        }
        return sum*S/n;
    };
    const auto out=ray(b);
    const double sweep=std::abs(std::remainder(leg(l0)+leg(2000)-out.phi_esc,2*M_PI));
    // Face on, no Doppler: g = N(emitter)/N(camera) sqrt(1-v^2).
    WormholeDisk d; d.inner=1.2; d.speed=-.1;
    wormhole_circular_orbits(d,p);
    const WormholeState up{5,M_PI/2,0,0,.4,N(r0),0};
    const double re=dneg_profile(5,p).r, v=d.speed*std::sqrt(d.inner/re);
    const double g=1/wormhole_emitter_energy(up,p,WormholeRotation{},v);
    const double red=std::abs(g-N(re)/N(r0)*std::sqrt(1-p.mass/re));
    std::cout<<"potential: force "<<force<<", orbits "<<slope<<", shadow edge "<<edge
             <<", deflection "<<sweep<<", redshift "<<red<<'\n';
    check(force<1e-8 && slope<1e-5 && stable && edge<1e-6 && sweep<2e-5 && red<1e-14);
    check(d.inner==3 && std::abs(d.speed+std::sqrt(.5))<1e-15);
    d.inner=4; wormhole_circular_orbits(d,p);
    check(d.inner==4 && std::abs(d.speed+std::sqrt(1.5/4))<1e-15);
}

// The flux of the circular orbits: energy and angular momentum budgets.
static void derived_flux() {
    const auto l_of=[](double r, const DnegParams& p) {
        double lo=0, hi=10*r+10;
        for (int i=0;i<200;++i) { const double m=(lo+hi)/2; (dneg_profile(m,p).r<r ? lo : hi)=m; }
        return lo;
    };
    for (double r_in : {3.,4.}) {
        const DnegParams p{1,.3,.7,false,0,false,1.5};
        const double out=3e5, m=p.mass;
        const WormholeFlux flux(p,r_in,out);
        // Conservation with zero torque at r_in: all that is lost is radiated,
        // int 4 pi N r F E dl = (E - Omega w)(out) - E(in), w the torque,
        // and int 4 pi N r F L dl = L(out) - w(out) - L(in).
        const auto E=[&](double r) { return std::exp(-m/r)/std::sqrt(1-m/r); };
        const auto L=[&](double r) { return r*std::sqrt(m/(r-m)); };
        const int n=20000;
        const double h=std::log(out/r_in)/n;
        double energy=0, momentum=0;
        for (int i=0;i<n;++i) {
            const double r=r_in*std::exp((i+.5)*h), rp=dneg_profile(l_of(r,p),p).r_prime;
            const double f=4*M_PI*std::exp(-m/r)*r*flux(r,rp)*r*h/rp;   // dl = dr/r'
            energy+=f*E(r); momentum+=f*L(r);
        }
        const double w=L(out)-L(r_in)-momentum, Om=std::exp(-m/out)*std::sqrt(m/(out*out*out));
        const double miss=std::abs(energy-(E(out)-Om*w-E(r_in)));
        std::cout<<"flux from r="<<r_in<<": radiates "<<energy<<" of the rest mass, budget off by "<<miss<<'\n';
        check(miss<1e-6 && w>0);
        if (r_in==3) check(std::abs(energy-(1-std::sqrt(2.)*std::exp(-.5)))<2e-5);
    }
    // Weak field: 3 m/(8 pi r^3) (1 - sqrt(r_in/r)), times r'.
    const DnegParams weak{1,.01,1,false,0,false,1e-5};
    const WormholeFlux flux(weak,2,50);
    for (double r : {3.,8.,30.}) {
        const double newton=3*weak.mass/(8*M_PI*r*r*r)*(1-std::sqrt(2/r));
        check(std::abs(flux(r,1)/newton-1)<1e-4);
    }
    // In a disk: the same texture, dimmed by F, and black at the zero-torque edge.
    const DnegParams p{1,.3,.7,false,0,false,1.5};
    for (auto palette : {DiskPalette::BLACKBODY,DiskPalette::INTERSTELLAR,DiskPalette::STRATIFIED}) {
        WormholeDisk d; d.enabled=true; d.palette=palette; d.inner=1; d.outer=12; d.derived_flux=true;
        wormhole_circular_orbits(d,p);
        const WormholeMaterial sides[]{WormholeMaterial(d,p),WormholeMaterial(d,p)};
        const auto at=[&](double r) {
            WormholeLayers layers{sides,0};
            WormholeState from{l_of(r,p),M_PI/2-1e-4,.3,0,.5,std::exp(-p.mass/40),0};
            auto to=from;
            rk4_step_wormhole(p,to,.01*r);
            layers.cross(from,to,.01*r,p);
            return layers.light.r;
        };
        const double edge=at(3.02), bright=at(5);
        check(std::isfinite(edge) && std::isfinite(bright) && bright>0 && edge<.02*bright);
    }
}

// DNEG with spin, against solutions that do not use the tracer or the table.
static void rotation() {
    // r = rho + |l| (no tunnel, no lensing length, no mass): omega = 2J/r^3 exactly.
    DnegParams cone{1.5,0,0};
    cone.drag=dneg_drag(cone,.4);
    const double J=.4*1.5*1.5;
    double table=0;
    for (double l : {0.,.013,.7,3.,50.,4000.}) {
        const double exact=2*J/std::pow(1.5+l,3);
        table=std::max({table,std::abs(cone.drag->at(l)-exact),
                        std::abs(cone.drag->at(-l)-(4*J/std::pow(1.5,3)-exact))});
    }
    // In general: J is the angular momentum read far away, and r^4 omega'/N is constant.
    DnegParams p{1,.3,.7,false,0,false,1.5};
    p.drag=dneg_drag(p,.3);
    double field=std::abs(p.drag->at(1e4)*std::pow(dneg_profile(1e4,p).r,3)/(2*.3)-1)*1e-2;
    for (double l : {-7.,-1.3,-.1,.2,.9,4.,20.}) {
        const double h=1e-4, r=dneg_profile(l,p).r;
        const double dw=(p.drag->at(l+h)-p.drag->at(l-h))/(2*h);
        field=std::max(field,std::abs(dw*std::pow(r,4)/std::exp(-1.5/r)+6*.3));
    }
    // Force: central difference of the Hamiltonian.
    double force=0, orbit=0;
    for (double l : {-6.,-2.,-.5,.8,1.7,9.}) for (double th : {.4,1.3,2.5}) {
        const WormholeState s{l,th,.2,.3,.9,-.7,-1.1};
        const double h=1e-5;
        const auto H=[&](double dl, double dth) {
            auto q=s; q.l+=dl; q.theta+=dth; return wormhole_hamiltonian(q,p);
        };
        double a,b,c,fl,fth;
        geodesic_rhs_wormhole(s,p,a,b,c,fl,fth);
        force=std::max({force,std::abs(fl+(H(h,0)-H(-h,0))/(2*h)),std::abs(fth+(H(0,h)-H(0,-h))/(2*h))});
    }
    // Circular orbits: no radial force on (E, L), and the angular speed of the geodesic.
    for (double l : {-9.,-4.,4.,9.}) for (double sense : {1.,-1.}) {
        const DnegOrbit o(l,sense,p);
        const double shift=l<0?p.drag->far_b:0;   // B's energy and angular speed in A's frame
        double dl,dth,dph,fl,fth;
        geodesic_rhs_wormhole({l,M_PI/2,0,0,0,o.E+shift*o.L,o.L},p,dl,dth,dph,fl,fth);
        const double N=dneg_lapse(dneg_profile(l,p).r,p);
        const double dt=(o.E+shift*o.L-p.drag->at(l)*o.L)/(N*N);
        orbit=std::max({orbit,std::abs(fl),std::abs(dph/dt-shift-o.Omega)});
        check(o.v*sense>0);
    }
    // Stable edge: curvature of the effective potential changes sign there. With
    // J = 0.3 the orbits along the rotation stay stable down to the throat.
    check(dneg_stable_edge(0,1,p)==p.rho && dneg_stable_edge(1,-1,p)==p.rho);
    DnegParams gentle=p; gentle.drag=dneg_drag(p,.05);
    for (const DnegParams& q : {gentle,p}) for (int side : {0,1}) for (double sense : {1.,-1.}) {
        const double edge=dneg_stable_edge(side,sense,q);
        if (edge==q.rho) continue;
        const auto curvature=[&](double r0) {
            const double l0=(side?-1:1)*dneg_l(r0,q), h=1e-3;
            const DnegOrbit o(l0,sense,q);
            const auto P=[&](double l) {   // p_l^2 of a unit mass with this E and L
                const double r=dneg_profile(l,q).r, u=(o.E-q.drag->local(l)*o.L)/std::exp(-1.5/r);
                return u*u-1-o.L*o.L/(r*r);
            };
            return (P(l0+h)+P(l0-h)-2*P(l0))/(h*h);
        };
        std::cout<<"  J="<<q.drag->J<<" side "<<"AB"[side]<<(sense>0?" +":" -")<<": stable from r="<<edge<<'\n';
        check(edge>q.rho && curvature(edge*1.002)<0 && curvature(edge*.998)>0);
    }
    // Against the rotation, seen from either mouth, the edge is farther out.
    check(dneg_stable_edge(0,1,gentle)<3 && dneg_stable_edge(0,-1,gentle)>3);
    check(std::abs(dneg_stable_edge(0,1,gentle)-dneg_stable_edge(1,-1,gentle))<1e-7);
    // Shadow edges in the plane: a ray gets through if -E/|L| exceeds N/r -+ omega
    // everywhere, B's side included (the momenta point into the past).
    IntegratorControls c; c.tol=1e-11;
    const double l0=40;
    const auto ray=[&](const DnegParams& q, double side, double s) {   // s = sine at the camera
        const double r=dneg_profile(l0,q).r, L=s*r;
        const double E=q.drag->at(side*l0)*L-dneg_lapse(r,q);
        return trace_single_wormhole({side*l0,M_PI/2,0,-side*std::sqrt(1-s*s),0,E,L},q,2000,c);
    };
    double shadow=0;
    for (double sign : {1.,-1.}) {
        double lo=0, hi=.6;
        for (int i=0;i<40;++i) {
            const double s=(lo+hi)/2;
            (ray(p,1,sign*s).out==Outcome::ESCAPED_B ? lo : hi)=s;
        }
        const double r=dneg_profile(l0,p).r, L=sign*lo*r;
        const double inverse=(p.drag->at(l0)*L-dneg_lapse(r,p))/L;   // E/L
        double peak=0;
        for (int i=-400000;i<400000;++i) {
            const double l=i*5e-5, x=dneg_profile(l,p).r;
            peak=std::max(peak,std::exp(-1.5/x)/x-sign*p.drag->at(l));
        }
        shadow=std::max(shadow,std::abs(-sign*inverse-peak));
    }
    // A ray without angular momentum is only dragged: in B's frame, back in time,
    // phi = int (far_b - omega) dl/N, most of it B turning while the light crosses A.
    double drag=0;
    {
        const int n=400000;
        const double top=std::asinh(2000.), low=std::asinh(l0), h=(top+low)/n;
        for (int i=0;i<n;++i) {
            const double l=std::sinh(-top+(i+.5)*h);
            drag+=(p.drag->far_b-p.drag->at(l))/dneg_lapse(dneg_profile(l,p).r,p)*std::sqrt(1+l*l)*h;
        }
        drag=std::abs(std::remainder(drag-ray(p,1,0).phi_esc,2*M_PI));
    }
    // From B the wormhole turns the other way: the same ray with -J seen from A.
    DnegParams back=p; back.drag=dneg_drag(DnegParams{1,.3,.7,false,0,false,1.5},-.3);
    double mirror=0;
    for (double s : {-.3,-.12,-.03,.05,.1,.25}) {
        const auto from_a=ray(back,1,s), from_b=ray(p,-1,s);
        const bool through=from_a.out==Outcome::ESCAPED_B;
        check(from_b.out==(through?Outcome::ESCAPED:Outcome::ESCAPED_B));
        mirror=std::max(mirror,std::abs(std::remainder(from_a.phi_esc-from_b.phi_esc,2*M_PI)));
    }
    // Slow rotation tends to the wormhole at rest.
    DnegParams rest=p, slow=p;
    rest.drag=nullptr; slow.drag=dneg_drag(rest,1e-7);
    const double r=dneg_profile(l0,p).r, b=.2*r;
    const auto a0=trace_single_wormhole({l0,M_PI/2,0,-std::sqrt(1-.04),0,dneg_lapse(r,p),b},rest,2000,c);
    const double limit=std::abs(std::remainder(a0.phi_esc-ray(slow,1,.2).phi_esc,2*M_PI));
    std::cout<<"rotation: table "<<table<<", field "<<field<<", force "<<force<<", orbits "<<orbit
             <<", shadow edges "<<shadow<<", drag "<<drag<<", mirror "<<mirror<<", slow limit "<<limit<<'\n';
    check(table<1e-9 && field<1e-5 && force<1e-7 && orbit<1e-12 && shadow<1e-7 && drag<1e-5 && mirror<1e-7 && limit<1e-5);

    // At the throat omega = far_b/2 is known; it is where the dragging is fastest here.
    check(std::abs(dneg_drag_speed(p)/(p.drag->far_b/2*std::exp(1.5))-1)<1e-12 && dneg_drag_speed(rest)==0);

    // Flux: what it radiates is what the orbits lose, on both sides and both ways round.
    for (int side : {0,1}) for (double sense : {1.,-1.}) {
        WormholeDisk d; d.inner=1.1; d.outer=3e4; d.speed=sense;
        wormhole_circular_orbits(d,p,side);
        const WormholeFlux flux(p,d.inner,d.outer,side,sense);
        const double sign=side?-1:1;
        const DnegOrbit in(sign*dneg_l(d.inner,p),sense,p), out(sign*dneg_l(d.outer,p),sense,p);
        double energy=0, momentum=0;
        const int n=20000;
        const double h=std::log(d.outer/d.inner)/n;
        for (int i=0;i<n;++i) {
            const double x=d.inner*std::exp((i+.5)*h), l=sign*dneg_l(x,p), rp=dneg_profile(l,p).r_prime;
            const DnegOrbit o(l,sense,p);
            const double f=4*M_PI*std::exp(-1.5/x)*x*flux(x,rp)*x*h/std::fabs(rp);
            energy+=f*o.E; momentum+=f*o.L;
        }
        const double w=out.L-in.L-momentum;
        const double miss=std::abs(energy-(out.E-out.Omega*w-in.E));
        std::cout<<"  flux "<<"AB"[side]<<(sense>0?" +":" -")<<": radiates "<<energy<<", budget off by "<<miss<<'\n';
        check(energy>0 && miss<2e-5);
    }
    const WormholeFlux f0(rest,3.5,20), f1(slow,3.5,20,0,1);
    for (double x : {4.,6.,15.}) {
        const double rp=dneg_profile(dneg_l(x,p),p).r_prime;
        check(std::abs(f1(x,rp)/f0(x,rp)-1)<1e-4);
    }
}

// Seen from above the equator, what turns anticlockwise comes towards us on the left:
// the disk is brighter there, and light can pass closer to the throat.
static void turns_the_right_way() {
    const int W=160;
    IntegratorControls c; c.tol=1e-8;
    for (bool teo : {false,true}) for (double sense : {1.,-1.}) {
        FrameParams fp;
        fp.spacetime=Spacetime::DNEG_WORMHOLE;
        fp.wh_rho=1; fp.wh_a_tunnel=.01; fp.wh_M_lens=.5; fp.wh_teo=teo; fp.wh_spherical=true;
        fp.wh_mass=teo?0:1.2; fp.wh_spin=.2*sense;
        fp.r_obs=20; fp.theta=80; fp.phi=0; fp.fov=34;
        fp.wh_disks[0].enabled=true; fp.wh_disks[0].palette=DiskPalette::BLACKBODY;
        fp.wh_disks[0].inner=4; fp.wh_disks[0].outer=5; fp.wh_disks[0].speed=.4*sense;
        const auto tracer=make_wormhole_tracer(W,3,fp,c,0,0,nullptr);
        const WormholeMaterial sides[]{wormhole_screen_material(fp,tracer.dp,0),wormhole_screen_material(fp,tracer.dp,1)};
        int hole[2]{}; double light[2]{};
        for (int x=0;x<W;++x) {
            const auto s=tracer.cam.pixel_ray(x,1,tracer.dp);
            hole[x>=W/2]+=trace_single_wormhole(s,tracer.dp,400,c).out==Outcome::ESCAPED_B;
            WormholeLayers layers{sides,0};
            trace_wormhole_path(s,tracer.dp,400,c,layers);
            light[x>=W/2]+=layers.light.r;
        }
        const int toward=sense>0?0:1;   // left half for a positive sense
        std::cout<<(teo?"teo":"dneg")<<" sense "<<sense<<": opening "<<hole[0]<<" | "<<hole[1]
                 <<", light "<<light[0]<<" | "<<light[1]<<'\n';
        check(hole[toward]<hole[1-toward] && light[toward]>1.2*light[1-toward]);
    }
}

// With an edge the opacity vanishes at both rims and is whole in the middle, so a
// ray just inside a rim sees what is behind; without one it is the same everywhere.
static void rims_fade() {
    const DnegParams p{1,.01,1};
    for (double edge : {0.,.25}) {
        WormholeDisk d; d.enabled=true; d.opacity=.8; d.inner=4; d.outer=8; d.edge=edge;
        d.palette=DiskPalette::BLACKBODY;
        const WormholeMaterial sides[]{WormholeMaterial(d),WormholeMaterial(d)};
        const auto left=[&](double r) {
            WormholeLayers layers{sides,0};
            WormholeState from{dneg_l(r,p),M_PI/2-1e-6,0,0,1,1,0};
            auto to=from;
            rk4_step_wormhole(p,to,1e-4);
            layers.cross(from,to,1e-4,p);
            return layers.remaining;
        };
        check(std::abs(left(6)-.2)<1e-12);
        for (double r : {4.001,7.999}) check(edge>0 ? left(r)>.999 : std::abs(left(r)-.2)<1e-12);
        if (edge>0) check(std::abs(left(4.5)-.6)<1e-3 && std::abs(left(7.5)-.6)<1e-3);
    }
}

static void mouth_turns_only_b() {
    const auto yaw=wormhole_rotation(90,0,0), any=wormhole_rotation(20,-50,130);
    double th=1, ph=.5;
    yaw.apply_angles(th,ph);
    check(std::abs(th-1)<1e-14 && std::abs(ph-.5-M_PI/2)<1e-14);
    const double v[]{.2,-.7,.4};
    double w[3],back[3];
    any.apply(v,w); any.apply_transposed(w,back);
    for (int i=0;i<3;++i) check(std::abs(back[i]-v[i])<1e-14);

    FrameParams fp;
    fp.spacetime=Spacetime::DNEG_WORMHOLE; fp.r_obs=6; fp.fov=60;
    IntegratorControls c; c.tol=1e-8;
    const auto plain=make_wormhole_tracer(40,24,fp,c,0,0,nullptr);
    fp.wh_mouth_b[0]=20; fp.wh_mouth_b[1]=-50; fp.wh_mouth_b[2]=130;
    const auto turned=make_wormhole_tracer(40,24,fp,c,0,0,nullptr);
    int a=0,b=0;
    for (int y=0;y<24;++y) for (int x=0;x<40;++x) {
        GeoPixel p{},q{};
        plain(x,y,p); turned(x,y,q);
        check(p.outcome==q.outcome);
        double t=p.theta_esc, f=p.phi_esc;
        if (p.outcome==uint8_t(Outcome::ESCAPED_B)) { any.apply_angles(t,f); ++b; } else ++a;
        check(std::abs(t-q.theta_esc)<1e-5 && std::abs(std::remainder(f-q.phi_esc,2*M_PI))*std::sin(t)<1e-5);
    }
    std::cout<<"mouth B: "<<b<<" rays turned, "<<a<<" untouched\n";
    check(a>50 && b>50);
}

// The three-equation tracer against the full equations of motion stepped with RK4,
// which share only the metric: same universe, same direction on the sky.
static void dneg_against_rk4() {
    for (double mass : {0.,.5}) for (double spin : {0.,.05}) for (double side : {1.,-1.}) for (double polar : {70.,3.}) {
        DnegParams p{1,.2,.6,false,0,false,mass};
        p.drag=dneg_drag(p,spin);
        const int W=15,H=9; const double sky=100;
        const WormholeCamera camera(12*side,polar,40,60,W,H);
        double worst=0; int through=0;
        for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
            const auto start=camera.pixel_ray(x,y,p,.3,.2);
            const auto hit=trace_single_wormhole(start,p,sky,{20000,1,1e-10});
            auto s=start, last=s;
            s.phi_b=s.phi;
            double h=.1;
            for (int i=0;i<200000 && std::abs(s.l)<sky;++i) { last=s; rk4_adaptive_wormhole(p,s,h,1e-11); }
            // Land on the sphere: bisect the length of the last step.
            double lo=0,hi=100;
            for (int i=0;i<50;++i) {
                const double m=(lo+hi)/2; s=last;
                for (int j=0;j<8;++j) rk4_step_wormhole(p,s,m/8);
                (std::abs(s.l)<sky ? lo : hi)=m;
            }
            check(hit.out==(s.l<0 ? Outcome::ESCAPED_B : Outcome::ESCAPED));
            through+=s.l*side<0;
            const double phi=s.l<0 && p.drag ? s.phi_b : s.phi;
            const double cosine=std::cos(hit.theta_esc)*std::cos(s.theta)
                +std::sin(hit.theta_esc)*std::sin(s.theta)*std::cos(hit.phi_esc-phi);
            worst=std::max(worst,std::sqrt(std::max(0.,2-2*cosine)));
        }
        std::cout<<"DNEG vs RK4, m "<<mass<<" spin "<<spin<<" side "<<side<<" theta "<<polar
                 <<": "<<through<<" through, direction within "<<worst<<'\n';
        check(through>3 && worst<1e-6);
    }
    // On the axis nothing is singular: every ray arrives.
    const DnegParams p{1,.01,1};
    const WormholeCamera camera(8,0,0,60,15,9);
    for (int y=0;y<9;++y) for (int x=0;x<15;++x) {
        const auto out=trace_single_wormhole(camera.pixel_ray(x,y,p),p,1e4,{500,1,1e-9}).out;
        check(out==Outcome::ESCAPED || out==Outcome::ESCAPED_B);
    }
}

// Disks: the light found with the steps of DOP853 and with those of RK4.
static void disks_against_rk4() {
    const DnegParams p{1,.01,.5,false,0,false,.6};
    WormholeDisk d; d.enabled=true; d.opacity=.6; d.palette=DiskPalette::BLACKBODY; d.inner=2; d.outer=8; d.edge=.25;
    d.tilt=30; d.tilt_azimuth=20;
    const WormholeMaterial a(d,p);
    d.tilt=70; d.tilt_azimuth=100; d.inner=1.5; d.speed=-d.speed;
    const WormholeMaterial sides[]{a,WormholeMaterial(d,p,1)};
    const int W=41,H=25; const WormholeCamera camera(20,75,10,40,W,H);
    int hits=0,wrong=0;
    for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
        const auto ray=camera.pixel_ray(x,y,p,.3,.2);
        WormholeLayers now{sides,0},rk4{sides,0};
        trace_wormhole_path(ray,p,200,{20000,1,1e-9},now);
        trace_teo_path(ray,p,200,{20000,1,1e-10},rk4);
        hits+=now.remaining<1;
        wrong+=std::abs(now.remaining-rk4.remaining)>1e-5
            || std::abs(now.light.g-rk4.light.g)>1e-4*(1e-3+rk4.light.g);
    }
    std::cout<<"Tilted disks vs RK4: "<<hits<<" hits, "<<wrong<<" differ\n";
    check(hits>300 && wrong<=2);
}

// --wh-disk-flow renew: steady light and contrast, no patch older than half a life, and
// a patch replaced only while it cannot be seen.
static void patches() {
    double was[3]{1,1,1}, before[3]{};
    for (int i=0;i<=4000;++i) {
        double sum = 0, squares = 0;
        for (int k=0;k<3;++k) {
            const DiskPatch a = disk_patch(k,i*.01,7);
            sum += a.weight; squares += a.weight*a.weight;
            check(std::fabs(a.age) <= 3.5+1e-9);
            if (i>0 && a.turn!=before[k]) check(a.weight<1e-4 && was[k]<1e-4);
            was[k] = a.weight; before[k] = a.turn;
        }
        check(std::fabs(sum-1)<1e-12 && std::fabs(squares-.5)<1e-12);
    }
    // One turn of the inner edge, at the speed the gas has there.
    DnegParams p{1,.01,.5,false,0,false,.6};
    WormholeDisk d;
    d.enabled = true; d.inner = 3; d.outer = 8; d.speed = .4; d.flow = DiskFlow::RENEW;
    const WormholeMaterial m(d,p);
    check(std::fabs(m.life-2*M_PI*3/(.4*std::exp(-.6/3)))<1e-9);
    check(std::fabs(m.rigid)<2*M_PI/m.life && m.rigid>0);
}

int main() {
    patches();
    dneg_against_rk4();
    disks_against_rk4();
    emitter_against_metric();
    tilt_is_a_rotation();
    potential();
    derived_flux();
    rotation();
    turns_the_right_way();
    rims_fade();
    mouth_turns_only_b();
    for (bool teo : {false,true}) for (bool sphere : {false,true}) {
        const DnegParams p{1,.01,1,teo,.1,sphere};
        WormholeDisk a,b;
        a.enabled=b.enabled=true;
        a.palette=b.palette=DiskPalette::BLACKBODY;
        a.opacity=.25;
        b.opacity=.5;
        a.temperature=3000;
        b.temperature=15000;
        const WormholeMaterial disks[]{WormholeMaterial(a),WormholeMaterial(b)};
        auto pass = [&](WormholeLayers& layers, double side) {
            WormholeState from{side*4,M_PI/2-.001,0,0,1,teo?-1.:1.,0};
            auto to=from;
            rk4_step_wormhole(p,to,.1);
            return layers.cross(from,to,.1,p);
        };
        WormholeLayers layers{disks,0};
        check(!pass(layers,1) && layers.remaining==.75);
        const auto first=layers.light;
        check(first.r>first.b && first.r>0);
        check(!pass(layers,-1) && layers.remaining==.375);
        const auto both=layers.light;
        layers.reset();
        check(!pass(layers,-1) && layers.remaining==.5);
        check(std::abs(both.b-first.b-.75*layers.light.b)<1e-10);
        a.opacity=0;
        b.opacity=1;
        const WormholeMaterial other[]{WormholeMaterial(a),WormholeMaterial(b)};
        WormholeLayers clear{other,0};
        check(!pass(clear,1) && clear.remaining==1 && clear.light.r==0);
        check(pass(clear,-1) && clear.remaining==0);
        for (double side : {-1.,1.}) {
            WormholeCamera cam(15*side,80,0,30,64,36);
            int hits[2]{};
            for (int y=0;y<36;y+=2) for (int x=0;x<64;x+=2) {
                WormholeLayers path{disks,0};
                auto ray=cam.pixel_ray(x,y,p);
                trace_wormhole_path(ray,p,100,{5000,1,1e-6},path);
                hits[0]+=path.remaining==.75;
                hits[1]+=path.remaining==.5;
            }
            check(hits[0]>0 && hits[1]>0);
        }
    }
}
