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
    for (int model=0;model<4;++model) for (double tilt : {0.,25.,70.,140.}) for (double az : {0.,50.,200.})
    for (double l : {-4.,-1.5,1.5,6.}) for (double psi=0.1;psi<6.2;psi+=0.7) for (double v : {-.6,.3}) {
        const DnegParams p{1,.01,1,model==1||model==2,.3,model==1,model==3?.8:0};
        const auto q=wormhole_tilt(tilt,az);
        const double in[]{std::cos(psi),std::sin(psi),0}, dn[]{-std::sin(psi),std::cos(psi),0};
        double x[3],t[3];
        q.apply(in,x); q.apply(dn,t);                       // position and orbital direction
        const double th=std::acos(x[2]), ph=std::atan2(x[1],x[0]);
        const double st=std::sin(th), ct=std::cos(th);
        const double r=p.teo?teo_profile(l,1).r:dneg_profile(l,p).r;
        const auto f=p.teo?teo_fields(r,th,p):TeoPotentials{std::exp(-p.mass/r),0,0};
        const double gam=1/std::sqrt(1-v*v), R=p.teo?r*f.N:r;       // Teo K = N, DNEG K = 1
        const double ut=gam/f.N;
        const double uth=gam*v*(t[0]*ct*std::cos(ph)+t[1]*ct*std::sin(ph)-t[2]*st)/R;
        const double uph=gam*v*(-t[0]*std::sin(ph)+t[1]*std::cos(ph))/(R*st)+f.omega*ut;
        norm=std::max(norm,std::abs(-f.N*f.N*ut*ut+R*R*uth*uth+R*R*st*st*(uph-f.omega*ut)*(uph-f.omega*ut)+1));
        // Camera-normalised photon into the past: p_t = -E (Teo E is signed; DNEG means p_t = 1).
        const double E=p.teo?-1.05:1, L=.4*r, pth=.3*r;
        const double pt=p.teo?-E:1;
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

int main() {
    emitter_against_metric();
    tilt_is_a_rotation();
    potential();
    derived_flux();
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
