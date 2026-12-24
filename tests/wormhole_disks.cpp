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
    for (int model=0;model<3;++model) for (double tilt : {0.,25.,70.,140.}) for (double az : {0.,50.,200.})
    for (double l : {-4.,-1.5,1.5,6.}) for (double psi=0.1;psi<6.2;psi+=0.7) for (double v : {-.6,.3}) {
        const DnegParams p{1,.01,1,model>0,.3,model==1};
        const auto q=wormhole_tilt(tilt,az);
        const double in[]{std::cos(psi),std::sin(psi),0}, dn[]{-std::sin(psi),std::cos(psi),0};
        double x[3],t[3];
        q.apply(in,x); q.apply(dn,t);                       // position and orbital direction
        const double th=std::acos(x[2]), ph=std::atan2(x[1],x[0]);
        const double st=std::sin(th), ct=std::cos(th);
        const double r=p.teo?teo_profile(l,1).r:dneg_profile(l,p).r;
        const auto f=p.teo?teo_fields(r,th,p):TeoPotentials{1,0,0};
        const double gam=1/std::sqrt(1-v*v), R=r*f.N;       // K = N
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
