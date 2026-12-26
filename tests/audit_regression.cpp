// Exercises the actual renderer helpers and the actual CUDA tracing function.
// CUDA_HOST_TEST changes only execution qualifiers and omits the GPU launcher.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"
#define KERRTRACE_CUDA_HOST_TEST
#include "../gpu/cuda/tracer.cu"

#include <filesystem>

namespace {
int failures = 0;
void check(bool ok, const char* description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}
bool near(double x, double y, double tol=1e-10) {
    return std::isfinite(x) && std::isfinite(y) && std::abs(x-y)<tol;
}
void physics_tests() {
    {
        KNdSMetric g(1,.998);
        Camera cam(40,80,15,45,48,27);
        auto ray = cam.pixel_ray(20,12,g,0,0);
        IntegratorControls ctl;
        ctl.max_steps = 1;
        for (auto method : {Integrator::RK4_DOUBLING, Integrator::DOPRI5}) {
            auto bl = trace_single(ray,g,g.r_isco(),12,42,method,ctl,nullptr);
            auto ks = trace_single_ks(ray,g,g.r_isco(),12,42,method,ctl,nullptr);
            check(bl.out == Outcome::MAX_STEPS_REACHED && ks.out == bl.out,
                  "step budget is not an escape in BL or KS");
        }
        KNdSParams_CUDA kp{1,.998,0,0,g.r_horizon(),g.r_isco(),12,0};
        for (int chart : {0,1}) {
            CameraParams_CUDA cp{40,cam.theta_obs,cam.phi_obs,cam.fov_h,48,27,chart,1,1,1,1e-9,0,0};
            check(d_trace_one(20,12,kp,cp).outcome == GEO_STEP_LIMIT,
                  "CUDA host step budget is not an escape");
        }
        ray.pr = NAN;
        auto invalid = trace_single(ray,g,g.r_isco(),12,42,Integrator::RK4_DOUBLING,ctl,nullptr);
        GeoPixel pixel{};
        store_single_ray(invalid, pixel);
        check(pixel.outcome == GEO_NUMERIC_FAILURE, "invalid ray is not a sky pixel");
        std::vector<GeoPixel> edge(3);
        edge[0].outcome = 1;
        edge[2].outcome = GEO_NUMERIC_FAILURE;
        check(ring_boundary_pixels(edge,3,1).empty(), "direct hits and diagnostics are not photon rings");
        edge[0].ring_order = 1;
        check(ring_boundary_pixels(edge,3,1).size() == 2, "first ring still triggers refinement");
        TraceResult disk{Outcome::DISK_HIT, 6, 1};
        disk.behind_out = Outcome::MAX_STEPS_REACHED;
        store_single_ray(disk, pixel);
        check(pixel.outcome == 1 && trace_status(pixel) == GEO_STEP_LIMIT,
              "disk hit retains failed continuation");
    }
    {
        const KNdSMetric flat(0, 0);
        double dr, dt, dpr, dpt;
        geodesic_rhs(flat, 4, M_PI/4, 0.5, 2, -1, 1, dr, dt, dpr, dpt);
        check(near(dr, .5) && near(dt, .125) && near(dpr, 6.0/64) && near(dpt, .125),
              "flat spherical Hamilton equations including angular forces");
        double dx, dy, dz, dpx, dpy, dpz;
        geodesic_rhs_ks(flat, {4, 2, 1, .6, 0, .8, -1}, dx, dy, dz, dpx, dpy, dpz);
        check(near(dx, .6) && near(dy, 0) && near(dz, .8)
              && near(dpx, 0) && near(dpy, 0) && near(dpz, 0),
              "flat Cartesian ray moves at constant momentum");
    }
    using kt::StepPolicy;
    double h = 20;
    check(kt::rk4_adjust<StepPolicy::Wormhole>(h, 0, 1e-7) && h == 50,
          "wormhole step cap");
    check(kt::rk4_adjust<StepPolicy::Affine>(h, 0, 1e-7) && h == 100,
          "affine step cap");
    h = 1e-10;
    check(!kt::rk4_adjust<StepPolicy::CudaAffine>(h, NAN, 1e-7) && h == 1e-10,
          "CUDA retains step floor on invalid error");
    check(!kt::rk4_adjust<StepPolicy::Affine>(h, NAN, 1e-7) && h == 1e-6,
          "CPU recovers from invalid error at step floor");
    h = 1;
    double state = 0;
    check(!kt::rk4_doubling<StepPolicy::Affine>(state, h, 1e-7,
              [](double& x, double dt) { x += dt*dt; return true; },
              [](double x, double y) { return std::abs(x-y); })
          && state == 0 && h > 0 && h <= 0.5, "rejected step leaves state unchanged");
    h = 1;
    check(!kt::rk4_adjust<StepPolicy::Mino>(h, 1e8, 1e-8) && h == 0.1,
          "Mino rejection shrink limit");
    WormholeState wh{0.1, 1.2, 0.0, -1.0, 0.1, 1.25, 0.3};
    for (int i = 0; i < 30; ++i) rk4_step_wormhole(DnegParams{}, wh, 0.01);
    check(wh.l < 0 && wh.E == 1.25 && wh.L == 0.3, "wormhole throat crossing preserves E and L");

    // Finite first derivative, overflowing radial potential at the midpoint.
    SeparableState sep{6, 1, 0, 1e150, 0};
    check(!rk4_step_separable_kerr({1, .5, 1, 2, 1}, sep, .1)
          && sep.r == 6 && sep.theta == 1 && sep.phi == 0 && sep.ur == 1e150 && sep.uth == 0,
          "invalid Kerr midpoint rejects the step without modifying state");
    for (double q : {0.0, 0.1}) for (double lambda : {0.0, 1e-4, -1e-4}) {
        KNdSMetric positive(1,.5,q,lambda), negative(1,-.5,q,lambda);
        const double rp=positive.r_isco(), rn=negative.r_isco();
        check(near(rp,rn,1e-5) && rp>3 && rp<6, "general ISCO respects corotating spin reflection");
    }
    KNdSMetric rn(1,0,1,0);
    check(near(rn.r_isco(),4.0,3e-4), "extremal Reissner-Nordstrom ISCO is 4M");
    KNdSMetric g(1,0,0,0);
    for (double observer : {10.,40.,1000.}) {
        Camera cam(observer,80,0,45,32,18);
        auto s=cam.angle_ray(0,0,g);
        const double frequency=-s.pt*g.static_observer_ut(s.r,s.theta);
        const double expected=std::sqrt(1.-3./8.)/std::sqrt(1.-2./observer);
        check(near(frequency,1.) && near(g.disk_frequency_shift(8,s.pt,s.pphi,frequency),expected),
              "redshift agrees with analytic finite-observer Schwarzschild value");
        check(near(d_robust_disk_redshift(8,s.pt,s.pphi,1,0,0,0,g.static_observer_ut(s.r,s.theta)),expected),
              "CUDA redshift agrees with independent Schwarzschild value");
    }
    ColorParams colors;colors.radial_profile=DiskRadialProfile::PHYSICAL_NT;
    const double isco=KNdSMetric(1,.5,0,0).r_isco();
    for(double radius : {5.,8.,12.}) {
        // The flux takes the spin as the orbit sees it (C2); a corotating disk
        // sees +|a| for either sign of a.
        const double ap=disk_orbit_spin(.5,0), am=disk_orbit_spin(-.5,0);
        const double plus=disk_flux_raw(radius,isco,ap,colors)/disk_flux_reference(isco,12,ap,colors);
        const double minus=disk_flux_raw(radius,isco,am,colors)/disk_flux_reference(isco,12,am,colors);
        check(near(plus,minus),"normalized NT proxy is invariant under corotating spin reflection");
    }
    for(double spin : {0.,.5,-.5,.998}) {
        KNdSMetric k(1,spin,0,0);Camera cam(40,80,15,45,32,18);
        auto s=cam.angle_ray(.03,-.02,k);
        double x,y,z,r,th,ph,px,py,pz;
        const double phi=s.phi+d_twist(s.r,spin,1,0);
        kt::BL_to_KS_spatial(s.r,s.theta,phi,spin,x,y,z);
        d_KS_to_BL_spatial(x,y,z,spin,r,th,ph);
        check(near(r,s.r) && near(th,s.theta) && near(ph,phi),"CUDA spatial embedding round-trip");
        bool converted=d_BL_covector_to_KS(s.r,s.theta,phi,spin,s.pr,s.ptheta,s.pphi,s.pt,1,0,px,py,pz);
        double p[]={s.pt,px,py,pz};
        check(converted && std::abs(k.hamiltonian_KS(0,x,y,z,p,true))<1e-10,
              "CUDA BL-to-KS transform preserves the null covector and Killing energy");
        double pr, ptheta, pphi;
        d_KS_covector_to_BL(s.r,s.theta,phi,spin,px,py,pz,s.pt,1,0,pr,ptheta,pphi);
        check(converted && near(pr,s.pr) && near(ptheta,s.ptheta) && near(pphi,s.pphi),
              "CUDA full covector transform round-trip");
        const double expected=k.disk_frequency_shift(8,s.pt,s.pphi,-s.pt*k.static_observer_ut(s.r,s.theta));
        check(near(d_robust_disk_redshift(8,s.pt,s.pphi,1,spin,0,0,k.static_observer_ut(s.r,s.theta)),expected),
              "CUDA redshift has the physical angular-momentum sign");
    }
}
void io_tests() {
    const auto dir=std::filesystem::temp_directory_path()/
        ("kerrtrace-audit-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto path=(dir/"frame.kgeo").string();
    KGeoMeta meta{2,2,1,.5,0,0,4.233,4.233,12,80,0,40};
    std::vector<GeoPixel> pixels(4),loaded;KGeoMeta read{};
    pixels[0].outcome=1;pixels[0].r=8;pixels[0].redshift=.8;
    KGeoProvenance made;made.complete=true;made.set("spacetime","knds");made.set("metric.a",.5);
    made.set("camera.fov_deg",30.0);made.set("solver.chart","bl");
    save_kgeo(path.c_str(),pixels,meta,made);
    KGeoProvenance got;
    check(load_kgeo(path.c_str(),loaded,read,&got) && loaded.size()==4 && loaded[0].r==8,"KGEO valid round-trip");
    check(got.complete && got.find("metric.a") && *got.find("metric.a")=="0.5"
          && got.find("camera.fov_deg") && *got.find("solver.chart")=="\"bl\""
          && got.find("kgeo_version") && *got.find("kgeo_version")=="7"
          && got.find("record_size") && *got.find("record_size")=="80",
          "KGEO v7 keeps the provenance and declares format, record size and schema");
    {
        // Version 4: same records, KGeoMeta right after the version, no provenance.
        std::ofstream f(path,std::ios::binary);const uint32_t v4=4;
        f.write(KGEO_MAGIC,4);f.write(reinterpret_cast<const char*>(&v4),4);
        f.write(reinterpret_cast<const char*>(&meta),sizeof(meta));
        // Its records are the first 64 bytes of today's.
        for(const GeoPixel& p : pixels) f.write(reinterpret_cast<const char*>(&p),64);
    }
    got=KGeoProvenance{};got.complete=true;
    check(load_kgeo(path.c_str(),loaded,read,&got) && loaded[0].r==8 && !got.complete,
          "KGEO v4 still loads, with provenance declared incomplete");
    // Patch one header word of a valid v5 file and expect a refusal.
    auto patched=[&](size_t offset,uint32_t value) {
        save_kgeo(path.c_str(),pixels,meta,made);
        std::fstream f(path,std::ios::in|std::ios::out|std::ios::binary);
        f.seekp(std::streamoff(offset));f.write(reinterpret_cast<const char*>(&value),4);
    };
    patched(8,0x04030201u);check(!load_kgeo(path.c_str(),loaded,read),"KGEO v6 rejects the other byte order");
    patched(16,60);check(!load_kgeo(path.c_str(),loaded,read),"KGEO v6 rejects another record size");
    patched(20,80);check(!load_kgeo(path.c_str(),loaded,read),"KGEO v6 rejects another KGeoMeta size");
    patched(12,200);check(!load_kgeo(path.c_str(),loaded,read),"KGEO v6 rejects an inconsistent header length");
    patched(4,8);check(!load_kgeo(path.c_str(),loaded,read),"KGEO rejects unknown versions");
    {
        // Version 5: 64-byte records without the second hit (v7), and the
        // ring_order byte was the third padding byte (v6).
        pixels[0].ring_order=0;
        save_kgeo(path.c_str(),pixels,meta,made);
        std::string all;{std::ifstream f(path,std::ios::binary);all.assign(std::istreambuf_iterator<char>(f),{});}
        uint32_t hdr=0,json_len=0;std::memcpy(&hdr,&all[12],4);std::memcpy(&json_len,&all[112],4);
        std::string json=all.substr(116,json_len);
        const std::string schema=kgeo_geopixel_schema();
        json.replace(json.find(schema),schema.size(),schema.substr(0,schema.find(",second_r")));
        const std::string v6="_pad:u1:1:2,ring_order:u1:3:1", v5="_pad:u1:1:3";
        const size_t at=json.find(v6);
        check(at!=std::string::npos,"KGEO v6 schema names ring_order");
        json.replace(at,v6.size(),v5);
        json.replace(json.find("\"kgeo_version\": 7"),17,"\"kgeo_version\": 5");
        json.replace(json.find("\"record_size\": 80"),17,"\"record_size\": 64");
        std::string v5file=all.substr(0,112);
        const auto put=[&](size_t off,uint32_t v){std::memcpy(&v5file[off],&v,4);};
        const uint32_t jl=uint32_t(json.size());
        put(4,5);put(12,116+jl);put(16,64);
        v5file.append(reinterpret_cast<const char*>(&jl),4);
        v5file+=json;
        for(const GeoPixel& p : pixels) v5file.append(reinterpret_cast<const char*>(&p),64);
        all=v5file;
        {std::ofstream f(path,std::ios::binary);f.write(all.data(),std::streamsize(all.size()));}
        KGeoProvenance p5;
        check(load_kgeo(path.c_str(),loaded,read,&p5) && loaded.size()==4 && loaded[0].r==8
              && p5.find("ring_order_recorded") && *p5.find("ring_order_recorded")=="false",
              "KGEO v5 still loads, with ring order marked as not recorded");
    }
    {
        // Same size, different meaning: swap two field names in the schema.
        save_kgeo(path.c_str(),pixels,meta,made);
        std::fstream f(path,std::ios::in|std::ios::out|std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
        const size_t at=all.find("theta_esc:f4");
        check(at!=std::string::npos,"KGEO v6 schema lists the GeoPixel fields");
        f.seekp(std::streamoff(at));f.write("theta_ESC",9);
    }
    check(!load_kgeo(path.c_str(),loaded,read),"KGEO v6 rejects a schema that differs from GeoPixel");
    auto raw_header=[&](uint32_t w,uint32_t h) {
        meta.W=w;meta.H=h;const uint32_t v4=4;
        std::ofstream f(path,std::ios::binary);f.write(KGEO_MAGIC,4);
        f.write(reinterpret_cast<const char*>(&v4),4);
        f.write(reinterpret_cast<const char*>(&meta),sizeof(meta));
    };
    raw_header(65536,65536);
    check(!load_kgeo(path.c_str(),loaded,read) && loaded.size()==4,"KGEO rejects overflowing dimensions without changing output");
    raw_header(2,2);check(!load_kgeo(path.c_str(),loaded,read),"KGEO rejects truncated payload before allocation");
    raw_header(0,2);check(!load_kgeo(path.c_str(),loaded,read),"KGEO rejects zero dimensions");
    {std::ofstream f(path,std::ios::binary);f.write("KGEO",4);}
    check(!load_kgeo(path.c_str(),loaded,read),"KGEO rejects truncated header");
    meta.W=meta.H=2;
    save_kgeo(path.c_str(),pixels,meta,made);
    {std::ofstream f(path,std::ios::app|std::ios::binary);f.put('x');}
    check(!load_kgeo(path.c_str(),loaded,read),"KGEO rejects unexpected trailing records");
    bool failed=false;try{save_kgeo((dir/"missing/file.kgeo").string().c_str(),pixels,meta,made);}catch(const std::exception&){failed=true;}
    check(failed,"KGEO writing propagates filesystem errors");
    failed=false;try{std::vector<RGB> rgb(4);write_png((dir/"missing/frame.png").string().c_str(),rgb,2,2);}catch(const std::exception&){failed=true;}
    check(failed,"PNG writing propagates filesystem errors");
    std::filesystem::remove_all(dir);
}
// Disk colour laws (audit C1). Blackbody: T ~ r^-3/4 by default, the thin-disk
// law, 6500 K at r = 6M; 1/2 still available for old frames. Interstellar: the
// colour ramp follows T ~ r^-3/4 instead of the linear fraction of the width.
void colour_law_tests() {
    ColorParams c;
    const double T6=disk_colour_temperature(6,1,1,c), T12=disk_colour_temperature(12,1,1,c);
    check(near(T6,6500,1e-9) && near(T12/T6,std::pow(0.5,0.75),1e-12),
          "blackbody temperature falls as r^-3/4 from 6500 K at r = 6M");
    check(near(disk_colour_temperature(6,1,1.3,c),1.3*6500,1e-9),"blackbody temperature scales with g");
    c.temp_exponent=0.5;
    check(near(disk_colour_temperature(24,1,1,c)/6500,0.5,1e-12),"legacy exponent 1/2 reproduces sqrt(6M/r)");
    c=ColorParams{};
    const double rin=2,rout=12,mid=7;
    check(near(interstellar_ramp_position(rin,rin,rout,c),0,1e-12) && near(interstellar_ramp_position(rout,rin,rout,c),1,1e-12),
          "Interstellar ramp spans 0 at r_in to 1 at r_out");
    const double expected=(1-std::pow(mid/rin,-0.75))/(1-std::pow(rout/rin,-0.75));
    check(near(interstellar_ramp_position(mid,rin,rout,c),expected,1e-12) && expected>0.5,
          "Interstellar ramp follows T ~ r^-3/4, past the linear midpoint at mid-width");
    c.interstellar_ramp_exponent=0;
    check(near(interstellar_ramp_position(mid,rin,rout,c),0.5,1e-12),"ramp exponent 0 restores the linear ramp");
}
// --ring-tint recolours only the photon-ring images, keeping their brightness.
void ring_tint_tests() {
    const RGB warm{220,150,70};
    auto lum=[](RGB c){return 0.2126*c.r+0.7152*c.g+0.0722*c.b;};
    const RGB t0=ring_tint_colour(warm,0), t1=ring_tint_colour(warm,1), t2=ring_tint_colour(warm,2), t5=ring_tint_colour(warm,5);
    check(t0.r==warm.r && t0.g==warm.g && t0.b==warm.b,"ring tint leaves the direct image (n=0) untouched");
    check(t1.b>t1.r && std::abs(lum(t1)/lum(warm)-1)<0.03,"ring tint turns n=1 blue at the same luminance");
    check(t2.r>t2.g && t2.b>t2.g && std::abs(lum(t2)/lum(warm)-1)<0.03 && t5.r==t2.r && t5.b==t2.b,
          "ring tint turns n>=2 violet at the same luminance");
    ColorParams c;c.ring_tint=true;c.ring_order_view=true;
    check(metal_cpu_reason(c,false,false)==nullptr,"Metal runs the ring-order view and tint itself");
    c=ColorParams{};c.ring_refine=4;
    check(metal_cpu_reason(c,false,false)==nullptr,"Metal runs ring refinement itself");
}
// A bundle ray into the horizon is a horizon pixel, not an escape towards the
// north pole: that filled the shadow with the sky's top row when a background
// was set (found 2026-12-02 while auditing sky lookups, D8).
void bundle_horizon_tests() {
    KNdSMetric g(1,.9,0,0);
    Camera cam(60,82,0,30,64,36);
    const BundleResult b=trace_bundle(32,18,cam,g,g.r_isco(),12,63);
    check(b.horizon && !b.disk_hit,"a bundle ray into the shadow reports the horizon");
    const IntegratorControls ctl;
    const KndsFrameSetup setup{cam,g,g.r_isco(),12,63,ctl,0,0,nullptr,false};
    GeoPixel pix{};
    BundlePixelTracer{setup,DiskTransparency{}}(32,18,pix);
    check(pix.outcome==2,"a bundle pixel in the shadow is stored as horizon, not sky");
}
void backend_tests() {
    ColorParams c;
    check(!metal_cpu_reason(c,false,false),"Metal accepts supported blackbody shading");
    // A3: every palette runs on Metal; the pre-v0.3 sin noise of the Interstellar
    // textures (--legacy-noise) does not. Stratified has no noise to switch.
    for(auto palette : {DiskPalette::STRATIFIED,DiskPalette::INTERSTELLAR,DiskPalette::INTERSTELLAR_NASA}) {
        c=ColorParams{};c.palette=palette;
        check(!metal_cpu_reason(c,false,false),"Metal shades every palette");
        c.legacy_noise_hash=true;
        check((metal_cpu_reason(c,false,false)!=nullptr)==(palette!=DiskPalette::STRATIFIED),
              "Metal sends --legacy-noise Interstellar textures to the CPU");
    }
    c=ColorParams{};
    for(double opacity : {0.0,0.5,0.999}) {
        c=ColorParams{};c.disk_opacity=opacity;
        check(metal_cpu_reason(c,false,false)!=nullptr,"Metal sends a transparent disk to CPU compositing");
    }
    c=ColorParams{};c.disk_opacity=1.0;
    check(!metal_cpu_reason(c,false,false),"Metal keeps an opaque disk");
    c=ColorParams{};
    check(metal_cpu_reason(c,true,false)!=nullptr,"Metal routes Jacobi footprint filtering to CPU");
    check(metal_cpu_reason(c,false,true)!=nullptr,"Metal does not silently drop requested KGEO export");
    c.planck_emission=true;check(metal_cpu_reason(c,false,false)!=nullptr,"Metal refuses unsupported emission controls");
    c=ColorParams{};
    check(!cuda_cpu_reason(c,false,RaySolverMode::STANDARD,Integrator::RK4_DOUBLING),"CUDA accepts geometry with shared CPU shading");
    check(cuda_cpu_reason(c,false,RaySolverMode::STANDARD,Integrator::DOPRI5)!=nullptr,"CUDA does not silently ignore DOPRI5");
}
void ks_dopri_tests() {
    const KNdSMetric g(1, .8);
    Camera camera(40, 80, 15, 45, 24, 14);
    IntegratorControls ctl;
    ctl.tol = 1e-10;
    KSState s{};
    check(init_ks_state(camera.pixel_ray(10, 5, g, 0, 0), g, s), "KS DOPRI initial ray");
    const KSState initial = s;
    KSRate cache{};
    double h = 30;
    check(!dopri5_step(g, s, h, cache, 1e-13) && h < 30 && cache.valid &&
          s.X == initial.X && s.Y == initial.Y && s.Z == initial.Z &&
          s.pX == initial.pX && s.pY == initial.pY && s.pZ == initial.pZ,
          "KS DOPRI rejects without moving the ray");
    h = .1;
    check(dopri5_step(g, s, h, cache, ctl.tol) && cache.valid && s.pT == initial.pT,
          "KS DOPRI retry preserves pT");
    KSRate fresh{};
    eval_rhs(g, s, fresh);
    check(std::equal(cache.v, cache.v+6, fresh.v), "KS FSAL matches endpoint derivative");
    int hits = 0, differences = 0;
    double max_dr = 0, max_dg = 0;
    for (int y=0; y<14; ++y) for (int x=0; x<24; ++x) {
        const auto ray = camera.pixel_ray(x,y,g,.25,-.25);
        auto trace = [&](Integrator method) {
            return trace_single_ks(ray,g,g.r_isco(),12,42,method,ctl,nullptr);
        };
        const auto a = trace(Integrator::RK4_DOUBLING), b = trace(Integrator::DOPRI5);
        differences += a.out != b.out;
        if (a.out == Outcome::DISK_HIT && b.out == a.out) {
            ++hits;
            max_dr = std::max(max_dr,std::abs(a.r-b.r));
            max_dg = std::max(max_dg,std::abs(a.redshift-b.redshift));
        }
    }
    std::cout << "KS DOPRI differences=" << differences << " hits=" << hits
              << " max dr=" << max_dr << " max dg=" << max_dg << '\n';
    check(!differences && hits > 30 && max_dr < .002 && max_dg < .001,
          "KS DOPRI agrees with tight RK4 reference");
}

void cuda_trace_tests() {
    const double diagonal[3][3] = {{1,0,0},{0,1e-15,0},{0,0,1}};
    const double rhs[3] = {1,2e-15,3};
    double solution[3];
    check(!kt::solve_3x3(diagonal,rhs,solution) &&
          kt::solve_3x3(diagonal,rhs,solution,1e-16) && near(solution[1],2.),
          "Shared solver preserves the native CUDA pivot threshold");
    // L_z = 0 through the axis (tests/bl_axis_regression.cpp): the centre column.
    {
        KNdSMetric g(1,0,0,0);Camera camera(40,60,15,40,33,61);
        KNdSParams_CUDA kp{1,0,0,0,g.r_horizon(),g.r_isco(),20,0};
        CameraParams_CUDA cp{40,camera.theta_obs,camera.phi_obs,camera.fov_h,33,61,0,60000,1,1,1e-9,0,0};
        IntegratorControls axis;axis.max_steps=60000;axis.tol=1e-9;
        int wrong=0,hits=0;double worst=0;
        for(int y=0;y<61;++y) {
            const auto gpu=d_trace_one(16,y,kp,cp);
            const auto ks=trace_single_ks(camera.pixel_ray(16,y,g),g,kp.r_isco,20,42,
                                          Integrator::RK4_DOUBLING,axis,nullptr);
            if(int(gpu.outcome)!=int(ks.out)) {++wrong;continue;}
            if(gpu.outcome!=1) continue;
            ++hits;
            worst=std::max({worst,std::abs(gpu.r-ks.r)/ks.r,std::abs(std::remainder(gpu.phi_disk-ks.phi_disk,2*M_PI))});
        }
        std::cout<<"CUDA host, rays through the axis: "<<hits<<" hits, "<<wrong<<" wrong, worst "<<worst<<"\n";
        check(hits>10 && wrong==0 && worst<1e-3,"CUDA BL sees the disk past the axis as KS does");
    }
    constexpr int width=48,height=27;
    IntegratorControls controls;controls.max_steps=60000;controls.tol=1e-9;
    for(double spin : {0.,.5,-.5}) for(int chart : {0,1}) {
        KNdSMetric g(1,spin,0,0);Camera camera(40,80,15,45,width,height);
        KNdSParams_CUDA kp{1,spin,0,0,g.r_horizon(),g.r_isco(),12,0};
        CameraParams_CUDA cp{40,camera.theta_obs,camera.phi_obs,camera.fov_h,width,height,
            chart,60000,1,1,1e-9,.25,-.25};
        int different=0,common=0,escapes=0;double max_dr=0,max_g=0,max_sky=0;
        for(int y=0;y<height;++y)for(int x=0;x<width;++x) {
            auto gpu=d_trace_one(x,y,kp,cp);
            auto s=camera.pixel_ray(x,y,g,.25,-.25);
            auto cpu=chart?trace_single_ks(s,g,kp.r_isco,12,42,Integrator::RK4_DOUBLING,controls,nullptr)
                          :trace_single(s,g,kp.r_isco,12,42,Integrator::RK4_DOUBLING,controls,nullptr);
            different+=int(gpu.outcome)!=int(cpu.out);
            if(gpu.outcome==1 && cpu.out==Outcome::DISK_HIT) {
                ++common;max_dr=std::max(max_dr,std::abs(gpu.r-cpu.r));
                max_g=std::max(max_g,std::abs(gpu.redshift-cpu.redshift));
            }
            if(gpu.outcome==0 && cpu.out==Outcome::ESCAPED) {   // sky by direction of travel
                ++escapes;
                const double c=std::sin(gpu.theta_esc)*std::sin(cpu.theta_esc)
                    *std::cos(gpu.phi_esc-cpu.phi_esc)+std::cos(gpu.theta_esc)*std::cos(cpu.theta_esc);
                max_sky=std::max(max_sky,std::acos(std::min(1.0,c))*180/M_PI);
            }
        }
        std::cout<<"CUDA host trace spin="<<spin<<" chart="<<chart<<" outcome differences="<<different
                 <<" common="<<common<<" max dr="<<max_dr<<" max dg="<<max_g
                 <<" escapes="<<escapes<<" max sky angle="<<max_sky<<" deg\n";
        check(different<=2 && common>150 && max_dr<.002 && max_g<.001,
              "actual CUDA tracing function agrees with CPU, including subpixel offsets");
        check(escapes>100 && max_sky<0.05,"CUDA looks the sky up by the same direction of travel as the CPU");
    }
}
}
#ifdef KT_USE_KOKKOS
static void kokkos_sky_tests() {
    // Red channel: 10, 30 / 50, 70. At the seam the two columns mix equally.
    BackgroundImage bg;
    bg.w = bg.h = 2;
    bg.px = {10,0,0,30,0,0,50,0,0,70,0,0};
    bg.light.assign(bg.px.begin(),bg.px.end());
    bg.sky_exposure = .25;
    double v[3];
    bg.sample_light(M_PI/2,0,v);
    check(near(v[0],10.) && bg.sample(M_PI/2,0).r == 40, "Four taps and HDR exposure");
    check(bg.sample(0,0).r == 20 && bg.sample(M_PI,0).r == 60 &&
          bg.sample(-M_PI/4,M_PI/2).r == 30 &&
          bg.sample(5*M_PI/4,M_PI/2).r == 70, "Sky poles reflect longitude");
    bg.mirror = true;
    check(bg.sample(0,0).r == 10 && bg.sample(0,M_PI).r == 30,
          "Mirrored endpoints clamp instead of repeating");

    const KGeoMeta meta{2,1,1,.7,0,0,3.4,3.4,12,80,0,40};
    ColorParams cp;
    cp.radiance = true;
    std::vector<GeoPixel> rays(2);
    rays[1].phi_esc = -4.5f;
    std::vector<LightSample> light;
    for (bool mirror : {false,true}) {
        bg.mirror = mirror;
        bg.hdr = false;
        auto rgb = kt::colorize_ks(rays,2,1,cp,bg,meta,nullptr);
        bg.hdr = true;
        kt::colorize_ks(rays,2,1,cp,bg,meta,&light);
        check(rgb[0].r == (mirror ? 10 : 20) &&
              near(light.at(0).disk.r,mirror ? 2.5 : 5.), "Kernel seam and mirror");
    }
    bg.w = bg.h = 1;
    bg.light = {2,4,8};
    kt::colorize_ks(rays,2,1,cp,bg,meta,&light);
    check(near(light.at(1).disk.b,2.), "Single texel HDR sky");
    auto empty = kt::colorize_ks(rays,2,1,cp,BackgroundImage{},meta,nullptr);
    check(empty[0].r == 0 && empty[1].b == 0, "Empty sky");
}

static void kokkos_shading_tests() {
    const KGeoMeta meta{3,65,1,.7,0,0,3.4,3.4,12,80,0,40};
    std::vector<GeoPixel> rays(3*65);
    for (size_t i=0; i<rays.size(); ++i) {
        auto& p = rays[i];
        p.outcome = i%7 == 0 ? 0 : i%7 == 1 ? 2 : 1;
        p.r = 4 + .1f*(i%70);
        p.phi_disk = -.1f*i;
        p.magnif = p.coverage = 1;
        p.redshift = .85f;
        p.ring_order = i%3;
        p.second_hit = i%2;
        p.second_r = 7;
        p.second_redshift = 1.4f;
        p.second_phi = .3f;
        p.second_ring_order = 2;
        p.theta_esc = 1.2f;
        p.phi_esc = .7f;
        p._pad[1] = i%3 ? 0 : 2;
    }
    rays[4].outcome = GEO_STEP_LIMIT;
    rays[5]._pad[1] = GEO_NUMERIC_FAILURE;
    BackgroundImage bg;
    bg.w = bg.h = 2;
    bg.px = {20,50,90,120,40,65,70,100,150,30,55,80};
    bg.light = {.1f,.2f,.3f,1.f,2.f,3.f,4.f,5.f,6.f,.5f,.8f,1.3f};
    bg.sky_exposure = .7;
    int errors = 0;
    for (bool beams : {false,true})   // outermost: it changes the rays
    for (double edge : {0.,.25})
    for (auto palette : {DiskPalette::BLACKBODY, DiskPalette::STRATIFIED,
                         DiskPalette::INTERSTELLAR, DiskPalette::INTERSTELLAR_NASA})
    for (bool hdr : {false,true})
    for (int mode : {0,1,2}) {
        bg.hdr = hdr;
        ColorParams cp;
        cp.palette = palette;
        cp.disk_opacity = .4;
        cp.disk_edge = edge;
        cp.disk_temperature = edge > 0 ? 7000 : 0;
        cp.radiance = mode == 1;
        cp.ring_tint = mode == 2;
        std::vector<LightSample> light;
        if (beams) {
            for (auto& p : rays) {
                p.coverage = .375f;
                p.fp_dr_a = .12f;
                p.fp_dphi_b = -.07f;
                p.sky_dth_a = .3f;
                p.sky_dph_b = -.4f;
            }
        }
        auto got = kt::colorize_ks(rays,3,65,cp,bg,meta,&light,nullptr,beams);
        auto ref = colorize_buffer(rays,3,65,cp,bg,1,.7,3.4,3.4,12);
        if (cp.radiance) {
            auto expected = colorize_light(rays,3,65,cp,bg,1,.7,3.4,3.4,12);
            for (size_t i=0; i<ref.size(); ++i) {
                ref[i] = display_light(expected[i],cp);
                const auto& a = light.at(i);
                const auto& b = expected[i];
                errors += !near(a.disk.r,b.disk.r) || !near(a.disk.g,b.disk.g) || !near(a.disk.b,b.disk.b);
                for (int j=0;j<3;++j) errors += !near(a.sky[j],b.sky[j]);
            }
        }
        for (size_t i=0; i<ref.size(); ++i)
            errors += got.at(i).r != ref[i].r || got[i].g != ref[i].g || got[i].b != ref[i].b;
    }
    check(!errors,"Kokkos phase 2: RGB, tint, radiance, HDR sky, diagnostics and partial tile");
}
#endif

int main() {
#ifdef KT_USE_KOKKOS
    Kokkos::ScopeGuard guard;
#endif
#ifdef KT_USE_KOKKOS
    kokkos_sky_tests();
    kokkos_shading_tests();
    for (auto method : {Integrator::RK4_DOUBLING, Integrator::DOPRI5})
    for (double spin : {0., .998}) {
        FrameParams fp;
        fp.a = spin;
        fp.r_obs = 40;
        fp.fov = 45;
        ColorParams cp;
        cp.palette = DiskPalette::BLACKBODY;
        IntegratorControls ctl;
        ctl.tol = 1e-9;
        auto run = [&](bool kernel) {
            ctl.kokkos_rays = kernel;
            return trace_geodesics(80,67,fp,false,RaySolverMode::STANDARD,
                CoordinateChart::KS,method,ctl,.25,-.25,1,0,0,&cp);
        };
        auto ref = run(false), got = run(true);
        int differences = 0, hits = 0, sky = 0;
        for (size_t i=0; i<ref.size(); ++i) {
            const auto& a = ref[i];
            const auto& b = got.at(i);
            hits += a.outcome == 1;
            sky += a.outcome == 0;
            differences += a.outcome != b.outcome || a.ring_order != b.ring_order ||
                !(std::abs(a.r-b.r)<.001 && std::abs(a.redshift-b.redshift)<.001 &&
                  std::abs(a.phi_disk-b.phi_disk)<.001 &&
                  std::abs(a.theta_esc-b.theta_esc)<.001 && std::abs(a.phi_esc-b.phi_esc)<.001);
        }
        check(!differences && hits && sky, "Kokkos KS parity including partial tile");
        if (spin == .998) {
            for (double edge : {0.,.25})
            for (int layers : {1,2})
            for (auto palette : {DiskPalette::INTERSTELLAR, DiskPalette::STRATIFIED}) {
                cp.palette = palette;
                cp.disk_sigma = .15;
                cp.interstellar_edge_transparency = .35;
                cp.disk_layers = layers;
                cp.disk_edge = edge;
                cp.disk_opacity = edge > 0 ? 1 : .4;
                auto expected = run(false);
                auto actual = run(true);
                int gaps = 0, behind = 0, secondary = 0, errors = 0;
                for (size_t i=0; i<expected.size(); ++i) {
                    const auto& a = expected[i];
                    const auto& b = actual.at(i);
                    gaps += ref[i].outcome == 1 && b.outcome != 1;
                    behind += b.outcome == 1 && b._pad[1] == 0;
                    secondary += b.second_hit;
                    errors += a.outcome != b.outcome || a.r != b.r ||
                        a.phi_disk != b.phi_disk || a.redshift != b.redshift ||
                        a.ring_order != b.ring_order || a._pad[1] != b._pad[1] ||
                        a.theta_esc != b.theta_esc || a.phi_esc != b.phi_esc ||
                        a.second_hit != b.second_hit || a.second_r != b.second_r ||
                        a.second_phi != b.second_phi || a.second_redshift != b.second_redshift ||
                        a.second_ring_order != b.second_ring_order;
                }
                check(!errors && gaps && behind && (layers == 2 || edge > 0 ? secondary > 0 : secondary == 0),
                      "Kokkos disk gaps, sky and requested layer count");
            }
        }
        ctl.max_steps = 1;
        got = run(true);
        check(std::all_of(got.begin(),got.end(),[](const GeoPixel& p){
            return p.outcome == GEO_STEP_LIMIT;
        }), "Kokkos records exhausted rays");
    }
#endif
    physics_tests();colour_law_tests();ring_tint_tests();bundle_horizon_tests();io_tests();backend_tests();ks_dopri_tests();cuda_trace_tests();
    return failures?1:0;
}
