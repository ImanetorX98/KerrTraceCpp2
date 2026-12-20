#import <Metal/Metal.h>
#define KERRTRACE_NO_MAIN
#define OUT_DIR "."
#include "../main.cpp"
#include "metal_device.hpp"

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        constexpr int width=96, height=54;
        FrameParams frame; frame.a=.5; frame.theta=80; frame.phi=15;
        frame.r_obs=40; frame.fov=45; frame.disk_out=12;
        BackgroundImage background;
        // Flat grey sky for the palettes with gaps: a ray stopped at an empty cell
        // renders black, one that goes through renders grey.
        BackgroundImage grey;
        grey.w=8; grey.h=4; grey.px.assign(size_t(grey.w)*grey.h*3, 128);
        IntegratorControls controls; controls.max_steps=60000;
        int failures=0;
        for (auto chart : {CoordinateChart::BL, CoordinateChart::KS}) {
            for (int variant : {0,1,2,3,4,5,6}) {
                const bool custom = variant==1;
                ColorParams colors;
                if (custom) { colors.temp_scale=.65; colors.doppler_exp=2; }
                // Interstellar: its colour ramp exponent must reach the shader too.
                if (variant>=2) colors.palette=DiskPalette::INTERSTELLAR;
                // The ring-order tint: the shader must count crossings like the CPU.
                if (variant==3) colors.ring_tint=true;
                // Stratified (with its see-through cells) and NASA on the GPU (A3).
                // sigma 0.2: at the default 0.5 the blend of the neighbours covers
                // every gap and no ray gets through.
                if (variant==4) { colors.palette=DiskPalette::STRATIFIED; colors.disk_sigma=0.2; }
                if (variant==5) colors.palette=DiskPalette::INTERSTELLAR_NASA;
                // C2: a retrograde disk (orbit towards -phi on a > 0), with the NT
                // profile, whose relativistic terms take the orbit spin.
                FrameParams fv=frame;
                if (variant==6) {
                    fv.disk_sense=-1; colors.disk_sense=-1;
                    colors.radial_profile=DiskRadialProfile::PHYSICAL_NT;
                }
                const BackgroundImage& sky = variant>=4 ? grey : background;
                RenderOptions renderOptions1;
                renderOptions1.chart = chart;
                renderOptions1.ctl = controls;
                renderOptions1.cp = colors;
                auto gpu=render_image(width, height, fv, sky, renderOptions1);
                if (std::string(last_render_backend)!="gpu-metal") {
                    std::cerr << "The Metal test must run on the GPU, not a CPU fallback\n";
                    return 1;
                }
                KGeoMeta meta;
                auto geo=trace_geodesics(width,height,fv,false,RaySolverMode::STANDARD,
                    chart,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&colors,&meta);
                auto cpu=colorize_buffer(geo,width,height,colors,sky,1,fv.a,
                    meta.r_isco,meta.r_disk_in,meta.r_disk_out);
                double total=0, disk_total=0; int samples=0, large=0, disk_samples=0;
                for(int y=1;y<height-1;++y) for(int x=1;x<width-1;++x) {
                    int i=y*width+x;
                    // Exclude one pixel around hit/miss boundaries: FP32 can
                    // move a marginal ray across a boundary at this resolution.
                    // Inside a stratified gap every ray must see through, as on
                    // the CPU, so the interior of any outcome counts there.
                    bool interior=true;
                    for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
                        interior=interior && (variant>=4
                            ? geo[i+dy*width+dx].outcome==geo[i].outcome
                            : geo[i+dy*width+dx].outcome==1);
                    if(!interior) continue;
                    double error=(std::abs(int(gpu[i].r)-cpu[i].r)
                        +std::abs(int(gpu[i].g)-cpu[i].g)+std::abs(int(gpu[i].b)-cpu[i].b))/3.;
                    total+=error; large+=error>20; ++samples;
                    if(geo[i].outcome==1) { disk_total+=error; ++disk_samples; }
                }
                const double mean=total/std::max(samples,1);
                std::cout << "Metal chart=" << int(chart) << " variant=" << variant
                    << " interior=" << samples << " RGB MAE=" << mean << " large=" << large << '\n';
                // Measured MAE 0.02-0.43; 1.5 still flags a colour law left behind
                // in the shader (the old r^-1/2 blackbody gives 2.1-5.2).
                // The retrograde NT disk measures 0.003-0.011: 0.2 catches the flux
                // profile given |a| instead of the orbit spin (0.57).
                const double limit = variant==6 ? 0.2 : 1.5;
                if(samples<500 || mean>limit || large>samples*.05) ++failures;
                if(variant==4 || variant==5) {
                    // The sky interiors are black on both sides: judge the disk alone,
                    // and make sure the frame has stratified gaps to see through.
                    ColorParams opaque; opaque.palette=DiskPalette::BLACKBODY;
                    auto solid=trace_geodesics(width,height,fv,false,RaySolverMode::STANDARD,
                        chart,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&opaque,nullptr);
                    // Where the CPU ray went through, the GPU one must too: grey sky,
                    // not the black of an empty cell. Boundaries included.
                    int gaps=0, gap_wrong=0;
                    for(int i=0;i<width*height;++i) {
                        if(!(solid[i].outcome==1&&geo[i].outcome!=1)) continue;
                        ++gaps;
                        gap_wrong+=std::abs(int(gpu[i].r)-cpu[i].r)+std::abs(int(gpu[i].g)-cpu[i].g)
                                   +std::abs(int(gpu[i].b)-cpu[i].b)>60;
                    }
                    const double disk_mae=disk_total/std::max(disk_samples,1);
                    std::cout << "  disk interior=" << disk_samples << " MAE=" << disk_mae
                              << " rays through gaps=" << gaps << " GPU differs on " << gap_wrong << '\n';
                    if(disk_samples<500 || disk_mae>1.5) ++failures;
                    if((variant==4 && gaps<100) || gaps<10 || gap_wrong>gaps/10) ++failures;
                }
            }
        }
        // Ring-order view: flat colour per order, so GPU and CPU must agree
        // pixel for pixel except where FP32 moves a ray across a boundary.
        // Each GPU path counts on its own: BL and KS loops, semi-analytic, elliptic.
        const std::pair<CoordinateChart,RaySolverMode> paths[] = {
            {CoordinateChart::BL, RaySolverMode::STANDARD}, {CoordinateChart::KS, RaySolverMode::STANDARD},
            {CoordinateChart::BL, RaySolverMode::SEMI_ANALYTIC}, {CoordinateChart::BL, RaySolverMode::ELLIPTIC_CLOSED}};
        for (const auto& [chart, solver] : paths) {
            ColorParams colors; colors.ring_order_view=true;
            RenderOptions renderOptions2;
            renderOptions2.solver_mode = solver;
            renderOptions2.chart = chart;
            renderOptions2.ctl = controls;
            renderOptions2.cp = colors;
            auto gpu=render_image(width, height, frame, background, renderOptions2);
            const bool on_gpu=std::string(last_render_backend)=="gpu-metal";
            KGeoMeta meta;
            auto geo=trace_geodesics(width,height,frame,false,solver,
                chart,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&colors,&meta);
            auto cpu=colorize_buffer(geo,width,height,colors,background,1,frame.a,
                meta.r_isco,meta.r_disk_in,meta.r_disk_out);
            int differ=0,rings=0;
            for(int i=0;i<width*height;++i) {
                differ+=gpu[i].r!=cpu[i].r||gpu[i].g!=cpu[i].g||gpu[i].b!=cpu[i].b;
                rings+=geo[i].outcome==1&&geo[i].ring_order>0;
            }
            std::cout << "Metal ring-order view chart=" << int(chart) << " solver=" << solver_mode_name(solver)
                      << " on_gpu=" << on_gpu
                      << " ring pixels=" << rings << " differ=" << differ << '\n';
            if(!on_gpu || rings==0 || differ>width*height/100) ++failures;
        }
        // Sky lookup by direction of travel on every GPU path, against the CPU,
        // with a smooth periodic background (colour = direction) so texture
        // sampling details do not matter. Position-based lookup was 11 deg off.
        {
            BackgroundImage sky; sky.w=720; sky.h=360; sky.px.resize(size_t(sky.w)*sky.h*3);
            for(int v=0;v<sky.h;++v) for(int u=0;u<sky.w;++u) {
                const double th=(v+0.5)/sky.h*M_PI, ph=(u+0.5)/sky.w*2*M_PI;
                const double c[3]={std::cos(th),std::sin(th)*std::cos(ph),std::sin(th)*std::sin(ph)};
                for(int k=0;k<3;++k) sky.px[(size_t(v)*sky.w+u)*3+k]=uint8_t(127.5+127*c[k]);
            }
            // Mirrored variant: a smooth image that is NOT periodic in longitude,
            // so a GPU sampler without --bg-mirror support would show its seam.
            BackgroundImage ramp; ramp.w=720; ramp.h=360; ramp.mirror=true; ramp.px.resize(size_t(ramp.w)*ramp.h*3);
            for(int v=0;v<ramp.h;++v) for(int u=0;u<ramp.w;++u) {
                const double s0=double(u)/(ramp.w-1), t0=double(v)/(ramp.h-1);
                const uint8_t c[3]={uint8_t(40+200*s0),uint8_t(60+150*t0),uint8_t(200-150*s0*t0)};
                for(int k=0;k<3;++k) ramp.px[(size_t(v)*ramp.w+u)*3+k]=c[k];
            }
            struct SkyCase { CoordinateChart chart; RaySolverMode solver; const BackgroundImage* img; const char* name; };
            const SkyCase paths[] = {
                {CoordinateChart::BL, RaySolverMode::STANDARD, &sky, "periodic"},
                {CoordinateChart::KS, RaySolverMode::STANDARD, &sky, "periodic"},
                {CoordinateChart::BL, RaySolverMode::SEMI_ANALYTIC, &sky, "periodic"},
                {CoordinateChart::BL, RaySolverMode::STANDARD, &ramp, "mirrored ramp"}};
            for (const auto& [chart, solver, img, name] : paths) {
                const BackgroundImage& sky_img=*img;
                ColorParams colors;
                RenderOptions renderOptions3;
                renderOptions3.solver_mode = solver;
                renderOptions3.chart = chart;
                renderOptions3.ctl = controls;
                renderOptions3.cp = colors;
                auto gpu=render_image(width, height, frame, sky_img, renderOptions3);
                const bool on_gpu=std::string(last_render_backend)=="gpu-metal";
                KGeoMeta meta;
                auto geo=trace_geodesics(width,height,frame,false,solver,chart,Integrator::RK4_DOUBLING,
                    controls,0,0,1,0,0,&colors,&meta);
                auto cpu=colorize_buffer(geo,width,height,colors,sky_img,1,frame.a,
                    meta.r_isco,meta.r_disk_in,meta.r_disk_out);
                double total=0; int n=0;
                for(int y=1;y<height-1;++y) for(int x=1;x<width-1;++x) {
                    bool interior=true;   // sky pixels away from any silhouette
                    for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
                        interior=interior && geo[(y+dy)*width+x+dx].outcome==0;
                    if(!interior) continue;
                    const int i=y*width+x;
                    total+=(std::abs(int(gpu[i].r)-cpu[i].r)+std::abs(int(gpu[i].g)-cpu[i].g)
                            +std::abs(int(gpu[i].b)-cpu[i].b))/3.0; ++n;
                }
                const double mae=total/std::max(n,1);
                std::cout << "Metal sky lookup (" << name << ") chart=" << int(chart) << " solver=" << solver_mode_name(solver)
                          << " on_gpu=" << on_gpu << " sky pixels=" << n << " RGB MAE=" << mae << '\n';
                if(!on_gpu || n<500 || mae>1.5) ++failures;
            }
        }

        // --ring-refine on the GPU: few pixels change, and the refined GPU frame
        // is closer to the refined CPU frame than the unrefined one is.
        {
            ColorParams colors; colors.palette=DiskPalette::INTERSTELLAR;
            auto gpu_at=[&](int k){ colors.ring_refine=k;
                RenderOptions renderOptions4;
                renderOptions4.chart = CoordinateChart::BL;
                renderOptions4.ctl = controls;
                renderOptions4.cp = colors;
                return render_image(width, height, frame, background, renderOptions4); };
            const auto g1=gpu_at(1);
            const auto g4=gpu_at(4);
            const bool on_gpu=std::string(last_render_backend)=="gpu-metal";
            colors.ring_refine=4;
            KGeoMeta meta;
            const auto geo=trace_geodesics(width,height,frame,false,RaySolverMode::STANDARD,
                CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&colors,&meta);
            const auto c4=colorize_and_refine(geo,width,height,frame,false,RaySolverMode::STANDARD,
                CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,colors,background,
                meta,false,nullptr);
            int changed=0; double before=0, after=0;
            for(int i=0;i<width*height;++i) {
                const bool ch=g1[i].r!=g4[i].r||g1[i].g!=g4[i].g||g1[i].b!=g4[i].b;
                if(!ch) continue;
                ++changed;
                auto d=[](RGB x,RGB y){return (std::abs(x.r-y.r)+std::abs(x.g-y.g)+std::abs(x.b-y.b))/3.0;};
                before+=d(g1[i],c4[i]); after+=d(g4[i],c4[i]);
            }
            std::cout << "Metal ring refinement on_gpu=" << on_gpu << " changed=" << changed
                      << " |GPU-CPU| on them: unrefined " << before/std::max(changed,1)
                      << ", refined " << after/std::max(changed,1) << '\n';
            // A 96x54 frame is mostly boundary near the shadow; the CPU test checks
            // the fraction on a larger frame.
            // The pixel-list kernel is one the paravirtual GPU of the CI runners
            // cannot build; the renderer then refines on the CPU (correct, but
            // not what this section measures).
            if(!on_gpu && metal_device_is_paravirtual(device))
                std::cout << "  skipped: the paravirtual GPU cannot build the pixel-list kernel\n";
            else if(!on_gpu || changed==0 || changed>width*height/8 || !(after<0.5*before)) ++failures;
        }
        // --radiance on the GPU: the shader writes each pixel's light, and the
        // ring refinement averages it before the tone map, as the CPU does.
        {
            ColorParams colors; colors.palette=DiskPalette::INTERSTELLAR; colors.ring_refine=4;
            colors.radiance=true;
            RenderOptions renderOptions5;
            renderOptions5.chart = CoordinateChart::BL;
            renderOptions5.ctl = controls;
            renderOptions5.cp = colors;
            const auto gpu=render_image(width, height, frame, background, renderOptions5);
            const bool on_gpu=std::string(last_render_backend)=="gpu-metal";
            colors.radiance=false;
            RenderOptions renderOptions6;
            renderOptions6.chart = CoordinateChart::BL;
            renderOptions6.ctl = controls;
            renderOptions6.cp = colors;
            const auto gpu_colour=render_image(width, height, frame, background, renderOptions6);
            colors.radiance=true;
            KGeoMeta meta;
            const auto geo=trace_geodesics(width,height,frame,false,RaySolverMode::STANDARD,
                CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&colors,&meta);
            const auto cpu=colorize_and_refine(geo,width,height,frame,false,RaySolverMode::STANDARD,
                CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,colors,background,
                meta,false,nullptr);
            double mae=0; int brighter=0, darker=0;
            auto lum=[](RGB c){return 0.2126*c.r+0.7152*c.g+0.0722*c.b;};
            for(int i=0;i<width*height;++i) {
                mae+=(std::abs(int(gpu[i].r)-cpu[i].r)+std::abs(int(gpu[i].g)-cpu[i].g)
                      +std::abs(int(gpu[i].b)-cpu[i].b))/3.0;
                const double d=lum(gpu[i])-lum(gpu_colour[i]);
                brighter+=d>1; darker+=d<-1;
            }
            mae/=width*height;
            std::cout << "Metal --radiance --ring-refine 4 on_gpu=" << on_gpu << " MAE vs CPU radiance "
                      << mae << "; vs GPU colour average: " << brighter << " brighter, " << darker << " darker\n";
            if(!on_gpu && metal_device_is_paravirtual(device))
                std::cout << "  skipped: the paravirtual GPU cannot build the pixel-list kernel\n";
            else if(!on_gpu || mae>0.6 || brighter<10 || darker>brighter/4) ++failures;
        }
        // HDR sky on the GPU: a half-float texture of linear light, through the
        // disk's tone map, as on the CPU. Synthetic sky: dim field, scattered stars.
        {
            const int SW=256, SH=128;
            std::vector<float> l(size_t(SW)*SH*3, 0.003f);
            uint32_t h=12345;
            for(int k=0;k<400;++k) {
                h=h*1664525u+1013904223u; const int u=int(h%SW);
                h=h*1664525u+1013904223u; const int v=int(h%SH);
                h=h*1664525u+1013904223u; const float b=0.05f+3.0f*float(h%1000)/1000.0f;
                for(int c=0;c<3;++c) l[3*(size_t(v)*SW+u)+c]=b;
            }
            const auto path=(std::filesystem::temp_directory_path()/"kerrtrace-metal-sky.hdr").string();
            stbi_write_hdr(path.c_str(),SW,SH,3,l.data());
            BackgroundImage hsky; hsky.sky_exposure=2.0;
            if(!hsky.load(path.c_str()) || !hsky.hdr) { std::cout << "[FAIL] HDR sky loads\n"; ++failures; }
            ColorParams colors; colors.palette=DiskPalette::INTERSTELLAR;
            KGeoMeta meta;
            const auto geo=trace_geodesics(width,height,frame,false,RaySolverMode::STANDARD,
                CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,&colors,&meta);
            for(int radiance=0; radiance<2; ++radiance) {
                colors.radiance=radiance; colors.ring_refine=radiance?4:1;
                RenderOptions renderOptions7;
                renderOptions7.chart = CoordinateChart::BL;
                renderOptions7.ctl = controls;
                renderOptions7.cp = colors;
                const auto gpu=render_image(width, height, frame, hsky, renderOptions7);
                const bool on_gpu=std::string(last_render_backend)=="gpu-metal";
                const auto cpu=colorize_and_refine(geo,width,height,frame,false,RaySolverMode::STANDARD,
                    CoordinateChart::BL,Integrator::RK4_DOUBLING,controls,0,0,1,0,0,colors,hsky,
                    meta,false,nullptr);
                double mae=0; int n=0;
                for(int y=1;y<height-1;++y) for(int x=1;x<width-1;++x) {
                    const int i=y*width+x;
                    bool sky_interior=true;
                    for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
                        sky_interior=sky_interior && geo[i+dy*width+dx].outcome==0;
                    if(!sky_interior) continue;
                    mae+=(std::abs(int(gpu[i].r)-cpu[i].r)+std::abs(int(gpu[i].g)-cpu[i].g)
                          +std::abs(int(gpu[i].b)-cpu[i].b))/3.0; ++n;
                }
                mae/=std::max(n,1);
                std::cout << "Metal HDR sky radiance=" << radiance << " on_gpu=" << on_gpu
                          << " sky pixels=" << n << " MAE vs CPU " << mae << '\n';
                const bool skip=!on_gpu && metal_device_is_paravirtual(device);
                if(skip) std::cout << "  skipped: the paravirtual GPU cannot build this kernel\n";
                else if(!on_gpu || n<500 || mae>1.5) ++failures;
            }
            std::filesystem::remove(path);
        }
        return failures?1:0;
    }
}
