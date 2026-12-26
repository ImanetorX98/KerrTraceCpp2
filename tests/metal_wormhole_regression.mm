// The DNEG wormhole with its rays on Metal (wormhole.metal) against the CPU: the
// same picture for every ingredient of a frame. Both colour with the same code, so
// what is compared is where the rays meet the disks and where they end.
#import <Metal/Metal.h>
#define KERRTRACE_NO_MAIN
#define OUT_DIR "."
#include "../main.cpp"
#include "metal_device.hpp"

namespace {
int failures = 0;
void check(bool ok, const std::string& description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}
constexpr int W = 160, H = 90;

BackgroundImage smooth_sky(int shift) {
    BackgroundImage sky;
    sky.w = 256; sky.h = 128;
    for (int y = 0; y < sky.h; ++y) for (int x = 0; x < sky.w; ++x)
        for (int c = 0; c < 3; ++c)
            sky.px.push_back(uint8_t(110 + 90*std::sin(2*M_PI*x/sky.w + c + shift) * std::sin(M_PI*y/sky.h)));
    return sky;
}
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        const BackgroundImage sky_a = smooth_sky(0), sky_b = smooth_sky(3);

        FrameParams plain;
        plain.spacetime = Spacetime::DNEG_WORMHOLE;
        plain.theta = 78; plain.phi = 20; plain.r_obs = 12; plain.fov = 60;
        plain.wh_rho = 1; plain.wh_a_tunnel = .01; plain.wh_M_lens = .5;
        const auto disks = [&](DiskPalette palette) {
            FrameParams fp = plain;
            for (int side = 0; side < 2; ++side) {
                WormholeDisk& d = fp.wh_disks[side];
                d.enabled = true; d.inner = side ? 2 : 3; d.outer = side ? 7 : 8;
                d.palette = palette; d.temperature = side ? 3000 : 7000; d.speed = side ? -.35 : .35;
            }
            return fp;
        };
        const auto turning = [&](FrameParams fp) {   // mass, spin, orbits and light derived from them
            fp.wh_mass = .6; fp.wh_spin = .05;
            DnegParams p{fp.wh_rho, fp.wh_a_tunnel, fp.wh_M_lens, false, fp.wh_spin, false, fp.wh_mass};
            p.drag = dneg_drag(p, fp.wh_spin);
            for (int side = 0; side < 2; ++side) {
                fp.wh_disks[side].derived_flux = true;
                fp.wh_disks[side].edge = .25;
                wormhole_circular_orbits(fp.wh_disks[side], p, side);
            }
            return fp;
        };
        struct Case { std::string name; FrameParams fp; };
        std::vector<Case> cases{{"no disks", plain}, {"opaque disks", disks(DiskPalette::BLACKBODY)},
                                {"a texture with gaps", disks(DiskPalette::STRATIFIED)},
                                {"mass, spin, fading rims", turning(disks(DiskPalette::INTERSTELLAR))}};
        cases.push_back({"half transparent, B's disk upright", disks(DiskPalette::INTERSTELLAR)});
        for (auto& d : cases.back().fp.wh_disks) d.opacity = .5;
        cases.back().fp.wh_disks[1].tilt = 90; cases.back().fp.wh_disks[1].tilt_azimuth = 71;
        cases.push_back({"in the throat, moving", cases[3].fp});
        cases.back().fp.wh_carried = true; cases.back().fp.r_obs = -.3; cases.back().fp.camera_beta[0] = -.4;
        cases.push_back({"in B, looking back", cases[3].fp});
        cases.back().fp.wh_carried = true; cases.back().fp.r_obs = -9; cases.back().fp.wh_look_deg = 180;

        for (const auto& c : cases) {
            RenderOptions o;
            o.bg_b = &sky_b;
            const auto gpu = render_image(W, H, c.fp, sky_a, o);
            const std::string backend = last_render_backend;
            if (backend == "cpu" && metal_device_is_paravirtual(device)) {
                std::cout << "SKIP: the paravirtual GPU cannot run the kernel\n";
                return 77;
            }
            const auto cpu = render_wormhole_disks(W, H, c.fp, o.ctl, 0, 0, sky_a, &sky_b, o.cp, nullptr);
            double sum = 0;
            int edges = 0;
            for (size_t i = 0; i < cpu.size(); ++i) {
                const int d = std::max({std::abs(gpu[i].r-cpu[i].r), std::abs(gpu[i].g-cpu[i].g),
                                        std::abs(gpu[i].b-cpu[i].b)});
                if (d > 8) ++edges; else sum += d;
            }
            std::cout << "  " << c.name << ": mean difference " << sum/double(cpu.size()) << " of 255, "
                      << edges << " pixels of " << cpu.size() << " by more than 8\n";
            check(backend == "gpu-metal", c.name + ": runs on the GPU (got " + backend + ")");
            check(sum/double(cpu.size()) < .05 && edges <= int(cpu.size()/1000), c.name + ": the picture of the CPU");
        }

        // Without disks the CPU frame goes through GeoPixels: the same picture too.
        KGeoMeta meta;
        RenderOptions o;
        const auto geo = trace_geodesics(W, H, plain, false, o.solver_mode, o.chart, Integrator::RK4_DOUBLING,
                                         o.ctl, 0, 0, 1, 0, 0, &o.cp, &meta);
        const auto two_phase = colorize_buffer(geo, W, H, o.cp, sky_a, 1, 0, meta.r_isco, meta.r_disk_in,
                                               meta.r_disk_out, false, &sky_b);
        o.bg_b = &sky_b;
        const auto gpu = render_image(W, H, plain, sky_a, o);
        int far = 0;
        for (size_t i = 0; i < gpu.size(); ++i)
            far += std::max({std::abs(gpu[i].r-two_phase[i].r), std::abs(gpu[i].g-two_phase[i].g),
                             std::abs(gpu[i].b-two_phase[i].b)}) > 2;
        std::cout << "  against the two-phase CPU frame: " << far << " pixels by more than 2\n";
        check(far <= int(gpu.size()/300), "no disks: the picture of the two-phase CPU frame");

        // What the kernel does not know stays on the CPU.
        FrameParams teo = plain;
        teo.wh_teo = true; teo.wh_spin = .1;
        render_image(W, H, teo, sky_a, o);
        check(std::string(last_render_backend) == "cpu", "a Teo wormhole stays on the CPU");
    }
    return failures != 0;
}
