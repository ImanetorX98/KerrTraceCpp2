#include "stb_image.h"
#include "renderer/wormhole_disks.hpp"
#include <stdexcept>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("wormhole disk regression");
}

int main() {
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
