// Standalone CPU probe; build instructions in tools/audit_teo.py.
#include "renderer/tracer_wormhole.hpp"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

static constexpr int W=1280, H=720;
static const WormholeCamera cam(15,90,0,30,W,H);

static void mask(const std::string& dir, const DnegParams& p, int j) {
    std::vector<unsigned char> rgb(W*H*3);
    std::atomic<int> row{0}, errors{0};
    auto worker = [&] {
        for (int y; (y=row++)<H;) {
            for (int x=0;x<W;++x) {
                const auto ray=cam.pixel_ray(x,y,p);
                const auto hit=trace_single_wormhole(ray,p,1e4,{60000,1,2e-5});
                auto* pixel=rgb.data()+3*(y*W+x);
                if (hit.out==Outcome::ESCAPED_B) std::fill_n(pixel,3,255);
                else if (hit.out!=Outcome::ESCAPED) { pixel[1]=255; ++errors; }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i=0;i<6;++i) pool.emplace_back(worker);
    for (auto& t:pool) t.join();
    const auto name=dir+(p.spherical?"/sphere_":"/original_")+std::to_string(j)+".png";
    if (std::filesystem::exists(name) || !stbi_write_png(name.c_str(),W,H,3,rgb.data(),3*W))
        throw std::runtime_error(name);
    std::cout<<name<<" failures="<<errors.load()<<std::endl;
}

int main(int argc,char** argv) {
    if (argc==2) {
        for (int j:{5,0,1,3,7,9}) for (bool sphere:{true,false})
            mask(argv[1],{1,0,1,true,j/10.,sphere},j);
        return 0;
    }
    std::cout<<std::setprecision(17);
    double spin,x,y,obs,theta,tol,sky;
    bool sphere;
    while (std::cin>>sphere>>spin>>x>>y>>obs>>theta>>tol>>sky) {
        const DnegParams p{1,0,1,true,spin,sphere};
        auto s=WormholeCamera(obs,theta,0,30,W,H).pixel_ray(0,0,p,x,y);
        double a,b,c,d,e;
        geodesic_rhs_wormhole(s,p,a,b,c,d,e);
        auto hit=trace_single_wormhole(s,p,sky,{60000,1,tol});
        std::cout<<s.p_l<<" "<<s.p_theta<<" "<<s.E<<" "<<s.L<<" "
                 <<a<<" "<<b<<" "<<c<<" "<<d<<" "<<e<<" "
                 <<int(hit.out)<<" "<<hit.theta_esc<<" "<<hit.phi_esc<<std::endl;
    }
}
