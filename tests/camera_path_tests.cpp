// The camera path of an animation, the camera carried through the throat and its velocity.
#include "stb_image.h"
#include "renderer/wormhole_disks.hpp"
#include "renderer/camera_path.hpp"
#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* message) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", message);
    failures += !ok;
}

static CameraPath parse(const std::string& text) {
    std::istringstream in(text);
    return CameraPath::parse(in, {60, 80, 10, 0, 30});
}

static bool refused(const std::string& text) {
    try { parse(text); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static double gap(const WormholeState& a, const WormholeState& b) {
    return std::fabs(a.p_l-b.p_l) + std::fabs(a.p_theta-b.p_theta) + std::fabs(a.L-b.L) + std::fabs(a.E-b.E);
}

int main() {
    using P = CameraPath;
    const auto path = parse("# comment\n t r look\n\n0 25 0\n2 5 0 # hold the look\n3 -1 0\n6 -20 180\n");
    bool through = true, monotone = true, smooth = true;
    for (size_t i = 0; i < path.t.size(); ++i) {
        const auto pose = path.at(path.t[i]/6);
        through &= std::fabs(pose[P::R]-path.poses[i][P::R]) < 1e-12
                && std::fabs(pose[P::LOOK]-path.poses[i][P::LOOK]) < 1e-12;
    }
    const auto r = [&](double t) { return path.at(t/6)[P::R]; };
    for (int i = 1; i <= 600; ++i) monotone &= r(i*.01) < r((i-1)*.01);
    for (double t : {2., 3.}) smooth &= std::fabs((r(t+1e-5)-r(t))-(r(t)-r(t-1e-5))) < 1e-8;
    check(through, "the path passes through its keyframes");
    check(monotone, "no overshoot between keyframes");
    check(smooth, "the speed does not jump at a keyframe");
    check(path.at(.2)[P::LOOK] == 0 && path.at(.5)[P::LOOK] == 0, "a value held stays still");
    check(path.at(.7)[P::THETA] == 80 && path.at(.7)[P::PHI] == 10 && path.at(.7)[P::FOV] == 30,
          "a column left out keeps the command line's value");
    const auto turn = parse("t phi\n0 0\n4 360\n");
    check(std::fabs(turn.at(.25)[P::PHI]-90) < 1e-12, "two keyframes are a uniform motion, and 0 to 360 a full turn");

    check(refused("r theta\n1 2\n3 4\n"), "a path without times is refused");
    check(refused("t r\n0 1\n0 2\n"), "times that do not increase are refused");
    check(refused("t r\n0 1\n1 2x\n"), "a value that is not a number is refused");
    check(refused("t r\n0 1\n1\n"), "a short line is refused");
    check(refused("t r r\n0 1 1\n1 2 2\n") && refused("t t r\n0 0 1\n1 1 2\n") && refused("t zoom\n0 1\n1 2\n"),
          "repeated and unknown columns are refused");
    check(refused("t r\n0 1\n") && refused(""), "fewer than two keyframes are refused");

    constexpr int W = 41, H = 25;
    const double eps = 1e-9;
    bool continuous = true, mirrored = true, same_a = true, null = true;
    DnegParams still{1, .01, .5}, teo{1, 0, 1, true, .3, true}, spinning{1, .01, .5, false, -.05, false, .6};
    spinning.drag = dneg_drag(spinning, -.05);
    for (const DnegParams* p : {&still, &teo, &spinning}) for (double look : {0., 35., 180.}) {
        const WormholeCamera before(eps, 72, 0, 60, W, H, look, true), after(-eps, 72, 0, 60, W, H, look, true);
        const WormholeCamera plain(5, 72, 0, 60, W, H, look), carried(5, 72, 0, 60, W, H, look, true);
        // The camera of universe B sees what the carried one does, mirrored and
        // with its look counted from the other side.
        const WormholeCamera there(-5, 72, 0, 60, W, H, 180-look), through_b(-5, 72, 0, 60, W, H, look, true);
        for (int y = 0; y < H; y += 6) for (int x = 0; x < W; x += 5) {
            continuous &= gap(before.pixel_ray(x, y, *p), after.pixel_ray(x, y, *p)) < 1e-6;
            same_a &= gap(plain.pixel_ray(x, y, *p), carried.pixel_ray(x, y, *p)) == 0;
            mirrored &= gap(there.pixel_ray(W-1-x, y, *p), through_b.pixel_ray(x, y, *p)) < 1e-12;
            null &= std::fabs(wormhole_hamiltonian(through_b.pixel_ray(x, y, *p), *p)) < 1e-12;
        }
    }
    check(continuous, "the carried camera's rays do not jump at the throat");
    check(same_a, "before the throat it is the camera as it was");
    check(mirrored, "past the throat it is the mirror of universe B's camera");
    check(null, "its rays are null");

    // Moving camera, against the textbook: cos = (cos' - b)/(1 - b cos') along the motion.
    bool aberration = true, area = true, moving_null = true, comoving = true;
    for (const double b : {.1, .5, .9}) {
        WormholeCamera moving(5, 90, 0, 100, W, H);
        moving.velocity[0] = -b;   // straight towards the wormhole, the middle of the image
        for (int x = 0; x < W; ++x) {
            const double seen = moving.fov_h*(x-.5*(W-1))/(W-1);
            double doppler = 0;
            const auto ray = moving.pixel_ray(x, H/2, still, 0, 0, &doppler);
            aberration &= std::fabs(-ray.p_l - (std::cos(seen)-b)/(1-b*std::cos(seen))) < 1e-12
                       && std::fabs(doppler - std::sqrt(1-b*b)/(1-b*std::cos(seen))) < 1e-12;
        }
    }
    const double areal = dneg_profile(5, spinning).r;
    for (const DnegParams* p : {&still, &spinning}) {
        WormholeCamera rest(5, 90, 0, 60, W, H, 25, true), moving = rest;
        moving.velocity[0] = -.3; moving.velocity[1] = .2; moving.velocity[2] = .5;
        const auto direction = [&](const WormholeCamera& c, double x, double y) {
            const auto s = c.pixel_ray(0, 0, *p, x, y);
            return std::array<double,3>{s.p_l, s.p_theta/areal, s.L/areal};
        };
        const auto solid = [&](const WormholeCamera& c, double x, double y) {
            const double h = 1e-3;
            const auto a = direction(c, x-h, y), b = direction(c, x+h, y), d = direction(c, x, y-h), e = direction(c, x, y+h);
            const double u[]{b[0]-a[0], b[1]-a[1], b[2]-a[2]}, v[]{e[0]-d[0], e[1]-d[1], e[2]-d[2]};
            return std::sqrt(std::pow(u[1]*v[2]-u[2]*v[1],2)+std::pow(u[2]*v[0]-u[0]*v[2],2)+std::pow(u[0]*v[1]-u[1]*v[0],2));
        };
        // A disk element's own observer: it sees the light it emits unshifted.
        const double speed = -.6;
        WormholeCamera rider = rest;
        rider.velocity[2] = speed;
        for (int y = 0; y < H; y += 6) for (int x = 0; x < W; x += 5) {
            double doppler = 0;
            const auto ray = moving.pixel_ray(x, y, *p, 0, 0, &doppler);
            moving_null &= std::fabs(wormhole_hamiltonian(ray, *p)) < 1e-12;
            // I/nu^3 is conserved, and so is nu^2 times the solid angle.
            area &= std::fabs(solid(moving, x, y)/solid(rest, x, y)/(doppler*doppler) - 1) < 1e-5;
            const auto own = rider.pixel_ray(x, y, *p, 0, 0, &doppler);
            comoving &= std::fabs(wormhole_emitter_energy(own, *p, {}, speed)/doppler - 1) < 1e-12;
        }
    }
    check(aberration, "aberration and Doppler of a camera heading for the wormhole");
    check(area, "solid angles scale with the square of the Doppler factor");
    check(moving_null, "the moving camera's rays are null");
    check(comoving, "a camera riding the disk sees the light beside it unshifted");
    double same[3], blue[3], red[3];
    sky_doppler_gain(1, same); sky_doppler_gain(1.5, blue); sky_doppler_gain(1/1.5, red);
    check(same[0] == 1 && same[1] == 1 && same[2] == 1 && blue[2] > blue[1] && blue[1] > blue[0] && blue[0] > 1
          && red[2] < red[1] && red[1] < red[0] && red[0] < 1, "the sky ahead is brighter and bluer, behind dimmer and redder");
    return failures != 0;
}
