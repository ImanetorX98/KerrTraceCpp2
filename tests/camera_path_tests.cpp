// The camera path of an animation, the camera carried through the throat and its velocity.
#include "stb_image.h"
#include "renderer/wormhole_disks.hpp"
#include "renderer/camera_path.hpp"
#include "renderer/motion_blur.hpp"
#include "renderer/film_clock.hpp"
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

    // --motion-blur auto: how far the picture goes while the shutter is open.
    FrameParams pose;
    pose.spacetime = Spacetime::DNEG_WORMHOLE;
    pose.wh_carried = true;
    pose.wh_M_lens = .5;
    pose.theta = 90; pose.phi = 0; pose.r_obs = 5; pose.fov = 60;
    bool as_traced = true;
    for (double l : {5., -5.}) for (bool carried : {true, false}) for (double look : {0., 35.}) {
        FrameParams fp = pose;
        fp.r_obs = l; fp.wh_carried = carried; fp.wh_look_deg = look;
        fp.camera_beta[0] = -.3; fp.camera_beta[1] = .2; fp.camera_beta[2] = .5;
        WormholeCamera camera(l, 90, 0, 60, W, H, look, carried);
        std::copy_n(fp.camera_beta, 3, camera.velocity);
        const double r = camera_areal_radius(fp);
        for (int y = 0; y < H; y += 6) for (int x = 0; x < W; x += 5) {
            const auto ray = camera.pixel_ray(x, y, still);
            const auto n = camera_look(fp, x, y, W, H);
            as_traced &= std::fabs(n[0]-ray.p_l) + std::fabs(n[2]+ray.p_theta/r) + std::fabs(n[1]-ray.L/r) < 1e-12;
        }
    }
    check(as_traced, "the sweep looks through the pixels as the traced camera does");
    const auto sweep = [&](auto move) {
        return camera_sweep([&](double x) { FrameParams fp = pose; move(fp, x); return fp; }, 0, 1, W, H);
    };
    const double pixels_per_degree = (W-1)/60.;
    const auto near_to = [](double x, double y, double tolerance) { return std::fabs(x/y - 1) < tolerance; };
    check(sweep([](FrameParams&, double) {}) == 0, "a camera at rest sweeps nothing");
    check(near_to(sweep([](FrameParams& fp, double x) { fp.wh_look_deg = 6*x; }), 6*pixels_per_degree, 1e-3),
          "a turn sweeps its angle");
    check(near_to(sweep([](FrameParams& fp, double x) { fp.wh_look_deg = 6*std::sin(M_PI*x); }), 12*pixels_per_degree, .01),
          "there and back count both");
    check(near_to(sweep([](FrameParams& fp, double x) { fp.spacetime = Spacetime::KNDS; fp.r_obs = 60; fp.phi = 358+6*x; }),
                  6*pixels_per_degree, .01), "an orbit sweeps the sky behind the hole");
    const double corner = std::sin(std::acos(std::cos(M_PI/6)*std::cos(M_PI/10)))*180/M_PI;
    check(near_to(sweep([](FrameParams& fp, double x) { fp.spacetime = Spacetime::KNDS; fp.r_obs = 60-.6*x; }),
                  .01*corner*pixels_per_degree/std::cos(M_PI/10), .01), "an approach opens the corners of the picture");
    check(sweep([](FrameParams& fp, double x) { fp.r_obs = .01-.02*x; }) < 1, "nothing jumps at the throat");
    check(sweep([](FrameParams& fp, double x) { fp.camera_beta[2] = .2*x; }) > 5, "aberration moves the picture too");
    check(blur_instants(0) == BLUR_FEWEST && blur_instants(20.5*BLUR_STEP) == 21 && blur_instants(1e9) == BLUR_MOST,
          "one instant per step, between the fewest and the most");

    // --time-scale: one clock for the disks, the stars of B and the camera.
    FrameParams spun = pose;
    spun.wh_spin = .05; spun.wh_mass = .6; spun.theta = 72;
    const double far_b = wormhole_drag_far_b(spun);
    const auto star = [](const FrameParams& fp) {   // where in the sky the middle of the picture ends
        const auto tracer = make_wormhole_tracer(3, 3, fp, {500000, 1, 1e-11}, 0, 0, nullptr);
        return trace_single_wormhole(tracer.cam.pixel_ray(1, 1, tracer.dp), tracer.dp, tracer.escape_radius, tracer.ctl);
    };
    const auto turn_between = [](double a, double b) { return std::remainder(b-a, 2*M_PI); };
    const auto still_film = [&](double l) {
        return [=](double) { FrameParams fp = spun; fp.r_obs = l; return fp; };
    };
    bool turning = true, own_stars = true;
    {
        const double l = 300, t = 2;   // so far away that space beside the camera is at rest
        const FilmClock clock(10, still_film(l));
        FrameParams now = still_film(l)(0), later = now;
        clock.set(now, 0); clock.set(later, t);
        const auto a = star(now), b = star(later);
        turning &= a.out == Outcome::ESCAPED_B && b.out == a.out && std::fabs(far_b) > .1
                && std::fabs(turn_between(a.phi_esc, b.phi_esc) + far_b*t) < 1e-6;
        // Waiting a time t and coming nearer by t show B's sky the same, but for the
        // light's delay near the hole: exp(m/r) and the drag, small out here.
        FrameParams nearer = still_film(l-t)(0);
        clock.set(nearer, 0);
        turning &= std::fabs(turn_between(star(nearer).phi_esc, b.phi_esc)) < 3e-3;
        // Far away in B the camera rests among B's own stars, although it turns for A.
        const FilmClock there(10, still_film(-l));
        FrameParams first = still_film(-l)(0), last = first;
        first.wh_carried = last.wh_carried = false;   // looks back at the mouth
        first.wh_look_deg = last.wh_look_deg = 180;   // and then away from it
        there.set(first, 0); there.set(last, 7);
        const auto c = star(first), d = star(last);
        own_stars &= c.out == Outcome::ESCAPED_B && std::fabs(turn_between(c.phi_esc, d.phi_esc)) < 1e-5
                  && std::fabs(last.phi-first.phi) > 100;
    }
    check(turning, "B's stars turn with the time, as fast as the light's delay says");
    check(own_stars, "a camera far away in B stays among B's stars");
    {
        FrameParams fp = spun;
        fp.r_obs = 5;
        const auto v = CameraRest(fp).velocity({.1, .02, -.03});
        const double r = camera_areal_radius(fp), N = std::exp(-.6/r);
        check(std::fabs(v[0]-.1/N) < 1e-12 && std::fabs(v[1]-.02*r/N) < 1e-12
              && std::fabs(v[2]+.03*r*std::sin(72*M_PI/180)/N) < 1e-12, "local speeds: lengths over the observer's own time");
        double worst = 0;
        for (double a : {0., .9, -.6}) for (int sense : {-1, 1}) {
            // A camera that goes round with the disk has the disk's speed (camera_velocity
            // checks that at this speed it sees the light beside it unshifted).
            FrameParams hole;
            hole.a = a; hole.disk_sense = sense; hole.r_obs = 11; hole.theta = 90;
            const KNdSMetric g(1, a, 0, 0, sense);
            double lo[4][4];
            g.covariant_BL(11, M_PI/2, lo);
            const double W0 = -g.keplerian_omega(11), e = std::sqrt(lo[3][3]-lo[0][3]*lo[0][3]/lo[0][0]);
            const double disk = e*W0/(std::sqrt(-lo[0][0])*(1+lo[0][3]/lo[0][0]*W0));
            worst = std::max(worst, std::fabs(CameraRest(hole).velocity({0, 0, -W0})[2]+disk));
        }
        check(worst < 1e-12, "round a black hole at the disk's pace the camera has the disk's speed");
        check(sweep([&](FrameParams& f, double x) { f = spun; f.r_obs = 5; f.wh_turn_b = -.3*x; }) > 3,
              "the sky turning beyond the throat counts for the blur");
    }

    double same[3], blue[3], red[3];
    sky_doppler_gain(1, same); sky_doppler_gain(1.5, blue); sky_doppler_gain(1/1.5, red);
    check(same[0] == 1 && same[1] == 1 && same[2] == 1 && blue[2] > blue[1] && blue[1] > blue[0] && blue[0] > 1
          && red[2] < red[1] && red[1] < red[0] && red[0] < 1, "the sky ahead is brighter and bluer, behind dimmer and redder");
    return failures != 0;
}
