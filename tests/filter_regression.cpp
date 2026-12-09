// Spatial filtering against a supersampled reference (audit E2, first step).
// The reference is the frame traced with 8 x 8 rays per pixel on a regular
// grid, averaged in linear light (render_reference_grid). Against it:
//   1. the reference has converged: 6 x 6 is within a fraction of a level;
//   2. one ray per pixel, --camera-spp 4, and ray bundles with and without
//      their footprint filter, measured on the whole frame and on the pixels
//      where the reference varies sharply (edges), where filtering matters;
//   3. --camera-spp 4 and the footprint filter both come closer to the
//      reference than one ray per pixel;
//   4. (E2b) bundle edge pixels resampled colour by colour come closer than
//      the old geometry average (--bundle-edge-geometry): measured edges 5.39
//      against 7.28 levels, mean 0.99 against 1.18.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"

namespace {
int failures = 0;
void check(bool ok, const std::string& description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}

struct Error { double all, edge, worst; };

// Mean absolute error per channel in display levels, over the frame and over
// the edge pixels; edges are where the reference differs from a neighbour by
// more than 24 levels.
Error error(const std::vector<RGB>& img, const std::vector<RGB>& ref, int W, int H,
            std::vector<char>* edge_mask = nullptr) {
    auto d = [](RGB a, RGB b) {
        return (std::abs(a.r - b.r) + std::abs(a.g - b.g) + std::abs(a.b - b.b)) / 3.0;
    };
    double all = 0, edge = 0, worst = 0;
    int n_edge = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const int i = y * W + x;
        const double e = d(img[i], ref[i]);
        all += e;
        worst = std::max(worst, e);
        bool is_edge = false;
        for (int k = 0; k < 4 && !is_edge; ++k) {
            static const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
            const int qx = x + dx[k], qy = y + dy[k];
            if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
            is_edge = d(ref[i], ref[qy * W + qx]) > 24;
        }
        if (edge_mask) (*edge_mask)[i] = is_edge;
        if (is_edge) { edge += e; ++n_edge; }
    }
    return {all / (W * H), edge / std::max(n_edge, 1), worst};
}
} // namespace

int main() {
    const int W = 192, H = 108;
    FrameParams fp; fp.a = 0.9; fp.theta = 80; fp.r_obs = 40; fp.fov = 40; fp.disk_out = 14;
    BackgroundImage bg;
    if (!bg.load(KERRTRACE_SOURCE_DIR "/assets/backgrounds/sfondo3.jpg")) {
        std::cout << "[FAIL] sfondo3.jpg loads\n";
        return 1;
    }
    IntegratorControls ctl;
    ColorParams cp; cp.palette = DiskPalette::INTERSTELLAR;
    const auto chart = CoordinateChart::KS;

    const auto ref = render_reference_grid(8, W, H, fp, bg, RaySolverMode::STANDARD, chart,
                                           Integrator::RK4_DOUBLING, ctl, 1, 0, 0, cp);
    const auto ref6 = render_reference_grid(6, W, H, fp, bg, RaySolverMode::STANDARD, chart,
                                            Integrator::RK4_DOUBLING, ctl, 1, 0, 0, cp);
    std::vector<char> edges(size_t(W) * H);
    const Error conv = error(ref6, ref, W, H, &edges);
    int n_edges = 0;
    for (char e : edges) n_edges += e;
    std::cout << "  reference 8x8, " << n_edges << " edge pixels (" << 100.0 * n_edges / (W * H)
              << "%); 6x6 against it: mean " << conv.all << ", edges " << conv.edge << " levels\n";
    check(conv.all < 0.5 && conv.edge < 3, "the 8x8 reference has converged (6x6 within a fraction)");

    auto render = [&](bool bundles, int spp, bool filter, bool geometry_edges = false) {
        ColorParams c = cp; c.bundle_filter = filter; c.bundle_edge_geometry = geometry_edges;
        return render_image(W, H, fp, bg, bundles, RaySolverMode::STANDARD,
                            bundles ? CoordinateChart::BL : chart, Integrator::RK4_DOUBLING, ctl,
                            spp, 1, 0, 0, IntersectionMode::HERMITE, 0, false, false, false, c);
    };
    const Error one = error(render(false, 1, false), ref, W, H);
    const Error spp4 = error(render(false, 4, false), ref, W, H);
    const Error bundle_raw = error(render(true, 1, false), ref, W, H);
    const Error bundle_filt = error(render(true, 1, true), ref, W, H);
    const Error bundle_geom = error(render(true, 1, true, true), ref, W, H);
    auto row = [](const char* name, const Error& e) {
        std::cout << "  " << std::left << std::setw(26) << name << std::right << std::fixed
                  << std::setprecision(2) << "mean " << std::setw(6) << e.all << "  edges "
                  << std::setw(6) << e.edge << "  worst " << std::setw(6) << e.worst << '\n';
    };
    std::cout << "  error against the 8x8 reference (levels):\n";
    row("1 ray per pixel", one);
    row("--camera-spp 4", spp4);
    row("bundles, no filter", bundle_raw);
    row("bundles, filter, old edges", bundle_geom);
    row("bundles, footprint filter", bundle_filt);
    check(spp4.edge < 0.7 * one.edge, "--camera-spp 4 comes closer to the reference at edges");
    check(bundle_filt.edge < bundle_raw.edge, "the footprint filter comes closer than the raw bundle");
    check(bundle_filt.edge < 0.85 * bundle_geom.edge && bundle_filt.all < bundle_geom.all,
          "edge beams shaded one by one come closer than their geometry averaged (E2b)");
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
