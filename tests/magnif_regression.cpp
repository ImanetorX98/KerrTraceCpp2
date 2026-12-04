// What the bundle's `magnif` is (audit C3). It is |det J| of the map from the
// camera's screen angles (alpha, beta) to the in-plane displacement on the
// disk, (dr, r dphi): disk coordinate area per unit solid angle, in M^2/sr.
// Not a dimensionless magnification, and not normalised: values of 10^4 are
// ordinary for a disk 60 M away.
//   1. on a tilted Kerr frame the bundle's |det J| agrees, pixel by pixel,
//      with the determinant from four single rays a quarter pixel away;
//   2. the stored disk footprint spans the same area.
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

void determinant_against_neighbours() {
    KNdSMetric g(1, 0.9, 0, 0);
    const double r_in = g.r_isco(), r_out = 12, r_esc = 63;
    const int W = 160, H = 90;
    Camera cam(60, 82, 0, 30, W, H);
    const double dang = cam.fov_h / (W - 1);
    const double h = 0.25;                       // pixels
    IntegratorControls fine;
    fine.tol = 1e-10;
    auto hit = [&](int x, int y, double ox, double oy, TraceResult& t) {
        t = trace_single(cam.pixel_ray(x, y, g, ox, oy), g, r_in, r_out, r_esc,
                         Integrator::RK4_DOUBLING, fine);
        return t.out == Outcome::DISK_HIT;
    };
    int n = 0, off = 0, fp_off = 0;
    std::vector<double> ratio, values;
    for (int y = 1; y < H - 1; y += 2) for (int x = 1; x < W - 1; x += 2) {
        const BundleResult bu = trace_bundle(x, y, cam, g, r_in, r_out, r_esc,
                                             500000, 1.0, 1e-9, 0.0, 0.0);
        if (!bu.disk_hit) continue;
        values.push_back(bu.magnif);
        TraceResult xp, xm, yp, ym;
        if (!hit(x, y, h, 0, xp) || !hit(x, y, -h, 0, xm) ||
            !hit(x, y, 0, h, yp) || !hit(x, y, 0, -h, ym)) continue;
        // All four on the same image: a pencil straddling a ring boundary or
        // the disk edge has no derivative to compare.
        if (xp.ring_order != bu.ring_order || xm.ring_order != bu.ring_order ||
            yp.ring_order != bu.ring_order || ym.ring_order != bu.ring_order) continue;
        // alpha grows with x, beta with -y; the sign does not enter |det|.
        const double e = 2 * h * dang;
        const double dr_a = (xp.r - xm.r) / e, dr_b = (ym.r - yp.r) / e;
        const double dp_a = std::remainder(xp.phi_disk - xm.phi_disk, 2 * M_PI) / e;
        const double dp_b = std::remainder(ym.phi_disk - yp.phi_disk, 2 * M_PI) / e;
        const double det_fd = std::abs(dr_a * dp_b - dr_b * dp_a) * bu.r_hit;
        ++n;
        const double q = bu.magnif / det_fd;
        ratio.push_back(q);
        off += std::abs(q - 1) > 0.05;
        const double fp_area = std::abs(bu.fp_dr_a * bu.fp_dphi_b - bu.fp_dr_b * bu.fp_dphi_a)
                             * bu.r_hit / (dang * dang);
        fp_off += std::abs(fp_area / bu.magnif - 1) > 1e-6;
    }
    std::sort(ratio.begin(), ratio.end());
    std::sort(values.begin(), values.end());
    std::cout << "  |det J| over " << values.size() << " disk hits (M^2/sr): min " << values.front()
              << ", median " << values[values.size() / 2] << ", max " << values.back() << '\n';
    const double med = ratio.empty() ? 0 : ratio[ratio.size() / 2];
    std::cout << "  " << n << " disk pixels; bundle |det J| / single-ray determinant: median "
              << med << ", off by >5%: " << off << "; footprint area off: " << fp_off << '\n';
    check(n > 200, "the sample has disk pixels with four disk-hitting neighbours");
    check(std::abs(med - 1) < 0.01 && off <= n / 50,
          "magnif is |det d(r, r phi)/d(alpha, beta)|, as the neighbouring rays give it");
    check(fp_off == 0, "the stored footprint spans |det J| times the pixel's solid angle");
}
} // namespace

int main() {
    determinant_against_neighbours();
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
