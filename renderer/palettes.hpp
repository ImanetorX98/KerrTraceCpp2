#pragma once
// Disk palettes and the radial emission profiles (phase 2).
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "disk_physics.hpp"
#include "trace_types.hpp"

#include "palette_math.hpp"

static double disk_flux_reference(double r_isco, double r_disk_out, double a,
                                  const ColorParams& cp) {
    if (cp.radial_profile == DiskRadialProfile::PHYSICAL_NT) {
        const double rin = std::max(1.0e-6, r_isco * 1.0005);
        const double rout = std::max(r_disk_out, rin + 1.0e-3);
        const int n = 1024;
        double peak = 0.0;
        for (int i = 0; i < n; ++i) {
            const double t = (double(i) + 0.5) / double(n);
            const double r = rin + (rout - rin) * t;
            const double f = disk_flux_raw(r, r_isco, a, cp);
            if (f > 0.0 && std::isfinite(f) && f > peak) peak = f;
        }
        if (std::isfinite(peak) && peak > 0.0) return peak;
        const double fallback = disk_flux_raw(std::max(rin, 1.5 * r_isco), r_isco, a, cp);
        return (std::isfinite(fallback) && fallback > 0.0) ? fallback : 1.0;
    }

    const double r_peak = 3.0 * r_isco;
    const double pt_peak = page_thorne_flux_raw(r_peak, r_isco, cp);
    return (std::isfinite(pt_peak) && pt_peak > 0.0) ? pt_peak : 1.0;
}


// The stratified cells for the GPU, computed here in double: per cell h1, h2
// and 1 when the cell is coloured (h3 >= 0.30), 0 when it is a gap. Deciding
// the gaps here keeps a cell near the threshold on the same side on both.
[[maybe_unused]] static std::vector<float> stratified_cell_table(const ColorParams& cp) {
    const int NR = cp.disk_rings > 0 ? cp.disk_rings : 1;
    const int NS = cp.disk_sectors > 0 ? cp.disk_sectors : 1;
    std::vector<float> t(size_t(NR) * NS * 3);
    for (int id = 0; id < NR * NS; ++id) {
        t[3*id]     = (float)cell_hash(id, 127.1, 311.7);
        t[3*id + 1] = (float)cell_hash(id, 269.5, 183.3);
        t[3*id + 2] = cell_hash(id, 419.2, 371.9) >= 0.30 ? 1.0f : 0.0f;
    }
    return t;
}

// Returns true when the local segmented Interstellar disk cell blend is effectively
// transparent (no opaque contribution). Used in Phase 1 to let rays pass through
// those tiles and continue to background/horizon events.
