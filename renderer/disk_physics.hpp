#pragma once
// Disk redshift and Doppler / magnification brightness factors.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "color_params.hpp"
#include "util.hpp"

static double disk_redshift(double r, double pt, double pphi, const KNdSMetric& g,
                             double observer_frequency) {
    return g.disk_frequency_shift(r, pt, pphi, observer_frequency);
}

// The spin as the disk's orbit sees it: sigma a, with sigma the disk's sense
// (KNdSMetric::orbit_sign); |a| for the legacy corotating disk (sense 0).
static inline double disk_orbit_spin(double a, int sense) {
    const double s = sense != 0 ? (sense > 0 ? 1.0 : -1.0) : (a < 0.0 ? -1.0 : 1.0);
    return s * a;
}
