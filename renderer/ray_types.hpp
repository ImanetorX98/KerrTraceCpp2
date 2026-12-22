#pragma once

struct GeodesicState {
    double r, theta, phi; ///< position  (BL coordinates; φ integrated for background)
    double pr, ptheta;    ///< covariant momenta
    double pt, pphi;      ///< conserved (set once at initialisation)
};

enum class Integrator { RK4_DOUBLING, DOPRI5 };

struct IntegratorControls {
    int    max_steps = 500000;
    double step_init = 1.0;
    double tol       = 1e-7;
    bool kokkos_rays = false;
};
