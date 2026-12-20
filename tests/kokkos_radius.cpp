#include "renderer/rk4.hpp"
#include "renderer/host_buffer.hpp"
#include "renderer/metric_math.hpp"
#include "renderer/ks_radius.hpp"
#include <cmath>
#include <iostream>

struct Oscillator {
    KOKKOS_INLINE_FUNCTION
    void operator()(const double* x, double* k) const {
        k[0] = x[1];
        k[1] = -x[0];
    }
};

int main() {
    Kokkos::ScopeGuard guard;
    for (size_t size : {0u, 1u, 257u, 4096u}) {
        std::vector<double> storage(size, 3.0);
        const auto output = kt::host_view(storage.data(), size);
        const auto input = kt::host_view(static_cast<const double*>(storage.data()), size);
        auto scratch = kt::host_scratch<double>("Test accumulator", size);
        if (input.data() != storage.data() || output.extent(0) != size) return 1;
        using Host = Kokkos::DefaultHostExecutionSpace;
        Kokkos::parallel_for("Buffer aliasing", Kokkos::RangePolicy<Host>(0, size),
            [=](int i) {
                scratch[i] += input[i];
                output[i] = scratch[i] + i;
            });
        Kokkos::fence();
        for (size_t i = 0; i < size; ++i)
            if (storage[i] != 3.0 + i) return 1;
    }
    // Invert the oblate spheroidal coordinate transform at known radii.
    constexpr int count = 4096;
    Kokkos::View<double*> values("KS radii", count);
    Kokkos::parallel_for("KS inverse", count, KOKKOS_LAMBDA(int i) {
        const double r = 0.1 + (i % 256) * 0.25;
        const double a = (i / 256 - 8) / 8.0;
        const double theta = (i % 33) * 0.098174770424681;
        values(i) = kt::ks_radius(r*Kokkos::sin(theta), a*Kokkos::sin(theta),
                                  r*Kokkos::cos(theta), a);
    });
    Kokkos::fence();
    const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
    for (int i = 0; i < count; ++i) {
        const double expected = 0.1 + (i % 256) * 0.25;
        if (!(std::abs(host(i) - expected) < 1e-11)) {
            std::cerr << "Invalid KS radius at " << i << ": " << host(i) << '\n';
            return 1;
        }
    }

    int errors = 0;
    // Independent analytic reference for coupled states and both step signs.
    Kokkos::parallel_reduce("RK4 oscillator", count, KOKKOS_LAMBDA(int i, int& failures) {
        const double t = (i - 2048) / 2048.0;
        double y[] = {1.0, 0.0};
        for (int j = 0; j < 64; ++j) kt::rk4_advance(y, t / 64, Oscillator{});
        if (!(Kokkos::abs(y[0] - Kokkos::cos(t)) < 6e-10 &&
              Kokkos::abs(y[1] + Kokkos::sin(t)) < 6e-10)) ++failures;
    }, errors);
    if (errors) {
        std::cerr << "Invalid RK4 trajectories: " << errors << '\n';
        return 1;
    }
    Kokkos::parallel_reduce("BL inverse", count, KOKKOS_LAMBDA(int i, int& failures) {
        const kt::MetricMath metric{1.0, (i / 256 - 8) / 8.0, 0.1, 1e-5};
        const double r = 3.0 + (i % 256) * 0.25;
        const double theta = 0.05 + (i % 31) * 0.1;
        double g[4][4], inverse[4][4];
        metric.covariant_BL(r, theta, g);
        metric.contravariant_BL(r, theta, inverse);
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                double sum = 0;
                for (int l = 0; l < 4; ++l) sum += g[j][l] * inverse[l][k];
                if (!(Kokkos::abs(sum - (j == k)) < 1e-11)) ++failures;
            }
        }
    }, errors);
    if (errors) {
        std::cerr << "Invalid BL inverse entries: " << errors << '\n';
        return 1;
    }
}
