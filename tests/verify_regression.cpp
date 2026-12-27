// kerr_tracer --verify: every check passes, and every check that compares with an
// outside result notices a mass (or a throat) wrong by one part in a thousand.
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"

int main() {
    int failures = 0;
    const auto good = verify::run();
    verify::print(good, 0, std::cout);
    if (!good.passed()) ++failures;
    const auto wrong = verify::run(1.001);
    for (const auto& c : wrong.checks) {
        // These compare the tracers with themselves, or are exact at any mass.
        if (c.status == verify::Status::SKIPPED || c.id == "null" || c.id == "carter" ||
            c.id == "angular_momentum" || c.id == "gpu" || c.id == "gpu_radius") continue;
        if (c.status != verify::Status::FAIL) {
            ++failures;
            std::cout << "[FAIL] a mass wrong by 0.1% goes unnoticed: " << c.id << ", " << c.scene
                      << " (off by " << c.error << ")\n";
        }
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
