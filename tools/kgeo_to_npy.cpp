// kgeo_to_npy <in.kgeo> <out-prefix>
//
// Writes <out-prefix>.npy and <out-prefix>.json (see kgeo_npy.hpp). kerr_tracer
// --npy writes the same two files without going through a .kgeo.
#include "kgeo_npy.hpp"

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: kgeo_to_npy <in.kgeo> <out-prefix>\n"); return 2; }
    std::vector<GeoPixel> geo;
    KGeoMeta meta{};
    KGeoProvenance prov;
    if (!load_kgeo(argv[1], geo, meta, &prov)) { std::fprintf(stderr, "cannot read %s (KGEO v4 or v%u)\n", argv[1], KGEO_VERSION); return 1; }
    std::string dtype;
    if (!write_kgeo_npy(argv[2], geo, meta, prov, &dtype)) return 1;
    std::printf("wrote %s.npy (%ux%u, %zu bytes/record) and %s.json\ndtype %s\n",
                argv[2], meta.W, meta.H, sizeof(GeoPixel), argv[2], dtype.c_str());
    return 0;
}
