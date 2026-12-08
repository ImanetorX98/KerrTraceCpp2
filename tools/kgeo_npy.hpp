#pragma once
// .npy export of a geometry buffer: <prefix>.npy, a structured NumPy array of
// shape (H, W) whose dtype is generated from the Reflection description of
// GeoPixel, and <prefix>.json with KGeoMeta and the provenance. In Python:
//     geo = numpy.load("out.npy"); geo["redshift"]
// Used by kgeo_to_npy and by kerr_tracer --npy, so the two write the same bytes.
#include "kgeo_reflection.hpp"

#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

// NumPy type string for one primitive member. The record is written in the host's
// byte order, which main() checks is little-endian.
template <typename R> constexpr const char* numpy_code() {
    static_assert(std::is_arithmetic<R>::value, "only primitive fields map to a dtype code");
    if (std::is_floating_point<R>::value) return sizeof(R) == 4 ? "<f4" : "<f8";
    if (sizeof(R) == 1) return std::is_signed<R>::value ? "|i1" : "|u1";
    if (std::is_signed<R>::value) return sizeof(R) == 2 ? "<i2" : sizeof(R) == 4 ? "<i4" : "<i8";
    return sizeof(R) == 2 ? "<u2" : sizeof(R) == 4 ? "<u4" : "<u8";
}

// Reflection visitor: one "('name', 'code'[, (n,)])" entry per member, in offset order.
template <typename T>
struct NumpyDescr {
    std::string descr = "[";
    size_t expected_offset = 0;
    bool in_order = true;

    template <typename R, int N>
    bool operator()(int, R T::*, const char (&name)[N], size_t offset) {
        in_order = in_order && offset == expected_offset;   // list form relies on it
        expected_offset = offset + sizeof(R);
        descr += std::string(descr.size() > 1 ? ", " : "") + "('" + name + "', ";
        using Elem = typename std::remove_all_extents<R>::type;
        descr += std::string("'") + numpy_code<Elem>() + "'";
        if (std::is_array<R>::value) descr += ", (" + std::to_string(std::extent<R>::value) + ",)";
        descr += ")";
        return true;
    }
};

// Reflection visitor: "name": value lines for the metadata sidecar.
template <typename T>
struct JsonFields {
    const T& obj;
    std::string out;
    template <typename R, int N>
    bool operator()(int, R T::* member, const char (&name)[N], size_t) {
        char value[64];
        if (std::is_floating_point<R>::value) std::snprintf(value, sizeof value, "%.17g", double(obj.*member));
        else std::snprintf(value, sizeof value, "%llu", (unsigned long long)(obj.*member));
        out += std::string(out.empty() ? "" : ",\n") + "  \"" + name + "\": " + value;
        return true;
    }
};

// Writes <prefix>.npy and <prefix>.json. `prov` is the provenance as a .kgeo
// file holds it (kgeo_file_provenance, or what load_kgeo read). Little-endian
// hosts only: the records are written in host byte order.
inline bool write_kgeo_npy(const std::string& prefix, const std::vector<GeoPixel>& geo,
                           const KGeoMeta& meta, const KGeoProvenance& prov,
                           std::string* dtype = nullptr) {
    const uint16_t probe = 1;
    if (*reinterpret_cast<const uint8_t*>(&probe) != 1) { std::fprintf(stderr, "big-endian host not supported\n"); return false; }
    if (geo.size() != size_t(meta.W) * meta.H) { std::fprintf(stderr, "geometry is not %ux%u\n", meta.W, meta.H); return false; }
    NumpyDescr<GeoPixel> d;
    SC::Reflection::Reflect<GeoPixel>::visit(d);
    if (!d.in_order || d.expected_offset != sizeof(GeoPixel)) { std::fprintf(stderr, "GeoPixel layout has gaps\n"); return false; }
    d.descr += "]";

    // .npy v1.0: magic, version, little-endian header length, then a Python dict
    // literal padded with spaces so the data starts on a 64-byte boundary.
    std::string header = "{'descr': " + d.descr + ", 'fortran_order': False, 'shape': (" +
                         std::to_string(meta.H) + ", " + std::to_string(meta.W) + "), }";
    const size_t preamble = 10;
    header.append((64 - (preamble + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    if (header.size() > 0xFFFF) { std::fprintf(stderr, "header too long for .npy v1\n"); return false; }

    const std::string npy = prefix + ".npy";
    std::FILE* f = std::fopen(npy.c_str(), "wb");
    if (!f) { std::perror(npy.c_str()); return false; }
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hlen = uint16_t(header.size());
    std::fwrite(magic, 1, 8, f);
    std::fwrite(&hlen, 2, 1, f);
    std::fwrite(header.data(), 1, header.size(), f);
    std::fwrite(geo.data(), sizeof(GeoPixel), geo.size(), f);
    if (std::fclose(f) != 0) { std::perror(npy.c_str()); return false; }

    JsonFields<KGeoMeta> j{meta, {}};
    SC::Reflection::Reflect<KGeoMeta>::visit(j);
    const std::string json = prefix + ".json";
    std::FILE* g = std::fopen(json.c_str(), "w");
    if (!g) { std::perror(json.c_str()); return false; }
    // The provenance block as read from the file (v4 files: incomplete).
    std::string provenance = prov.to_json();
    for (size_t i = 0; (i = provenance.find('\n', i)) != std::string::npos && i + 1 < provenance.size(); i += 3)
        provenance.replace(i, 1, "\n  ");
    provenance.pop_back();
    const std::string* version = prov.find("kgeo_version");
    std::fprintf(g, "{\n  \"kgeo_version\": %s,\n%s,\n  \"provenance\": %s\n}\n",
                 version ? version->c_str() : "null", j.out.c_str(), provenance.c_str());
    if (std::fclose(g) != 0) { std::perror(json.c_str()); return false; }
    if (dtype) *dtype = d.descr;
    return true;
}
