// ============================================================
//  metal_renderer.mm — Objective-C++ Metal dispatch layer
//
//  Compiles only on macOS/iOS with Xcode.
//  Loads tracer.metal at runtime, dispatches one thread per pixel.
// ============================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_renderer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// ── Per-process Metal singleton ───────────────────────────────────────────────
// Compiling tracer.metal takes ~60 s on first call. Cache device, library, and
// all three PSOs so subsequent calls within the same process are instant.
namespace {

struct MetalCache {
    id<MTLDevice>              device  = nil;
    id<MTLLibrary>             lib     = nil;
    id<MTLComputePipelineState> pso_single  = nil; // trace_pixel_single
    id<MTLComputePipelineState> pso_bundle  = nil; // trace_pixel_bundle
    id<MTLComputePipelineState> pso_unified = nil; // trace_pixel (legacy)
    id<MTLComputePipelineState> pso_list    = nil; // trace_pixel_list (ring refinement)
    id<MTLComputePipelineState> pso_geometry = nil; // trace_pixel_geometry (--gpu-geometry)
    id<MTLCommandQueue>        queue   = nil;
    MetalMath                  math    = MetalMath::RELAXED;
};

static MetalCache g_cache;
static bool       g_cache_valid = false;
static int        g_math_set = -1;   // -1: not set, take KERR_METAL_PRECISE_MATH or RELAXED

static MetalMath resolve_math()
{
    if (g_math_set >= 0) return static_cast<MetalMath>(g_math_set);
    if (const char* env = std::getenv("KERR_METAL_PRECISE_MATH"))
        return std::atoi(env) != 0 ? MetalMath::SAFE : MetalMath::FAST;
    return MetalMath::RELAXED;
}

static NSString* load_shader(NSString* file)
{
    NSError* err = nil;
    // The executable's real directory: argv[0] holds no directory when the
    // binary is found on the PATH, and an installed one (Homebrew) is reached
    // through a symlink.
    NSString* exeDir = [[[[NSBundle mainBundle] executablePath]
                          stringByResolvingSymlinksInPath] stringByDeletingLastPathComponent];
    // In the repository: build*/kerr_tracer -> gpu/metal/tracer.metal, loaded
    // from source so an edit takes effect on the next run. Installed
    // (cmake --install, Homebrew): bin/kerr_tracer -> share/kerrtrace/tracer.metal.
    NSString* shaderPath = [exeDir stringByAppendingPathComponent:[@"../gpu/metal/" stringByAppendingString:file]];
    NSString* src = [NSString stringWithContentsOfFile:shaderPath
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) {
        shaderPath = [exeDir stringByAppendingPathComponent:[@"../share/kerrtrace/" stringByAppendingString:file]];
        src = [NSString stringWithContentsOfFile:shaderPath
                                        encoding:NSUTF8StringEncoding
                                           error:&err];
    }
    if (!src) {
        shaderPath = [[[NSBundle mainBundle] resourcePath]
                        stringByAppendingPathComponent:file];
        src = [NSString stringWithContentsOfFile:shaderPath
                                        encoding:NSUTF8StringEncoding
                                           error:&err];
    }
    if (!src)
        throw std::runtime_error(
            std::string("Cannot load ") + [file UTF8String] + ": " +
            [err.localizedDescription UTF8String]);
    return src;
}

static void ensure_metal_cache(MetalMath math)
{
    if (g_cache_valid && g_cache.math == math) return;

    NSError* err = nil;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
        throw std::runtime_error("No Metal-capable GPU found");

    NSString* src = load_shader(@"tracer.metal");

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion2_4;
    if (@available(macOS 15.0, *)) {
        opts.mathMode = math == MetalMath::SAFE    ? MTLMathModeSafe
                      : math == MetalMath::RELAXED ? MTLMathModeRelaxed : MTLMathModeFast;
    } else {
        // No Relaxed before macOS 15: fast math there assumes finite values.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = math == MetalMath::FAST ? YES : NO;
#pragma clang diagnostic pop
    }

    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib)
        throw std::runtime_error(
            std::string("Metal compile error: ") +
            [err.localizedDescription UTF8String]);

    auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) return nil;
        NSError* e2 = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&e2];
        return p; // nil on failure is handled at call-site
    };

    id<MTLComputePipelineState> pso_single  = make_pso(@"trace_pixel_single");
    id<MTLComputePipelineState> pso_bundle  = make_pso(@"trace_pixel_bundle");
    id<MTLComputePipelineState> pso_unified = make_pso(@"trace_pixel");
    id<MTLComputePipelineState> pso_list    = make_pso(@"trace_pixel_list");
    id<MTLComputePipelineState> pso_geometry = make_pso(@"trace_pixel_geometry");

    if (!pso_single && !pso_unified)
        throw std::runtime_error("PSO creation failed: no usable kernel found in tracer.metal");

    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue)
        throw std::runtime_error("Failed to create Metal command queue");

    g_cache.device      = device;
    g_cache.lib         = lib;
    g_cache.pso_single  = pso_single;
    g_cache.pso_bundle  = pso_bundle;
    g_cache.pso_unified = pso_unified;
    g_cache.pso_list    = pso_list;
    g_cache.pso_geometry = pso_geometry;
    g_cache.queue       = queue;
    g_cache.math        = math;
    g_cache_valid       = true;
}


// The equirectangular background as an RGBA8 texture plus its sampler.
static void make_background(id<MTLDevice> device, const uint8_t* bg_rgb, int bg_w, int bg_h,
                            id<MTLTexture> __strong& bgTex, id<MTLSamplerState> __strong& bgSamp,
                            const float* bg_light = nullptr)
{
    // An HDR sky: its linear light as RGBA half floats (the NASA maps are half
    // precision to begin with; float32 would be 512 MB at 8k).
    if (bg_light && bg_w > 0 && bg_h > 0) {
        const size_t n = (size_t)bg_w * (size_t)bg_h;
        std::vector<__fp16> rgba(n * 4);
        for (size_t i = 0; i < n; ++i) {
            rgba[4*i + 0] = (__fp16)std::min(bg_light[3*i + 0], 65000.0f);
            rgba[4*i + 1] = (__fp16)std::min(bg_light[3*i + 1], 65000.0f);
            rgba[4*i + 2] = (__fp16)std::min(bg_light[3*i + 2], 65000.0f);
            rgba[4*i + 3] = (__fp16)1.0f;
        }
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:(NSUInteger)bg_w
                                                              height:(NSUInteger)bg_h
                                                           mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        bgTex = [device newTextureWithDescriptor:td];
        if (!bgTex) throw std::runtime_error("Failed to create Metal HDR background texture");
        [bgTex replaceRegion:MTLRegionMake2D(0, 0, bg_w, bg_h) mipmapLevel:0
                   withBytes:rgba.data() bytesPerRow:(NSUInteger)(bg_w * 4 * sizeof(__fp16))];
        MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
        sd.minFilter = MTLSamplerMinMagFilterLinear;
        sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.sAddressMode = MTLSamplerAddressModeRepeat;
        sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        bgSamp = [device newSamplerStateWithDescriptor:sd];
        if (!bgSamp) throw std::runtime_error("Failed to create Metal sampler state");
        return;
    }
    // ── Background texture (RGB8 -> RGBA8, sampled in shader) ─
    const bool has_bg = (bg_rgb != nullptr && bg_w > 0 && bg_h > 0);
    const int tex_w = has_bg ? bg_w : 1;
    const int tex_h = has_bg ? bg_h : 1;
    std::vector<uint8_t> rgba((size_t)tex_w * (size_t)tex_h * 4u, 0u);
    if (has_bg) {
        for (size_t i = 0, n = (size_t)bg_w * (size_t)bg_h; i < n; ++i) {
            rgba[4*i + 0] = bg_rgb[3*i + 0];
            rgba[4*i + 1] = bg_rgb[3*i + 1];
            rgba[4*i + 2] = bg_rgb[3*i + 2];
            rgba[4*i + 3] = 255u;
        }
    } else {
        rgba[3] = 255u;
    }

    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:(NSUInteger)tex_w
                                                          height:(NSUInteger)tex_h
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    bgTex = [device newTextureWithDescriptor:td];
    if (!bgTex)
        throw std::runtime_error("Failed to create Metal background texture");

    MTLRegion region = MTLRegionMake2D(0, 0, tex_w, tex_h);
    [bgTex replaceRegion:region
             mipmapLevel:0
               withBytes:rgba.data()
             bytesPerRow:(NSUInteger)(tex_w * 4)];

    MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeRepeat;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    bgSamp = [device newSamplerStateWithDescriptor:sd];
    if (!bgSamp)
        throw std::runtime_error("Failed to create Metal sampler state");

}

// The stratified cell table at buffer(6); one zero cell when there is none,
// since Metal wants a buffer bound at every declared index.
id<MTLBuffer> make_cell_buffer(id<MTLDevice> device, const std::vector<float>& cells) {
    static const float none[3] = {0.0f, 0.0f, 0.0f};
    const void* data = cells.empty() ? static_cast<const void*>(none) : cells.data();
    const NSUInteger bytes = cells.empty() ? sizeof(none) : cells.size() * sizeof(float);
    return [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

} // namespace

void metal_set_math(MetalMath mode) { g_math_set = static_cast<int>(mode); }
MetalMath metal_math() { return resolve_math(); }
const char* metal_math_name(MetalMath mode) {
    switch (mode) {
        case MetalMath::SAFE:    return "safe";
        case MetalMath::RELAXED: return "relaxed";
        case MetalMath::FAST:    return "fast";
    }
    return "relaxed";
}

std::vector<uint32_t> metal_render_pixels(
    const KNdSParams_C&  kp,
    const CameraParams_C& cp,
    const std::vector<uint32_t>& pixels,
    const uint8_t* bg_rgb,
    int bg_w,
    int bg_h,
    const std::vector<float>& stratified_cells,
    std::vector<float>* light,
    const float* bg_light)
{
    if (pixels.empty()) return {};
    ensure_metal_cache(resolve_math());
    id<MTLDevice> device = g_cache.device;
    id<MTLComputePipelineState> pso = g_cache.pso_list;
    if (!pso) throw std::runtime_error("trace_pixel_list kernel missing from tracer.metal");

    const NSUInteger npix = NSUInteger(cp.width) * NSUInteger(cp.height);
    id<MTLBuffer> outBuf = [device newBufferWithLength:npix * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> kpBuf = [device newBufferWithBytes:&kp length:sizeof(kp)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> cpBuf = [device newBufferWithBytes:&cp length:sizeof(cp)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> cellBuf = make_cell_buffer(device, stratified_cells);
    // --radiance: 6 floats per pixel (PixelLight); one float otherwise, since
    // Metal wants a buffer bound at every declared index.
    const bool want_light = light && cp.radiance != 0;
    id<MTLBuffer> lightBuf = [device newBufferWithLength:(want_light ? npix * 6 : 1) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
    struct RenderParams_C { uint32_t width, height, x_offset, tile_w, y_offset, tile_h; };
    const RenderParams_C rp{(uint32_t)cp.width, (uint32_t)cp.height, 0, 1, 0, 1};
    id<MTLBuffer> rpBuf = [device newBufferWithBytes:&rp length:sizeof(rp)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> listBuf = [device newBufferWithBytes:pixels.data()
                                                length:pixels.size() * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    id<MTLTexture> bgTex = nil;
    id<MTLSamplerState> bgSamp = nil;
    make_background(device, bg_rgb, bg_w, bg_h, bgTex, bgSamp, bg_light);

    // Chunks keep each command buffer well inside the GPU watchdog: boundary
    // pixels are the expensive ones (they sit next to the shadow).
    constexpr uint32_t CHUNK = 16384;
    for (uint32_t first = 0; first < (uint32_t)pixels.size(); first += CHUNK) {
        const uint32_t n = std::min<uint32_t>(CHUNK, (uint32_t)pixels.size() - first);
        id<MTLCommandBuffer> cmd = [g_cache.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:outBuf  offset:0 atIndex:0];
        [enc setBuffer:kpBuf   offset:0 atIndex:1];
        [enc setBuffer:cpBuf   offset:0 atIndex:2];
        [enc setBuffer:rpBuf   offset:0 atIndex:3];
        [enc setBuffer:listBuf offset:first * sizeof(uint32_t) atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBuffer:cellBuf offset:0 atIndex:6];
        [enc setBuffer:lightBuf offset:0 atIndex:7];
        [enc setTexture:bgTex atIndex:0];
        [enc setSamplerState:bgSamp atIndex:0];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSString* why = cmd.error ? cmd.error.localizedDescription : @"unknown Metal failure";
            throw std::runtime_error(std::string("Metal pixel-list command failed: ") + [why UTF8String]);
        }
    }
    const uint32_t* all = static_cast<const uint32_t*>([outBuf contents]);
    std::vector<uint32_t> out(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) out[i] = all[pixels[i]];
    if (want_light) {
        const float* l = static_cast<const float*>([lightBuf contents]);
        light->resize(pixels.size() * 6);
        for (size_t i = 0; i < pixels.size(); ++i)
            for (int k = 0; k < 6; ++k) (*light)[6 * i + k] = l[6 * size_t(pixels[i]) + k];
    }
    return out;
}

std::vector<uint32_t> metal_render(
    const KNdSParams_C&  kp,
    const CameraParams_C& cp,
    const uint8_t* bg_rgb,
    int bg_w,
    int bg_h,
    const std::vector<float>& stratified_cells,
    std::vector<float>* light,
    const float* bg_light,
    std::vector<uint32_t>* geo)
{
    // ── Ensure cached device / compiled library / PSOs ────────
    ensure_metal_cache(resolve_math());

    id<MTLDevice>       device = g_cache.device;
    id<MTLCommandQueue> queue  = g_cache.queue;

    // ── Select PSO ────────────────────────────────────────────
    NSString* kernelName = @"trace_pixel_single";
    switch (cp.metal_kernel_mode) {
        case 1:  kernelName = @"trace_pixel";        break;
        case 2:  kernelName = @"trace_pixel_single"; break;
        case 3:  kernelName = @"trace_pixel_bundle"; break;
        default: kernelName = (cp.use_bundles != 0) ? @"trace_pixel_bundle"
                                                    : @"trace_pixel_single";
                 break;
    }

    id<MTLComputePipelineState> pso = nil;
    if      ([kernelName isEqualToString:@"trace_pixel_bundle"])  pso = g_cache.pso_bundle;
    else if ([kernelName isEqualToString:@"trace_pixel_single"])  pso = g_cache.pso_single;
    else                                                           pso = g_cache.pso_unified;
    // Fallback chain
    if (!pso) pso = g_cache.pso_single;
    if (!pso) pso = g_cache.pso_unified;
    if (cp.geo_export != 0) {
        pso = g_cache.pso_geometry;
        if (!pso) throw std::runtime_error("trace_pixel_geometry kernel unavailable");
    }
    if (!pso)
        throw std::runtime_error("No suitable Metal PSO available for requested kernel");

    // ── Buffers ───────────────────────────────────────────────
    const NSUInteger npix = cp.width * cp.height;
    id<MTLBuffer> outBuf = [device
        newBufferWithLength:npix * sizeof(uint32_t)
        options:MTLResourceStorageModeShared];

    id<MTLBuffer> kpBuf  = [device
        newBufferWithBytes:&kp
        length:sizeof(kp)
        options:MTLResourceStorageModeShared];

    id<MTLBuffer> cpBuf  = [device
        newBufferWithBytes:&cp
        length:sizeof(cp)
        options:MTLResourceStorageModeShared];
    id<MTLBuffer> cellBuf = make_cell_buffer(device, stratified_cells);
    // --radiance: 6 floats per pixel (PixelLight); one float otherwise, since
    // Metal wants a buffer bound at every declared index.
    const bool want_light = light && cp.radiance != 0;
    id<MTLBuffer> lightBuf = [device newBufferWithLength:(want_light ? npix * 6 : 1) * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
    // --gpu-geometry: 20 words (one GeoPixel) per pixel.
    constexpr NSUInteger GEO_WORDS = 20;
    const bool want_geo = geo && cp.geo_export != 0;
    id<MTLBuffer> geoBuf = [device newBufferWithLength:(want_geo ? npix * GEO_WORDS : 1) * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];

    struct RenderParams_C {
        uint32_t width;
        uint32_t height;
        uint32_t x_offset;
        uint32_t tile_w;
        uint32_t y_offset;
        uint32_t tile_h;
    };

    id<MTLTexture> bgTex = nil;
    id<MTLSamplerState> bgSamp = nil;
    make_background(device, bg_rgb, bg_w, bg_h, bgTex, bgSamp, bg_light);

    // ── Dispatch ──────────────────────────────────────────────
    // (queue is the cached g_cache.queue)

    // Tiles. Each tile is one command buffer, so it must finish well inside the
    // macOS GPU watchdog; within that limit it should be large enough to fill the
    // GPU. Rows are a multiple of the 16-row threadgroup: the grid is rounded up to
    // 16, and the former 2-row tiles at 4K left 7 of every 8 threads idle (398 s
    // against 39 s for the same frame). Heavier modes get proportionally fewer
    // pixels per tile. A tile that still fails is split and retried below, so
    // coverage never depends on these numbers being right.
    //
    // Tiles are submitted one at a time. Keeping several command buffers in flight,
    // on one queue or on several, was measured and gained nothing: a tile of this
    // size already occupies the whole GPU.
    //
    // Optional env overrides:
    //   KERR_METAL_TILE_ROWS=<1..256>
    //   KERR_METAL_TILE_COLS=<16..4096>
    // The shader uses x_offset/y_offset so each tile writes to the correct area.
    constexpr int TILE_ROWS_MAX = 256;
    constexpr int TILE_COLS_MAX = 4096;
    auto clamp_i = [](int v, int lo, int hi) {
        return std::max(lo, std::min(v, hi));
    };
    const int target_pixels = (cp.use_bundles != 0) ? 16384
                            : (cp.solver_mode != 0) ? 65536
                            : 262144;
    const int default_cols = clamp_i((cp.width + 15) / 16 * 16, 16, TILE_COLS_MAX);
    const int rows_for_target = target_pixels / default_cols;
    const int default_rows = (rows_for_target >= 16)
        ? clamp_i(rows_for_target / 16 * 16, 16, 64)
        : clamp_i(rows_for_target, 1, 16);

    int tile_rows = default_rows;
    int tile_cols = default_cols;
    if (const char* env = std::getenv("KERR_METAL_TILE_ROWS")) {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0')
            tile_rows = clamp_i((int)parsed, 1, TILE_ROWS_MAX);
    }
    if (const char* env = std::getenv("KERR_METAL_TILE_COLS")) {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0')
            tile_cols = clamp_i((int)parsed, 16, TILE_COLS_MAX);
    }

    MTLSize tg = MTLSizeMake(16, 16, 1);

    // Build an explicit tile list, then split failed tiles.
    // This guarantees full image coverage even when retries shrink tile size.
    struct Tile {
        int x;
        int y;
        int w;
        int h;
    };
    std::vector<Tile> tiles;
    tiles.reserve(((cp.width + tile_cols - 1) / tile_cols) *
                  ((cp.height + tile_rows - 1) / tile_rows));
    for (int y0 = 0; y0 < cp.height; y0 += tile_rows) {
        const int h = std::min(tile_rows, cp.height - y0);
        for (int x0 = 0; x0 < cp.width; x0 += tile_cols) {
            const int w = std::min(tile_cols, cp.width - x0);
            tiles.push_back(Tile{x0, y0, w, h});
        }
    }

    const size_t total_tiles = tiles.size();
    size_t done_tiles = 0;
    const auto t0 = std::chrono::steady_clock::now();
    // KERR_METAL_STATS=1 prints tile counts, failed tiles and GPU time vs wall time:
    // the quickest way to tell slow kernels from idle GPU between tiles.
    const bool diag_stats = std::getenv("KERR_METAL_STATS") != nullptr;
    size_t diag_ok = 0, diag_failed = 0;
    double diag_gpu_ok = 0.0, diag_gpu_failed = 0.0;
    std::string diag_first_error;

    for (size_t i = 0; i < tiles.size();) {
        const Tile t = tiles[i];
        const RenderParams_C rp{
            (uint32_t)cp.width, (uint32_t)cp.height,
            (uint32_t)t.x, (uint32_t)t.w,
            (uint32_t)t.y, (uint32_t)t.h
        };
        id<MTLBuffer> rpBuf = [device
            newBufferWithBytes:&rp
            length:sizeof(rp)
            options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:outBuf  offset:0 atIndex:0];
        [enc setBuffer:kpBuf   offset:0 atIndex:1];
        [enc setBuffer:cpBuf   offset:0 atIndex:2];
        [enc setBuffer:rpBuf   offset:0 atIndex:3];
        [enc setBuffer:cellBuf offset:0 atIndex:6];
        [enc setBuffer:lightBuf offset:0 atIndex:7];
        [enc setBuffer:geoBuf  offset:0 atIndex:8];
        [enc setTexture:bgTex atIndex:0];
        [enc setSamplerState:bgSamp atIndex:0];

        MTLSize grid = MTLSizeMake(
            ((NSUInteger)t.w + 15) / 16 * 16,
            ((NSUInteger)t.h + 15) / 16 * 16,
            1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (diag_stats) {
            const double gpu_s = cmd.GPUEndTime - cmd.GPUStartTime;
            if (cmd.status == MTLCommandBufferStatusCompleted) { ++diag_ok; diag_gpu_ok += gpu_s; }
            else {
                ++diag_failed; diag_gpu_failed += gpu_s;
                if (diag_first_error.empty() && cmd.error)
                    diag_first_error = [cmd.error.localizedDescription UTF8String];
            }
        }
        if (cmd.status == MTLCommandBufferStatusCompleted) {
            ++i;
            ++done_tiles;
            // Emit progress in the same format the CPU renderer uses so the
            // server and frontend can track it.
            if (total_tiles > 0) {
                const int pct = (int)(done_tiles * 100 / total_tiles);
                const auto now = std::chrono::steady_clock::now();
                const double elapsed = std::chrono::duration<double>(now - t0).count();
                const double eta = (done_tiles < total_tiles && elapsed > 0.0)
                    ? elapsed * (double)(total_tiles - done_tiles) / (double)done_tiles
                    : 0.0;
                // Build a fixed-width bar (40 chars)
                const int bar_fill = (int)(pct * 40 / 100);
                char bar[41];
                for (int b = 0; b < 40; ++b) bar[b] = (b < bar_fill) ? '#' : '-';
                bar[40] = '\0';
                fprintf(stderr, "\r[%s] %3d%%  %.1fs elapsed, %.1fs ETA   ",
                        bar, pct, elapsed, eta);
                fflush(stderr);
                if (done_tiles == total_tiles) fprintf(stderr, "\n");
            }
            continue;
        }

        NSString* why = cmd.error ? cmd.error.localizedDescription : @"unknown Metal failure";
        const std::string last_error = [why UTF8String];

        if (t.h > 1) {
            const int h0 = t.h / 2;
            const int h1 = t.h - h0;
            tiles[i] = Tile{t.x, t.y, t.w, h0};
            tiles.insert(tiles.begin() + static_cast<std::ptrdiff_t>(i + 1),
                         Tile{t.x, t.y + h0, t.w, h1});
            continue;
        }
        if (t.w > 16) {
            const int w0 = std::max(16, t.w / 2);
            const int w1 = t.w - w0;
            tiles[i] = Tile{t.x, t.y, w0, t.h};
            if (w1 > 0) {
                tiles.insert(tiles.begin() + static_cast<std::ptrdiff_t>(i + 1),
                             Tile{t.x + w0, t.y, w1, t.h});
            }
            continue;
        }

        throw std::runtime_error("Metal command failed: " + last_error);
    }

    if (diag_stats) {
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "METAL_STATS tiles_initial=%zu tile=%dx%d ok=%zu failed=%zu gpu_ok=%.3fs gpu_failed=%.3fs wall=%.3fs first_error=%s\n",
                total_tiles, tile_cols, tile_rows, diag_ok, diag_failed, diag_gpu_ok, diag_gpu_failed, wall,
                diag_first_error.empty() ? "-" : diag_first_error.c_str());
    }
    // ── Copy result ───────────────────────────────────────────
    std::vector<uint32_t> pixels(npix);
    std::memcpy(pixels.data(), [outBuf contents], npix * sizeof(uint32_t));
    if (want_light) {
        light->resize(npix * 6);
        std::memcpy(light->data(), [lightBuf contents], npix * 6 * sizeof(float));
    }
    if (want_geo) {
        geo->resize(npix * GEO_WORDS);
        std::memcpy(geo->data(), [geoBuf contents], npix * GEO_WORDS * sizeof(uint32_t));
    }
    return pixels;
}

const WormholePath_C* metal_trace_wormhole(const WormholeParams_C& params, const std::vector<float>& drag,
                                           const std::vector<WormholeStart_C>& starts)
{
    static id<MTLDevice> device = nil;
    static id<MTLComputePipelineState> pso = nil;
    static id<MTLCommandQueue> queue = nil;
    static id<MTLBuffer> in = nil, out = nil;
    @autoreleasepool {
        NSError* err = nil;
        if (!pso) {
            device = MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("No Metal-capable GPU found");
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion2_4;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = resolve_math() == MetalMath::SAFE ? MTLMathModeSafe : MTLMathModeRelaxed;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            id<MTLLibrary> lib = [device newLibraryWithSource:load_shader(@"wormhole.metal") options:opts error:&err];
            if (!lib) throw std::runtime_error(std::string("Metal compile error: ") + [err.localizedDescription UTF8String]);
            id<MTLComputePipelineState> built =
                [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trace_wormhole"] error:&err];
            if (!built) throw std::runtime_error(std::string("Metal kernel trace_wormhole: ") + [err.localizedDescription UTF8String]);
            queue = [device newCommandQueue];
            pso = built;
        }
        const NSUInteger n = starts.size();
        // Kept between calls: a band of a large frame is tens of megabytes.
        if (!in || in.length < n*sizeof(WormholeStart_C)) {
            in = [device newBufferWithLength:n*sizeof(WormholeStart_C) options:MTLResourceStorageModeShared];
            out = [device newBufferWithLength:n*sizeof(WormholePath_C) options:MTLResourceStorageModeShared];
            if (!in || !out) { in = out = nil; throw std::runtime_error("Metal: not enough memory for the rays"); }
        }
        std::memcpy([in contents], starts.data(), n*sizeof(WormholeStart_C));
        static const float none[2] = {0.0f, 0.0f};
        id<MTLBuffer> dragBuf = [device newBufferWithBytes:drag.empty() ? none : drag.data()
                                                    length:drag.empty() ? sizeof(none) : drag.size()*sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        [enc setBuffer:dragBuf offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, pso.maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(std::string("Metal wormhole command failed: ") +
                (cmd.error ? [cmd.error.localizedDescription UTF8String] : "unknown failure"));
        if (std::getenv("KERR_METAL_STATS"))
            std::fprintf(stderr, "[METAL STATS] wormhole: %lu rays, gpu %.3fs\n", (unsigned long)n,
                         cmd.GPUEndTime - cmd.GPUStartTime);
        return static_cast<const WormholePath_C*>([out contents]);
    }
}
