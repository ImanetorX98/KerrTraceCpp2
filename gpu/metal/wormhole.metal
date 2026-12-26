// ============================================================
//  wormhole.metal — light rays of the DNEG wormhole on the GPU
//
//  The rays only. The CPU sets each one up (camera, its velocity) and colours what
//  it met (disks, skies), with the code of a CPU frame: see
//  renderer/wormhole_disks.hpp. FP32 twin of renderer/dneg_ray.hpp, dop853.hpp,
//  trace_dneg_path and dneg_profile/DnegDrag: change them together.
//  kerrtrace.metal_wormhole compares the two.
// ============================================================
#include <metal_stdlib>
using namespace metal;

constant int N = 5;          // l, p_l, psi, turn, turn in B's frame
constant int MAX_HITS = 8;   // disk crossings recorded per ray

// Twins of the structs in metal_renderer.hpp.
struct WormholeDisk_ { float inner, outer, edge, opacity, nx, ny, nz; int enabled; };
struct Params {
    float rho, a, M_lens, mass;
    float J, far_b, scale, dx;   // DnegDrag; J = 0: no spin
    int   drag_n;
    float l_obs, escape_radius, tol, step_init;
    int   max_steps;
    WormholeDisk_ disk[2];
};
struct Start { float p_l, E, L, phi, st, ct, K, q, e_theta, e_phi; };
struct Hit { float l, theta, phi, p_theta; };
struct Path { int outcome, hits; float theta, phi; Hit hit[MAX_HITS]; };
enum { SKY_A = 0, SKY_B = 1, BLOCKED = 2, UNRESOLVED = 3 };   // the CPU traces the last

static float2 profile(float l, constant Params& p) {   // r, dr/dl
    const float out = fabs(l) - p.a;
    if (out <= 0.0f) return float2(p.rho, 0.0f);
    const float x = 2.0f*out/(M_PI_F*p.M_lens), t = atan(x);
    return float2(p.rho + p.M_lens*(x*t - 0.5f*log(1.0f + x*x)), copysign(t*(2.0f/M_PI_F), l));
}

struct Ray {
    constant Params* p;
    constant float2* drag;       // omega and its slope at the nodes
    Start s;

    float omega(float l) const {
        const float x = asinh(fabs(l)/p->scale)/p->dx;
        float v = 0.0f;
        if (x < float(p->drag_n)) {
            const int i = int(x);
            const float t = x - float(i), u = 1.0f - t;
            const float2 a = drag[i], b = drag[i + 1];
            v = u*u*((1.0f + 2.0f*t)*a.x + t*p->dx*a.y) + t*t*((3.0f - 2.0f*t)*b.x - u*p->dx*b.y);
        }
        return l >= 0.0f ? v : p->far_b - v;
    }
    void operator()(thread const float* y, thread float* d) const {
        const float2 f = profile(y[0], *p);
        const float r2 = f.x*f.x, lapse = p->mass == 0.0f ? 1.0f : exp(-p->mass/f.x);
        const float w = p->J != 0.0f ? omega(y[0]) : 0.0f, u = (s.E - w*s.L)/lapse;
        d[0] = y[1];
        d[1] = f.y*(s.K/f.x - u*u*p->mass)/r2;
        d[2] = s.q/r2;
        d[3] = d[4] = 0.0f;
        if (p->J != 0.0f) {
            d[1] += 6.0f*p->J*u*s.L/(r2*r2);
            d[3] = w*u/lapse;
            d[4] = (w - p->far_b)*u/lapse;
        }
    }
    /// The point on the ray; phi in B's own frame when `in_b`.
    Hit point(thread const float* y, bool in_b) const {
        const float c = cos(y[2]), n = sin(y[2]);
        const float x = s.st*c + s.ct*s.e_theta*n, w = s.e_phi*n, z = s.ct*c - s.st*s.e_theta*n;
        const float across = sqrt(x*x + w*w);
        const float slope = (s.ct*n + s.st*s.e_theta*c)/max(1e-7f, across);
        return Hit{y[0], atan2(across, z), s.phi + atan2(w, x) + (in_b ? y[4] : y[3]), s.q*slope};
    }
    /// Height over the plane of the disk of `side`, over r.
    float height(thread const float* y, int side) const {
        const Hit h = point(y, side == 1);
        constant WormholeDisk_& k = p->disk[side];
        return sin(h.theta)*(k.nx*cos(h.phi) + k.ny*sin(h.phi)) + k.nz*cos(h.theta);
    }
};

float dop853_try(thread const float (&y)[N], float h, thread float (&k)[16][N],
                                thread float (&next)[N], thread const Ray& rate, float tol0) {
    float x[N];
    for (int j=0;j<N;++j) x[j] = y[j] + h*(5.26001519587677318785587544488e-2*k[0][j]);
    rate(x,k[1]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(1.97250569845378994544595329183e-2*k[0][j] +5.91751709536136983633785987549e-2*k[1][j]);
    rate(x,k[2]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(2.95875854768068491816892993775e-2*k[0][j] +8.87627564304205475450678981324e-2*k[2][j]);
    rate(x,k[3]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(2.41365134159266685502369798665e-1*k[0][j] -8.84549479328286085344864962717e-1*k[2][j]
        +9.24834003261792003115737966543e-1*k[3][j]);
    rate(x,k[4]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(3.7037037037037037037037037037e-2*k[0][j] +1.70828608729473871279604482173e-1*k[3][j]
        +1.25467687566822425016691814123e-1*k[4][j]);
    rate(x,k[5]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(3.7109375e-2*k[0][j] +1.70252211019544039314978060272e-1*k[3][j]
        +6.02165389804559606850219397283e-2*k[4][j] -1.7578125e-2*k[5][j]);
    rate(x,k[6]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(3.70920001185047927108779319836e-2*k[0][j] +1.70383925712239993810214054705e-1*k[3][j]
        +1.07262030446373284651809199168e-1*k[4][j] -1.53194377486244017527936158236e-2*k[5][j]
        +8.27378916381402288758473766002e-3*k[6][j]);
    rate(x,k[7]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(6.24110958716075717114429577812e-1*k[0][j] -3.36089262944694129406857109825*k[3][j]
        -8.68219346841726006818189891453e-1*k[4][j] +2.75920996994467083049415600797e1*k[5][j]
        +2.01540675504778934086186788979e1*k[6][j] -4.34898841810699588477366255144e1*k[7][j]);
    rate(x,k[8]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(4.77662536438264365890433908527e-1*k[0][j] -2.48811461997166764192642586468*k[3][j]
        -5.90290826836842996371446475743e-1*k[4][j] +2.12300514481811942347288949897e1*k[5][j]
        +1.52792336328824235832596922938e1*k[6][j] -3.32882109689848629194453265587e1*k[7][j]
        -2.03312017085086261358222928593e-2*k[8][j]);
    rate(x,k[9]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(-9.3714243008598732571704021658e-1*k[0][j] +5.18637242884406370830023853209*k[3][j]
        +1.09143734899672957818500254654*k[4][j] -8.14978701074692612513997267357*k[5][j]
        -1.85200656599969598641566180701e1*k[6][j] +2.27394870993505042818970056734e1*k[7][j]
        +2.49360555267965238987089396762*k[8][j] -3.0467644718982195003823669022*k[9][j]);
    rate(x,k[10]);
    for (int j=0;j<N;++j) x[j] = y[j] + h*(2.27331014751653820792359768449*k[0][j] -1.05344954667372501984066689879e1*k[3][j]
        -2.00087205822486249909675718444*k[4][j] -1.79589318631187989172765950534e1*k[5][j]
        +2.79488845294199600508499808837e1*k[6][j] -2.85899827713502369474065508674*k[7][j]
        -8.87285693353062954433549289258*k[8][j] +1.23605671757943030647266201528e1*k[9][j]
        +6.43392746015763530355970484046e-1*k[10][j]);
    rate(x,k[11]);
    for (int j=0;j<N;++j) next[j] = y[j] + h*(5.42937341165687622380535766363e-2*k[0][j] +4.45031289275240888144113950566*k[5][j]
        +1.89151789931450038304281599044*k[6][j] -5.8012039600105847814672114227*k[7][j]
        +3.1116436695781989440891606237e-1*k[8][j] -1.52160949662516078556178806805e-1*k[9][j]
        +2.01365400804030348374776537501e-1*k[10][j] +4.47106157277725905176885569043e-2*k[11][j]);
    rate(next,k[12]);
    float e3 = 0, e5 = 0;
    for (int j=0;j<N;++j) {
        const float tol = tol0*(j==0 ? max(1.0f,min(fabs(y[0]),fabs(next[0]))) : 1.0f);
        const float a = ((next[j]-y[j])/h - (0.244094488188976377952755905512*k[0][j] +0.733846688281611857341361741547*k[8][j]
            +0.220588235294117647058823529412e-1*k[11][j]))/tol;
        const float b = (0.1312004499419488073250102996e-1*k[0][j] -0.1225156446376204440720569753e+1*k[5][j]
            -0.4957589496572501915214079952*k[6][j] +0.1664377182454986536961530415e+1*k[7][j]
            -0.3503288487499736816886487290*k[8][j] +0.3341791187130174790297318841*k[9][j]
            +0.8192320648511571246570742613e-1*k[10][j] -0.2235530786388629525884427845e-1*k[11][j])/tol;
        e3 += a*a;
        e5 += b*b;
    }
    const float sum = e5+0.01*e3;
    return sum == 0 ? 0 : fabs(h)*e5/sqrt(sum*N);
}

/// The solution inside an accepted step: 7th order, three more evaluations.
struct Dop853Dense {
    float y0[N], f[7][N];
    void build(thread const float (&y)[N], thread const float (&next)[N], float h,
                             thread float (&k)[16][N], thread const Ray& rate) {
        float x[N];
        for (int j=0;j<N;++j) x[j] = y[j] + h*(5.61675022830479523392909219681e-2*k[0][j] +2.53500210216624811088794765333e-1*k[6][j]
            -2.46239037470802489917441475441e-1*k[7][j] -1.24191423263816360469010140626e-1*k[8][j]
            +1.5329179827876569731206322685e-1*k[9][j] +8.20105229563468988491666602057e-3*k[10][j]
            +7.56789766054569976138603589584e-3*k[11][j] -8.298e-3*k[12][j]);
        rate(x,k[13]);
        for (int j=0;j<N;++j) x[j] = y[j] + h*(3.18346481635021405060768473261e-2*k[0][j] +2.83009096723667755288322961402e-2*k[5][j]
            +5.35419883074385676223797384372e-2*k[6][j] -5.49237485713909884646569340306e-2*k[7][j]
            -1.08347328697249322858509316994e-4*k[10][j] +3.82571090835658412954920192323e-4*k[11][j]
            -3.40465008687404560802977114492e-4*k[12][j] +1.41312443674632500278074618366e-1*k[13][j]);
        rate(x,k[14]);
        for (int j=0;j<N;++j) x[j] = y[j] + h*(-4.28896301583791923408573538692e-1*k[0][j] -4.69762141536116384314449447206*k[5][j]
            +7.68342119606259904184240953878*k[6][j] +4.06898981839711007970213554331*k[7][j]
            +3.56727187455281109270669543021e-1*k[8][j] -1.39902416515901462129418009734e-3*k[12][j]
            +2.9475147891527723389556272149*k[13][j] -9.15095847217987001081870187138*k[14][j]);
        rate(x,k[15]);
        for (int j=0;j<N;++j) {
            const float d = next[j]-y[j];
            y0[j] = y[j];
            f[0][j] = d;
            f[1][j] = h*k[0][j]-d;
            f[2][j] = 2*d-h*(k[12][j]+k[0][j]);
            f[3][j] = h*(-0.84289382761090128651353491142e+1*k[0][j] +0.56671495351937776962531783590*k[5][j]
                -0.30689499459498916912797304727e+1*k[6][j] +0.23846676565120698287728149680e+1*k[7][j]
                +0.21170345824450282767155149946e+1*k[8][j] -0.87139158377797299206789907490*k[9][j]
                +0.22404374302607882758541771650e+1*k[10][j] +0.63157877876946881815570249290*k[11][j]
                -0.88990336451333310820698117400e-1*k[12][j] +0.18148505520854727256656404962e+2*k[13][j]
                -0.91946323924783554000451984436e+1*k[14][j] -0.44360363875948939664310572000e+1*k[15][j]);
            f[4][j] = h*(0.10427508642579134603413151009e+2*k[0][j] +0.24228349177525818288430175319e+3*k[5][j]
                +0.16520045171727028198505394887e+3*k[6][j] -0.37454675472269020279518312152e+3*k[7][j]
                -0.22113666853125306036270938578e+2*k[8][j] +0.77334326684722638389603898808e+1*k[9][j]
                -0.30674084731089398182061213626e+2*k[10][j] -0.93321305264302278729567221706e+1*k[11][j]
                +0.15697238121770843886131091075e+2*k[12][j] -0.31139403219565177677282850411e+2*k[13][j]
                -0.93529243588444783865713862664e+1*k[14][j] +0.35816841486394083752465898540e+2*k[15][j]);
            f[5][j] = h*(0.19985053242002433820987653617e+2*k[0][j] -0.38703730874935176555105901742e+3*k[5][j]
                -0.18917813819516756882830838328e+3*k[6][j] +0.52780815920542364900561016686e+3*k[7][j]
                -0.11573902539959630126141871134e+2*k[8][j] +0.68812326946963000169666922661e+1*k[9][j]
                -0.10006050966910838403183860980e+1*k[10][j] +0.77771377980534432092869265740*k[11][j]
                -0.27782057523535084065932004339e+1*k[12][j] -0.60196695231264120758267380846e+2*k[13][j]
                +0.84320405506677161018159903784e+2*k[14][j] +0.11992291136182789328035130030e+2*k[15][j]);
            f[6][j] = h*(-0.25693933462703749003312586129e+2*k[0][j] -0.15418974869023643374053993627e+3*k[5][j]
                -0.23152937917604549567536039109e+3*k[6][j] +0.35763911791061412378285349910e+3*k[7][j]
                +0.93405324183624310003907691704e+2*k[8][j] -0.37458323136451633156875139351e+2*k[9][j]
                +0.10409964950896230045147246184e+3*k[10][j] +0.29840293426660503123344363579e+2*k[11][j]
                -0.43533456590011143754432175058e+2*k[12][j] +0.96324553959188282948394950600e+2*k[13][j]
                -0.39177261675615439165231486172e+2*k[14][j] -0.14972683625798562581422125276e+3*k[15][j]);
        }
    }
    /// At the fraction s of the step.
    void at(float s, thread float (&y)[N]) const {
        const float c = 1-s;
        for (int j=0;j<N;++j)
            y[j] = y0[j]+s*(f[0][j]+c*(f[1][j]+s*(f[2][j]+c*(f[3][j]+s*(f[4][j]
                 + c*(f[5][j]+s*f[6][j]))))));
    }
};

struct Step {
    float from[N], to[N], k[16][N], h;
    Dop853Dense dense;
    bool built;
    void at(float s, thread const Ray& ray, thread float (&y)[N]) {
        if (!built) dense.build(from, to, h, k, ray);
        built = true;
        dense.at(s, y);
    }
};

// Where a function of the ray vanishes between the fractions a and b of the step:
// false position, Illinois variant. side >= 0: that disk's plane; -1: the sky.
static float value(thread const float* y, int side, thread const Ray& ray) {
    return side >= 0 ? ray.height(y, side) : fabs(y[0])/ray.p->escape_radius - 1.0f;
}
static void root(thread Step& step, thread const Ray& ray, int side,
                 float a, float fa, float b, float fb, thread float (&y)[N]) {
    int kept = 0;
    float s = b;
    for (int i = 0; i < 40; ++i) {
        s = (a*fb - b*fa)/(fb - fa);
        if (!(s > min(a, b) && s < max(a, b))) s = 0.5f*(a + b);
        step.at(s, ray, y);
        const float fs = value(y, side, ray);
        if (fabs(fs) < 1e-7f || fabs(b - a) < 1e-7f) return;
        if ((fs < 0.0f) == (fa < 0.0f)) { a = s; fa = fs; if (kept == 1) fb *= 0.5f; kept = 1; }
        else                            { b = s; fb = fs; if (kept == 2) fa *= 0.5f; kept = 2; }
    }
}

static float rim(float edge0, float edge1, float x) {
    const float t = clamp((x - edge0)/(edge1 - edge0), 0.0f, 1.0f);
    return t*t*(3.0f - 2.0f*t);
}

kernel void trace_wormhole(device const Start* starts [[buffer(0)]],
                           constant Params&    p      [[buffer(1)]],
                           constant float2*    drag   [[buffer(2)]],
                           device Path*        paths  [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    const Ray ray{&p, drag, starts[gid]};
    device Path& path = paths[gid];
    path.outcome = UNRESOLVED;
    path.hits = 0;
    Step step;
    step.from[0] = p.l_obs; step.from[1] = ray.s.p_l;
    step.from[2] = step.from[3] = step.from[4] = 0.0f;
    ray(step.from, step.k[0]);
    const bool active[2] = {p.disk[0].enabled != 0, p.disk[1].enabled != 0};
    float before[2] = {0.0f, 0.0f}, l_before = p.l_obs, remaining = 1.0f, h = p.step_init;
    for (int side = 0; side < 2; ++side) if (active[side]) before[side] = ray.height(step.from, side);

    int rejects = 0;
    for (int it = 0; it < p.max_steps;) {
        const float err = dop853_try(step.from, h, step.k, step.to, ray, p.tol);
        if (!isfinite(err) || (err >= 1.0f && h > 1e-6f)) {
            if (++rejects > 64) return;
            h = max(1e-6f, h*(isfinite(err) ? max(0.2f, 0.9f*pow(err, -0.125f)) : 0.2f));
            continue;
        }
        rejects = 0;
        ++it;
        step.h = h;
        step.built = false;

        if (active[0] || active[1]) {
            const int pieces = 1 + int(min(1e4f, step.to[2] - step.from[2]));
            for (int i = 0; i < pieces; ++i) {
                const float a = float(i)/float(pieces), b = float(i + 1)/float(pieces);
                float y[N];
                if (i + 1 == pieces) { for (int j = 0; j < N; ++j) y[j] = step.to[j]; }
                else step.at(b, ray, y);
                const float l_after = y[0];
                float after[2] = {0.0f, 0.0f};
                for (int side = 0; side < 2; ++side) if (active[side]) after[side] = ray.height(y, side);
                const int first = l_before < 0.0f ? 1 : 0;
                for (int k = 0; k < 2; ++k) {
                    const int side = k == 0 ? first : 1 - first;
                    if (!active[side] || (before[side] < 0.0f) == (after[side] < 0.0f)) continue;
                    if (side ? l_before >= 0.0f && l_after >= 0.0f : l_before < 0.0f && l_after < 0.0f) continue;
                    root(step, ray, side, a, before[side], b, after[side], y);
                    if ((y[0] < 0.0f ? 1 : 0) != side) continue;
                    constant WormholeDisk_& d = p.disk[side];
                    const float r = profile(y[0], p).x;
                    // A hair beyond the rims: the CPU decides there.
                    if (!(r >= d.inner*0.99999f && r <= d.outer*1.00001f)) continue;
                    if (path.hits == MAX_HITS) return;
                    path.hit[path.hits++] = ray.point(y, side == 1);
                    float opacity = r >= d.inner && r <= d.outer ? d.opacity : 0.0f;
                    if (d.edge > 0.0f) {
                        const float width = d.edge*(d.outer - d.inner);
                        opacity *= rim(0.0f, width, r - d.inner)*rim(0.0f, width, d.outer - r);
                    }
                    remaining *= 1.0f - opacity;
                    if (remaining < 1e-6f) { path.outcome = BLOCKED; return; }
                }
                before[0] = after[0]; before[1] = after[1];
                l_before = l_after;
            }
        }
        if (fabs(step.from[0]) < p.escape_radius && fabs(step.to[0]) >= p.escape_radius) {
            float y[N];
            root(step, ray, -1, 0.0f, fabs(step.from[0])/p.escape_radius - 1.0f,
                                1.0f, fabs(step.to[0])/p.escape_radius - 1.0f, y);
            const bool in_b = y[0] < 0.0f;
            const Hit sky = ray.point(y, in_b);
            path.theta = sky.theta;
            path.phi = sky.phi - 2.0f*M_PI_F*floor(sky.phi/(2.0f*M_PI_F));
            path.outcome = in_b ? SKY_B : SKY_A;
            return;
        }
        for (int j = 0; j < N; ++j) {
            step.from[j] = step.to[j];
            step.k[0][j] = step.k[12][j];
        }
        h *= err > 0.0f ? min(6.0f, 0.9f*pow(err, -0.125f)) : 6.0f;
    }
}
