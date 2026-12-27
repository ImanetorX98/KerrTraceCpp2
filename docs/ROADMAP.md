# Roadmap e stato

Fonte unica dello stato del progetto: cosa funziona, cosa manca, in che ordine.
Le stime e le evidenze del backlog vengono da
[AUDIT-MIGLIORIE-2026-11-15.md](AUDIT-MIGLIORIE-2026-11-15.md) (S < ½ giorno,
M 1–2 giorni, L 3–5, XL oltre una settimana). I problemi aperti puntuali sono in
[OPEN-ISSUES.md](OPEN-ISSUES.md).

Modo di lavorare concordato: una voce alla volta, dalla più piccola, ciascuna con
un test che fallisce prima della correzione e una propria PR su `main`, unita
quando le due suite (`build/` Metal, `build_rcpu/` CPU) passano.

---

## Funziona

| area | stato | note |
|---|---|---|
| Metrica KNdS, carte BL e KS | ✅ | KS coincide con BL e con l'ombra analitica di Schwarzschild (`kerrtrace.chart_consistency`) |
| Integratori RK4 a passo doppio e DOPRI5 | ✅ | |
| Camera statica a distanza finita, redshift di Bardeen | ✅ | |
| Disco sottile: blackbody, Interstellar, NASA, stratificato | ✅ | tutte e quattro anche su Metal (A3) |
| CPU / OpenMP | ✅ | riferimento |
| Metal | ✅ | FP32; forze BL e KS analitiche; rumore su hash intero bit-identico alla CPU |
| CUDA | ⚠️ | test solo lato host; mai validato su GPU NVIDIA |
| Fasci di raggi (campo di Jacobi), impronte, copertura | ✅ | solo CPU |
| Costante di Carter | ✅ | usata da semi-analitico ed ellittico; manca la classificazione delle orbite (C7) |
| Solver semi-analitico (`--semi-analytic`) | ✅ | tempo di Mino, ~4× più veloce di BL (A1, PR #2) |
| Forma chiusa ellittica (`--elliptic-closed`) | ✅ | corretta in B2 (PR #1); ricade sul numerico per il cielo e i casi limite |
| Wormhole DNEG | ✅ | potenziale, rotazione lenta e dischi; CPU, Metal e, senza rotazione né dischi, Kokkos; veloce quanto il buco nero (DOP853) |
| Formato `.kgeo` v5 autodescrittivo con provenienza | ✅ | D2, PR #4 |
| Gate di verifica: manifest dei binari, confronto impronte, valori golden | ✅ | D1, D3, PR #3 |
| Verifica fisica (`--verify`, scheda «Verifica») | ✅ | i tracciatori contro formule note, sul computer di chi usa il programma; elenco in FISICA |
| Navigazione web (server + frontend) | ✅ | |

---

## Backlog

Fatte: D1, D3, B2, A1, D2, A5, D4 (PR #1–#6), C1 (temperatura r^-3/4 nel corpo nero e rampa Interstellar), C4 e C4b: ordine degli anelli, `--ring-order-view`, `--ring-tint`, `--ring-refine`, su CPU e Metal (PR #8–#13). D8: cielo letto per direzione di volo, poli, `--bg-mirror` (PR #15–#16); trovato e corretto anche l'orizzonte dei fasci (PR #14). C3: `magnif` è un'area sul disco per steradiante, validata contro raggi vicini; Metal ometteva il fattore r (PR #18). D5: tolte sei build vecchie, sei rami remoti e due locali già in `main`, il worktree `navigate-stable-test` e i `.kgeo` v1 illeggibili; restano `falling-camera-wip` e il worktree `feature/photon-ring-multipass` (riferimento per C4c). B4: `kerr_tracer --npy <prefisso>` scrive `.npy` e `.json` identici a `kgeo_to_npy`, senza `.kgeo` intermedio; lo scrittore è uno solo, `tools/kgeo_npy.hpp` (PR #21). A 1080p la conversione costava 0.07 s contro 23.5 s di tracciamento: si risparmia il file intermedio (133 MB), non tempo. A3: palette NASA e stratificata su Metal, buchi e bordo trasparente compresi; la stratificata legge le sue celle da una tabella calcolata sulla CPU, così l'aspetto resta quello di prima (PR #22). A6: i residui Metal sul bordo del disco di taglio non sono errori di traiettoria ma centri di pixel su una discontinuità (entro 0,15 px da dove cambia esito anche la CPU); nessuna modifica al tracciatore, test `kerrtrace.metal_edge` (PR #23). C2: verso del disco `--disk-sense` (+1 / −1, 0 = corotante legacy) indipendente dal segno di a, con ISCO, Ω, redshift e flusso sullo stesso ramo, su CPU, Metal, CUDA e interfaccia (PR #24). C4c: disco semitrasparente a due strati su richiesta (`--disk-layers 2`; default opaco a uno strato), `.kgeo` v7 con il secondo impatto (PR #25).

| ID | voce | effort | note |
|---|---|---|---|
| A2 | blackbody Metal "slavato" | M diagnosi | non riprodotto: prima un caso |
| A4 | export della geometria dalla GPU | L / XL | A4a fatto: `--gpu-geometry`, raggio singolo e disco opaco (PR #34), casella nell'interfaccia (PR #35), disco semitrasparente a uno e due strati (PR #36) |
| B1 | Metal: secondo passaggio, riordino dei raggi, coda persistente | — | chiusa (PR #37): misurata l'efficienza SIMD al 97–98% in cinque scene, riordino e compattazione renderebbero al più il 2–3%. Il tempo era nella modalità matematica Safe: con Relaxed (`--metal-math`, nuovo default) 4K da 1,9 s a 0,15 s, stessa accuratezza |
| B3 | CUDA: visibilità Interstellar, fasci | L / XL | serve hardware NVIDIA |
| D7 | schema unico dei parametri CLI / server / frontend | L / XL | |
| E2 | filtro spaziale e temporale alla DNGR | L / XL | E2a ed E2b fatti (riferimento 8×8 e `kerrtrace.filter`; bordi dei fasci colorati uno per uno, PR #28). Pipeline in radianza `--radiance` (CPU PR #30, Metal PR #31), cielo HDR `.hdr` con `--sky-exposure` (PR #32). Resta: E2c temporale |
| C5 | polarizzazione | XL | la premessa "campo B da Connors–Stark–Piran 1980" va corretta |
| C6 | wormhole con potenziale, disco, rotazione | L / XL | **priorità per un'immagine da pubblicare**: studio sotto |
| C7 | cambio di carta, classificazione di Carter, disco spesso, spettri | XL | |
| C8 | buco bianco | M | fatto su CPU (`--white-hole`, Schwarzschild e Kerr, PR #40), interfaccia con "Buco bianco" e "Disco di accrescimento" (PR #41). Resta: Metal, l'orizzonte dietro un disco semitrasparente |
| E3 | camera in movimento e video | L | fatti percorso a fotogrammi chiave (`--camera-path`) e camera che attraversa la gola (`--wh-camera carried`), aberrazione e Doppler della camera per wormhole e buco nero (`--camera-velocity`, `--camera-top-speed`), anche su Metal, sfocatura di movimento (`--motion-blur`, anche `auto`, `--shutter`), un solo orologio per dischi, cielo B e camera (`--time-scale`). Resta: il percorso nell'interfaccia |
| E1 | modalità interattiva nativa | XL | piano sotto |

---

## Studio: wormhole DNEG rotante con dischi nei due universi (C6)

**Fatto finora:** Teo rotante, dischi nei due universi con velocità prescritte
(PR #45), inclinazione di ogni disco e orientamento della bocca B (PR #58), potenziale Φ con
dischi su orbite circolari dall'ISCO (`--wh-mass`, `--wh-disk-orbits circular`, PR
#59), flusso di Page–Thorne ricavato (`--wh-disk-flux derived`, PR #60) e DNEG
rotante (`--wh-spin`, punto 3). **Restano** le immagini finali (punto 5) e la
verifica che siano una novità.

Obiettivo: un'immagine da pubblicare del wormhole di Interstellar (metrica DNEG,
`wormhole_metric.hpp`) che ruota, con un disco di accrescimento da questa parte e
uno dall'altra, visto con i due cieli, Doppler e beaming, in alta risoluzione.

**Già pubblicato (dicembre 2026).** Il disco dall'altra parte della gola non è
nuovo: Paul, Shaikh, Banerjee, Sarkar 2019 (arXiv:1911.05525,
`sources/WormholeDisks_BothSides_Paul_2019_1911.05525.pdf`) mostrano wormhole di Teo
e "Kerr-like" rotanti con il disco dalla parte dell'osservatore, dall'altra parte
(più immagini annidate dentro la gola) e la sovrapposizione dei due. Sono mappe di
flusso in falsi colori, osservatore all'infinito, nessun cielo, nessun colore
fisico. Altri: Rahaman, Manna, Shaikh et al. 2021 (arXiv:2110.09820, Teo rotante:
orbite marginalmente stabili, spettri, immagini dai due lati), Hassan, Balani,
Sahoo 2026 (arXiv:2608.09974, wormhole rotanti in materia oscura, dischi con
Doppler; PDF di 29 MB non salvato), Batic e coautori 2026 (arXiv:2602.21906 e
2609.22823, Morris–Thorne rotante esatto: ombre ed ergoregione, nessun disco). Le immagini del
wormhole DNEG (James et al. 2015) sono statiche e senza disco. Non ho trovato il
wormhole DNEG rotante, né un'immagine con i due dischi *e* i due cieli resa con
colori fisici: questa è la parte nuova, da ricontrollare prima di pubblicare.

**Piano** (dalla derivazione dell'ottobre 2026, in memoria):
1. **Potenziale Φ(ℓ) = −m/r(ℓ)**: senza Φ non ci sono orbite circolari stabili,
   quindi nessun disco fisico. Con Φ: anello di fotoni a r = m, ISCO a r = 2m in
   forma chiusa, redshift fra gli universi e^{Φ_oss − Φ_∞}.
2. **Disco** in ognuno dei due universi (il wormhole è simmetrico in ℓ → −ℓ): stesso
   modello Novikov–Thorne o Interstellar, con redshift e Doppler da Ω² = e^{2Φ} m/r³.
3. **Rotazione** (Batic et al., eq. 36, generalizzata): ω′ = −6J/r(ℓ)⁴ per ogni r(ℓ),
   quindi vale per la forma DNEG. Separabile (costante K come in Kerr), E → E − ωL.
   Soglia dell'ergoregione J_c (DNEG a = 0,01: 0,140). Il cielo dell'universo B
   ruota; dentro l'ergoregione la camera dev'essere ZAMO. Da ricavare: ISCO e Ω
   prograda/retrograda con ω ≠ 0.
4. Validazione: limite J = 0 uguale al codice attuale; Φ e disco contro una
   geodetica integrata indipendentemente; ombra rotante contro Batic et al.
5. Immagini: disco solo qui, solo di là, entrambi; CPU FP64 a 16 raggi per pixel.

## Studio di fattibilità: modalità interattiva (E1)

Scritto prima dell'audit; resta valido come piano, con una correzione dell'audit:
la navigazione **web** esiste già (`server/index.js`, `frontend/`). Mancano la
finestra nativa, la camera libera e una pipeline persistente. Stime dell'audit:
5a 3–5 settimane, 5b 1–2, 5c 4–8, 5d 3–6.

### Feasibility Summary (2026, pre-audit)

**Overall verdict: Feasible. Medium-high complexity. Recommended phased approach.**

The core physics engine (geodesic integrator, metric, disk model) is already production-quality.
The main new work is: (1) a real-time preview pipeline at low res/quality, (2) a native window +
3D camera controller, (3) progressive refinement up to cinematic quality, (4) an optional LUT
pre-bake for "instant" preview. The web-based frontend (Express + WebSocket) already handles
parameter dispatch and image delivery, which simplifies integration.

### Module Feasibility Breakdown

| Module | Difficulty | Notes |
|--------|-----------|-------|
| **PreviewInteractive** (live Metal, 64–256 px, <100 ms) | Low | Metal tile dispatch already exists; just reduce resolution |
| **PhysicsPreview** (720p, full physics, 1–5 s) | Low | Already works via `metal_render()`; add async dispatch |
| **CinematicRender** (4K, bundles, full quality) | Low | Already works; just needs UI trigger |
| **CameraController** (orbit, pan, roll, FOV) | Medium | New: 3D arcball/quaternion math; maps to `Camera` params |
| **RenderSettings** (live param sliders) | Low | Frontend already does this via JSON POST |
| **MetricModule** (KNdS param switching) | Low | Already runtime-configurable |
| **GeodesicIntegrator** (RK4/DOPRI5 switch) | Low | Already a runtime flag |
| **DiskModule** (profile, palette, taper) | Low | Already runtime flags |
| **RedshiftDopplerModule** | Done | v0.2.12 exact g formula |
| **Background/Skybox** (HDR HDRI rotation) | Medium | Need equirect rotation by camera yaw; currently fixed |
| **LookupTable** (pre-baked r,θ → hit-record) | High | New: offline bake step; significant engineering; optional |
| **ProgressiveRefinement** (coarse→fine) | Medium | Needs multi-pass accumulation buffer |
| **TemporalAccumulation** (TAA-style) | High | Needs per-pixel history; complex for non-linear projection |
| **Upscaling** (bilinear / MetalFX SR) | Medium | Bilinear trivial; MetalFX requires AVFoundation integration |
| **Native Window / UI** | High | Biggest new component; recommend SDL2 + Dear ImGui |

### Risks & Constraints

- **LUT bake** is the highest-risk item: a full `(r_obs, θ_obs, α, β)` → hit-record table is
  O(GB) for 4K. Practical only for fixed-metric, fixed-r_obs slices. Mark as optional/stretch.
- **Temporal accumulation** with GR lensing is non-trivial: pixel history is in screen space but
  lensing maps non-linearly. Reprojection from previous frame requires storing geodesic endpoints
  per pixel. Defer to stretch goal.
- **MetalFX Super Resolution** requires macOS 13+ and a Metal Performance Shaders dependency.
  Bilinear 2× upscale is a free 1-day task; MetalFX is a separate sprint.
- **Native window** is the largest new dependency. SDL2 (MIT license, single `.framework` on
  macOS) is the lowest-friction choice. Dear ImGui adds ~5k LOC but gives free sliders/panels.
- **Camera controller**: arcball orbit is standard; the tricky part is mapping 3D screen-space
  mouse deltas to BL coordinate `(θ_obs, φ_obs)` increments. Gimbal-lock-free quaternion
  accumulation then re-projection to BL angles is the correct approach.

### Recommended Architecture

```
┌─────────────────────────────────────────┐
│  SDL2 window  +  Dear ImGui sidebar     │  ← new (Phase 5a)
├─────────────────────────────────────────┤
│  CameraController                       │  ← new (Phase 5a)
│   arcball quaternion → BL (r,θ,φ,fov)  │
├──────────────┬──────────────────────────┤
│ Preview path │ Full-quality path        │
│ 128×72 px    │ up to 4K                 │
│ Metal, 1 ms  │ Metal/CPU, async         │  ← mostly exists
├──────────────┴──────────────────────────┤
│  Shared render core (metal_render / CPU)│  ← unchanged
│  KNdSMetric, Geodesic, Camera, Disk     │
└─────────────────────────────────────────┘
```

### Implementation Roadmap

#### Phase 5a — Live Preview Window (2–3 weeks)
- [ ] Add SDL2 + Dear ImGui as optional CMake deps (`-DUSE_INTERACTIVE=ON`)
- [ ] `InteractiveWindow` class: SDL2 event loop, MTLTexture → SDL_Texture blit
- [ ] `CameraController`: arcball quaternion, map to BL `(θ_obs, φ_obs, fov_h)`; mouse drag = orbit, scroll = zoom, middle-drag = pan
- [ ] Async render thread: on param change, dispatch low-res Metal (128×72) immediately; dispatch 720p after 300 ms debounce; dispatch cinematic on explicit button press
- [ ] ImGui sidebar: sliders for `a`, `Q`, `Λ`, inclination, FOV, disk brightness, p exponent, toggle Doppler/bundles/chart
- [ ] Background rotation: add `phi_bg_offset` uniform to shader for skybox yaw sync with camera φ

#### Phase 5b — Progressive Refinement (1–2 weeks)
- [ ] Multi-pass accumulation: render at 1/8 res, 1/4, 1/2, full — blit each pass to screen
- [ ] Pixel-stable jitter: Halton (2,3) sub-pixel offset per pass for free MSAA convergence
- [ ] Cancel-on-move: abort in-flight render when camera moves (use `MTLCommandBuffer cancel` + a `std::atomic<bool>`)

#### Phase 5c — LUT Pre-bake (stretch, 3–4 weeks)
- [ ] Offline bake tool (`kerr_bake`): for fixed `(M, a, Q, Λ, r_obs)` sweep `(θ_obs, α, β)` grid, store `GeoPixel` hit-records in a flat binary `.kgeo` file
- [ ] Runtime LUT loader: on LUT hit, skip geodesic integration entirely; interpolate `(r_hit, theta_hit, phi_hit, redshift)` from 4 nearest samples
- [ ] LUT memory budget: 1920×1080×(1 byte type + 3×4 byte coords + 4 byte redshift) ≈ 24 MB per inclination slice — manageable for a small grid of inclinations

#### Phase 5d — Temporal Accumulation & Upscaling (stretch, 2–3 weeks)
- [ ] Per-pixel geodesic endpoint cache: store `(r_hit, phi_hit)` in a secondary Metal buffer
- [ ] TAA reprojection: reproject previous frame endpoint into current frame UV; blend with α=0.1
- [ ] Bilinear 2× upscale: render at 960×540, blit to 1920×1080 (Metal blit encoder, trivial)
- [ ] MetalFX SR (macOS 13+): optional CMake flag `-DUSE_METALFX=ON`; wrap `MTLFXSpatialScaler`

### File Changes Required

| File | Change |
|------|--------|
| `CMakeLists.txt` | Add `USE_INTERACTIVE` flag, find SDL2 + ImGui |
| `interactive/window.hpp/.mm` | New: SDL2 window, MTL texture blit |
| `interactive/camera_controller.hpp` | New: arcball quaternion → BL angles |
| `interactive/render_scheduler.hpp` | New: async multi-pass dispatch |
| `interactive/ui.hpp` | New: Dear ImGui sidebar layout |
| `gpu/metal/tracer.metal` | Add `phi_bg_offset` uniform to `CameraParams_C` |
| `renderer/cli.hpp` | Add `--interactive` flag dispatching to `InteractiveWindow::run()` |
