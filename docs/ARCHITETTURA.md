# Architettura — mappa del progetto

Scopo: capire dov'è cosa senza rileggere 12 000 righe. Se una riga qui contraddice
il codice, ha ragione il codice — e va corretta questa.

Ultimo allineamento: 27 novembre 2026 (dopo le voci D1–D4, B2, A1, A5 dell'audit).
Numeri di riga e conteggi storici sono indicativi; cercare i simboli nel sorgente.
Fisica e convenzioni: [FISICA.md](FISICA.md). Stato e backlog:
[ROADMAP.md](ROADMAP.md). Problemi aperti: [OPEN-ISSUES.md](OPEN-ISSUES.md).

Aggiornamento Metal BL (9 settembre 2026): `geodesic_rhs` nello shader usa
derivate analitiche della Hamiltoniana, mentre il riferimento CPU conserva
le differenze finite in double. Il tracciamento BL limita il passo vicino
all’asse e il single-ray riusa gli eventi del tracciatore condiviso. Vedere
[il resoconto del bump](METAL-BUMP-FIX-2026-09-09.md) e il test nativo
`metal_rhs_regression.mm`; non reintrodurre differenze finite FP32 nelle forze BL.

---

## Albero

```
KerrTraceCpp2/
├── main.cpp                      29  solo stb + main(): include renderer/cli.hpp
├── renderer/                         il renderer CPU, un header per argomento
│   ├── cli.hpp                  843  parsing dei flag, frame singolo, animazione
│   ├── camera_path.hpp          112  percorso della camera (--camera-path)
│   ├── camera_sweep.hpp          90  pixel percorsi durante la posa (--motion-blur auto)
│   ├── film_clock.hpp           104  orologio della scena nei video (--time-scale)
│   ├── motion_blur.hpp           59  media degli istanti a otturatore aperto (--motion-blur)
│   ├── render.hpp               350  fase 1 + fase 2 sul backend scelto
│   ├── backend_select.hpp       168  pianificatore unico CPU/Metal/CUDA
│   ├── phase1.hpp               280  trace_geodesics: setup del frame, resampling di bordo
│   ├── pixel_tracers.hpp        276  un tipo per tracciatore + std::variant + ciclo
│   ├── parallel.hpp              37  ciclo parallelo per righe (OpenMP o thread)
│   ├── tracer_bl.hpp            197  BL numerico, il riferimento
│   ├── tracer_ks.hpp            478  Kerr-Schild Cartesiano
│   ├── tracer_separable.hpp     303  Kerr separabile (Q=0, Λ=0)
│   ├── tracer_elliptic.hpp      651  forma chiusa, Carlson + Jacobi
│   ├── tracer_wormhole.hpp      180  integrazione di un raggio, DNEG (DOP853) e Teo (RK4)
│   ├── dneg_ray.hpp              90  raggio DNEG: tre equazioni più il trascinamento
│   ├── dop853.hpp               142  Dormand-Prince 8(5,3) con uscita densa
│   ├── white_hole.hpp            60  buco bianco: g della luce dall'orizzonte passato
│   ├── colorize.hpp             172  fase 2: GeoPixel → RGB
│   ├── palettes.hpp             649  palette del disco, profili radiali
│   ├── frame.hpp                 54  FrameParams, Spacetime, spacetime_traits
│   ├── provenance.hpp           117  provenienza dei .kgeo, controllo di --color-only
│   ├── verify.hpp               532  --verify: i tracciatori contro risultati noti
│   └── …                             trace_types, color_params, background,
│                                     disk_physics, util, common
├── knds_metric.hpp              444  metrica Kerr-Newman-de Sitter, carte BL e KS
├── geodesic.hpp                 444  RHS hamiltoniana, RK4 a passo doppio, DOPRI5
├── camera.hpp                   146  tetrad dell'osservatore statico, pixel → raggio
├── ray_bundle.hpp               687  fascio: deviazione geodetica, impronta, copertura
├── wormhole_metric.hpp          270  metrica DNEG del wormhole
│
├── gpu/metal/
│   ├── tracer.metal            3079  shader MSL: rispecchia renderer/, float32
│   ├── wormhole.metal           327  raggi del wormhole DNEG, float32: li colora la CPU
│   ├── metal_renderer.mm        374  ponte Objective-C++
│   └── metal_renderer.hpp        81  struct dei parametri, gemella di quella MSL
├── gpu/cuda/
│   ├── tracer.cu                624  kernel CUDA + launcher
│   └── tracer.cuh                26
│
├── tests/                             45 test per build, tutti via ctest
│   ├── core_tests.cpp           124  unità pure
│   ├── bump_detector.cpp        324  self-test
│   ├── spin_orientation_regression.cpp   268
│   ├── ray_bundle_regression.cpp         329
│   └── chart_consistency_regression.cpp  293
│
├── server/index.js                    Express + WebSocket: traduce JSON → flag CLI
├── frontend/src/app/                  Angular: app.ts, app.html, render.service.ts
├── assets/backgrounds/                sfondo1..5.jpg, black.png
├── sources/                      25   i paper (DNGR, Gralla-Lupsasca, GRay, …)
├── docs/                              questi file
└── out/                               render e .kgeo — ignorato da git, rigenerabile
```

---

## Il flusso: due fasi, un file in mezzo

È la struttura portante, e spiega perché certe cose sono difficili.

```
   parametri CLI
        │
        ▼
  ┌───────────────┐   GeoPixel[]    ┌───────────────┐
  │   FASE 1      │ ──────────────► │   FASE 2      │ ──► PNG
  │  geometria    │   (.kgeo)       │   colore      │
  └───────────────┘                 └───────────────┘
   traccia le geodetiche             applica palette,
   e registra DOVE finiscono         redshift, filtri
```

**Fase 1** (`trace_geodesics`, `renderer/phase1.hpp`) non conosce i colori. Per ogni pixel
traccia un raggio e scrive un `GeoPixel`: esito, raggio d'impatto, redshift,
azimut, direzione di fuga, impronta.

**Fase 2** (`colorize_buffer`, `renderer/colorize.hpp`) non traccia niente: legge il
buffer e produce colori.

Si possono eseguire separatamente: `--geo-only` scrive il `.kgeo`, `--color-only
file.kgeo` lo rilegge. Utile per riprovare palette senza ritracciare.

**Conseguenza da tenere a mente**: la fase 2 vede un solo campione per pixel. Per
i pixel di bordo il colore corretto sarebbe la media dei colori dei
sotto-campioni, ma noi mediamo la *geometria* e ombreggiamo una volta.
È il limite residuo documentato in `PROGRESS-P2.md`.

---

## `GeoPixel`: il contratto fra le fasi (`render_data.hpp`)

80 byte, `KGEO_VERSION` = 7 (v7 aggiunge il secondo impatto, 16 byte in coda; i v4–v6 hanno record da 64 byte e si leggono senza secondo impatto, `second_hit_recorded = false`; v6 aveva aggiunto `ring_order`, i v5 si leggono con `ring_order_recorded = false`). Dalla v5 il file **si descrive da solo**:
l'intestazione dichiara ordine dei byte, dimensione del record e di `KGeoMeta`,
e un blocco JSON di provenienza con lo schema dei campi (`nome:tipo:offset:byte`)
e come è stato fatto il buffer:
- metrica: `spacetime` è `knds`, `teo-wormhole` o `dneg-wormhole`, perché il wormhole riusa i
  campi di `KGeoMeta` con altro significato;
- camera e FOV, solver, carta, integratore e tolleranze, bundle;
- versione e revisione git del codice (`source_rev_at_configure`: letta al
  configure, che si ripete a ogni commit), backend;
- le impostazioni di colore che decidono quali raggi attraversano il disco
  (`visibility.*`: palette, opacità, bordo Interstellar, tessere stratificate).

`load_kgeo` rifiuta ordine dei byte, dimensioni o schema diversi dai propri: uno
schema che cambia a parità di dimensione non passa più. I file v4 si leggono
ancora, con `provenance_complete = false`. `--color-only` avvisa se palette o
impostazioni `visibility.*` correnti differiscono da quelle del tracciamento:
la geometria resta quella vecchia. Se un campo cambia significato senza cambiare
nome o dimensione, incrementa comunque `KGEO_VERSION`.

| campo | significato |
|---|---|
| `outcome` | 0 = fuga, 1 = disco, 2 = orizzonte, 3 = universo B |
| `r`, `phi_disk` | punto d'impatto sul disco |
| `redshift` | rapporto di frequenza fra camera statica finita ed emettitore |
| `magnif` | `\|det ∂(r, r φ)/∂(α, β)\|` del fascio: area sul disco per steradiante, in M²/sr, non una magnificazione adimensionale (1 in single-ray) |
| `theta_esc`, `phi_esc` | direzione di fuga, per lo sfondo |
| `fp_dr_*`, `fp_dphi_*` | impronta del pixel **sul disco** |
| `sky_dth_*`, `sky_dph_*` | impronta del pixel **sulla sfera celeste** |
| `coverage` | frazione di pixel coperta dal disco |
| `ring_order` | attraversamenti del piano equatoriale prima dell'impatto: 0 immagine diretta, 1 primo anello di fotoni… (`.kgeo` v6) |
| `second_*` | il secondo impatto col disco dietro un disco semitrasparente (`--disk-opacity` < 1 e `--disk-layers 2`, oppure `--disk-edge`, opzionali): `second_hit` 0/1, `second_r`, `second_redshift` (per la frequenza della camera), `second_phi`, `second_ring_order`; con un secondo impatto `_pad[1]` e `theta_esc`/`phi_esc` descrivono ciò che sta dietro di esso (`.kgeo` v7) |
| `_pad2` | fattore Doppler di una camera in moto, 16 bit logaritmici (`camera_doppler`); 0 = camera ferma. È già incluso nei redshift, serve al cielo |

I test che leggono `.kgeo` usano `GeoPixel` e `load_kgeo` di `render_data.hpp`:
non ne esistono più copie scritte a mano.

**Lettura da Python.** `kgeo_to_npy file.kgeo out` scrive `out.npy` (array NumPy
strutturato H×W, `numpy.load("out.npy")["redshift"]`) e `out.json` con
`KGeoMeta` e la provenienza. Gli stessi due file, byte per byte, li scrive
`kerr_tracer --npy out` senza passare dal `.kgeo`: con `--geo-only` (senza
`--geo-file` non scrive alcun `.kgeo`), con `--color-only file.kgeo` e in un render
completo, che come con `--geo-file` gira allora sulla CPU. Lo scrittore è uno solo,
`tools/kgeo_npy.hpp`. Il dtype non è scritto a mano: viene da `tools/kgeo_reflection.hpp`,
che descrive ogni campo con Sane C++ Reflection (`third_party/sane_cpp/`). I suoi
`static_assert` fermano il build se un campo aggiunto a `GeoPixel` non è descritto
lì o se compare padding. Se cambi `GeoPixel`, aggiorna anche quel file
(tag nuovi in coda, mai riusati).

---

## I tracciatori: quale corre quando

Selezionati da spaziotempo, `--solver-mode` e carta.

| tipo in `pixel_tracers.hpp` | chiama | file | quando |
|---|---|---|---|
| `BlPixelTracer` | `trace_single` | tracer_bl.hpp | BL, numerico, il riferimento |
| `KsPixelTracer` | `trace_single_ks` | tracer_ks.hpp | KS Cartesiana, default quando `Q=0, Λ=0` |
| `SeparablePixelTracer` | `trace_single_separable_kerr` | tracer_separable.hpp | Kerr puro, potenziali separati in tempo di Mino, ~4× più veloce di BL |
| `EllipticPixelTracer` | `trace_single_elliptic_closed` | tracer_elliptic.hpp | forma chiusa con integrali ellittici |
| `BundlePixelTracer` | `trace_bundle` | ray_bundle.hpp | modalità `--bundles` |
| `WormholePixelTracer` | `trace_single_wormhole` | tracer_wormhole.hpp | DNEG o Teo (originale/sferico) |

### Come si sceglie, e perché non con `virtual`

Ogni tracciatore è un piccolo oggetto funzione con
`void operator()(int px, int py, GeoPixel&) const`. `trace_geodesics` ne
costruisce **uno per frame** e lo mette in `PixelTracer`, uno `std::variant`.
`trace_frame` fa un solo `std::visit`, che istanzia `trace_rows<T>` per quel
tipo: il ciclo sui pixel è monomorfo, senza if-chain né chiamata virtuale per
pixel. Costo misurato: nessuno (stessi tempi a 720p di prima del refactor).

Per aggiungere un tracciatore: un tipo nuovo in `pixel_tracers.hpp`, una voce nel
variant, un ramo nella scelta in `phase1.hpp`. Ciclo, thread e barra di
avanzamento restano condivisi.

### Spaziotempo e backend

`FrameParams::spacetime` (`KNDS` o `DNEG_WORMHOLE`) sostituisce il vecchio
`bool wormhole`. Quel che cambia fra i due fuori dal tracciatore (kernel GPU
disponibili? `r_obs` può essere negativo?) si chiede a `spacetime_traits`, non
controllando "è il wormhole?" in ogni punto.

"Questo frame può girare su Metal/CUDA?" ha **una sola** risposta:
`plan_metal` / `plan_cuda` in `backend_select.hpp`. `render_image` la esegue, la
CLI la usa (`planned_backend`) per la riga `Mode:` e i nomi dei file. Prima la
stessa logica stava in tre copie sincronizzate a mano.

**BL e KS devono dare la stessa immagine.** Non era così fino a v0.2.18: KS
sbagliava il raggio d'ombra del 5%. Ora `kerrtrace.chart_consistency` lo verifica
sia contro l'altra carta sia contro il valore analitico di Schwarzschild.

Il solver ellittico risolve in forma chiusa solo i colpi diretti sul disco; il cielo
e i casi limite ricadono sul numerico (~69% dei raggi a `a=0.998`, 1280x720). Su
Metal gira anche in carta KS: lo shader controlla solo Q ≈ 0 e Λ ≈ 0.

**Difetti corretti nel novembre 2026 (B2)**, coperti da `kerrtrace.elliptic` e
`kerrtrace.metal_elliptic`. La diagnosi di aprile ("B75 valuta r sul ramo dopo il
rimbalzo") era sbagliata; le cause vere:
- `ellint_F_incomplete` ignorava il quadrante dell'ampiezza: F(π−φ) dava F(φ)
  invece di 2K−F(φ), e la Region III partiva ~59 M dentro la camera;
- il quartico radiale è reso monico dividendo per E², ma le frequenze radiali non
  ripristinavano E: r(τ) e θ(τ) correvano su tempi di Mino diversi (~1,7% su r);
- solo Metal: segno di cn per u in (2K, 4K), e Durand–Kerner FP32 partito da punti
  simmetrici che non separava due radici reali vicine;
- fotoni che cadono nel buco senza punto d'inversione fuori da 1,03 r₊: la mappa
  proseguiva oltre l'orizzonte; `elliptic_mino_time_to_cut` dà il tempo d'arrivo
  e un attraversamento successivo ricade sul numerico.

Risultato a 1280×720, a = 0,998, blackbody, pixel con scarto > 2 livelli dal BL
numerico: CPU 66 693 → 3, Metal 116 715 → 23. Cosa resta: [OPEN-ISSUES.md](OPEN-ISSUES.md).

**Solver semi-analitico (A1)**: in tempo di Mino al secondo ordine, con proiezione
sugli integrali primi; prima l'82% dei raggi si fermava ai punti d'inversione.
Coperto da `kerrtrace.separable` e `kerrtrace.metal_separable`.

---

## Il fascio (`ray_bundle.hpp`)

Integra la deviazione geodetica accanto al raggio centrale:

```
z = (r, θ, φ, p_r, p_θ)      parametri: (p_t, p_φ)
d(δz)/dλ = (∂f/∂z)·δz + (∂f/∂p_t)·δp_t + (∂f/∂p_φ)·δp_φ
```

Tre cose non ovvie, tutte imparate rompendosi la testa (vedi `PROGRESS-P1.md`):

1. `p_t` e `p_φ` sono conservati *lungo* un raggio ma **differiscono fra i raggi**
   del fascio: sono parametri, non costanti, e il termine di forzamento serve.
2. `δφ` va tracciato: l'impronta vive nel piano `(δr, r·δφ)`, non `(δr, δθ)`.
3. La deviazione va letta sulla **superficie di attraversamento**, non a λ uguale:
   i raggi vicini attraversano l'equatore a λ diversi.

`H = ½g^{μν}p_μp_ν` è esattamente quadratico nei momenti, quindi il blocco
momento-momento **è** la metrica inversa: nessuna Hessiana numerica.

Costo: **1.13×** il single-ray per il fascio nudo. Il resto è il resampling di
bordo (2.11× totale a 720p).

---

## Le palette (fase 2)

Cinque, tutte funzioni pure di `(r, φ)` più scalari per-pixel — per questo il
filtro d'impronta sta **fuori** da esse e nessuna ha dovuto cambiare.

| palette | flag | note |
|---|---|---|
| blackbody | `--disk-blackbody` | l'unica con temperatura di colore vera |
| stratified | `--disk-stratified` | piastrelle con `cell_hash`; su Metal dalla tabella `stratified_cell_table` |
| interstellar | `--disk-interstellar` | bande + turbolenza, default |
| NASA | `--disk-nasa` | turbolenza propria, `--disk-nasa-gain` |
| radio | `--disk-radio` | gas trasparente: gli attraversamenti si sommano in luce (`colorize_light`), solo CPU |

**Trappola dell'azimut**: le texture sono funzioni di φ, che ha un taglio di ramo.
Il rumore a reticolo va **piastrellato** (`fbm2d_tiled`) o si vede una barra
verticale. Tre siti: la maschera condivisa, la turbolenza Interstellar, quella
NASA. La stratified è periodica per costruzione: settori presi modulo `NS` e
distanze avvolte, nessun salto a φ = 0. Il suo `cell_hash` è un seno con argomenti
fino a ~4·10⁴ rad, che in float darebbe altre celle: Metal non lo calcola, legge
h1, h2 e il flag "cella piena" da `stratified_cell_table`, calcolata sulla CPU in
double e passata come `buffer(6)`.

---

## GPU

`tracer.metal` rispecchia i tracciatori di `renderer/` in float32. Regole:

- **Preset dell'interfaccia**: "Anteprima" è 1 raggio per pixel sul backend scelto;
  "Qualità finale" è 16 raggi per pixel sulla CPU in FP64 con tolleranza 1e-7 o più
  fine (1080p circa 3 minuti), e tornando all'anteprima si ritrovano backend e
  tolleranza di prima.
- **Modalità matematica** (`--metal-math`, B1): `relaxed` di default, `safe` per i
  frame di prima di dicembre 2026, `fast`. Safe vieta FMA e riassociazioni ed è
  circa 10 volte più lenta (4K: 1,9 s contro 0,15 s) senza essere più accurata: gli
  errori di geometria rispetto alla CPU FP64 sono identici. Relaxed conserva NaN e
  infiniti, quindi `isfinite` funziona; cade solo il trucco `x != x`, da non usare
  nello shader (`kerrtrace.metal_math`). La divergenza fra raggi non è il collo di
  bottiglia: efficienza SIMD 97–98% misurata contando i passi di ogni raggio.
- **Si carica dal sorgente**, `exeDir/../gpu/metal/tracer.metal`
  (`metal_renderer.mm:49`), non dalla copia in build. Modificarlo ha effetto al
  run successivo senza ricompilare; patchare `build*/tracer.metal` non fa nulla.
- Le due struct dei parametri (`metal_renderer.hpp` e `tracer.metal`) sono
  **gemelle**: campi nuovi vanno aggiunti **in coda a entrambe**, nello stesso
  ordine.
- Esportazione KGEO, bundle con impronte, opacità < 1, `--legacy-noise` con
  Interstellar/NASA e i controlli di emissione extra sono instradati
  esplicitamente alla CPU (`metal_cpu_reason`). Tutte e quattro le palette girano
  su Metal. `Backend used:` dichiara il backend effettivo.
- **`--gpu-geometry` (A4, opzionale).** Quando un frame va alla CPU solo per il
  colore o l'export (`.kgeo`, `--npy`, Planck, attenuazioni), Metal traccia i raggi
  e scrive i `GeoPixel` (buffer 8, 20 parole per pixel, `write_geo`); la CPU li
  colora con la fase 2 normale. Backend `gpu-metal-geo`, provenienza
  `trace.precision: fp32`. Solo raggio singolo e solver standard: fasci e
  `--legacy-noise` restano alla CPU (`metal_geometry_cpu_reason`). Il disco
  semitrasparente sì: il kernel della geometria usa i tracciatori istanziati con
  `LAYERED = true` (`DiskLayers`), che registrano il primo impatto (e il secondo
  con `--disk-layers 2`) e proseguono attraverso il piano fino al cielo o
  all'orizzonte; i kernel colore usano l'istanza `false`, identica a prima. Un
  frame 1080p con Planck ed export passa da 24 s a 0,7 s; con opacità 0,85 e due
  strati da 27 s a 0,8 s. L'errore FP32 rispetto alla CPU è di circa 1e-4 (r, direzione di fuga),
  fino a 1e-3 accanto all'anello di fotoni: per `.kgeo` di riferimento resta la CPU
  in FP64 (`kerrtrace.metal_geometry`).
- **Wormhole DNEG** (`wormhole.metal`, libreria e kernel a parte): la CPU prepara i
  raggi in FP64 (camera, velocità, `DnegRay`), Metal li traccia in FP32 e restituisce
  gli incontri con i dischi (fino a 8) e il punto d'uscita, la CPU li colora con lo
  stesso `WormholeLayers::shade` di un frame CPU. Così camera e palette non hanno una
  copia nello shader. I raggi non risolti, con troppi incontri o che la CPU non trova
  coperti si rifanno sulla CPU ("traced again on the CPU"). La scelta è in
  `metal_wormhole`: il binario Metal lo usa sempre, tranne che per Teo, l'export della
  geometria e `--gpu-fp64`. Tolleranza minima 1e-6: contro 1e-9 in FP64 lo scarto sulla
  direzione d'uscita è sotto 0,05 pixel nel 99,9% dei raggi a 1080p. Su un M2 Max, a 1080p, da
  8 a 0,3 s per frame senza dischi e da circa 10 a 1,1 s con due dischi, massa e spin
  (0,6 s di raggi, il resto è colore e PNG). Verifica: `kerrtrace.metal_wormhole`.
- CUDA restituisce `GeoPixel[]` e condivide la fase colore CPU; la funzione
  realmente chiamata dal kernel è confrontata con la CPU anche nei test host.
- I test Metal compilano lo shader e confrontano frame BL/KS sulla GPU reale;
  senza dispositivo accessibile vengono saltati esplicitamente.
- Ogni correzione di fisica va portata di là a mano. Il bug del covettore BL→KS
  c'era identico e l'ho scoperto solo perché mi è stato chiesto se fosse a posto.

---

## Web

`server/index.js` traduce il JSON del frontend in flag CLI e lancia il binario.
Non parsa i `.kgeo`. Quindi **una nuova opzione va aggiunta in tre punti**:
`renderer/cli.hpp` (parsing), `server/index.js` (inoltro), `frontend/src/app/` (controllo
e tipo in `render.service.ts`). Un preset salvato prima di un'opzione nuova la riceve
dalla migrazione in `app.ts`: per le opzioni che cambiano il colore, con il valore
che riproduce il vecchio aspetto.

Il pannello Render ha sei schede (`sections` in `app.ts`): Scena, Disco, Camera e
cielo, Qualità, Animazione, Avanzate. Un controllo nuovo va nella scheda del suo
argomento; preset e pulsante Render restano sempre visibili. "Stile del disco" è
Standard (la palette com'è, il default) o Wormhole (`--disk-edge 0.25
--disk-temperature 7000`, luminosità ×3): non cambia la palette scelta.

**Il `.kgeo` costa la GPU.** Scrivere la geometria richiede la CPU, e il pianificatore
manda allora tutto il frame alla CPU, salvo `--gpu-geometry` (casella "Geometria
sulla GPU" con il backend Metal, spenta di default). Fino a dicembre 2026 il server aggiungeva
`--geo-file` a ogni render, quindi un render "Metal" dall'interfaccia girava sempre
sulla CPU. Ora è la casella "Salva geometria", attiva di default solo con il backend CPU.

---

## Build e test

**Installazione** (`cmake --install`, base della formula Homebrew):
`bin/kerr_tracer` (con Metal se `USE_METAL`), `bin/kgeo_to_npy` e gli shader (`tracer.metal`, `wormhole.metal`) in
`share/kerrtrace/`, dove il binario installato li cerca (dalla repo li
carica invece da `gpu/metal/`). Il binario trova la propria cartella dal percorso
reale dell'eseguibile, non da `argv[0]`: lanciato dal PATH attraverso un link
simbolico, come fa Homebrew, `argv[0]` non ha cartella. Le uscite vanno in
`--out-dir`, altrimenti in `$KERRTRACE_OUT_DIR`, altrimenti nella cartella
compilata `KERRTRACE_OUT_DIR` (la `out/` della repo; vuota per un'installazione:
la cartella corrente). Test: `kerrtrace.install`.

```bash
cmake -B build_rcpu -DUSE_METAL=OFF && cmake --build build_rcpu -j8   # CPU + kerr_tracer_metal
cmake -B build      -DUSE_METAL=ON  && cmake --build build -j8        # Metal: kerr_tracer
cmake -B build      -DUSE_CUDA=ON   && cmake --build build -j8        # CUDA (Linux/Windows, nvcc)
ctest --test-dir build_rcpu && ctest --test-dir build                 # 44 test ciascuna
```

**CI** (`.github/workflows/ci.yml`, Ubuntu e macOS a ogni push e PR): guardarla
prima di unire, non bastano le due suite locali. Fino a dicembre 2026 era rossa
da settimane senza che nessuno se ne accorgesse. Due cose che solo lì si vedono:
- `kerrtrace.golden` gira anche su Linux x86, dove il compilatore non fonde
  moltiplicazione e somma (FMA) come su Apple Silicon: l'ultimo bit cambia,
  l'integratore adattivo sceglie altri passi e i valori si spostano dell'errore
  d'integrazione (fino a 6e-5 in r, 1,7e-3 in φ con DOPRI5). Le tolleranze del
  test ne tengono conto; per riprodurre in locale: `-ffp-contract=off`.
- i runner macOS hanno la GPU "Apple Paravirtual device", che compila lo shader
  ma non costruisce i kernel più grandi (`trace_pixel`, la lista di pixel di
  `--ring-refine`, kernel di test che contengono interi tracciatori). Lì quei
  test risultano saltati (codice 77, `tests/metal_device.hpp`); su una GPU vera
  restano obbligatori.

Le uniche build sono `build/` e `build_rcpu/`; il server usa solo le cartelle
`build*` con un `kerrtrace-binaries.json`. Le build vecchie (`build_cpu/`,
`build_audit/`…) sono state tolte in D5: non ricrearle con quei nomi. Dopo un
build controllare la data del binario.

**Quale binario ha Metal.** Con `USE_METAL=ON` è `kerr_tracer`; con `USE_METAL=OFF`
su macOS è il `kerr_tracer_metal` costruito accanto. Una cartella riconfigurata da
un layout all'altro conserva il vecchio eseguibile: un `build/kerr_tracer_metal`
fermo da settimane è stato misurato per sbaglio. Ogni build scrive
`kerrtrace-binaries.json` con i soli binari che costruisce e i loro backend; il
server (`server/binaries.js`) e i test passano da lì, mai dal nome del file.

**Refactor senza cambi di comportamento**: `tests/render_fingerprint.py` rende
una ventina di configurazioni piccole (carte, solutori, bundle, palette, Q, Λ,
wormhole, round trip `.kgeo`) e ne salva gli hash. Baseline col binario prima
della modifica, poi `--compare`: ogni hash deve restare uguale. Gli hash valgono
solo sulla stessa macchina e con gli stessi flag (`-march=native`, driver Metal).

**Valori di riferimento versionati**: `tests/golden/phase1_rays.txt` contiene,
per 14 configurazioni da 24×14 pixel, l'uscita della fase 1 pixel per pixel
(esito, r, redshift, magnificazione, φ sul disco, direzione di fuga, copertura).
`kerrtrace.golden` la ricalcola e confronta con tolleranza 1e-5: non dipende dal
compilatore come gli hash, e non serve generare una baseline a mano. Se una
modifica cambia la fisica di proposito, si rigenera con
`kerrtrace_golden_regression tests/golden/phase1_rays.txt --update` nello stesso
commit, scrivendo nel messaggio quali casi si sono mossi e perché. Verificato sui
commit precedenti: prima di A1 fallisce solo `semi_analytic`, prima di B2 anche
`elliptic_closed`.

Su Apple Silicon il build è vincolato ad arm64: `CMakeLists.txt` interroga
`sysctl hw.optional.arm64` **prima** di `project()` e fallisce se il toolchain
punta a x86_64, perché cmake stesso può girare sotto Rosetta e mentire.

---

## Come si lavora

Regole comuni a chiunque modifichi il codice, persona o agente:

1. **Un test che fallisce prima della correzione**, e una verifica che fallisca
   davvero sul codice vecchio (mutazione o build del commit precedente).
2. **Una voce, una PR** su `main`, unita quando `build/` e `build_rcpu/` passano.
   La descrizione dice cosa cambia e con quali numeri.
3. **Refactor**: impronte identiche (`render_fingerprint.py --compare`) e valori
   golden invariati. **Cambi voluti della fisica**: `--update` dei golden nello
   stesso commit, dicendo quali casi si muovono.
4. **Guardare il frame**, non solo le statistiche, e misurare sulla maschera giusta.
5. **Riportare le misure come sono**, anche quando smentiscono una diagnosi
   precedente: lo storico ne conserva diverse, ed è utile proprio per questo.

## Dove sta scritto cosa

| file | contenuto |
|---|---|
| `CLAUDE.md`, `AGENTS.md` | punti d'ingresso brevi per gli agenti, rimandano qui |
| `docs/ARCHITETTURA.md` | questa mappa: codice, build, test, regole, trappole |
| `docs/FISICA.md` | formule, convenzioni del codice, riferimenti |
| `docs/ROADMAP.md` | cosa funziona, backlog con priorità, piano interattivo |
| `docs/OPEN-ISSUES.md` | problemi aperti oggi |
| `docs/AUDIT-MIGLIORIE-2026-11-15.md` | audit di fattibilità del backlog (Codex) |
| `docs/STORICO-PROBLEMI-2026-09.md` | diario delle diagnosi di settembre, misure comprese |
| `docs/PLAN-2026-09-05.md` | piano P0–P8 con criteri di verifica (storico) |
| `docs/PROGRESS-P1.md`, `PROGRESS-P2.md` | diari del campo di Jacobi e dello sfondo |
| `docs/RESOLVED-2026-09-05.md` | difetti chiusi a settembre, con le misure |
| `docs/*-2026-*.md` | resoconti datati: GPU a 4K, pass-through Metal, contorno |

---

## Trappole, in ordine di quanto tempo mi hanno fatto perdere

1. **zsh non fa word-splitting.** `ARGS="--a --b"; cmd $ARGS` passa **un solo**
   argomento. Mi ha ingannato quattro volte. Usare array.
2. **Misurare sulla maschera giusta.** Le statistiche sul fotogramma intero sono
   dominate dallo sfondo: a 720p sono 776 000 pixel contro 145 000 di disco. Due
   diagnosi sbagliate sono nate da qui.
3. **Lo shader si carica dal sorgente** (`exeDir/../gpu/metal/tracer.metal`,
   `metal_renderer.mm`), non dalla build dir: modificare `gpu/metal/tracer.metal`
   vale al prossimo avvio senza ricompilare, patchare `build*/tracer.metal` non
   fa nulla.
4. **`grep "fallback"` matcha la riga `Mode:`**, che contiene
   `elliptic-fallback-black=off`.
5. **Guardare il frame prima di committare.** Le statistiche possono essere vere
   e indicare il colpevole sbagliato.
6. **Cambi `GeoPixel`** → aggiorna lo schema in `kgeo_geopixel_schema`
   (`render_data.hpp`, fallisce se un campo manca) e `tools/kgeo_reflection.hpp`;
   se cambia un significato, incrementa `KGEO_VERSION`.
