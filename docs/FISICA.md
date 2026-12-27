# Fisica e convenzioni

Fonte unica per le formule, le convenzioni del codice e i riferimenti. `CLAUDE.md`
e `AGENTS.md` rimandano qui; la mappa del codice è in `ARCHITETTURA.md`, lo stato
delle funzionalità in `ROADMAP.md`. Se il codice contraddice questa pagina, ha
ragione il codice e la pagina va corretta.

## Sintesi fisica

### Metric: Kerr-Newman-de Sitter
Parameters `(M, a, Q, Λ)` in `KNdSMetric`.  Set to zero to reduce:
- `Q=0, Λ=0` → Kerr
- `a=0, Λ=0` → Reissner-Nordström
- `a=0, Q=0` → Schwarzschild-de Sitter
- `a=0, Q=0, Λ=0` → Schwarzschild

Key functions in BL coordinates:
- `Σ = r² + a²cos²θ`
- `Δ_r = (r²+a²)(1−Λr²/3) − 2Mr + Q²`
- `Δ_θ = 1 + (Λa²/3)cos²θ`
- `Ξ = 1 + Λa²/3`

### KS Cartesian chart (Λ=0)
`g_ab = η_ab + H·l_a·l_b` where:
- `H = (2Mr−Q²)/ρ²`
- `l_a^{in} = (1, (rX+aY)/(r²+a²), (rY−aX)/(r²+a²), Z/r)`  [ingoing]
- `l_a^{out} = (−1, (rX−aY)/(r²+a²), (rY+aX)/(r²+a²), Z/r)` [outgoing]
- `r` implicit from `r⁴ − (X²+Y²+Z²−a²)r² − a²Z² = 0`

### Geodesic integration
Hamiltonian `H = ½g^μν p_μ p_ν = 0` (null).
Conserved: `p_t = −E`, `p_φ = L` (Killing symmetries).
Reduced state: `(r, θ, p_r, p_θ)`.
RHS via numerical `∂H/∂r`, `∂H/∂θ`.
Two adaptive integrators (`enum class Integrator` in `geodesic.hpp`):

| Flag | Enum | Method | RHS evals/step | Notes |
|------|------|--------|----------------|-------|
| *(default)* | `RK4_DOUBLING` | RK4 + Richardson step-doubling | 12 | Simple, robust |
| `--dopri5`  | `DOPRI5` | Dormand-Prince RK45 | 7 first, 6 with FSAL | `ode45` standard |

DOPRI5 Butcher tableau: 7 stages, embedded 4th/5th order pair, error = `‖y5−y4‖`.
FSAL: `k7 = f(y5)` reused as `k1` of the next step → 6 new evaluations per subsequent accepted step; rejected trials add evaluations.
RK4-doubling: 1 full step + 2 half steps, Richardson factor = 2⁴−1 = 15.

### Ray bundles
Variational equations `d(δz)/dλ = M(z)·δz` alongside main geodesic.
`M = J_s · Hess(H)`, Hessian by central finite differences.
Jacobi matrix `W[:,0]` = deviation in α, `W[:,1]` = deviation in β.
All'attraversamento del disco la deviazione è proiettata sulla superficie
d'intersezione e presa nel piano del disco come `(δr, r δφ)`. `magnif = |det J|`
con `J = ∂(r, r φ)/∂(α, β)` è quindi un'area sul disco per unità di angolo solido
(M²/sr): non una magnificazione adimensionale e non normalizzata, ~10³–10⁶ per una
camera a r = 60 M. Serve come impronta per filtrare l'emissione, non come fattore
di flusso: per Liouville la brillanza di un disco risolto è g⁴ volte quella
emessa, qualunque sia l'impronta. Metal calcola lo stesso determinante da quattro
raggi a mezzo pixel di distanza (`bundle_disk_magnif`). Entrambi sono confrontati
con raggi singoli vicini (`kerrtrace.magnif`, `kerrtrace.metal_magnif`).
Reference: James et al. (2015) CQG 32 065001.

### Sky lookup
The background is at infinity, so an escaping ray reads it at its direction of
travel when it reaches r_escape = 1.05 r_obs (`sky_direction` in `geodesic.hpp`,
mirrored by `ks_sky_direction`, the separable tracer, Metal and CUDA), not at
its position on that sphere. The sphere is centred on the hole, not on the
camera, and the position was 11 deg off in the median, 16 deg at most (a=0.9,
r_obs=60): the sky behaved like a sphere just outside the camera, and most of
the lensing of the background was lost. The direction is within ~0.03 deg of
r -> infinity. In KS the Cartesian velocity is used as it is: KS axes are flat
at infinity, and subtracting the BL azimuth twist would put it 0.8 deg off.
The bundle's sky footprint is the change of that direction across the pixel.
The sampler brings a direction past a pole back onto the sphere (theta
reflected, phi + pi) instead of clamping it to the image's edge row, and
`--bg-mirror` covers half the sky with the image and the other half with its
mirror, for photos whose left and right edges do not meet (all of
`assets/backgrounds`: 3:2 photos, seams 2-7x the neighbour step).

### Disk colour temperature
Blackbody palette: `T = 6500 K · temp_scale · (6M/r)^q · g`, with `q = 3/4` by
default: for a thin disk `σT⁴ = F ∝ r^-3` away from the inner edge, so
`T ∝ r^-3/4`. Before 2026-11 the code used `q = 1/2` (`--disk-temp-exponent 0.5`).
The luminosity uses the radial flux profile, not this temperature. The
Interstellar palette has no temperature, but its colour ramp is placed by the
same law (`interstellar_ramp_position`, `q = 3/4`; `0` = linear in radius).

### Disk redshift
Full formula (Bardeen 1972):
`g = ν_obs/ν_emit = u_obs^t · √(−g_tt−2g_tφΩ−g_φφΩ²) / (1−Ω·b)`
where `b = p_φ/(−p_t)`, `u_obs^t = 1/√(−g_tt_obs)` for the static camera,
and Kerr `Ω_K = σ√M/(r^{3/2}+σa√M)`, with σ the sense of the disk's orbit.
The KNdS implementation uses metric derivatives for the general circular orbit.
The observer-at-infinity approximation is recovered when `u_obs^t → 1`.

### Benchmark: ombra di Kerr (Bardeen 1973)
Il destino di un fotone dipende solo da ξ = L/E ed η = Q/E², letti esattamente
dallo stato iniziale della camera. Entrando da r_obs viene catturato se e solo
se il potenziale radiale R(r) = (r² + a² − aξ)² − Δ(η + (ξ − a)²) resta positivo
fra r₊ e r_obs, cioè se le sue coordinate celesti (α = −ξ/sin i,
β = ±√(η + a²cos²i − ξ²cot²i)) cadono dentro la curva critica di Bardeen.
`kerrtrace.kerr_shadow` confronta l'esito di ogni pixel (orizzonte o fuga) con
questo criterio: a = 0,998, i = 17°, 60°, 90°, camera a 1000 M, BL e KS, 153 600
raggi, nessun disaccordo; uno spin sbagliato dello 0,8% nel predittore ne dà
42–104 per inclinazione. È il benchmark esterno standard della letteratura
(l'ombra "a D" dello spin quasi estremo).

### Verifica nel programma (`--verify`)
`renderer/verify.hpp` confronta i tracciatori con valori calcolati a parte, da
formule chiuse o integrali in una variabile (M = 1, tolleranza predefinita, carte
BL e KS dove esistono entrambe):

| prova | valore atteso | scarto trovato |
|---|---|---|
| ombra statica | b = √27; con Q dalla sfera dei fotoni r = (3+√(9−8Q²))/2; con Λ b² = 27/(1−9Λ) | < 1e-6 M |
| bordi dell'ombra, a = 0,9 | 3√r_ph ∓ a, r_ph = 2(1+cos(⅔ arccos ∓a)) | < 1e-6 M |
| forma dell'ombra, a = 0,998 | segno di R(r) per ogni pixel (sopra) | 0 pixel su 86 400 |
| ISCO | r² − 6r + 8a√r − 3a² = 0; con Q r³ − 6r² + 9Q²r − 4Q⁴ = 0 | 1e-15; 3e-5 con Q (scansione numerica) |
| deviazione della luce | φ = ∫du/√(1/b² − u² + 2u³), da 1000 M e ritorno | 5e-4 gradi a b = 5,3 M |
| punto colpito sul disco | stesso integrale, raggi con b < √27 | 1e-4 gradi |
| redshift del disco | u^t e Ω chiusi di Bardeen-Press-Teukolsky | 4e-6 |
| Carter, H = 0, p_φ (solo KS) | costanti lungo il raggio | 8e-7, 6e-5, 3e-7 |
| bocca del wormhole DNEG | b = ρ | 1e-8 ρ |
| Metal contro CPU | stesso esito, stesso raggio | 0,003% dei pixel; 4e-5 mediano |

Le ultime due righe e le costanti sono controlli di coerenza o casi semplici; le
altre dipendono da risultati esterni. `kerrtrace.verify` ripete tutto con la massa
(o la gola) tracciata sbagliata dello 0,1%: ogni prova esterna deve fallire.
Non coperti: raggi con Λ in KS (la carta non esiste), dischi e spin del wormhole,
luce del disco, CUDA.

### Pipeline in radianza (`--radiance`, E2)
Le palette calcolano la luce del disco (`disk_light_*`, intensità relativa per
canale, esposizione esclusa) e la convertono in colore con un'unica funzione,
`light_to_display` (Reinhard x/(1+x), poi gamma). Senza `--radiance` le medie di
antialiasing e la composizione col cielo lavorano sui colori già convertiti: un
pixel metà su un anello brillante e metà sul nero diventa grigio (183 invece di
249). Con `--radiance` ogni campione (`LightSample`) porta la luce del disco e il
cielo in luce lineare da schermo ((v/255)^γ: la foto del cielo non passa mai dal
tonemapping); filtro d'impronta, bordi dei fasci, `--ring-refine`,
`--camera-spp`, disco semitrasparente mediano e compongono queste, e il colore è
gamma(T(luce del disco) + cielo) una volta sola. Un pixel di un solo campione è
identico bit per bit. Su un primo piano degli anelli con 16 raggi per pixel
cambiano 1769 pixel, tutti più luminosi (fino a 68 livelli): l'anello n = 2
resta brillante. Su Metal lo shader scrive accanto al colore la luce di ogni
pixel (`PixelLight`, buffer 7, solo con `--radiance`), che l'host media per
`--ring-refine` e `--camera-spp`: 16 raggi per pixel a 1280×720 in 3,6 s invece
dei 157 s della CPU, scarto medio dalla CPU 0,011 livelli. Le viste diagnostiche
degli anelli usano il percorso a colori. Test: `kerrtrace.radiance`, e la sezione
radianza di `kerrtrace.metal_render`.

### Cielo HDR
Uno sfondo `.hdr` (Radiance; per esempio le Deep Star Maps 2020 della NASA, in
`assets/backgrounds`, non versionate) è luce, non una foto: `BackgroundImage`
lo tiene in float (`light`), lo campiona con `sample_light` per `--sky-exposure`
e lo fa passare per lo stesso tonemapping del disco, nel percorso a colori come
in radianza (dove conta con la luce del disco, non col cielo da schermo). Una
stella brillante mediata a metà col nero resta a 212 invece di scendere a 168.
Su Metal è una texture RGBA16Float (256 MB a 8k) e `sky_pixel` fa lo stesso;
scarto dalla CPU 0,03 livelli. Gli sfondi JPG/PNG restano come prima. Con la
mappa NASA, `--sky-exposure 1` dà un cielo scuro con stelle nitide. Test:
`kerrtrace.hdr_sky` e la sezione HDR di `kerrtrace.metal_render`.

### Bordi sfumati e colore da temperatura
`--disk-edge f` (0–0,5; default 0) sfuma l'opacità del disco sulla frazione f della
larghezza, a entrambi i bordi (`kt::disk_rim_fade`, la stessa funzione di
`--wh-disk-edge`). Senza, all'ISCO la coppia nulla spegne il disco ma non lo rende
trasparente, e resta un bordo nero netto sopra il cielo e gli anelli. È una scelta di
resa, non un profilo di densità ricavato. Dove l'opacità è sotto 1 il raggio prosegue
come per il disco semitrasparente, sempre con due strati; dove è sotto 0,001 il disco è
un buco, per non sprecare uno strato. Un terzo impatto è ignorato.

`--disk-temperature K` dà il colore dalla temperatura efficace, σT⁴ = F:
T = K (F/F_max)^¼ g, con K la temperatura dell'anello più luminoso. È la regola dei
dischi del wormhole con `--wh-disk-flux derived`, così i due si confrontano a pari
colore. Blackbody la usa come temperatura al posto di 6500 K (6M/r)^¾; le altre palette
la prendono come tinta sopra i propri colori, che restano artistici. Per gli stessi
colori del wormhole: `--disk-interstellar --disk-edge 0.25 --disk-temperature 7000
--disk-brightness 3`.

Entrambi si colorano sulla CPU (con `--gpu-geometry` Metal traccia i raggi) e valgono
su Kokkos. Con i fasci `--disk-edge` è rifiutato: un fascio non prosegue dietro il
disco. Test: `kerrtrace.multi_hit` (secondo impatto contro Binet anche con i bordi
sfumati), `kerrtrace.metal_geometry`, `kerrtrace.kokkos_charts`.

### Disco semitrasparente: due strati (C4c)
Il default è un disco opaco a un solo strato. Con `--disk-opacity` α < 1 il raggio
prosegue dopo il primo impatto; con `--disk-layers 2` (opzionale, per le immagini)
cerca il disco di nuovo: il colore è
α c₁ + (1 − α)(α c₂ + (1 − α) cielo), con c₂ il secondo impatto (di solito
l'anello n = 1, il retro del disco visto attraverso la parte anteriore) e
"cielo" ciò che sta dietro di esso, disco ignorato. Con `--disk-layers 1`, il
default, dietro il primo impatto c'è solo il cielo, come prima di dicembre 2026. La
continuazione riparte dallo stato esatto all'inizio del passo che ha attraversato
il disco, saltando quell'attraversamento: uno stato interpolato nel punto
d'impatto, dopo un giro vicino all'orbita fotonica, sposta il secondo impatto
dello 0,1%. Il redshift del secondo impatto usa la frequenza della camera.
Colore sulla CPU, raggio singolo (BL, KS; semi-analitico ed ellittico ricadono su
questi); i fasci di raggi compongono ancora un solo strato. Test:
`kerrtrace.multi_hit` (Binet in Schwarzschild, 254 secondi impatti su 5458).
Con `--gpu-geometry` la geometria la traccia Metal, che non riparte: integra
senza interruzioni attraverso il piano. Dietro un solo strato la CPU riparte invece
da uno stato interpolato linearmente, e le sue due ripartenze danno per lo stesso
raggio direzioni di fuga diverse fino a 1e-2 rad (BL) e 2e-2 (KS) vicino
all'anello; la GPU sta entro quella differenza (`kerrtrace.metal_geometry`).

### Verso del disco (C2)
σ = +1 se il disco orbita verso +φ, −1 verso −φ (`--disk-sense`,
`KNdSMetric::disk_sense`, `FrameParams::disk_sense`). Il default 0 è il disco
legacy corotante, σ = segno di a (+1 a a = 0), che si ribalta quando un'animazione
porta a attraverso lo zero. A σ fisso l'orbita è prograda per σa > 0 e
retrograda per σa < 0, e tutto segue lo stesso ramo:
- ISCO di Bardeen, Press & Teukolsky su |a| col segno − (prograda) o + (retrograda):
  2,32M e 8,72M a |a| = 0,9; il ramo numerico KNdS sceglie l'orbita con
  `orbit_sign()`;
- Ω_K qui sopra, e quindi il redshift;
- il profilo di flusso NT, che riceve lo spin dell'orbita σa
  (`disk_orbit_spin`), |a| per il disco legacy;
- la rotazione della texture Interstellar/NASA nelle animazioni (solo con σ
  esplicito: il disco legacy la fa sempre girare verso +φ).

Simmetria: l'immagine con (a, σ) è lo specchio destra-sinistra di quella con
(−a, −σ), su camera a φ = 0. La ricolorazione (`--color-only`) legge σ dalla
provenienza del `.kgeo` (`metric.disk_sense`). Test: `kerrtrace.disk_sense`, e la
variante retrograda di `kerrtrace.metal_render`.

### Buco bianco (`--white-hole`)
Fuori dall'orizzonte un buco bianco di Kerr è lo stesso spaziotempo del buco nero:
lente, anello di fotoni e disco non cambiano. Cambia l'ombra: un raggio che,
tracciato all'indietro, raggiunge l'orizzonte viene dall'orizzonte passato. La
sorgente scelta è la materia che esce dal buco bianco, l'inverso temporale della
goccia di Doran (E = 1, L = 0, in caduta da ferma dall'infinito):
u_μ = (−1, +√(2Mr(r²+a²))/Δ, 0, 0) in BL. Per un fotone (E, L, Q) che lascia
l'orizzonte passato, i due termini in 1/Δ si cancellano e resta la forma chiusa

−k·u = [ (r₊²+a²) K/(2P) + P/2 − a(aE sin²θ − L) ] / Σ,  P = 2Mr₊E − aL,  K = Q + (L − aE)²,

con θ dove il raggio incontra l'orizzonte. P ≥ 0 per ogni fotone che attraversa
l'orizzonte, quindi è finita. In Schwarzschild g = 2/(√f_oss (1 + b²/4M²)): visto
da lontano il centro è spostato verso il blu di 2, il bordo dell'ombra
(b = 3√3 M) verso il rosso a 0,26. Con lo spin il massimo si sposta sul lato dei
fotoni co-rotanti (a = 0,9, equatore: L ≈ +0,5). L'emissione è un corpo nero a
`--white-hole-temp` nel riferimento della materia, vista a gT, con intensità
∝ g⁴ (`--white-hole-glow` = luminosità a g = 2). I tracciatori CPU (BL, KS,
separabile) scrivono g nel campo `redshift` dei pixel dell'orizzonte; Metal,
fasci e la coda dietro un disco semitrasparente non lo calcolano (dietro il disco
l'orizzonte resta nero). Test: `kerrtrace.white_hole` (formula di Schwarzschild
pixel per pixel, limite della forma chiusa in Kerr, BL contro KS). Studi:
Strokov 2026 (arXiv:2608.05270, emissione termica dalla regione del buco bianco
di un buco nero eterno), Bi & Cao 2026 (arXiv:2607.20945, buchi bianchi di Kerr
da rimbalzo quantistico), Eardley 1974 (instabilità).

### Spacetime non-Kerr: wormhole DNEG
Metrica di James, von Tunzelmann, Franklin & Thorne (2015), "Visualizing
Interstellar's Wormhole" (arXiv:1502.03809): Morris–Thorne statico con Φ = 0,
generalizzazione del wormhole di Ellis. Formule, parametri (ρ, a, M_lens) e
Hamiltoniana in `wormhole_metric.hpp`. Dischi, massa e varianti rotanti: sotto. CPU, Metal (DNEG) e Kokkos.

### Solver alternativi per Kerr puro (Q = 0, Λ = 0)
- `--semi-analytic`: potenziali separati R(r), Θ(θ) in tempo di Mino, al secondo
  ordine (r'' = R'/2, θ'' = Θ'/2), con proiezione sugli integrali primi.
- `--elliptic-closed`: forma chiusa di Gralla & Lupsasca (2019), Appendice B,
  con integrali di Carlson e funzioni di Jacobi; ricade sul numerico per raggio.
Dettagli e difetti corretti in `ROADMAP.md` e nei commit di A1 e B2.

### Ring order (photon rings)
Every CPU tracer counts the crossings of the equatorial plane before a disk hit
(`EquatorCrossings`, `geodesic.hpp`): the n-th image comes from the (n+1)-th
crossing (Gralla, Lupsasca & Marrone 2020). n = 0 is the direct image; the
lower arc below the shadow at high inclination is n = 1, because those rays go
through the hole (r < r_in) before hitting the far disk from below. A crossing
counts once, also when a step ends exactly on the plane. Stored in
`GeoPixel::ring_order`; `--ring-order-view` colours the disk by order, `--ring-tint`
recolours the ring images over the normal shading (both diagnostic, CPU and
Metal; on Metal every path counts: BL, KS, semi-analytic, elliptic).
Each order is ~e^pi narrower than the previous one (Schwarzschild), so from
n = 2 on a ring is narrower than a pixel and one ray per pixel draws it dotted;
`--ring-refine K` traces the pixels on a ring-order boundary again with K x K
rays and averages their colours in linear light. On Metal the order map comes
from one extra ring-order-view frame, and the boundary pixels are traced again
by the `trace_pixel_list` kernel.
Checked against an independent Schwarzschild prediction from the Binet
equation (`kerrtrace.ring_order`).

## Convenzioni del codice
- C++17, geometric units `G=c=1`.
- All angles in radians internally.
- BL coordinate order: `(t=0, r=1, θ=2, φ=3)`.
- KS Cartesian order: `(T=0, X=1, Y=2, Z=3)`.
- Metric signature: `(−+++)`.
- `pt < 0` always (future-directed, `E = −p_t > 0`).
- Headers are self-contained; no `.cpp` files for metric/geodesic.
- GPU code mirrors CPU math exactly (same formulas, different types).
- Never use `std::clamp` for C++14 compatibility in GPU ports.

## Riferimenti (in `sources/`)
- James et al. (2015) — DNGR / Interstellar technique, ray bundles
- Gralla & Lupsasca (2019) — Analytical Kerr null geodesics
- Pihajoki et al. (2018) — Arcmancer: multi-chart library
- Luminet (2019) — History of BH imaging
- Chan et al. (2013) — GRay: GPU ray-tracing
- James, von Tunzelmann, Franklin & Thorne (2015) — wormhole DNEG (non in `sources/`: arXiv:1502.03809)

### Come si integra il wormhole DNEG

Con o senza potenziale e rotazione, `K = p_θ² + L²/sin²θ` si conserva: la parte
angolare di H è K/(2r²) e il trascinamento aggiunge solo un giro attorno all'asse.
Ogni raggio percorre quindi un cerchio massimo, di un angolo ψ con `dψ/dλ = √K/r²`,
girato attorno all'asse di `ω(E−ωL)/N²` per unità di λ. Si integrano `l`, `p_l`, ψ e il
giro (nel riferimento di A e in quello di B); θ e φ seguono in forma chiusa e l'asse
non è più un punto singolare (`renderer/dneg_ray.hpp`).

L'integratore è DOP853 (Hairer, Nørsett & Wanner, *Solving ODEs I*, II.5–II.6), con la
sua uscita densa per trovare i piani dei dischi e la sfera del cielo dentro il passo
(`renderer/dop853.hpp`). Non c'è un passo massimo: il cielo sta a 10⁴ρ. Tolleranza
predefinita 1e-9; `--rk4` e `--dopri5` non hanno effetto su DNEG. Teo, il cui K non si
conserva se N dipende da θ, resta su RK4 a passo doppio.

Misure del 25 dicembre 2026 (M = 0,4, spin 0,048, disco in A, 1280×720 a 4 raggi per
pixel): da 185 a 17,5 s. Il vecchio RK4 a 1e-10 e DOP853 a 1e-9 danno la stessa immagine
entro un livello di colore su 255; a 1e-7, il vecchio default, RK4 se ne scosta di più.
Sull'asse (θ = 0) RK4 falliva quasi ovunque, DOP853 no.

### Wormhole rotante: Teo

Con `--wormhole` il default resta DNEG. Aggiungere `--wh-metric teo`
per l'esempio di Teo (1998), eq. 26 e 28, oppure `--wh-metric teo-spherical`
per la variante con N=K=1. In entrambi i casi b=ρ, ω=2J/r³ e
`--wh-spin` indica J/ρ² (intervallo applicativo [-1,1]). A spin zero
le varianti coincidono fra loro, non con DNEG. La camera Teo integra
verso il passato con energia locale unitaria in un riferimento non rotante.

Il passo RK4 adattivo può superare 50 solo per Teo in uscita, oltre 40ρ.
La stima di errore per raddoppio di passo resta attiva. Il tratto finale
viene limitato in base alla distanza residua dalla sfera celeste.

**Limitazioni numeriche** (misurate il 22 dicembre 2026 con `tools/audit_teo.py`,
riferimento SciPy DOP853 a rtol 1e-11, varianti `teo` e `teo-spherical`, J/ρ²
fino a 0,9, camere a 15, 1,5 e −0,7 ρ e 57°–100°):

- **Esito** (universo A o B): uguale al riferimento in tutti i raggi controllati,
  anche alla tolleranza di anteprima. Il bordo della cattura si sposta al più di
  0,0012 px.
- **Direzione del cielo**, scarto massimo dal riferimento sui raggi critici
  vicino alla gola: 1,5e-5 px a `--tol 1e-11`, 0,05 px a 1e-7 (default della
  CLI), **1,8 px a 2e-5** (default dell'interfaccia e delle anteprime). Per
  un'immagine finale di Teo dall'interfaccia conviene abbassare la tolleranza a
  1e-7.
- **Campo debole**: deflessione media e separazione progrado/retrogrado seguono
  Ono et al. (2018, eq. 21–22) entro il 3–4% a b = 20 ρ e l'1% da b = 50 ρ;
  lo scarto residuo è l'ordine successivo dello sviluppo.
- **Modello**: b = ρ e ω = 2J/r³ sono fissati (l'esempio di Teo, non una
  famiglia); lo spin è limitato a [−1, 1] per scelta applicativa. Non è derivato
  da una sorgente di materia né studiato per stabilità.
- **Backend**: CPU e Kokkos. Metal ha solo il wormhole DNEG, CUDA standard nessuno
  dei due: ripiegano sulla CPU.

Confronto CPU/Kokkos con Pillow, sfondi 3 e 5 e camera a 15:

```sh
OMP_NUM_THREADS=4 python3 tools/benchmark_kokkos.py ./build-kokkos-openmp/app/kerr_tracer --teo --backend OpenMP --size 1280 720 --runs 3
```

### Dischi del wormhole (CPU; raggi anche su Metal con DNEG)

In Scene > Wormhole, "Dischi di accrescimento" offre Nessuno, Solo A
(ℓ positivo), Solo B (ℓ negativo), Entrambi. Le etichette A/B non seguono
l'osservatore. Il default senza dischi mantiene il tracciamento precedente.
Esempio per DNEG o, aggiungendo --wh-metric teo-spherical --wh-spin 0.1, Teo:

```sh
build_rcpu/kerr_tracer --wormhole --720p --theta 80 --r-obs 15 --fov 30 \
  --bg assets/backgrounds/sfondo3.jpg --bg-b assets/backgrounds/sfondo5.jpg \
  --wh-disk-a interstellar 1.5 6 2 0.7 5000 0.35 32 128 0.5 1 \
  --wh-disk-b blackbody 1.5 6 2 1 14000 -0.35 32 128 0.5 1
```

Ordine: palette (blackbody, stratified, interstellar), r_in, r_out,
luminosità, opacità, temperatura in K, velocità locale firmata in unità di c,
corone, settori, sigma e turbolenza. Vale ρ < r_in < r_out in raggio
areale, non in distanza propria. Per le palette artistiche la temperatura
modula la tinta. Corone, settori e sigma valgono per Stratificata;
turbolenza per Interstellar. Il modello prescrive v=v_in sqrt(r_in/r)
nel riferimento localmente non rotante. Sul piano equatoriale N=K=1,
Ω=ω+v/r e g=sqrt(1-v²)/(-E+ΩL) per un raggio diretto nel passato
normalizzato alla camera. Per DNEG si usa -E=1 e ω=0.
Non è una soluzione idrodinamica né una derivazione dell'ISCO.
La fase delle texture usa il tempo del frame, non ritardi di propagazione.

**Bordi.** `--wh-disk-edge f` (0–0,5; default 0) sfuma l'opacità di ogni disco sulla
frazione f della larghezza, a entrambi i bordi. Senza, un bordo che non emette più
(coppia nulla) resta opaco e copre le immagini di ordine superiore con falde scure
dal margine netto. È una scelta di resa, non un profilo di densità ricavato.

**Verso.** Spin e velocità positivi girano in senso antiorario visti da sopra
(θ = 0), come a > 0 per il buco nero: la materia ci viene incontro a sinistra, il lato
luminoso. Sullo schermo la φ del codice cresce verso sinistra, perciò
`make_wormhole_tracer` e `wormhole_screen_material` cambiano segno a entrambi prima
di tracciare. Fino alla PR #60 mancava: le immagini di Teo e dei dischi giravano al
contrario del valore dichiarato.

**Inclinazione.** `--wh-tilt-a <incl> <azimut>` e `--wh-tilt-b` (gradi) mettono
ogni disco in un piano proprio per il centro, con normale
n = (sin i cos ψ, sin i sin ψ, cos i). L'elemento a posizione x si muove lungo
t = n × x con la stessa v(r) rispetto allo ZAMO locale, quindi
1/g = γ[(−E + ωL)/N + v(t_θ p_θ + t_φ L/sin θ)/(rN)]. Senza spin la metrica è
sferica e il disco inclinato è esattamente quello equatoriale ruotato. Con spin è
un'istantanea: il trascinamento lo farebbe precedere e non è modellato, quindi
non è adatto ad animazioni lunghe.

**Massa (solo DNEG).** `--wh-mass m` aggiunge il potenziale Φ = −m/r(ℓ), uguale
nei due universi: g_tt = −N², N = e^(−m/r); il resto della metrica non cambia. Con
m = 0 (default) è il wormhole dell'articolo, che non attira e non ha orbite
circolari stabili. È una scelta di Φ, non una soluzione con materia assegnata. Vale
in forma chiusa per ogni r(ℓ):

- luce: dp_ℓ/dλ = r′K/r³ − E² m r′/(r²N²); anello di fotoni a r = m (se m > ρ) con
  parametro d'impatto r/N = e·m;
- orbite circolari: velocità per l'osservatore statico locale v = √(m/r),
  Ω = N v/r, L² = m r²/(r − m), stabili per r > 2m (ISCO, dove v = 1/√2);
- la camera è statica: g = 1/[γ(p·u)] contiene N(disco)/N(camera).

`--wh-disk-orbits circular` mette i dischi su queste orbite: il bordo interno è
2m, o quello chiesto se è più grande, e di `velocità` conta solo il segno.
L'emissività è quella della palette, salvo `--wh-disk-flux derived` (sotto). I cieli
non prendono lo spostamento 1/N(camera). Verifiche in `tests/wormhole_disks.cpp`: forza
contro la derivata numerica di H, orbite contro il potenziale efficace, bordo
dell'ombra contro e·m, deflessione contro la quadratura.

```sh
build_rcpu/kerr_tracer --wormhole --wh-lensing 0.5 --wh-mass 1.5 --wh-disk-orbits circular \
  --theta 80 --r-obs 20 --fov 40 --wh-disk-a interstellar 1 12 1.4 0.75 5000 0.35 32 128 0.5 1
```

**Luminosità ricavata.** `--wh-disk-flux derived` (con le orbite circolari) usa il
flusso di un disco sottile stazionario, coppia nulla al bordo interno (Page & Thorne
1974) per ds² = −N²dt² + dℓ² + r²dφ²:

F = Ṁ/(4πNr) · (−dΩ/dℓ)/(E − ΩL)² · ∫ (E − ΩL) dL, con E − ΩL = N√(1 − m/r).

Il fattore r′ = dr/dℓ in dΩ/dℓ conta: vicino alla gola gli anelli sono più larghi di
dr. L'intensità è g⁴F normalizzata al massimo, il colore T = T_max (F/F_max)^¼ g,
dove T_max è la temperatura del disco nei parametri. Blackbody non ha altro;
Interstellar e Stratificata tengono la loro trama e i loro colori, che restano
artistici. Verifica: l'energia irradiata è 1 − E(r_in), dall'ISCO
1 − √2 e^(−1/2) = 14,2% della massa a riposo (Schwarzschild: 5,7%). Non c'è la
radiazione che ricade sul disco o arriva dall'altro universo.

**Rotazione (DNEG).** `--wh-spin j` (|j| ≤ 1, J = jρ²) sostituisce dφ con dφ − ω(ℓ)dt.
L'equazione (tφ) senza correnti di materia, (r⁴ω′/N)′ = 0, dà per ogni r(ℓ)

ω′ = −6JN/r⁴, con ω = 0 lontano in A e ω = ω_B lontano in B.

ω(ℓ) è tabulata. Come per Φ, è una scelta esplicita: r(ℓ) e N restano quelli del
wormhole fermo, senza le correzioni di ordine J². CPU e Metal.

**Validità: solo rotazione lenta.** Le correzioni trascurate sono dell'ordine di
(ωr/N)², il quadrato della velocità di trascinamento. Con massa 1,2, ρ = 1 e lensing
0,5 quella velocità alla gola è 0,33 c per spin 0,05, 0,66 c per 0,1 e 3,3 c per
0,5. Sopra 0,5 c il programma avvisa: l'immagine non è affidabile. Lo spin è J/ρ²,
non l'a/M di Kerr.

- **Lato B:** visto da B il wormhole gira nel verso opposto. Cielo e disco di B
  sono descritti nel riferimento fermo lontano in B, φ_B = φ − ω_B t, che coincide con
  φ all'istante della camera (t = 0; nei video con `--time-scale` t scorre). Mentre la luce arriva dalla gola il cielo B
  ruota: anche uno spin piccolo lo sposta, in proporzione alla distanza.
- **Camera:** osservatore a momento angolare nullo, come per Teo.
- **Orbite circolari:** v² + 6J v/(r²r′) − m/r = 0 (r′ con segno, v rispetto
  all'osservatore locale a momento angolare nullo), Ω = ω + N v/r. L'ultima orbita
  stabile si trova numericamente. Contro la rotazione è oltre 2m; a favore è più
  interna e, sopra una soglia di J, le orbite sono stabili fino alla gola: il
  disco parte allora dal raggio chiesto.
- **Due dischi con lo stesso segno di velocità:** uno gira a favore e uno contro.
- **Flusso:** la stessa formula di sopra, con E, L e Ω di queste orbite.

Verifiche: ω contro la soluzione esatta 2J/(ρ+|ℓ|)³; forza contro la derivata di H;
orbite e stabilità contro il potenziale efficace; bordi dell'ombra contro
max(N/r ∓ ω); trascinamento del raggio con L = 0 contro la quadratura; simmetria
A ↔ B con J → −J; energia irradiata.

```sh
build_rcpu/kerr_tracer --wormhole --wh-lensing 0.5 --wh-mass 0.6 --wh-spin 0.05 --wh-disk-edge 0.25 \
  --wh-disk-orbits circular --wh-disk-flux derived --theta 80 --r-obs 40 --fov 34 \
  --wh-disk-a interstellar 3 8 5 0.75 7000 0.35 32 128 0.5 1
```

**Bocca B.** `--wh-mouth-b <imbardata> <beccheggio> <rollio>` (gradi,
R = Rz Ry Rx) orienta la bocca rispetto alle stelle dell'universo B: una fuga in
direzione d guarda il cielo in R d. Come sono incollati i due spazi lontani è una
scelta libera, quindi vale per ogni metrica e ruota solo il cielo B; il disco B
resta riferito all'asse del wormhole. La direzione ruotata finisce nel `.kgeo`,
con gli angoli nella provenienza.

**Camera che attraversa la gola.** Per ℓ < 0 la camera predefinita
(`--wh-camera static`) è un osservatore dell'universo B: `--wh-look 0` guarda verso
la gola, cioè lungo +ê_ℓ, e la sua terna ha l'orientamento opposto. Va bene per un
fotogramma, ma in un'animazione che passa per ℓ = 0 l'immagine si girerebbe di colpo
e si specchierebbe. Con `--wh-camera carried` la terna è la stessa dalle due parti:
`--wh-look 0` è sempre −ê_ℓ (dal nostro universo verso l'altro), 180 è guardare
indietro. Oltre la gola la sua immagine è quella statica con look 180 − look,
specchiata. `kerrtrace.camera_path` controlla continuità e corrispondenza.
Senza le opzioni qui sotto la camera è ferma in ogni fotogramma.

**Velocità della camera** (CPU e Metal; il wormhole di Teo solo CPU). `--camera-velocity <r> <theta> <phi>` dà a
un fotogramma la velocità β rispetto all'osservatore locale fermo (a momento angolare
nullo se c'è rotazione), in unità di c. Con n′ la direzione guardata dalla camera:

- aberrazione: n = D [n′ + (γ²/(γ+1) (β·n′) − γ) β];
- Doppler: D = ν_camera/ν_ferma = 1/[γ(1 − β·n′)].

Il redshift del disco diventa D·g. Un cielo fotografico non ha spettro: la sua luce
è trattata come quella di un corpo nero a 6500 K, che D porta a D × 6500 K; ogni
canale è moltiplicato per il rapporto delle due leggi di Planck a 610, 550 e 465 nm.
È un'approssimazione, e lo stesso vale per i cieli HDR.

Con `--camera-path`, `--camera-top-speed <β>` prende la velocità dal percorso: il
punto più veloce va a β, gli altri in proporzione. È una scelta di scala, perché i
secondi del film non sono legati alla massa. Predefinito: spento.

**Tempo della scena** (`--time-scale T`, `film_clock.hpp`): un secondo di film dura T
unità di M del tempo coordinato t. Vale per tutto:

- **Dischi del wormhole:** la trama gira a Ω per t, invece che di 1 M al secondo.
- **Cielo e disco B, con spin DNEG:** φ_B = φ − ω_B t al tempo della camera, a cui si
  somma il giro durante il viaggio della luce. Il cielo B ruota anche a camera ferma.
- **Camera:** β = (lunghezze locali)/(tempo proprio dell'osservatore locale) lungo il
  percorso, quindi aberrazione e Doppler. Al wormhole dτ = N dt; al buco nero
  dτ = √(−g_tt)·(1 − (g_tφ/g_tt) dφ/dt) dt, con il segno del mondo dell'immagine. Oltre
  0,99 c il programma si ferma e dice la scala minima.
- **φ della camera con spin (wormhole):** è contato rispetto allo spazio trascinato,
  φ(t) = φ_percorso + ∫ω dt, lo stesso osservatore a cui si riferisce β. A φ fisso per A la
  camera, lontana in B, supererebbe la luce fra le stelle di B; così lì è ferma.

**Trama dei dischi** (`--wh-disk-flow`): la rotazione differenziale stira le macchie in fili
sempre più sottili, mentre in un disco vero la turbolenza ne crea di nuove. `wind` lascia
avvolgere la trama (predefinito senza `--time-scale`). `rigid` la gira tutta alla Ω del
raggio √(r_in r_out): niente fili, ma il gas non scorre alla sua velocità. `renew`
(predefinito con `--time-scale`) media tre copie sfasate di un terzo di vita: ognuna si
stira con la Ω vera per un giro del bordo interno, è intera a metà vita e viene sostituita
quando il suo peso (1 + cos)/3 è zero. La somma dei pesi è 1 e quella dei quadrati 1/2,
quindi luce e contrasto non pulsano; la turbolenza è moltiplicata per √2 per compensare.
È un modello della resa, non della turbolenza. `--wh-disk-time T` dice da quanto il gas gira
all'inizio (anche per le immagini singole): con `wind` è quante righe si vedono. Le righe
del disco delle visualizzazioni NASA hanno la stessa origine, la rotazione differenziale.

**Trama del disco del buco nero** (`--disk-flow`, `--disk-time`): gli stessi tre modi per le
palette con una trama (Interstellar, NASA, Radio). La trama al tempo t è quella iniziale
girata di Ω(r) t, con Ω = 1/(r^{3/2} + σa) delle orbite di Kerr; carica e Λ vi sono
trascurate. Nell'immagine un disco con σ = +1 si muove verso −φ, perché i raggi partono
dalla camera in avanti nel tempo: è il verso per cui il lato che si avvicina è quello
spostato verso il blu (`kerrtrace.radio_disk`). La vecchia `--disk-interstellar-time` usa
invece una Ω0 (r/r_in)^{-3/2} scelta a mano e il verso opposto: resta solo per riprodurre
le immagini di prima.

**Luce radio** (`--disk-radio`): gas caldo otticamente sottile su un piano, con emissività
r^{−p} ν^{−α}. Lungo un raggio I_ν/ν³ è invariante, quindi ogni attraversamento porta
g^{3+α} (r/r_in)^{−p} (p = 6 e α = 1 predefiniti, scelti sul confronto con M87*); i primi due
attraversamenti si sommano e il cielo dietro non è attenuato. Mancano lo spessore del
disco, l'assorbimento, il cammino più lungo dei raggi radenti e gli attraversamenti dal
terzo in poi. La trama è lognormale con media circa 1. `--beam B` sfoca la luce, prima
della curva di tono, con una gaussiana larga B a metà altezza, B/r_obs radianti: per
M87* (1 M ≈ 3,75 µas) i 20 µas dell'EHT sono 5,3 M.

Restano fuori il ritardo della luce nella trama dei dischi (ogni punto è visto
all'istante della camera) e la precessione dei dischi inclinati. Senza l'opzione nulla
cambia: dischi a 1 M al secondo, cielo B fermo, camera senza velocità propria.

**Sfocatura di movimento** (`--motion-blur N`, `--shutter F`): ogni fotogramma è la media
di N istanti distribuiti su F fotogrammi (0,5 di default) attorno al suo tempo; camera,
velocità, spin e dischi del wormhole sono ricalcolati a ogni istante. La media è in luce
lineare come per `--camera-spp`: dopo il tone mapping, o prima con `--radiance`, che è la
scelta fisica. Ogni istante passa per un punto diverso del pixel, quindi gli N raggi
lisciano anche i bordi. Se la scena si sposta di molti più pixel di N durante la posa si
vedono copie separate invece di una scia: serve N più grande.

`--motion-blur auto` sceglie N per ogni fotogramma: un istante per pixel di spostamento,
fra 8 e 256. Lo spostamento (`camera_sweep.hpp`) è il più lungo fra quelli di una griglia
5 × 5 di pixel, sommato su quattro tratti della posa e misurato per due profondità: il
cielo, che si muove solo se la camera gira (orbita, sguardo, campo visivo, aberrazione), e
ciò che dista quanto il raggio areale della camera, che risente anche del suo spostamento.
La deflessione della luce non è seguita: una rotazione muove rigidamente anche l'immagine
deviata, per il resto è una stima. Dei dischi del wormhole conta la velocità al bordo
interno, del cielo oltre la gola il giro dovuto allo spin. Con la scena ferma N è 8. Il minimo serve ai bordi. Nell'attraversamento della gola, a
960 × 540, sotto un istante per pixel le stelle tornano file di punti.

Per il buco nero l'osservatore di riferimento è quello statico, come per il resto
della camera: nell'ergosfera non esiste e l'opzione è rifiutata. I raggi partono dalla
camera in avanti nel tempo, cioè in un mondo a tempo invertito dove camera e disco si
muovono al contrario; β è la velocità nell'immagine, con φ che cresce verso sinistra.
D moltiplica i redshift del `GeoPixel` ed è salvato nei 16 bit di `_pad2`, da cui la
fase 2 ricava il cielo: anche `.kgeo` e `--color-only` funzionano. Il wormhole con
camera in moto non esporta la geometria. Su Metal lo shader fa gli stessi conti
(`move_camera`, `sky_doppler_gain`): `kerrtrace.metal_velocity` li confronta con la CPU.

Verifiche in `kerrtrace.camera_velocity` (buco nero): D contro la quadrivelocità della
camera, camera che viaggia con il disco, accordo fra i cinque tracciatori. In
`kerrtrace.camera_path` (wormhole): formule di aberrazione e Doppler, angoli solidi
in D², raggi nulli, e una camera che viaggia con il disco ne vede la luce accanto a
sé senza spostamento.

`--camera-path <file>` legge il percorso di un'animazione: la prima riga dà i nomi
delle colonne (`t` in secondi, poi a scelta `r theta phi look fov`), le altre i
fotogrammi chiave, uniti da una cubica monotòna: nessuno scatto di velocità
e nessun valore oltre quelli chiesti. Gli angoli non sono ridotti: da 0 a 360 è un giro
intero. Senza `--frames` la durata è quella del percorso. Per il wormhole la camera è
sempre `carried`; per il buco nero la colonna `look` non c'è. Esempio in
`assets/paths/wormhole_crossing.path`.

Ogni attraversamento del piano di un disco viene composto in ordine
di profondità. Il rendering è CPU senza esportazione .kgeo/NPY né
ricolorazione: il buffer geometrico storico non registra questa sequenza.
