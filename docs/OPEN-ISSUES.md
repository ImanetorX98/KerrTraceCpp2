# Problemi aperti

Solo ciò che è aperto oggi, con un rimando alla voce del backlog in
[ROADMAP.md](ROADMAP.md). Quando una voce si chiude, toglierla da qui e scriverne
le misure nel commit o nella PR. Il diario storico con le diagnosi è in
[STORICO-PROBLEMI-2026-09.md](STORICO-PROBLEMI-2026-09.md).

Ultimo allineamento: 4 dicembre 2026.

## Solver ellittico (`--elliptic-closed`)

Corretto in B2; restano, da togliere solo dopo validazione:
- la guardia `r_now < rh_cut`;
- il ritracciamento numerico di ogni colpo diretto per la precedenza
  dell'orizzonte: nei test non corregge più nessun colpo, quindi è puro costo;
- non calcola gli attraversamenti successivi (`tau_period` inutilizzato) né φ
  nel punto d'impatto: le palette diverse da blackbody ricadono sul numerico.

- **Disco semitrasparente con i fasci di raggi** (C4c): `--bundles` compone ancora
  un solo strato sul cielo; il secondo impatto c'è solo in raggio singolo.

## Backend

- **CUDA** non è mai stato compilato ed eseguito su una GPU NVIDIA: i test
  coprono solo il codice host.
