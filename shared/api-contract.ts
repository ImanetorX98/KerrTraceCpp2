export interface ApiInfo {
  resolutions: string[];
  resolutionSizes?: Record<string, { w: number; h: number }>;
  maxVideoWidth?: number;
  backgrounds: string[];
  backends: string[];
  version?: string;
}

/** One line of `kerr_tracer --verify-json`. */
export interface VerifyCheck {
  id: string;
  scene: string;
  quantity: string;
  unit: string;
  reference: string;
  status: 'pass' | 'fail' | 'skipped';
  measured: number | null;
  expected: number | null;
  error: number | null;
  tolerance: number;
  note: string;
}

export interface VerifyReport {
  program: string;
  version: string;
  source_rev: string;
  passed: boolean;
  seconds: number;
  checks: VerifyCheck[];
  /** Added by the server. */
  machine?: { backend: string; cpu: string; system: string; date: string };
}

export interface ApiStatus {
  running: boolean;
  startedAtSec?: number | null;
  lastFile?: string | null;
  activeJobId?: number | null;
  queuedCount?: number;
  recentCount?: number;
}

export interface WormholeDisk {
  palette: 'interstellar' | 'blackbody' | 'stratified';
  inner: number; outer: number; brightness: number; opacity: number;
  temperature: number; speed: number; rings: number; sectors: number;
  sigma: number; turbulence: number;
  tilt: number; tilt_azimuth: number;   // deg
}

export interface RenderParams {
  resolution: string;
  // Black hole
  a: number;
  q: number;
  lambda: number;
  disk_out: number;
  // Camera
  theta: number;
  phi: number;
  r_obs: number;
  fov: number;
  // Options
  backend: string;
  integration_chart: 'ks' | 'bl' | 'gks';
  solver_mode: 'standard' | 'semi_analytic' | 'elliptic_closed';
  semi_analytic: boolean;
  bundles: boolean;
  anti_fireflies: boolean;
  gpu_fp64: boolean;
  dopri5: boolean;
  max_steps: number;
  step_init: number;
  integrator_tol: number;
  camera_spp: number;
  background: string;
  bg_mirror: boolean;          // --bg-mirror: background mirrored in longitude (no seam)
  disk_sense: number;
  sky_exposure: number;        // --sky-exposure: brightness of an HDR (.hdr) sky          // --disk-sense: 0 corotating with the hole, +1 / -1 fixed orbit sense
  save_geo: boolean;           // --geo-file: keep the .kgeo for recolouring (forces the CPU)
  gpu_geometry: boolean;
  disk_visible: boolean;       // false: no accretion disk (--disk-out 0)
  white_hole: boolean;         // --white-hole: the shadow is light from the past horizon (CPU)
  white_hole_temp: number;     // --white-hole-temp: K, in the frame of the matter flowing out
  white_hole_glow: number;     // --white-hole-glow: brightness at the centre       // --gpu-geometry: Metal traces what only the CPU could colour (A4)
  // Photon rings (diagnostics and refinement)
  ring_order_view: boolean;    // --ring-order-view
  ring_tint: boolean;          // --ring-tint
  ring_refine: number;         // --ring-refine K (1 = off)
  disk_temp_exponent: number;  // --disk-temp-exponent (blackbody, 0.75 physical, 0.5 legacy)
  interstellar_ramp_exponent: number; // --disk-interstellar-ramp-exponent (0 = linear legacy)
  // Disk palette
  disk_palette: 'blackbody' | 'stratified' | 'interstellar' | 'radio';
  disk_radial_profile: 'page_thorne' | 'physical_nt';
  disk_brightness: number;
  disk_opacity: number;
  disk_edge: number;           // --disk-edge, fraction of the width, 0 = sharp rims
  disk_temperature: number;    // --disk-temperature, K of the brightest ring, 0 = the palette's colours
  disk_flow: '' | 'renew' | 'rigid' | 'wind';   // --disk-flow; '' = the texture stands still
  disk_time: number;           // --disk-time, units of M
  radio_index: number;         // --radio-index
  radio_spectrum: number;      // --radio-spectrum
  beam: number;                // --beam, units of M at the hole, radio palette only
  camera_roll: number;         // --camera-roll, degrees anticlockwise, black hole only
  doppler_enabled: boolean;
  disk_inner_emission_floor: number;
  disk_inner_emission_floor_width: number;
  radial_term_zero_torque: boolean;
  radial_term_r3_decay: boolean;
  radial_term_relativistic: boolean;
  radial_term_b_denom: boolean;
  disk_rings: number;
  disk_sectors: number;
  disk_sigma: number;
  disk_hue_offset: number;
  interstellar_omega0: number;
  interstellar_p: number;
  interstellar_physical_profile: boolean;
  interstellar_inner_glow: boolean;
  interstellar_inner_falloff_scale: number;
  interstellar_band_strength: number;
  interstellar_band_frequency: number;
  interstellar_band_warp: number;
  interstellar_turbulence_strength: number;
  interstellar_hdr_intensity: number;
  interstellar_softness_in_scale: number;
  interstellar_softness_out_scale: number;
  interstellar_edge_transparency: number;
  interstellar_time: number;
  interstellar_outer_r: number;
  interstellar_outer_g: number;
  interstellar_outer_b: number;
  // Scene mode
  scene_mode: 'black_hole' | 'wormhole';
  // Wormhole (DNEG metric)
  wormhole: boolean;
  wh_metric: 'dneg' | 'teo';
  wh_spin: number;
  wh_profile: 'spherical' | 'original';
  wh_disks: 'none' | 'a' | 'b' | 'both';
  wh_a: WormholeDisk;
  wh_b: WormholeDisk;
  wh_rho: number;
  wh_M_lens: number;
  wh_a_tunnel: number;
  wh_dneg_spin: number;     // DNEG J/rho^2, 0 = at rest; wh_spin is Teo's
  wh_mass: number;          // DNEG potential -m/r, 0 = none
  wh_circular: boolean;     // disks on circular geodesics instead of a chosen speed
  wh_derived_flux: boolean; // their brightness from those orbits, not the palette
  wh_disk_flow: '' | 'renew' | 'rigid' | 'wind';   // --wh-disk-flow; '' = the renderer's choice
  wh_disk_time: number;     // --wh-disk-time, units of M
  wh_disk_edge: number;     // --wh-disk-edge, both disks
  wh_mouth_yaw: number;     // deg: mouth B against the stars of universe B
  wh_mouth_pitch: number;
  wh_mouth_roll: number;
  bg_b: string;
  // Animation
  anim: boolean;
  anim_frames: number;
  anim_fps: number;
  anim_crf: number;
  anim_orbits: number;
  anim_ease: boolean;
  anim_time_scale: number;   // units of M per second of film; 0 = off
  anim_theta_start: number;
  anim_theta_end: number;
  anim_phi_start: number;
  anim_phi_end: number;
  anim_r_start: number;
  anim_r_end: number;
  anim_a_start: number;
  anim_a_end: number;
  anim_disk_start: number;
  anim_disk_end: number;
}

export interface QueueJobState {
  id: number;
  kind: 'render' | 'colorize';
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  resolution: string;
  backend: string;
  chart: 'ks' | 'bl' | 'gks' | 'unknown';
  createdAt: string;
  startedAt?: string | null;
  finishedAt?: string | null;
  progressPct?: number;
  elapsedSec?: number;
  etaSec?: number;
  etaSmoothedSec?: number;
  throughputPixPerSec?: number;
  throughputRaysPerSec?: number;
  pixelCount?: number;
  rayCount?: number;
  cameraSpp?: number;
  donePixels?: number;
  doneRays?: number;
  code?: number | null;
  outputFile?: string | null;
  previewFile?: string | null;
  queueIndex?: number | null;
  fallbackUsed?: boolean;
  warnings?: string[];
  logsTail?: string[];
}

export interface QueueStateResponse {
  active: QueueJobState | null;
  queued: QueueJobState[];
  recent: QueueJobState[];
}

export interface WsMessage {
  type: 'status' | 'start' | 'progress' | 'done' | 'stdout' | 'queue_state' | 'job_preview' | 'nav_frame' | 'nav_error'
      | 'nav_bake_progress' | 'nav_bake_done' | 'nav_bake_cancelled' | 'nav_bake_error';
  running?: boolean;
  pct?: number;
  elapsed?: number;
  eta?: number;
  etaSmoothed?: number;
  throughputPixPerSec?: number;
  throughputRaysPerSec?: number;
  pixelCount?: number;
  rayCount?: number;
  donePixels?: number;
  doneRays?: number;
  code?: number | null;
  file?: string | null;
  line?: string;
  args?: string[];
  resolution?: string;
  jobId?: number;
  active?: QueueJobState | null;
  queued?: QueueJobState[];
  recent?: QueueJobState[];
  // Navigate
  dataUrl?: string;
  error?: string;
  // Nav bake
  bakeId?: string;
  done?: number;
  total?: number;
}

export interface RenderFile {
  name: string;
  size: number;
  mtime: string;
  meta?: RenderFileMeta;
}

export interface RenderFileMeta {
  resolution: string;
  backend: 'cpu' | 'metal' | 'cuda' | 'unknown';
  chart: 'ks' | 'bl' | 'gks' | 'unknown';
  rayMode?: 'single_ray' | 'ray_bundle';
  solver?: 'standard' | 'semi_analytic' | 'elliptic_closed';
}

export interface RenderMeta extends RenderFile {
  resolution: string;
  backend: 'cpu' | 'metal' | 'cuda' | 'unknown';
  chart: 'ks' | 'bl' | 'gks' | 'unknown';
}

export interface GeoFile {
  name: string;
  size: number;
  mtime: string;
}

export interface ColorizeParams {
  geoFile: string;
  exposure: number;
  gamma: number;
  tempScale: number;
}

export interface NavBakeMeta {
  id: string;
  thetaStep: number;
  phiStep: number;
  total: number;
  createdAt: string;
}

export interface RenderHistoryQuery {
  limit?: number;
  page?: number;
  page_size?: number;
  include_total?: 0 | 1;
  q?: string;
  resolution?: string;
  backend?: string;
  chart?: string;
  type?: string;
  from?: string;
  to?: string;
}

export interface RenderHistoryPage {
  items: RenderFile[];
  total: number;
  page: number;
  pageSize: number;
  totalPages: number;
  hasNext: boolean;
  hasPrev: boolean;
}

export interface EnqueueResponse {
  status: 'started' | 'queued';
  jobId: number;
  queuePosition: number;
  args: string[];
}
