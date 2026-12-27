import { Component, OnInit, OnDestroy, HostListener, signal, computed } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClientModule } from '@angular/common/http';
import { Subscription } from 'rxjs';

import { MatProgressBarModule } from '@angular/material/progress-bar';
import { NumericInputComponent } from './numeric-input.component';
import { MatSelectModule } from '@angular/material/select';
import { MatIconModule } from '@angular/material/icon';
import { MatTooltipModule } from '@angular/material/tooltip';

import {
  RenderService,
  RenderParams,
  RenderFile,
  GeoFile,
  ColorizeParams,
  ApiInfo,
  RenderHistoryQuery,
  QueueJobState,
  QueueStateResponse,
  NavBakeMeta,
  VerifyCheck,
  VerifyReport,
} from './render.service';

interface RenderMetaLite {
  resolution: string;
  backend: 'cpu' | 'metal' | 'cuda' | 'unknown';
  chart: 'ks' | 'bl' | 'gks' | 'unknown';
}

interface SavedPreset {
  name: string;
  createdAt: string;
  params: RenderParams;
}

// Title and explanation of each group of `--verify` checks.
const VERIFY_TEXT: Record<string, [string, string]> = {
  shadow_static: ['Ombra senza rotazione', 'Raggio apparente dell’ombra, senza e con carica o costante cosmologica.'],
  shadow_kerr: ['Ombra con rotazione', 'I due bordi dell’ombra sul piano equatoriale: la rotazione la sposta di lato.'],
  shadow_pixels: ['Forma dell’ombra', 'Pixel dalla parte sbagliata della curva critica, a tre inclinazioni.'],
  isco: ['Bordo interno del disco', 'Ultima orbita circolare stabile.'],
  bending: ['Deviazione della luce', 'Angolo percorso attorno al buco nero da raggi che passano a distanze diverse.'],
  disk_position: ['Immagine del disco', 'Punto del disco raggiunto da ogni raggio: scarto massimo.'],
  disk_redshift: ['Effetto Doppler e gravità', 'Spostamento in frequenza della luce del disco: scarto massimo.'],
  carter: ['Costante di Carter', 'Deve restare uguale lungo ogni raggio: variazione massima.'],
  null: ['Raggi di tipo luce', 'Ogni raggio deve restare di tipo luce: scarto massimo da zero.'],
  angular_momentum: ['Momento angolare', 'Deve restare uguale lungo ogni raggio: variazione massima.'],
  wormhole: ['Bocca del wormhole', 'Raggio entro cui la luce attraversa la gola.'],
  gpu: ['CPU contro GPU: pixel', 'Pixel in cui i due calcoli incontrano oggetti diversi.'],
  gpu_radius: ['CPU contro GPU: raggio', 'Scarto tipico del punto colpito sul disco.'],
};

// The renderer writes its report in English.
const VERIFY_WORDS: [string, string][] = [
  ['prograde side', 'lato concorde'], ['retrograde side', 'lato opposto'],
  ['prograde', 'disco concorde'], ['retrograde', 'disco opposto'], [' rays', ' raggi'], [' deg', '°'],
  ['photon sphere', 'sfera dei fotoni'], ['critical curve', 'curva critica'],
  ['exact Schwarzschild integral', 'integrale esatto di Schwarzschild'], ['circular orbits', 'orbite circolari'],
  ['constant along the ray', 'costante lungo il raggio'], ['zero for light', 'zero per la luce'],
  ['axial symmetry', 'simmetria assiale'], ['the CPU tracer, in double precision', 'calcolo su CPU in doppia precisione'],
];

function diskDefaults(remote: boolean): RenderParams['wh_a'] {
  return {
    palette: remote ? 'blackbody' : 'interstellar', inner: 1.5, outer: 6,
    temperature: remote ? 14000 : 5000, speed: remote ? -0.35 : 0.35,
    brightness: 2, opacity: remote ? 1 : 0.7,
    rings: 32, sectors: 128, sigma: 0.5, turbulence: 1,
    tilt: 0, tilt_azimuth: 0
  };
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [
    CommonModule, FormsModule, HttpClientModule,
    MatProgressBarModule, MatSelectModule,
    MatIconModule, MatTooltipModule,
    NumericInputComponent,
  ],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App implements OnInit, OnDestroy {
  readonly supersamplingLevels = [1, 2, 3, 4, 6, 8, 12, 16];
  readonly historyResolutionOptions = ['all', '144p', '256p', '480p', '512p', '720p', '1080p', '2K', '4K', 'custom'];
  readonly historyBackendOptions = ['all', 'cpu', 'metal', 'cuda'];
  readonly historyChartOptions = ['all', 'ks', 'gks', 'bl'];
  readonly historyTypeOptions = [
    'all',
    'single_ray',
    'ray_bundle',
    'standard_rk4',
    'semi_analytic',
    'elliptic_closed',
  ];

  // ── Info from server ──────────────────────────────────────────
  info: ApiInfo | null = null;

  // ── Render parameters ─────────────────────────────────────────
  params: RenderParams = {
    resolution: '720p',
    a: 0.5,
    q: 0.0,
    lambda: 0.0,
    disk_out: 12,
    theta: 80,
    phi: 0,
    r_obs: 60,
    fov: 30,
    backend: 'cpu',
    integration_chart: 'ks',
    solver_mode: 'standard',
    semi_analytic: false,
    bundles: false,
    anti_fireflies: false,
    gpu_fp64: false,
    dopri5: false,
    max_steps: 60000,
    step_init: 1.0,
    integrator_tol: 2e-5,
    camera_spp: 1,
    background: 'black.png',
    bg_mirror: false,
    disk_sense: 0,
    sky_exposure: 1,
    save_geo: true,
    gpu_geometry: false,
    disk_visible: true,
    white_hole: false,
    white_hole_temp: 4500,
    white_hole_glow: 1,
    ring_order_view: false,
    ring_tint: false,
    ring_refine: 1,
    disk_temp_exponent: 0.75,
    interstellar_ramp_exponent: 0.75,
    scene_mode: 'black_hole',
    disk_palette: 'blackbody',
    disk_radial_profile: 'page_thorne',
    disk_brightness: 1.0,
    disk_opacity: 1.0,
    disk_edge: 0,
    disk_temperature: 0,
    disk_flow: '',
    disk_time: 100,
    radio_index: 6,
    radio_spectrum: 1,
    beam: 0,
    camera_roll: 0,
    doppler_enabled: true,
    disk_inner_emission_floor: 0.0,
    disk_inner_emission_floor_width: 0.25,
    radial_term_zero_torque: true,
    radial_term_r3_decay: true,
    radial_term_relativistic: true,
    radial_term_b_denom: true,
    disk_rings: 7,
    disk_sectors: 14,
    disk_sigma: 0.5,
    disk_hue_offset: 0.0,
    interstellar_omega0: 1.0,
    interstellar_p: 2.2,
    interstellar_physical_profile: true,
    interstellar_inner_glow: false,
    interstellar_inner_falloff_scale: 0.7,
    interstellar_band_strength: 0.18,
    interstellar_band_frequency: 20.0,
    interstellar_band_warp: 2.0,
    interstellar_turbulence_strength: 1.0,
    interstellar_hdr_intensity: 4.0,
    interstellar_softness_in_scale: 0.08,
    interstellar_softness_out_scale: 0.15,
    interstellar_edge_transparency: 0.02,
    interstellar_time: 0.0,
    interstellar_outer_r: 0.16,
    interstellar_outer_g: 0.045,
    interstellar_outer_b: 0.018,
    wormhole: false,
    wh_disks: 'none',
    wh_a: diskDefaults(false),
    wh_b: diskDefaults(true),
    wh_metric: 'dneg',
    wh_spin: 0.1,
    wh_profile: 'spherical',
    wh_rho: 1.0,
    wh_M_lens: 1.0,
    wh_a_tunnel: 0.01,
    wh_mass: 0,
    wh_dneg_spin: 0,
    wh_circular: false,
    wh_derived_flux: false,
    wh_disk_edge: 0,
    wh_disk_flow: '',
    wh_disk_time: 0,
    wh_mouth_yaw: 0,
    wh_mouth_pitch: 0,
    wh_mouth_roll: 0,
    bg_b: '',
    anim: false,
    anim_frames: 60,
    anim_fps: 30,
    anim_crf: 18,
    anim_orbits: 1,
    anim_ease: true,
    anim_time_scale: 0,
    anim_a_start: 0.5,
    anim_a_end: 0.5,
    anim_theta_start: 80,
    anim_theta_end: 80,
    anim_phi_start: 0,
    anim_phi_end: 360,
    anim_r_start: 60,
    anim_r_end: 60,
    anim_disk_start: 12,
    anim_disk_end: 12,
  };

  // ── State signals ─────────────────────────────────────────────
  readonly status   = signal<'idle' | 'running' | 'done' | 'error'>('idle');
  readonly progress = signal(0);
  readonly hasDeterminateProgress = signal(false);
  readonly elapsed  = signal(0);
  readonly eta      = signal(0);
  readonly logLines = signal<string[]>([]);
  readonly queueActive = signal<QueueJobState | null>(null);
  readonly queuePending = signal<QueueJobState[]>([]);
  readonly queueRecent = signal<QueueJobState[]>([]);
  readonly livePreviewFile = signal<string | null>(null);

  // ── Gallery ───────────────────────────────────────────────────
  renders: RenderFile[] = [];
  readonly activeRender = signal<string | null>(null);
  readonly compareRender = signal<string | null>(null);
  compareMode = false;
  compareLayout: 'split' | 'side_by_side' = 'split';
  compareSplitPercent = 50;
  historyQuery = '';
  historyDateFrom = '';
  historyDateTo = '';
  historyTypeFilter = 'all';
  historyResolutionFilter = 'all';
  historyBackendFilter = 'all';
  historyChartFilter = 'all';
  historyPage = 1;
  historyPageSize = 24;
  historyTotal = 0;
  historyTotalPages = 1;
  historyHasNext = false;
  historyHasPrev = false;
  historyMode: 'latest' | 'search' = 'latest';
  readonly isMobileView = signal(false);
  private readonly presetStorageKey = 'knds_presets_v1';
  presets: SavedPreset[] = [];
  presetDraftName = '';
  selectedPresetName = '';

  // ── Post-process panel ────────────────────────────────────────
  geoFiles: GeoFile[] = [];
  colorParams: ColorizeParams = { geoFile: '', exposure: 1.0, gamma: 2.2, tempScale: 1.0 };
  postProcessTab: 'render' | 'recolor' | 'navigate' | 'verify' = 'render';

  // ── Physics checks ────────────────────────────────────────────
  verifyBackend = 'cpu';
  readonly verifying = signal(false);
  readonly verifyError = signal('');
  readonly verifyReport = signal<VerifyReport | null>(null);
  readonly verifyGroups = computed(() => {
    const groups: { id: string; title: string; hint: string; reference: string; checks: VerifyCheck[] }[] = [];
    for (const check of this.verifyReport()?.checks ?? []) {
      const [title, hint] = VERIFY_TEXT[check.id] ?? [check.quantity, ''];
      const last = groups[groups.length - 1];
      if (last?.id === check.id && last.reference === check.reference) last.checks.push(check);
      // The same check against another formula goes on under the same title.
      else groups.push({ id: check.id, title: last?.id === check.id ? '' : title, hint: last?.id === check.id ? '' : hint, reference: check.reference, checks: [check] });
    }
    return groups;
  });
  readonly verifyCounts = computed(() => {
    const checks = this.verifyReport()?.checks ?? [];
    const count = (status: VerifyCheck['status']) => checks.filter(c => c.status === status).length;
    return { pass: count('pass'), fail: count('fail'), skipped: count('skipped') };
  });

  runVerify() {
    if (this.verifying()) return;
    this.verifying.set(true);
    this.verifyError.set('');
    this.verifyReport.set(null);
    this.svc.verify(this.verifyBackend).subscribe({
      next: report => { this.verifyReport.set(report); this.verifying.set(false); },
      error: e => { this.verifyError.set(e?.error?.error || 'Il server non risponde'); this.verifying.set(false); },
    });
  }

  verifyText(text: string): string {
    return VERIFY_WORDS.reduce((t, [english, italian]) => t.replace(english, italian), text);
  }

  verifyNumber(x: number | null): string {
    if (x === null) return '–';
    return x !== 0 && Math.abs(x) < 1e-3 ? x.toExponential(1) : String(Number(x.toPrecision(8)));
  }

  downloadVerify() {
    const report = this.verifyReport();
    if (!report) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `kerrtrace-verifica-${report.version}-${report.machine?.backend ?? 'cpu'}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  // ── Sections of the render panel ──────────────────────────────
  readonly areas = [
    { id: 'render',   label: 'Render',   icon: 'photo_camera' },
    { id: 'recolor',  label: 'Ricolora', icon: 'palette' },
    { id: 'navigate', label: 'Naviga',   icon: '360' },
    { id: 'verify',   label: 'Verifica', icon: 'fact_check' },
  ] as const;

  readonly sections = [
    { id: 'scene',    label: 'Scena',         icon: 'public' },
    { id: 'disk',     label: 'Disco',         icon: 'album' },
    { id: 'camera',   label: 'Camera e cielo', icon: 'videocam' },
    { id: 'quality',  label: 'Qualità',       icon: 'high_quality' },
    { id: 'anim',     label: 'Animazione',    icon: 'movie' },
    { id: 'advanced', label: 'Avanzate',      icon: 'settings' },
  ] as const;
  section: (typeof this.sections)[number]['id'] = 'scene';

  // ── Navigate ──────────────────────────────────────────────────
  navTheta        = 80;
  navPhi          = 0;
  navSensitivity  = 0.35;
  navBackground: string | null = null;  // null = use params.background
  navPalette: 'blackbody' | 'stratified' | 'interstellar' | null = null;  // null = use params.disk_palette

  // Nav bake
  navBakeStepTheta   = signal(10); // degrees for θ
  navBakeStepPhi     = signal(10); // degrees for φ
  navBakeId          = signal<string | null>(null);   // active bake being used
  navBakeList        = signal<NavBakeMeta[]>([]);
  navBaking          = signal(false);
  navBakeDone        = signal(0);
  navBakeTotal       = signal(0);
  readonly navBakeEta = computed(() => {
    const done = this.navBakeDone(), total = this.navBakeTotal();
    if (!this.navBaking() || done === 0 || total === 0) return null;
    const avg = this.navAvgMs() > 0 ? this.navAvgMs() : 1000;
    return Math.round((total - done) * avg / 1000);
  });
  readonly navBakePct = computed(() => {
    const total = this.navBakeTotal();
    return total > 0 ? Math.round(this.navBakeDone() / total * 100) : 0;
  });
  readonly navBakeEstFrames = computed(() => {
    const tCount = Math.floor(179 / this.navBakeStepTheta());
    const pCount = Math.ceil(360 / this.navBakeStepPhi());
    return tCount * pCount;
  });

  readonly navFrameUrl    = signal<string | null>(null);
  readonly navLoading     = signal(false);
  readonly navElapsedMs   = signal(0);
  readonly navAvgMs       = signal(0);
  readonly navProgressPct = computed(() => {
    const avg = this.navAvgMs();
    if (avg <= 0) return -1;  // -1 = indeterminate
    return Math.min(99, Math.round(this.navElapsedMs() / avg * 100));
  });
  private navStartMs      = 0;
  private navAvgHistory: number[] = [];
  private navElapsedTimer: ReturnType<typeof setInterval> | null = null;
  private navDragging  = false;
  private navDragX0    = 0;
  private navDragY0    = 0;
  private navTheta0    = 80;
  private navPhi0      = 0;
  private navThrottle: ReturnType<typeof setTimeout> | null = null;

  readonly previewUrl = computed(() => {
    if (this.status() === 'running' && this.livePreviewFile()) {
      return this.svc.livePreviewUrl(this.livePreviewFile()!);
    }
    const r = this.activeRender();
    return r ? this.svc.renderUrl(r) : null;
  });

  readonly comparePreviewUrl = computed(() => {
    const r = this.compareRender();
    return r ? this.svc.renderUrl(r) : null;
  });

  private sub: Subscription | null = null;
  private statusPollTimer: ReturnType<typeof setInterval> | null = null;
  private readonly chartEpsilon = 1e-12;

  constructor(readonly svc: RenderService) {}

  @HostListener('window:resize')
  onWindowResize() {
    this.updateViewportFlag();
  }

  private updateViewportFlag() {
    this.isMobileView.set(window.innerWidth <= 860);
  }

  ngOnInit() {
    this.syncIntegrationChartForMetric(true);
    this.updateViewportFlag();
    this.loadPresets();
    this.svc.getInfo().subscribe(info => {
      this.info = info;
      if (info.backends?.includes('metal')) this.verifyBackend = 'metal';
      if (this.params.wormhole) this.selectWormholeSky();
      if (info.backgrounds?.length && !info.backgrounds.includes(this.params.background)) {
        this.params.background = info.backgrounds[0];
      }
    });
    this.loadLatestRenders();
    this.loadGeoFiles();
    this.loadQueueState();
    this.loadNavBakes();

    this.sub = this.svc.messages$.subscribe(msg => {
      switch (msg.type) {
        case 'status':
          if (msg.running) this.status.set('running');
          break;
        case 'queue_state':
          this.applyQueueState({
            active: msg.active ?? null,
            queued: msg.queued ?? [],
            recent: msg.recent ?? [],
          });
          break;
        case 'start':
          this.status.set('running');
          this.progress.set(0);
          this.hasDeterminateProgress.set(false);
          this.elapsed.set(0);
          this.eta.set(0);
          this.logLines.set([`Starting: ${msg.args?.join(' ')}`]);
          this.startStatusPolling();
          break;
        case 'job_preview':
          if (msg.file) {
            this.livePreviewFile.set(msg.file);
          }
          break;
        case 'progress':
          if (typeof msg.pct === 'number') {
            this.progress.set(msg.pct);
            this.hasDeterminateProgress.set(true);
          }
          if (typeof msg.elapsed === 'number') {
            this.elapsed.set(msg.elapsed);
          }
          if (typeof msg.etaSmoothed === 'number') {
            this.eta.set(msg.etaSmoothed);
          } else if (typeof msg.eta === 'number') {
            this.eta.set(msg.eta);
          }
          break;
        case 'stdout':
          if (msg.line?.trim()) {
            this.logLines.update(l => [...l.slice(-49), msg.line!.trim()]);
          }
          break;
        case 'done':
          this.status.set(msg.code === 0 ? 'done' : 'error');
          this.progress.set(100);
          this.livePreviewFile.set(null);
          this.stopStatusPolling();
          this.refreshOutputs(msg.file ?? null);
          break;
        case 'nav_frame':
          if (msg.dataUrl) {
            this.navStopTimer();
            this.navFrameUrl.set(msg.dataUrl);
            this.navLoading.set(false);
          }
          break;
        case 'nav_error':
          this.navStopTimer();
          this.navLoading.set(false);
          break;
        case 'nav_bake_progress':
          this.navBakeDone.set(msg.done ?? 0);
          this.navBakeTotal.set(msg.total ?? 0);
          break;
        case 'nav_bake_done':
          this.navBaking.set(false);
          this.navBakeDone.set(msg.total ?? 0);
          this.loadNavBakes();
          break;
        case 'nav_bake_cancelled':
          this.navBaking.set(false);
          break;
        case 'nav_bake_error':
          this.navBaking.set(false);
          break;
      }
    });

    // Fallback for remote/tunnel sessions: keep UI in sync even if WS drops.
    this.svc.getStatus().subscribe(s => {
      if (s.running) {
        this.status.set('running');
        this.startStatusPolling();
      }
    });
  }

  ngOnDestroy() {
    this.sub?.unsubscribe();
    this.stopStatusPolling();
  }

  private applyQueueState(state: QueueStateResponse) {
    this.queueActive.set(state.active ?? null);
    this.queuePending.set(Array.isArray(state.queued) ? state.queued : []);
    this.queueRecent.set(Array.isArray(state.recent) ? state.recent.slice(0, 24) : []);
    if (state.active?.previewFile) {
      this.livePreviewFile.set(state.active.previewFile);
    }
    if (state.active?.status === 'running') {
      this.status.set('running');
    } else if (!state.active && this.status() === 'running') {
      this.status.set('done');
      this.livePreviewFile.set(null);
    }
  }

  loadQueueState() {
    this.svc.getQueueState().subscribe({
      next: s => this.applyQueueState(s),
      error: () => {
        // noop
      },
    });
  }

  private holeBackground = 'black.png';
  private wormholeBackground?: string;

  private selectWormholeSky() {
    const skies = this.info?.backgrounds ?? [];
    this.params.background = this.wormholeBackground ??
      skies.find(name => name !== 'black.png') ?? this.params.background;
  }

  readonly scenes = [
    { id: 'black_hole', label: 'Buco nero' },
    { id: 'white_hole', label: 'Buco bianco' },
    { id: 'wormhole', label: 'Wormhole' },
  ] as const;

  get selectedScene() {
    return this.params.white_hole ? 'white_hole' : this.params.scene_mode;
  }

  setSceneMode(mode: 'black_hole' | 'white_hole' | 'wormhole') {
    if (mode === 'wormhole' && !this.params.wormhole) {
      this.holeBackground = this.params.background;
      if (this.params.background !== 'black.png' && this.wormholeBackground === undefined) {
        this.wormholeBackground = this.params.background;
      }
      this.selectWormholeSky();
    } else if (mode !== 'wormhole' && this.params.wormhole) {
      this.wormholeBackground = this.params.background;
      this.params.background = this.holeBackground;
    }
    this.params.scene_mode = mode === 'wormhole' ? 'wormhole' : 'black_hole';
    this.setWhiteHole(mode === 'white_hole');
    this.params.wormhole = (mode === 'wormhole');
    if (this.cpuWormhole) this.setBackend('cpu');
    // The throat shows the whole local sky in a ring and the whole remote sky
    // inside, so a mirrored background puts its fold in view and doubles every
    // feature left and right. Off on entering the wormhole; still selectable.
    if (mode === 'wormhole') this.params.bg_mirror = false;
    if (mode !== 'wormhole') {
      this.syncIntegrationChartForMetric(true);
    }
  }

  applyAnimationPreset(mode: 'black_hole' | 'wormhole') {
    this.setAnim(true);
    this.setSceneMode(mode);

    if (mode === 'black_hole') {
      this.params.anim_frames = 180;
      this.params.anim_fps = 30;
      this.params.anim_crf = 18;
      this.params.anim_orbits = 1;
      this.params.anim_ease = true;
      this.params.anim_a_start = 0.7;
      this.params.anim_a_end = 0.7;
      this.params.anim_theta_start = 80;
      this.params.anim_theta_end = 80;
      this.params.anim_phi_start = 0;
      this.params.anim_phi_end = 360;
      this.params.anim_r_start = 60;
      this.params.anim_r_end = 60;
      this.params.anim_disk_start = 12;
      this.params.anim_disk_end = 12;
      return;
    }

    // Wormhole preset: no spin sweep, camera-forward pass with moderate pan.
    this.params.wh_rho = 1.0;
    this.params.wh_M_lens = 1.0;
    this.params.wh_a_tunnel = 0.01;
    this.params.wh_mass = 0;
    this.params.wh_dneg_spin = 0;
    this.params.wh_circular = false;
    this.params.wh_derived_flux = false;
    this.params.wh_mouth_yaw = this.params.wh_mouth_pitch = this.params.wh_mouth_roll = 0;
    this.params.anim_frames = 220;
    this.params.anim_fps = 30;
    this.params.anim_crf = 18;
    this.params.anim_orbits = 0.5;
    this.params.anim_ease = true;
    this.params.anim_a_start = this.params.a;
    this.params.anim_a_end = this.params.a;
    this.params.anim_theta_start = 78;
    this.params.anim_theta_end = 78;
    this.params.anim_phi_start = -40;
    this.params.anim_phi_end = 40;
    this.params.anim_r_start = 60;
    this.params.anim_r_end = 20;
    this.params.anim_disk_start = this.params.disk_out;
    this.params.anim_disk_end = this.params.disk_out;
  }

  // Quality presets: 1 ray per pixel to explore, 16 for a final image (against
  // a 16-ray reference the thin n = 2 ring is continuous at 16, dashed at 1).
  // The supersampling menu below stays free for any other value.
  // An HDR sky (.hdr) has an exposure of its own (--sky-exposure).
  isHdrBackground(): boolean {
    return /\.hdr$/i.test(this.params.background ?? '');
  }

  // Final quality: 16 rays per pixel, traced on the CPU in FP64 (the GPU is
  // FP32). The preview goes back to the backend in use before it.
  private backendBeforeFinal: string | null = null;
  // The final quality also integrates at 1e-7 or finer: at the preview's 2e-5
  // a Teo ray near the throat lands up to 1.8 px off on the sky, 0.05 px at
  // 1e-7 (docs/FISICA.md). Standard KS on the CPU keeps its own DOPRI5 at 1e-9.
  private tolBeforeFinal: number | null = null;
  // 8K and 16K are for single images: a video stops at 4K.
  isHuge(resolution: string) {
    return (this.info?.resolutionSizes?.[resolution]?.w ?? 0) > (this.info?.maxVideoWidth ?? Infinity);
  }

  get resolutionChoices() {
    return (this.info?.resolutions ?? []).filter(r => !this.params.anim || !this.isHuge(r));
  }

  setAnim(on: boolean) {
    this.params.anim = on;
    if (on && this.isHuge(this.params.resolution)) this.params.resolution = '4K';
  }

  setQuality(level: 'preview' | 'final') {
    this.params.camera_spp = level === 'final' ? 16 : 1;
    if (level === 'final' && this.params.backend !== 'cpu') {
      this.backendBeforeFinal = this.params.backend;
      this.setBackend('cpu');
    } else if (level === 'preview' && this.backendBeforeFinal) {
      this.setBackend(this.backendBeforeFinal);
      this.backendBeforeFinal = null;
    }
    if (level === 'final' && this.params.integrator_tol > 1e-7) {
      this.tolBeforeFinal = this.params.integrator_tol;
      this.params.integrator_tol = 1e-7;
    } else if (level === 'preview' && this.tolBeforeFinal !== null) {
      this.params.integrator_tol = this.tolBeforeFinal;
      this.tolBeforeFinal = null;
    }
  }

  isFinalQuality(): boolean {
    return this.params.camera_spp === 16 && this.params.backend === 'cpu';
  }

  toggleBundles() {
    this.params.bundles = !this.params.bundles;
    if (!this.params.bundles) {
      this.params.anti_fireflies = false;
    }
  }

  // Standard: the palette as it is, sharp rims. Wormhole: faded rims and the
  // colour of the wormhole's disks. The palette itself is a separate choice.
  get diskStyle(): 'standard' | 'wormhole' {
    return this.params.disk_edge > 0 || this.params.disk_temperature > 0 ? 'wormhole' : 'standard';
  }

  private standardBrightness: number | null = null;

  setDiskStyle(style: 'standard' | 'wormhole') {
    if (style === this.diskStyle) return;
    const p = this.params;
    if (style === 'wormhole') {
      p.disk_edge = 0.25;
      p.disk_temperature = 7000;
      if (p.disk_palette !== 'blackbody') {   // the tint darkens the other palettes
        this.standardBrightness = p.disk_brightness;
        p.disk_brightness *= 3;
      }
    } else {
      p.disk_edge = 0;
      p.disk_temperature = 0;
      if (this.standardBrightness !== null) p.disk_brightness = this.standardBrightness;
      this.standardBrightness = null;
    }
  }

  // The black hole of the comparison with the Event Horizon Telescope's picture:
  // the beam is its 20 microarcseconds, at 3.75 for one M.
  viewLikeM87() {
    Object.assign(this.params, {
      a: 0.7, theta: 163, phi: 0, r_obs: 1000, fov: 3.4, camera_roll: 108,
      disk_visible: true, disk_out: 30, disk_sense: 1, disk_palette: 'radio', disk_brightness: 3,
      disk_flow: 'wind', disk_time: 100, radio_index: 6, radio_spectrum: 1, beam: 5.3,
      disk_edge: 0, disk_temperature: 0, background: 'black.png',
    } satisfies Partial<RenderParams>);
  }

  // Off, or a warm yellow to start from.
  toggleDiskTemperature() {
    this.params.disk_temperature = this.params.disk_temperature > 0 ? 0 : 7000;
  }

  // Saving the .kgeo needs the CPU geometry pipeline, so on a GPU backend it
  // would silently send the whole frame to the CPU: off by default there.
  private ksSettings = { dopri5: true, integrator_tol: 1e-9 };

  get standardCpuKs(): boolean {
    const p = this.params;
    return p.backend === 'cpu' && p.scene_mode === 'black_hole' && !p.wormhole &&
      p.integration_chart === 'ks' && p.solver_mode === 'standard' && !p.bundles &&
      Math.abs(p.q) <= 1e-15 && Math.abs(p.lambda) <= 1e-15;
  }

  // DNEG has one integrator, fast enough that even a preview runs it at 1e-9.
  private dnegSettings = { dopri5: false, integrator_tol: 1e-9 };

  get dnegWormhole(): boolean {
    return this.params.wormhole && this.params.wh_metric === 'dneg';
  }

  get integrationSettings(): Pick<RenderParams, 'dopri5' | 'integrator_tol'> {
    return this.standardCpuKs ? this.ksSettings : this.dnegWormhole ? this.dnegSettings : this.params;
  }

  toggleIntegrator() {
    const settings = this.integrationSettings;
    settings.dopri5 = !settings.dopri5;
    if (this.standardCpuKs && settings.integrator_tol === (settings.dopri5 ? 1e-7 : 1e-9)) {
      settings.integrator_tol = settings.dopri5 ? 1e-9 : 1e-7;
    }
  }

  private renderSnapshot(): RenderParams {
    const snapshot = this.cloneParams(this.params);
    if (this.disksActive) {
      snapshot.save_geo = false;
      snapshot.gpu_geometry = false;
    }
    if (!snapshot.wormhole && (snapshot.disk_palette === 'radio' || snapshot.camera_roll !== 0))
      snapshot.bundles = snapshot.anti_fireflies = false;   // neither works with beams
    if (snapshot.bundles) snapshot.disk_edge = 0;   // beams are not followed behind the disk
    snapshot.dopri5 = this.integrationSettings.dopri5;
    snapshot.integrator_tol = this.integrationSettings.integrator_tol;
    return snapshot;
  }

  readonly diskSides = ['a','b'] as const;

  get disksActive() {
    return this.params.wormhole && this.params.wh_disks !== 'none';
  }

  selectDisks(mode: RenderParams['wh_disks']) {
    this.params.wh_disks = mode;
    if (this.disksActive) this.setBackend('cpu');
  }

  activeDisk(side: 'a' | 'b') {
    if (!this.disksActive || !['both',side].includes(this.params.wh_disks)) return null;
    return side === 'a' ? this.params.wh_a : this.params.wh_b;
  }

  get invalidDisks() {
    return this.diskSides.some(side => {
      const d = this.activeDisk(side);
      return d && !this.validRadii(d);
    });
  }

  // Disks on circular geodesics: only DNEG with a mass has them.
  get circularDisks() {
    return this.params.wormhole && this.params.wh_metric === 'dneg'
      && this.params.wh_mass > 0 && this.params.wh_circular;
  }

  // Circular orbits start at the ISCO, r = 2m, or farther out if asked.
  innerRadius(d: RenderParams['wh_a']) {
    // With spin the renderer finds the stable edge, different for A and B.
    return this.circularDisks && !this.spinningWormhole ? Math.max(d.inner, 2 * this.params.wh_mass) : d.inner;
  }

  validRadii(d: RenderParams['wh_a']) {
    const inner = this.innerRadius(d);
    return inner > this.params.wh_rho && d.outer > inner;
  }

  get teoActive() {
    return this.params.wormhole && this.params.wh_metric === 'teo';
  }

  // Either metric turning: the spin of the one that is selected.
  get spinningWormhole() {
    return this.params.wormhole && (this.teoActive ? this.params.wh_spin : this.params.wh_dneg_spin) !== 0;
  }

  get cpuWormhole() {
    return this.teoActive || this.disksActive || this.spinningWormhole;
  }

  setDnegSpin(spin: number) {
    this.params.wh_dneg_spin = spin;
    if (this.cpuWormhole) this.setBackend('cpu');
  }

  restoreWormholeView() {
    Object.assign(this.params, {
      r_obs: 15, theta: 80, phi: 0, fov: 30, wh_rho: 1,
      background: 'sfondo3.jpg', bg_b: 'sfondo5.jpg', bg_mirror: false
    });
  }

  selectWormholeMetric(metric: 'dneg' | 'teo') {
    this.params.wh_metric = metric;
    this.params.wh_spin ??= 0.1;
    this.params.wh_profile ??= 'spherical';
    if (this.cpuWormhole) this.setBackend('cpu');
  }

  setBackend(b: string) {
    if ((this.params.white_hole || this.cpuWormhole) && b !== 'cpu') return;
    this.params.backend = b;
    this.params.save_geo = b === 'cpu';
  }

  // --gpu-geometry (A4): a frame that needs the CPU only to colour or export
  // it (the .kgeo, Planck, tapers) is traced on Metal instead, in FP32.
  // White hole (--white-hole): traced on the CPU only, so switching it on
  // moves the frame there.
  setWhiteHole(on: boolean) {
    this.params.white_hole = on;
    if (on && this.params.backend !== 'cpu') this.setBackend('cpu');
  }

  canGpuGeometry(): boolean {
    return this.params.backend === 'metal';
  }

  toggleAntiFireflies() {
    if (!this.params.bundles) {
      this.params.anti_fireflies = false;
      return;
    }
    this.params.anti_fireflies = !this.params.anti_fireflies;
  }

  toggleGpuFp64() {
    if (this.params.backend === 'cpu') {
      this.params.gpu_fp64 = false;
      return;
    }
    this.params.gpu_fp64 = !this.params.gpu_fp64;
  }

  isEllipticClosedAvailable(): boolean {
    return Math.abs(this.params.q) <= this.chartEpsilon && Math.abs(this.params.lambda) <= this.chartEpsilon;
  }

  setCharge(v: number) {
    this.params.q = v;
    this.enforceSolverConstraints();
  }

  setLambda(v: number) {
    this.params.lambda = v;
    this.enforceSolverConstraints();
  }

  selectIntegrationChart(chart: 'ks' | 'gks' | 'bl') {
    this.params.integration_chart = chart;
    this.enforceSolverConstraints();
  }

  private enforceSolverConstraints() {
    this.syncIntegrationChartForMetric(true);
    if (!this.isEllipticClosedAvailable() && this.params.solver_mode === 'elliptic_closed') {
      this.params.solver_mode = 'standard';
    }
  }

  private expectedIntegrationChartForMetric(): 'ks' | 'gks' {
    return this.isEllipticClosedAvailable() ? 'ks' : 'gks';
  }

  private syncIntegrationChartForMetric(force = false) {
    if (this.params.scene_mode !== 'black_hole') return;
    const expected = this.expectedIntegrationChartForMetric();
    if (force || this.params.integration_chart === 'ks' || this.params.integration_chart === 'gks') {
      this.params.integration_chart = expected;
    }
  }

  startRender() {
    // On a phone the image is above the controls.
    if (this.isMobileView()) window.scrollTo({ top: 0, behavior: 'smooth' });
    // Keep legacy payload field in sync for backward compatibility.
    this.enforceSolverConstraints();
    this.params.semi_analytic = this.params.solver_mode === 'semi_analytic';
    if (!this.params.bundles) {
      this.params.anti_fireflies = false;
    }
    this.svc.startRender(this.renderSnapshot()).subscribe({
      next: rsp => {
        if (rsp.status === 'started') {
          this.status.set('running');
          this.progress.set(0);
          this.hasDeterminateProgress.set(false);
          this.elapsed.set(0);
          this.eta.set(0);
          this.startStatusPolling();
        } else {
          this.logLines.update(l => [...l.slice(-49), `Render in coda #${rsp.jobId ?? '?'} (posizione ${rsp.queuePosition ?? '?'})`]);
        }
        this.loadQueueState();
      },
      error: err => {
        console.error(err);
      },
    });
  }

  cancelRender(jobId?: number) {
    this.svc.cancelRender(jobId).subscribe({
      next: () => this.loadQueueState(),
      error: err => console.error(err),
    });
    this.stopStatusPolling();
  }

  private refreshOutputs(preferredFile: string | null) {
    const refreshOnce = () => {
      this.loadRenders(preferredFile);
      this.loadQueueState();
      this.loadGeoFiles();
    };
    // Retry a few times to avoid races between process exit and fs mtime visibility.
    [0, 250, 800, 1800].forEach(delay => {
      setTimeout(refreshOnce, delay);
    });
  }

  loadRenders(preferredFile: string | null = null) {
    const query = this.buildHistoryQuery();
    this.svc.getRendersPage(query).subscribe(page => {
      this.renders = page.items;
      this.historyTotal = page.total;
      this.historyTotalPages = page.totalPages;
      this.historyHasNext = page.hasNext;
      this.historyHasPrev = page.hasPrev;
      const select = preferredFile
        ?? this.activeRender()
        ?? (page.items.length > 0 ? page.items[0].name : null);
      if (select) this.activeRender.set(select);
      this.syncCompareSelection();
    });
  }

  loadLatestRenders() {
    this.historyMode = 'latest';
    this.historyPage = 1;
    this.historyPageSize = 10;
    this.loadRenders();
  }

  runHistorySearch() {
    this.historyMode = 'search';
    this.historyPage = 1;
    this.historyPageSize = 24;
    this.loadRenders();
  }

  historyNextPage() {
    if (this.historyMode !== 'search') return;
    if (!this.historyHasNext) return;
    this.historyPage += 1;
    this.loadRenders();
  }

  historyPrevPage() {
    if (this.historyMode !== 'search') return;
    if (!this.historyHasPrev) return;
    this.historyPage = Math.max(1, this.historyPage - 1);
    this.loadRenders();
  }

  resetHistoryToLatest() {
    this.historyQuery = '';
    this.historyDateFrom = '';
    this.historyDateTo = '';
    this.historyTypeFilter = 'all';
    this.historyResolutionFilter = 'all';
    this.historyBackendFilter = 'all';
    this.historyChartFilter = 'all';
    this.historyMode = 'latest';
    this.historyPage = 1;
    this.historyPageSize = 10;
    this.loadRenders();
  }

  historySummaryLabel(): string {
    if (this.historyMode === 'latest') {
      return 'Mostrando le ultime 10 immagini';
    }
    return `Archivio: ${this.historyTotal} risultati`;
  }

  private buildHistoryQuery(): RenderHistoryQuery {
    if (this.historyMode !== 'search') {
      // Strict default mode: always show only latest 10.
      return {
        include_total: 1,
        page: this.historyPage,
        page_size: 10,
        limit: 10,
      };
    }

    const q = this.historyQuery.trim();
    const from = this.historyDateFrom;
    const to = this.historyDateTo;
    const normalizedFrom = from && to && from > to ? to : from;
    const normalizedTo = from && to && from > to ? from : to;
    return {
      include_total: 1,
      page: this.historyPage,
      page_size: this.historyPageSize,
      limit: this.historyPageSize,
      q: q || undefined,
      from: normalizedFrom || undefined,
      to: normalizedTo || undefined,
      type: this.historyTypeFilter !== 'all' ? this.historyTypeFilter : undefined,
      resolution: this.historyResolutionFilter !== 'all' ? this.historyResolutionFilter : undefined,
      backend: this.historyBackendFilter !== 'all' ? this.historyBackendFilter : undefined,
      chart: this.historyChartFilter !== 'all' ? this.historyChartFilter : undefined,
    };
  }

  private startStatusPolling() {
    if (this.statusPollTimer !== null) return;
    this.statusPollTimer = setInterval(() => {
      if (this.status() !== 'running') return;
      this.svc.getStatus().subscribe({
        next: s => {
          this.loadQueueState();
          if (!s.running) {
            this.status.set('done');
            this.progress.set(100);
            this.stopStatusPolling();
            this.refreshOutputs(s.lastFile ?? null);
          }
        },
        error: () => {
          // Keep running; WS may still deliver completion.
        },
      });
    }, 2000);
  }

  private stopStatusPolling() {
    if (this.statusPollTimer === null) return;
    clearInterval(this.statusPollTimer);
    this.statusPollTimer = null;
  }

  loadGeoFiles() {
    this.svc.getGeoFiles().subscribe(files => {
      this.geoFiles = files;
      if (!this.colorParams.geoFile && files.length > 0) {
        this.colorParams.geoFile = files[0].name;
      }
    });
  }

  startColorize() {
    if (!this.colorParams.geoFile) return;
    this.svc.colorize(this.colorParams).subscribe({
      next: rsp => {
        if (rsp.status === 'started') {
          this.status.set('running');
          this.progress.set(0);
          this.hasDeterminateProgress.set(false);
          this.elapsed.set(0);
          this.eta.set(0);
        } else {
          this.logLines.update(l => [...l.slice(-49), `Ricolorazione in coda #${rsp.jobId ?? '?'} (posizione ${rsp.queuePosition ?? '?'})`]);
        }
        this.loadQueueState();
      },
      error: err => {
        console.error(err);
      },
    });
  }

  selectRender(name: string) {
    this.activeRender.set(name);
    if (this.compareMode && !this.compareRender()) {
      const alt = this.renders.find(r => r.name !== name);
      this.compareRender.set(alt?.name ?? null);
    }
  }

  toggleCompareMode() {
    this.compareMode = !this.compareMode;
    if (this.compareMode && !this.compareRender()) {
      const active = this.activeRender();
      const alt = this.renders.find(r => r.name !== active);
      this.compareRender.set(alt?.name ?? null);
    }
  }

  setCompareLayout(layout: 'split' | 'side_by_side') {
    this.compareLayout = layout;
  }

  clampCompareSplit() {
    const v = Number(this.compareSplitPercent);
    if (!Number.isFinite(v)) {
      this.compareSplitPercent = 50;
      return;
    }
    this.compareSplitPercent = Math.max(0, Math.min(100, Math.round(v)));
  }

  selectCompareRender(name: string) {
    this.compareRender.set(name);
  }

  swapCompare() {
    const a = this.activeRender();
    const b = this.compareRender();
    if (!a || !b) return;
    this.activeRender.set(b);
    this.compareRender.set(a);
  }

  filteredRenders(): RenderFile[] {
    return this.renders;
  }

  getRenderMeta(renderOrName: RenderFile | string): RenderMetaLite {
    if (typeof renderOrName !== 'string') {
      const serverMeta = renderOrName.meta;
      if (serverMeta) {
        return {
          resolution: serverMeta.resolution,
          backend: serverMeta.backend,
          chart: serverMeta.chart,
        };
      }
    }

    const name = typeof renderOrName === 'string' ? renderOrName : renderOrName.name;
    const lower = name.toLowerCase();
    let resolution = 'unknown';
    if (lower.startsWith('4k_')) resolution = '4K';
    else if (lower.startsWith('2k_')) resolution = '2K';
    else if (lower.startsWith('1080p_')) resolution = '1080p';
    else if (lower.startsWith('720p_')) resolution = '720p';
    else if (lower.startsWith('512p_')) resolution = '512p';
    else if (lower.startsWith('480p_') || lower.startsWith('hd_')) resolution = '480p';
    else if (lower.startsWith('256p_')) resolution = '256p';
    else if (lower.startsWith('144p_')) resolution = '144p';
    else if (lower.startsWith('custom_')) resolution = 'custom';

    let backend: RenderMetaLite['backend'] = 'unknown';
    if (lower.includes('gpu-metal')) backend = 'metal';
    else if (lower.includes('gpu-cuda')) backend = 'cuda';
    else if (lower.includes('_cpu_') || lower.endsWith('_cpu.png') || lower.includes('_cpu-')) backend = 'cpu';

    let chart: RenderMetaLite['chart'] = 'unknown';
    if (lower.includes('_gks-') || lower.includes('_gks_')) chart = 'gks';
    else if (lower.includes('_ks-') || lower.includes('_ks_')) chart = 'ks';
    else if (lower.includes('_bl-') || lower.includes('_bl_')) chart = 'bl';

    return { resolution, backend, chart };
  }

  humanBackend(meta: RenderMetaLite): string {
    if (meta.backend === 'metal') return 'GPU Metal';
    if (meta.backend === 'cuda') return 'GPU CUDA';
    if (meta.backend === 'cpu') return 'CPU';
    return 'N/A';
  }

  historyTypeLabel(type: string): string {
    if (type === 'all') return 'Tipo: tutti';
    if (type === 'single_ray') return 'Tipo: raggio singolo';
    if (type === 'ray_bundle') return 'Tipo: fasci di raggi';
    if (type === 'standard_rk4') return 'Tipo: standard (RK4 o DOPRI5)';
    if (type === 'semi_analytic') return 'Tipo: semi-analitico';
    if (type === 'elliptic_closed') return 'Tipo: ellittico chiuso';
    return `Tipo: ${type}`;
  }

  queueStatusLabel(status: QueueJobState['status']): string {
    if (status === 'queued') return 'In coda';
    if (status === 'running') return 'In corso';
    if (status === 'done') return 'Finito';
    if (status === 'failed') return 'Fallito';
    if (status === 'cancelled') return 'Annullato';
    return status;
  }

  queueStatusClass(status: QueueJobState['status']): string {
    return `job-${status}`;
  }

  cancelQueuedJob(jobId: number) {
    this.cancelRender(jobId);
  }

  moveQueuedJob(jobId: number, direction: 'up' | 'down') {
    this.svc.reorderQueue(jobId, direction).subscribe({
      next: () => this.loadQueueState(),
      error: err => console.error(err),
    });
  }

  retryRecentJob(jobId: number) {
    this.svc.retryRecentJob(jobId).subscribe({
      next: rsp => {
        this.logLines.update(l => [...l.slice(-49), `Riprova in coda #${rsp.jobId ?? '?'}, dal render #${jobId}`]);
        this.loadQueueState();
      },
      error: err => console.error(err),
    });
  }

  duplicateRecentJob(jobId: number) {
    this.svc.duplicateRecentJob(jobId).subscribe({
      next: rsp => {
        this.logLines.update(l => [...l.slice(-49), `Copia in coda #${rsp.jobId ?? '?'}, dal render #${jobId}`]);
        this.loadQueueState();
      },
      error: err => console.error(err),
    });
  }

  saveCurrentPreset() {
    const name = this.presetDraftName.trim();
    if (!name) return;
    const snapshot = this.renderSnapshot();
    const existingIdx = this.presets.findIndex(p => p.name.toLowerCase() === name.toLowerCase());
    const next: SavedPreset = {
      name,
      createdAt: new Date().toISOString(),
      params: snapshot,
    };
    if (existingIdx >= 0) this.presets.splice(existingIdx, 1);
    this.presets.unshift(next);
    this.presets = this.presets.slice(0, 40);
    this.selectedPresetName = name;
    this.persistPresets();
  }

  applySelectedPreset() {
    if (!this.selectedPresetName) return;
    const preset = this.presets.find(p => p.name === this.selectedPresetName);
    if (!preset) return;
    const next = this.cloneParams(preset.params);
    if (!next.disk_radial_profile) next.disk_radial_profile = 'page_thorne';
    if (typeof (next as any).doppler_enabled !== 'boolean') next.doppler_enabled = true;
    if (typeof (next as any).disk_inner_emission_floor !== 'number') next.disk_inner_emission_floor = 0.0;
    if (typeof (next as any).disk_inner_emission_floor_width !== 'number') next.disk_inner_emission_floor_width = 0.25;
    if (typeof (next as any).radial_term_zero_torque !== 'boolean') next.radial_term_zero_torque = true;
    if (typeof (next as any).radial_term_r3_decay !== 'boolean') next.radial_term_r3_decay = true;
    if (typeof (next as any).radial_term_relativistic !== 'boolean') next.radial_term_relativistic = true;
    if (typeof (next as any).radial_term_b_denom !== 'boolean') next.radial_term_b_denom = true;
    // Fields added after a preset was saved take their defaults. The two colour
    // exponents default to the old look (0.5, linear ramp) so an old preset
    // renders as it did when it was saved.
    if (typeof (next as any).bg_mirror !== 'boolean') next.bg_mirror = false;
    if (![-1, 0, 1].includes((next as any).disk_sense)) next.disk_sense = 0;
    if (typeof (next as any).sky_exposure !== 'number') next.sky_exposure = 1;
    if (typeof (next as any).save_geo !== 'boolean') next.save_geo = next.backend === 'cpu';
    if (typeof (next as any).gpu_geometry !== 'boolean') next.gpu_geometry = false;
    if (typeof (next as any).disk_visible !== 'boolean') next.disk_visible = true;
    if (typeof (next as any).white_hole !== 'boolean') next.white_hole = false;
    if (typeof (next as any).white_hole_temp !== 'number') next.white_hole_temp = 4500;
    if (typeof (next as any).white_hole_glow !== 'number') next.white_hole_glow = 1;
    if (typeof (next as any).ring_order_view !== 'boolean') next.ring_order_view = false;
    if (typeof (next as any).ring_tint !== 'boolean') next.ring_tint = false;
    if (typeof (next as any).ring_refine !== 'number') next.ring_refine = 1;
    if (typeof (next as any).disk_temp_exponent !== 'number') next.disk_temp_exponent = 0.5;
    if (typeof (next as any).interstellar_ramp_exponent !== 'number') next.interstellar_ramp_exponent = 0;
    next.wh_disks ??= 'none';
    next.wh_a = { ...diskDefaults(false), ...next.wh_a };
    next.wh_b = { ...diskDefaults(true), ...next.wh_b };
    next.wh_mass ??= 0;
    next.wh_dneg_spin ??= 0;
    next.wh_circular ??= false;
    next.wh_derived_flux ??= false;
    next.wh_disk_edge ??= 0;
    next.wh_disk_flow ??= '';
    next.wh_disk_time ??= 0;
    next.disk_flow ??= '';
    next.disk_time ??= 100;
    next.radio_index ??= 6;
    next.radio_spectrum ??= 1;
    next.beam ??= 0;
    next.camera_roll ??= 0;
    next.disk_edge ??= 0;
    next.disk_temperature ??= 0;
    next.wh_mouth_yaw ??= 0;
    next.wh_mouth_pitch ??= 0;
    next.wh_mouth_roll ??= 0;
    next.wh_profile ??= next.wh_metric === 'teo' ? 'original' : 'spherical';
    next.wh_metric ??= 'dneg';
    next.wh_spin ??= 0.1;
    if (next.wormhole) {
      if (!this.params.wormhole) this.holeBackground = this.params.background;
      this.wormholeBackground = next.background;
    }
    this.standardBrightness = null;
    this.params = next;
    if (this.cpuWormhole) this.setBackend('cpu');
    this.setWhiteHole(next.scene_mode !== 'wormhole' && next.white_hole);
    this.enforceSolverConstraints();
    if (this.standardCpuKs) {
      this.ksSettings = { dopri5: next.dopri5 ?? true, integrator_tol: next.integrator_tol ?? 1e-9 };
      this.params.dopri5 = false;
      this.params.integrator_tol = 2e-5;
    }
    // Scenes saved before DOP853 carry the loose tolerance of the RK4 previews.
    if (this.dnegWormhole) this.dnegSettings.integrator_tol = Math.min(1e-9, next.integrator_tol ?? 1e-9);
    if (!this.params.bundles) this.params.anti_fireflies = false;
  }

  deleteSelectedPreset() {
    if (!this.selectedPresetName) return;
    this.presets = this.presets.filter(p => p.name !== this.selectedPresetName);
    this.persistPresets();
    this.selectedPresetName = '';
  }

  private cloneParams(src: RenderParams): RenderParams {
    return JSON.parse(JSON.stringify(src)) as RenderParams;
  }

  private loadPresets() {
    try {
      const raw = localStorage.getItem(this.presetStorageKey);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!Array.isArray(data)) return;
      const presets = data
        .filter((p: any) => p && typeof p.name === 'string' && p.params)
        .map((p: any) => ({
          name: p.name,
          createdAt: typeof p.createdAt === 'string' ? p.createdAt : new Date().toISOString(),
          params: this.cloneParams(p.params as RenderParams),
        })) as SavedPreset[];
      this.presets = presets.slice(0, 40);
      if (this.presets.length > 0) this.selectedPresetName = this.presets[0].name;
    } catch {
      this.presets = [];
    }
  }

  private persistPresets() {
    localStorage.setItem(this.presetStorageKey, JSON.stringify(this.presets));
  }

  private syncCompareSelection() {
    const names = new Set(this.renders.map(r => r.name));
    const active = this.activeRender();
    const compare = this.compareRender();
    if (active && !names.has(active)) this.activeRender.set(this.renders[0]?.name ?? null);
    if (compare && !names.has(compare)) this.compareRender.set(null);
    if (this.compareMode && !this.compareRender()) {
      const a = this.activeRender();
      const alt = this.renders.find(r => r.name !== a);
      this.compareRender.set(alt?.name ?? null);
    }
  }

  fmt(v: number, d = 2): string {
    return v.toFixed(d);
  }

  fmtClock(seconds: number): string {
    const s = Math.max(0, Math.floor(seconds || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    if (h > 0) {
      return `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
    }
    return `${m}:${String(sec).padStart(2, '0')}`;
  }

  fmtSize(bytes: number): string {
    if (bytes > 1e6) return (bytes / 1e6).toFixed(1) + ' MB';
    return (bytes / 1e3).toFixed(0) + ' KB';
  }

  currentResolutionSize(): { w: number; h: number } | null {
    const sizes = this.info?.resolutionSizes;
    if (!sizes) return null;
    return sizes[this.params.resolution] ?? null;
  }

  raysPerFrame(): number | null {
    const sz = this.currentResolutionSize();
    if (!sz) return null;
    return Math.max(1, Math.floor(this.params.camera_spp)) * sz.w * sz.h;
  }

  fmtInt(v: number): string {
    return new Intl.NumberFormat('it-IT').format(Math.floor(v));
  }

  fmtRate(v: number): string {
    if (!Number.isFinite(v) || v <= 0) return '0';
    return new Intl.NumberFormat('it-IT', { maximumFractionDigits: 0 }).format(v);
  }

  // ── Navigate ──────────────────────────────────────────────────

  navSyncFromParams() {
    this.navTheta = this.params.theta;
    this.navPhi   = ((this.params.phi % 360) + 360) % 360;
    this.sendNavigateNow();
  }

  navSyncToParams() {
    this.params.theta = this.navTheta;
    this.params.phi   = this.navPhi;
  }

  private navStartTimer() {
    if (this.navElapsedTimer) clearInterval(this.navElapsedTimer);
    this.navStartMs = Date.now();
    this.navElapsedMs.set(0);
    this.navElapsedTimer = setInterval(() => {
      this.navElapsedMs.set(Date.now() - this.navStartMs);
    }, 50);
  }

  private navStopTimer() {
    if (this.navElapsedTimer) { clearInterval(this.navElapsedTimer); this.navElapsedTimer = null; }
    const duration = Date.now() - this.navStartMs;
    if (duration > 50) {
      this.navAvgHistory.push(duration);
      if (this.navAvgHistory.length > 5) this.navAvgHistory.shift();
      const avg = Math.round(this.navAvgHistory.reduce((a, b) => a + b, 0) / this.navAvgHistory.length);
      this.navAvgMs.set(avg);
    }
  }

  loadNavBakes() {
    this.svc.getNavBakes().subscribe(r => {
      this.navBakeList.set(r.bakes ?? []);
    });
  }

  startNavBake() {
    const body: Record<string, unknown> = {
      theta_step: this.navBakeStepTheta(), phi_step: this.navBakeStepPhi(),
      a: this.params.a, disk_out: this.params.disk_out, r_obs: this.params.r_obs,
      fov: this.params.fov, disk_palette: this.navPalette ?? this.params.disk_palette,
      disk_brightness: this.params.disk_brightness,
      doppler_enabled: this.params.doppler_enabled,
      radial_term_zero_torque: this.params.radial_term_zero_torque,
      interstellar_p: this.params.interstellar_p,
      background: this.navBackground ?? this.params.background,
      bg_mirror: this.params.bg_mirror,
      disk_sense: this.params.disk_sense,
      sky_exposure: this.params.sky_exposure,
    };
    this.svc.startNavBake(body).subscribe(r => {
      if (r.bakeId) {
        this.navBaking.set(true);
        this.navBakeDone.set(0);
        this.navBakeTotal.set(r.total ?? 0);
      }
    });
  }

  cancelNavBake() {
    this.svc.cancelNavBake().subscribe();
    this.navBaking.set(false);
  }

  deleteNavBake(id: string) {
    this.svc.deleteNavBake(id).subscribe(() => this.loadNavBakes());
  }

  useNavBake(id: string) {
    this.navBakeId.set(id);
  }

  findBakedFrameUrl(theta: number, phi: number): string | null {
    const id = this.navBakeId();
    if (!id) return null;
    const bake = this.navBakeList().find(b => b.id === id);
    if (!bake) return null;
    const st = bake.thetaStep;
    const sp = bake.phiStep;
    const tSnap = Math.max(st, Math.min(180 - st, Math.round(theta / st) * st));
    const pSnap = ((Math.round(phi / sp) * sp) % 360 + 360) % 360;
    return this.svc.navBakeFrameUrl(id, tSnap, pSnap);
  }

  sendNavigateNow() {
    const bakedUrl = this.findBakedFrameUrl(this.navTheta, this.navPhi);
    if (bakedUrl) {
      this.navFrameUrl.set(bakedUrl);
      return;
    }
    this.navLoading.set(true);
    this.navStartTimer();
    this.svc.sendWs({
      type:                    'navigate',
      theta:                   this.navTheta,
      phi:                     this.navPhi,
      a:                       this.params.a,
      disk_out:                this.params.disk_out,
      r_obs:                   this.params.r_obs,
      fov:                     this.params.fov,
      disk_palette:            this.navPalette ?? this.params.disk_palette,
      disk_brightness:         this.params.disk_brightness,
      doppler_enabled:         this.params.doppler_enabled,
      radial_term_zero_torque: this.params.radial_term_zero_torque,
      interstellar_p:          this.params.interstellar_p,
      background:              this.navBackground ?? this.params.background,
      bg_mirror:               this.params.bg_mirror,
      disk_sense:              this.params.disk_sense,
      sky_exposure:            this.params.sky_exposure,
    });
  }

  private scheduleNavigate() {
    if (this.navThrottle) return;
    this.navThrottle = setTimeout(() => {
      this.navThrottle = null;
      this.sendNavigateNow();
    }, 80);
  }

  onNavMouseDown(e: MouseEvent) {
    this.navDragging = true;
    this.navDragX0   = e.clientX;
    this.navDragY0   = e.clientY;
    this.navTheta0   = this.navTheta;
    this.navPhi0     = this.navPhi;
    (e.currentTarget as HTMLElement).style.cursor = 'grabbing';
  }

  onNavMouseMove(e: MouseEvent) {
    if (!this.navDragging) return;
    const dx = e.clientX - this.navDragX0;
    const dy = e.clientY - this.navDragY0;
    this.navPhi   = ((this.navPhi0 - dx * this.navSensitivity) % 360 + 360) % 360;
    this.navTheta = Math.max(1, Math.min(179,
                    this.navTheta0 + dy * this.navSensitivity));
    this.scheduleNavigate();
  }

  onNavMouseUp(e: MouseEvent) {
    if (!this.navDragging) return;
    this.navDragging = false;
    (e.currentTarget as HTMLElement).style.cursor = 'grab';
    if (this.navThrottle) { clearTimeout(this.navThrottle); this.navThrottle = null; }
    this.sendNavigateNow();
  }

  onNavMouseLeave(e: MouseEvent) {
    if (this.navDragging) this.onNavMouseUp(e);
  }
}
