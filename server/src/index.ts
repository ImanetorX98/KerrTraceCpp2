import express from 'express';
import cors from 'cors';
import http from 'node:http';
import WebSocket from 'ws';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';
import { execFile, spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { MANIFEST, discoverBinaries, pickBinary, newestSourceMtime } from '../binaries';
import type { ApiInfo, ApiStatus, EnqueueResponse, RenderParams, QueueJobState, QueueStateResponse, VerifyReport, WsMessage } from '../../shared/api-contract';

type JobInput = Pick<QueueJobState, 'kind' | 'resolution' | 'chart' | 'backend'> & {
  args: string[];
  binary: string;
  clonedFromId?: number;
};
type Job = QueueJobState & JobInput & {
  startedAtSec?: number;
  hasRealProgress?: boolean;
  heartbeat?: NodeJS.Timeout | null;
  stderrCarry?: string;
  cancelRequested?: boolean;
  proc?: ChildProcess | null;
  previewProc?: ChildProcess | null;
};
interface Bake {
  id: string;
  bakeDir: string;
  frames: {theta: number; phi: number; file: string}[];
  renderParams: Partial<RenderParams>;
  done: number;
  total: number;
  cancelled: boolean;
  currentProc: ChildProcess | null;
}

const app    = express();
const server = http.createServer(app);
const wss    = new WebSocket.Server({ server, path: '/ws' });

const ROOT         = path.resolve(__dirname, '../../../..');
const OUT_DIR      = process.env.KERRTRACE_OUT_DIR || path.join(ROOT, 'out');
const THUMB_DIR    = path.join(OUT_DIR, '.thumbs');
const QUEUE_STATE_FILE = path.join(OUT_DIR, '.queue_state.json');
const ASSETS_DIR   = path.join(ROOT, 'assets', 'backgrounds');
const DEFAULT_BACKGROUND = 'sfondo5.jpg';
const NAV_BAKES_DIR = path.join(OUT_DIR, 'nav_bakes');
fs.mkdirSync(NAV_BAKES_DIR, { recursive: true });

// Binaries come from the build manifests, never from file names: see binaries.js.
const BINARIES     = discoverBinaries(ROOT);
const BINARY_CPU   = pickBinary(BINARIES, 'cpu');
const BINARY_METAL = pickBinary(BINARIES, 'metal');
const BINARY_CUDA  = pickBinary(BINARIES, 'cuda');

function resolveBinary(backend: string) {
  if (backend === 'metal' && BINARY_METAL) return BINARY_METAL;
  if (backend === 'cuda'  && BINARY_CUDA)  return BINARY_CUDA;
  return BINARY_CPU || BINARY_METAL || BINARY_CUDA;
}

// A path saved with a queued or recent job is reused only while a current
// manifest still lists it; otherwise the job goes to today's binary.
function isKnownBinary(p: unknown): p is string {
  return typeof p === 'string' && BINARIES.some(b => b.path === p);
}

function availableBackends() {
  const b = [];
  if (BINARY_CPU) b.push('cpu');
  if (BINARY_METAL) b.push('metal');
  if (BINARY_CUDA)  b.push('cuda');
  return b;
}

// ── Resolutions ───────────────────────────────────────────────
const RESOLUTIONS: Record<string, {w: number; h: number}> = {
  '144p':  { w: 256,  h: 144  },
  '256p':  { w: 454,  h: 256  },
  '480p':  { w: 854,  h: 480  },
  '512p':  { w: 910,  h: 512  },
  '720p':  { w: 1280, h: 720  },
  '1080p': { w: 1920, h: 1080 },
  '2K':    { w: 2560, h: 1440 },
  '4K':    { w: 3840, h: 2160 },
  '8K':    { w: 7680, h: 4320 },
  '16K':   { w: 15360, h: 8640 },
};
// The renderer refuses larger videos; larger sizes are for single images.
const MAX_VIDEO_WIDTH = 4096;

const DEFAULT_R_OBS = 60;
const DEFAULT_DISK_OUT = 12;

app.use(express.static(path.join(ROOT, 'frontend/dist/frontend/browser')));
app.use(cors());
app.use(express.json());
app.use('/renders', express.static(OUT_DIR));
fs.mkdirSync(THUMB_DIR, { recursive: true });

// ── Render queue state ────────────────────────────────────────
let activeJob: Job | null = null;
let queuedJobs: Job[] = [];
let recentJobs: Job[] = [];
let nextJobId = 1;
const MAX_RECENT_JOBS = 80;

// ── Nav bake state ────────────────────────────────────────────
let navBakeJob: Bake | null = null; // { id, bakeDir, frames, renderParams, done, total, cancelled, currentProc }
const QUEUE_STATE_VERSION = 1;

function nowSeconds() {
  return Date.now() / 1000;
}

function nowIso() {
  return new Date().toISOString();
}

function safeNumber(value: unknown, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function readArgValue(args: string[], flag: string) {
  const idx = Array.isArray(args) ? args.indexOf(flag) : -1;
  if (idx < 0 || idx + 1 >= args.length) return null;
  return args[idx + 1];
}

function derivePixelCount(resolution: string, args: string[]) {
  if (resolution === 'custom') {
    const idx = Array.isArray(args) ? args.indexOf('--custom-res') : -1;
    if (idx >= 0 && idx + 2 < args.length) {
      const w = safeNumber(args[idx + 1], 0);
      const h = safeNumber(args[idx + 2], 0);
      if (w > 0 && h > 0) return Math.floor(w * h);
    }
  }
  const dim = RESOLUTIONS[resolution] || RESOLUTIONS['1080p'];
  return Math.floor(dim.w * dim.h);
}

function deriveCameraSpp(args: string[]) {
  const val = safeNumber(readArgValue(args, '--camera-spp'), 1);
  return Math.max(1, Math.floor(val));
}

function attachRenderMetrics(job: Job) {
  if (!job || job.kind !== 'render') return;
  const pixelCount = derivePixelCount(job.resolution, job.args);
  const spp = deriveCameraSpp(job.args);
  const rayCount = pixelCount * spp;
  job.pixelCount = pixelCount;
  job.cameraSpp = spp;
  job.rayCount = rayCount;
  if (!Number.isFinite(job.donePixels)) job.donePixels = 0;
  if (!Number.isFinite(job.doneRays)) job.doneRays = 0;
  if (!Number.isFinite(job.throughputPixPerSec)) job.throughputPixPerSec = 0;
  if (!Number.isFinite(job.throughputRaysPerSec)) job.throughputRaysPerSec = 0;
  if (!Number.isFinite(job.etaSmoothedSec)) job.etaSmoothedSec = 0;
}

function smoothValue(prev: number | undefined, next: number, alpha = 0.25) {
  if (!Number.isFinite(next) || next < 0) return Number.isFinite(prev) ? prev : 0;
  if (prev === undefined || !Number.isFinite(prev) || prev <= 0) return next;
  return alpha * next + (1 - alpha) * prev;
}

function updateDerivedProgress(job: Job, pct: number, elapsed: number, etaRaw: number) {
  if (!job) return;
  const clampedPct = Math.max(0, Math.min(100, safeNumber(pct, 0)));
  const elapsedSafe = Math.max(0, safeNumber(elapsed, 0));
  const etaSafe = Math.max(0, safeNumber(etaRaw, 0));

  job.progressPct = clampedPct;
  job.elapsedSec = elapsedSafe;
  job.etaSec = etaSafe;

  if (!job.pixelCount || !Number.isFinite(job.pixelCount) || job.pixelCount <= 0) return;
  const donePixels = (job.pixelCount * clampedPct) / 100.0;
  const doneRays = ((job.rayCount ?? 0) * clampedPct) / 100.0;
  const instPixPerSec = elapsedSafe > 0 ? (donePixels / elapsedSafe) : 0;
  const instRaysPerSec = elapsedSafe > 0 ? (doneRays / elapsedSafe) : 0;

  job.donePixels = donePixels;
  job.doneRays = doneRays;
  job.throughputPixPerSec = smoothValue(job.throughputPixPerSec, instPixPerSec, 0.2);
  job.throughputRaysPerSec = smoothValue(job.throughputRaysPerSec, instRaysPerSec, 0.2);
  job.etaSmoothedSec = smoothValue(job.etaSmoothedSec, etaSafe, 0.3);
}

function cloneTextArray(arr: unknown, maxItems: number) {
  if (!Array.isArray(arr)) return [];
  const cleaned = arr
    .map(v => String(v || '').trim())
    .filter(Boolean);
  if (!Number.isFinite(maxItems) || maxItems <= 0) return cleaned;
  return cleaned.slice(-maxItems);
}

function buildTimestampCompact() {
  return new Date().toISOString().replace(/[^0-9]/g, '').slice(0, 15);
}

function makeGeoFilePath() {
  return path.join(OUT_DIR, `geo_${buildTimestampCompact()}.kgeo`);
}

function rewriteCloneArgs(kind: Job['kind'], args: string[]) {
  if (!Array.isArray(args)) return [];
  let out = args.slice();
  if (kind === 'render' && !out.includes('--anim')) {
    out = stripArgWithValue(out, '--geo-file');
    out.push('--geo-file', makeGeoFilePath());
  }
  return out;
}

function serializeJobForState(job: Job) {
  if (!job) return null;
  return {
    id: safeNumber(job.id, 0),
    kind: job.kind === 'colorize' ? 'colorize' : 'render',
    status: String(job.status || 'queued'),
    resolution: String(job.resolution || 'unknown'),
    backend: String(job.backend || 'cpu'),
    chart: String(job.chart || 'ks'),
    binary: typeof job.binary === 'string' ? job.binary : '',
    args: Array.isArray(job.args) ? job.args.map(v => String(v)) : [],
    createdAt: job.createdAt || nowIso(),
    startedAt: job.startedAt || null,
    finishedAt: job.finishedAt || null,
    progressPct: safeNumber(job.progressPct, 0),
    elapsedSec: safeNumber(job.elapsedSec, 0),
    etaSec: safeNumber(job.etaSec, 0),
    etaSmoothedSec: safeNumber(job.etaSmoothedSec, 0),
    throughputPixPerSec: safeNumber(job.throughputPixPerSec, 0),
    throughputRaysPerSec: safeNumber(job.throughputRaysPerSec, 0),
    pixelCount: safeNumber(job.pixelCount, 0),
    rayCount: safeNumber(job.rayCount, 0),
    cameraSpp: safeNumber(job.cameraSpp, 1),
    donePixels: safeNumber(job.donePixels, 0),
    doneRays: safeNumber(job.doneRays, 0),
    code: job.code ?? null,
    outputFile: job.outputFile || null,
    previewFile: job.previewFile || null,
    fallbackUsed: !!job.fallbackUsed,
    warnings: cloneTextArray(job.warnings, 40),
    logsTail: cloneTextArray(job.logsTail, 80),
  };
}

function hydrateJobFromState(raw: Partial<Job> | undefined, defaultStatus: Job['status'] = 'queued') {
  if (!raw || typeof raw !== 'object') return null;
  const id = safeNumber(raw.id, 0);
  if (!Number.isFinite(id) || id <= 0) return null;
  const kind = raw.kind === 'colorize' ? 'colorize' : 'render';
  const backend = String(raw.backend || 'cpu');
  const binary = isKnownBinary(raw.binary) ? raw.binary : resolveBinary(backend);
  if (!binary || !fs.existsSync(binary)) return null;

  const job: Job = {
    id: Math.floor(id),
    kind,
    status: raw.status || defaultStatus,
    resolution: String(raw.resolution || 'unknown'),
    backend,
    chart: raw.chart || 'ks',
    binary,
    args: Array.isArray(raw.args) ? raw.args.map(v => String(v)) : [],
    createdAt: raw.createdAt || nowIso(),
    startedAt: raw.startedAt || null,
    finishedAt: raw.finishedAt || null,
    progressPct: safeNumber(raw.progressPct, 0),
    elapsedSec: safeNumber(raw.elapsedSec, 0),
    etaSec: safeNumber(raw.etaSec, 0),
    etaSmoothedSec: safeNumber(raw.etaSmoothedSec, 0),
    throughputPixPerSec: safeNumber(raw.throughputPixPerSec, 0),
    throughputRaysPerSec: safeNumber(raw.throughputRaysPerSec, 0),
    pixelCount: safeNumber(raw.pixelCount, 0),
    rayCount: safeNumber(raw.rayCount, 0),
    cameraSpp: Math.max(1, Math.floor(safeNumber(raw.cameraSpp, 1))),
    donePixels: safeNumber(raw.donePixels, 0),
    doneRays: safeNumber(raw.doneRays, 0),
    code: raw.code ?? null,
    outputFile: raw.outputFile || null,
    previewFile: raw.previewFile || null,
    fallbackUsed: !!raw.fallbackUsed,
    warnings: cloneTextArray(raw.warnings, 40),
    logsTail: cloneTextArray(raw.logsTail, 80),
  };
  if (job.kind === 'render' && (!job.pixelCount || !Number.isFinite(job.pixelCount) || job.pixelCount <= 0)) {
    attachRenderMetrics(job);
  }
  return job;
}

function persistQueueState() {
  const payload = {
    version: QUEUE_STATE_VERSION,
    savedAt: nowIso(),
    nextJobId,
    active: activeJob ? serializeJobForState(activeJob) : null,
    queued: queuedJobs.map(j => serializeJobForState(j)).filter(Boolean),
    recent: recentJobs.map(j => serializeJobForState(j)).filter(Boolean),
  };
  try {
    fs.writeFileSync(QUEUE_STATE_FILE, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
  } catch (err) {
    console.warn(`[queue] cannot persist state: ${(err instanceof Error ? err.message : String(err))}`);
  }
}

function loadQueueState() {
  if (!fs.existsSync(QUEUE_STATE_FILE)) return;
  try {
    const raw: {nextJobId?: number; queued?: Partial<Job>[]; recent?: Partial<Job>[]; active?: Partial<Job>} = JSON.parse(fs.readFileSync(QUEUE_STATE_FILE, 'utf8'));
    const queued = Array.isArray(raw?.queued) ? raw.queued.map(v => hydrateJobFromState(v, 'queued')).filter(item => item !== null) : [];
    const recent = Array.isArray(raw?.recent) ? raw.recent.map(v => hydrateJobFromState(v, 'done')).filter(item => item !== null) : [];
    const restoredActive = hydrateJobFromState(raw?.active, 'running');
    queuedJobs = queued.map(j => ({ ...j, status: 'queued' }));
    recentJobs = recent.slice(0, MAX_RECENT_JOBS);
    if (restoredActive) {
      restoredActive.status = 'cancelled';
      restoredActive.finishedAt = nowIso();
      restoredActive.code = null;
      restoredActive.warnings = [...(restoredActive.warnings || []), 'Recovered after restart: previous active job marked as cancelled'];
      rememberRecentJob(restoredActive);
    }
    const maxSeenId = [0, ...queuedJobs.map(j => j.id), ...recentJobs.map(j => j.id)].reduce((acc, v) => Math.max(acc, safeNumber(v, 0)), 0);
    const loadedNext = Math.floor(safeNumber(raw?.nextJobId, 1));
    nextJobId = Math.max(maxSeenId + 1, loadedNext, 1);
  } catch (err) {
    console.warn(`[queue] cannot load state file: ${(err instanceof Error ? err.message : String(err))}`);
  }
}

function startProgressHeartbeat(job: Job) {
  if (!job) return;
  job.startedAtSec = nowSeconds();
  job.hasRealProgress = false;
  job.heartbeat = setInterval(() => {
    if (!activeJob || activeJob !== job || job.status !== 'running') return;
    if (job.hasRealProgress) return;
    const elapsed = Math.max(0, nowSeconds() - (job.startedAtSec ?? nowSeconds()));
    job.elapsedSec = elapsed;
    // Heartbeat progress: elapsed-only update (UI can show indeterminate bar).
    broadcast({
      type: 'progress',
      elapsed,
      etaSmoothed: job.etaSmoothedSec || 0,
      throughputPixPerSec: job.throughputPixPerSec || 0,
      throughputRaysPerSec: job.throughputRaysPerSec || 0,
      pixelCount: job.pixelCount || 0,
      rayCount: job.rayCount || 0,
      donePixels: job.donePixels || 0,
      doneRays: job.doneRays || 0,
      jobId: job.id,
    });
    broadcastQueueSnapshot();
  }, 1000);
}

function stopProgressHeartbeat(job: Job) {
  if (!job || !job.heartbeat) return;
  clearInterval(job.heartbeat);
  job.heartbeat = null;
}

function broadcast(data: WsMessage) {
  const msg = JSON.stringify(data);
  wss.clients.forEach(c => { if (c.readyState === WebSocket.OPEN) c.send(msg); });
}

function tailLines(text: string, keep = 80) {
  const lines = String(text || '').split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (lines.length <= keep) return lines;
  return lines.slice(lines.length - keep);
}

function buildQueueSnapshot(): QueueStateResponse {
  const serialize = (j: Job, queueIndex: number | null = null) => ({
    id: j.id,
    kind: j.kind,
    status: j.status,
    resolution: j.resolution || 'unknown',
    backend: j.backend || 'cpu',
    chart: j.chart || 'ks',
    createdAt: j.createdAt,
    startedAt: j.startedAt || null,
    finishedAt: j.finishedAt || null,
    progressPct: Number.isFinite(j.progressPct) ? j.progressPct : 0,
    elapsedSec: Number.isFinite(j.elapsedSec) ? j.elapsedSec : 0,
    etaSec: Number.isFinite(j.etaSec) ? j.etaSec : 0,
    etaSmoothedSec: Number.isFinite(j.etaSmoothedSec) ? j.etaSmoothedSec : 0,
    throughputPixPerSec: Number.isFinite(j.throughputPixPerSec) ? j.throughputPixPerSec : 0,
    throughputRaysPerSec: Number.isFinite(j.throughputRaysPerSec) ? j.throughputRaysPerSec : 0,
    pixelCount: Number.isFinite(j.pixelCount) ? j.pixelCount : 0,
    rayCount: Number.isFinite(j.rayCount) ? j.rayCount : 0,
    cameraSpp: Number.isFinite(j.cameraSpp) ? j.cameraSpp : 1,
    donePixels: Number.isFinite(j.donePixels) ? j.donePixels : 0,
    doneRays: Number.isFinite(j.doneRays) ? j.doneRays : 0,
    code: j.code ?? null,
    outputFile: j.outputFile || null,
    previewFile: j.previewFile || null,
    queueIndex,
    fallbackUsed: !!j.fallbackUsed,
    warnings: Array.isArray(j.warnings) ? j.warnings.slice(-8) : [],
    logsTail: Array.isArray(j.logsTail) ? j.logsTail.slice(-8) : [],
  });

  return {
    active: activeJob ? serialize(activeJob) : null,
    queued: queuedJobs.map((j, idx) => serialize(j, idx + 1)),
    recent: recentJobs.map(j => serialize(j)),
  };
}

function broadcastQueueSnapshot() {
  broadcast({ type: 'queue_state', ...buildQueueSnapshot() });
}

function rememberRecentJob(job: Job) {
  recentJobs.unshift({
    ...job,
    logsTail: Array.isArray(job.logsTail) ? job.logsTail.slice(-80) : [],
    warnings: Array.isArray(job.warnings) ? job.warnings.slice(-40) : [],
  });
  if (recentJobs.length > MAX_RECENT_JOBS) {
    recentJobs = recentJobs.slice(0, MAX_RECENT_JOBS);
  }
  persistQueueState();
}

function extractSavedFileFromStdoutChunk(chunkText: string) {
  const m = String(chunkText || '').match(/Saved:\s+(.+\.(png|mp4))/i);
  if (!m) return null;
  return path.basename(m[1].trim());
}

function markFallbackFromLine(job: Job, chunk: string) {
  // Every render prints the option's state, the elliptic solver what it may do,
  // and a summary that can be zero: none of these is a fallback that happened.
  const found = String(chunk || '').split('\n').map(line => line.trim()).filter(line =>
    /fallback/i.test(line) &&
    !/^Mode: |fallback to chart-native|fallback summary: 0\//.test(line));
  if (!found.length) return;
  job.fallbackUsed = true;
  job.warnings = [...(job.warnings ?? []), ...found].slice(-40);
}

function stripArgWithValue(args: string[], flag: string, valueCount = 1) {
  const skip = Math.max(0, Math.floor(Number(valueCount) || 0));
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === flag) {
      i += skip;
      continue;
    }
    out.push(args[i]);
  }
  return out;
}

function parseProgressFromChunk(job: Job, chunkText: string) {
  if (!job || !chunkText) return;
  // Render progress is printed with carriage-return updates; chunks can split
  // in the middle of a progress line. Keep a rolling buffer and parse matches
  // across chunk boundaries.
  const prev = typeof job.stderrCarry === 'string' ? job.stderrCarry : '';
  const merged = `${prev}${String(chunkText)}`;
  job.stderrCarry = merged.slice(-1024);

  const progressRe = /\]\s+(\d+)%\s+([\d.]+)s elapsed,\s+([\d.]+)s ETA/g;
  let m;
  let last = null;
  while ((m = progressRe.exec(merged)) !== null) {
    last = m;
  }
  if (!last) return;

  job.hasRealProgress = true;
  updateDerivedProgress(
    job,
    parseInt(last[1], 10),
    parseFloat(last[2]),
    parseFloat(last[3])
  );
  broadcast({
    type: 'progress',
    pct: job.progressPct,
    elapsed: job.elapsedSec,
    eta: job.etaSec,
    etaSmoothed: job.etaSmoothedSec,
    throughputPixPerSec: job.throughputPixPerSec,
    throughputRaysPerSec: job.throughputRaysPerSec,
    pixelCount: job.pixelCount,
    rayCount: job.rayCount,
    donePixels: job.donePixels,
    doneRays: job.doneRays,
    jobId: job.id,
  });
  broadcastQueueSnapshot();
  persistQueueState();
}

function runAuxPreviewJob(job: Job) {
  if (!job || job.kind !== 'render' || !job.binary || !Array.isArray(job.args)) return;
  if (job.args.includes('--anim')) return;

  let previewArgs = job.args.slice();
  ['--4k', '--2k', '--720p', '--hd', '--preview'].forEach(flag => {
    previewArgs = previewArgs.filter(a => a !== flag);
  });
  previewArgs = stripArgWithValue(previewArgs, '--custom-res', 2);
  previewArgs = stripArgWithValue(previewArgs, '--camera-spp');
  previewArgs = stripArgWithValue(previewArgs, '--geo-file');
  // Strip bundle-mode flags from the aux preview: it runs single-ray for instant feedback.
  previewArgs = previewArgs.filter(a => a !== '--bundles' && a !== '--anti-fireflies');
  previewArgs.push('--preview', '--camera-spp', '1');

  const p = spawn(job.binary, previewArgs, { cwd: ROOT });
  job.previewProc = p;
  p.on('close', () => {
    if (job.previewProc === p) job.previewProc = null;
  });
  p.stdout.on('data', chunk => {
    const line = chunk.toString();
    const saved = extractSavedFileFromStdoutChunk(line);
    if (saved) {
      const src = path.join(OUT_DIR, saved);
      const ext = path.extname(saved).toLowerCase() || '.png';
      const stableName = `job_${job.id}_preview${ext}`;
      const dst = path.join(THUMB_DIR, stableName);
      try {
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, dst);
          fs.unlinkSync(src);
          job.previewFile = stableName;
        } else {
          job.previewFile = saved;
        }
      } catch {
        job.previewFile = saved;
      }
      broadcast({ type: 'job_preview', jobId: job.id, file: job.previewFile });
      broadcastQueueSnapshot();
      persistQueueState();
    }
  });
  p.on('error', () => {
    if (job.previewProc === p) job.previewProc = null;
    // Non-blocking helper process: ignore errors.
  });
}

function startNextQueuedJob() {
  if (activeJob || queuedJobs.length === 0) return;
  const job = queuedJobs.shift();
  if (!job) return;
  attachRenderMetrics(job);

  job.status = 'running';
  job.startedAt = new Date().toISOString();
  job.startedAtSec = nowSeconds();
  job.hasRealProgress = false;
  job.progressPct = 0;
  job.elapsedSec = 0;
  job.etaSec = 0;
  job.etaSmoothedSec = 0;
  job.throughputPixPerSec = 0;
  job.throughputRaysPerSec = 0;
  job.donePixels = 0;
  job.doneRays = 0;
  job.logsTail = [];
  job.warnings = [];
  job.fallbackUsed = false;
  job.stderrCarry = '';
  job.previewProc = null;

  const proc = spawn(job.binary, job.args, { cwd: ROOT });
  job.proc = proc;
  activeJob = job;
  startProgressHeartbeat(job);

  broadcast({ type: 'start', args: job.args, resolution: job.resolution, jobId: job.id });
  broadcastQueueSnapshot();
  persistQueueState();
  runAuxPreviewJob(job);

  proc.stdout.on('data', chunk => {
    const line = chunk.toString();
    parseProgressFromChunk(job, line);
    broadcast({ type: 'stdout', line, jobId: job.id });
    const saved = extractSavedFileFromStdoutChunk(line);
    if (saved) {
      job.outputFile = saved;
    }
    markFallbackFromLine(job, line);
    const tail = tailLines(line, 12);
    if (tail.length > 0) {
      job.logsTail = [...(job.logsTail || []), ...tail].slice(-80);
    }
  });

  proc.stderr.on('data', chunk => {
    const raw = chunk.toString();
    parseProgressFromChunk(job, raw);
    markFallbackFromLine(job, raw);
    const tail = tailLines(raw, 12);
    if (tail.length > 0) {
      job.logsTail = [...(job.logsTail || []), ...tail].slice(-80);
    }
  });

  proc.on('close', code => {
    stopProgressHeartbeat(job);
    const wasCancelled = !!job.cancelRequested;
    job.finishedAt = new Date().toISOString();
    job.code = code;
    job.status = wasCancelled ? 'cancelled' : (code === 0 ? 'done' : 'failed');
    if (job.previewProc && !job.previewProc.killed) {
      try { job.previewProc.kill('SIGTERM'); } catch {}
    }
    job.previewProc = null;
    if (!job.outputFile && code === 0) {
      job.outputFile = latestOutputFile();
    }
    rememberRecentJob(job);

    broadcast({ type: 'done', code, file: job.outputFile || null, jobId: job.id });
    activeJob = null;
    persistQueueState();
    broadcastQueueSnapshot();
    startNextQueuedJob();
  });
}

function enqueueJob(job: JobInput) {
  const next: Job = {
    ...job,
    id: nextJobId++,
    createdAt: new Date().toISOString(),
    status: 'queued',
    progressPct: 0,
    elapsedSec: 0,
    etaSec: 0,
    logsTail: [],
    warnings: [],
    fallbackUsed: false,
  };
  attachRenderMetrics(next);
  queuedJobs.push(next);
  persistQueueState();
  broadcastQueueSnapshot();
  startNextQueuedJob();
  return next;
}

function findRecentJobById(jobId: number) {
  return recentJobs.find(j => j.id === jobId) || null;
}

function enqueueFromRecentJobId(jobId: number) {
  const source = findRecentJobById(jobId);
  if (!source) {
    return { error: `Recent job ${jobId} not found`, code: 404 };
  }
  const backend = String(source.backend || 'cpu');
  const binary = isKnownBinary(source.binary) ? source.binary : resolveBinary(backend);
  if (!binary || !fs.existsSync(binary)) {
    return { error: `Binary unavailable for backend ${backend}`, code: 503 };
  }
  const args = rewriteCloneArgs(source.kind, source.args);
  if (!Array.isArray(args) || args.length === 0) {
    return { error: `Recent job ${jobId} has no reproducible arguments`, code: 400 };
  }
  const enqueued = enqueueJob({
    kind: source.kind === 'colorize' ? 'colorize' : 'render',
    binary,
    args,
    resolution: source.resolution || 'unknown',
    backend,
    chart: source.chart || 'ks',
    clonedFromId: source.id,
  });
  return { enqueued, source };
}

function latestOutputFile() {
  return fs.readdirSync(OUT_DIR)
    .filter(f => /\.(png|mp4)$/.test(f))
    .map(f => ({ f, t: fs.statSync(path.join(OUT_DIR, f)).mtime }))
    .sort((a, b) => b.t.getTime() - a.t.getTime())[0]?.f ?? null;
}

function toBoundedInt(value: unknown, fallback: number, min: number, max: number) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, Math.floor(parsed)));
}

function parseDateYmd(value: unknown, endOfDay = false) {
  if (typeof value !== 'string') return null;
  const m = value.trim().match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return null;
  const year = Number(m[1]);
  const monthIdx = Number(m[2]) - 1;
  const day = Number(m[3]);
  const hour = endOfDay ? 23 : 0;
  const minute = endOfDay ? 59 : 0;
  const second = endOfDay ? 59 : 0;
  const ms = endOfDay ? 999 : 0;
  return new Date(Date.UTC(year, monthIdx, day, hour, minute, second, ms));
}

function parseRenderMeta(fileName: string) {
  const lower = String(fileName || '').toLowerCase();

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

  let backend = 'unknown';
  if (lower.includes('gpu-metal')) backend = 'metal';
  else if (lower.includes('gpu-cuda')) backend = 'cuda';
  else if (lower.includes('_cpu_') || lower.endsWith('_cpu.png') || lower.includes('_cpu-')) backend = 'cpu';

  let chart = 'unknown';
  if (lower.includes('_gks-') || lower.includes('_gks_')) chart = 'gks';
  else if (lower.includes('_ks-') || lower.includes('_ks_')) chart = 'ks';
  else if (lower.includes('_bl-') || lower.includes('_bl_')) chart = 'bl';

  let rayMode = 'single_ray';
  if (lower.includes('ray-bundle') || lower.includes('ray_bundle') || lower.includes('bundles')) {
    rayMode = 'ray_bundle';
  }

  let solver = 'standard';
  if (lower.includes('elliptic-closed') || lower.includes('elliptic_closed')) solver = 'elliptic_closed';
  else if (lower.includes('semi-analytic') || lower.includes('semi_analytic')) solver = 'semi_analytic';

  return { resolution, backend, chart, rayMode, solver };
}

function normalizeTypeToken(type: unknown) {
  return String(type || '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, '_')
    .replace(/-/g, '_');
}

function normalizeResolutionToken(value: unknown) {
  const raw = String(value || '').trim();
  const lower = raw.toLowerCase();
  if (!raw || lower === 'all') return 'all';
  if (lower === '16k') return '16K';
  if (lower === '8k') return '8K';
  if (lower === '4k') return '4K';
  if (lower === '2k') return '2K';
  if (lower === '1080p') return '1080p';
  if (lower === '720p') return '720p';
  if (lower === '512p') return '512p';
  if (lower === '480p' || lower === 'hd') return '480p';
  if (lower === '256p') return '256p';
  if (lower === '144p') return '144p';
  if (lower === 'custom') return 'custom';
  return raw;
}

function matchesTypeFilter(meta: ReturnType<typeof parseRenderMeta>, typeToken: string) {
  if (!typeToken || typeToken === 'all') return true;
  if (meta.backend === typeToken || meta.chart === typeToken || meta.rayMode === typeToken || meta.solver === typeToken) {
    return true;
  }
  if (typeToken === 'raybundle' || typeToken === 'bundle' || typeToken === 'raybundles') {
    return meta.rayMode === 'ray_bundle';
  }
  if (typeToken === 'single' || typeToken === 'single_ray' || typeToken === 'single_rays') {
    return meta.rayMode === 'single_ray';
  }
  if (typeToken === 'rk4' || typeToken === 'standard_rk' || typeToken === 'standard_rk4') {
    return meta.solver === 'standard';
  }
  return false;
}

function safeOutputFilePath(fileName: string) {
  const raw = String(fileName || '');
  const base = path.basename(raw);
  if (!base || base !== raw) return null;
  if (!/\.(png|jpg|jpeg|mp4)$/i.test(base)) return null;
  return path.join(OUT_DIR, base);
}

function ensureRenderThumbnail(sourceFilePath: string, sourceName: string, widthPx: number) {
  const parsed = path.parse(sourceName);
  const thumbName = `${parsed.name}_w${widthPx}.jpg`;
  const thumbPath = path.join(THUMB_DIR, thumbName);
  try {
    const srcStat = fs.statSync(sourceFilePath);
    if (fs.existsSync(thumbPath)) {
      const thumbStat = fs.statSync(thumbPath);
      if (thumbStat.mtimeMs >= srcStat.mtimeMs) {
        return thumbPath;
      }
    }
  } catch {
    return null;
  }

  if (process.platform === 'darwin') {
    const out = spawnSync(
      'sips',
      ['-s', 'format', 'jpeg', '-Z', String(widthPx), sourceFilePath, '--out', thumbPath],
      { stdio: 'ignore' }
    );
    if (out.status === 0 && fs.existsSync(thumbPath)) return thumbPath;
  }
  return null;
}

loadQueueState();

// ── Nav bake runner ───────────────────────────────────────────
async function runNavBake(job: Bake) {
  // CPU binary (OpenMP) is ~70× faster than Metal for small bake frames (160×90).
  const navBinary = BINARY_CPU || BINARY_METAL;
  if (!navBinary) {
    broadcast({ type: 'nav_bake_error', error: 'no binary available' });
    navBakeJob = null;
    return;
  }

  // Build static args (everything except --theta / --phi which go via stdin)
  const staticMsg = { ...job.renderParams, theta: 0, phi: 0 };
  const allArgs = buildNavArgs(staticMsg);
  // Remove --theta and --phi from args (sent per-frame via stdin instead)
  const thetaIdx = allArgs.indexOf('--theta');
  if (thetaIdx >= 0) allArgs.splice(thetaIdx, 2);
  const phiIdx = allArgs.indexOf('--phi');
  if (phiIdx >= 0) allArgs.splice(phiIdx, 2);
  allArgs.push('--bake-mode');

  const proc = spawn(navBinary, allArgs, { cwd: ROOT, stdio: ['pipe', 'pipe', 'ignore'] });
  job.currentProc = proc;

  let stdoutBuf = '';

  const processNextFrame = (frameIdx: number) => {
    return new Promise<void>((resolve) => {
      if (frameIdx >= job.frames.length || job.cancelled) {
        proc.stdin.end();
        resolve();
        return;
      }
      const frame = job.frames[frameIdx];

      const onData = (chunk: Buffer) => {
        stdoutBuf += chunk.toString();
        const lines = stdoutBuf.split('\n');
        stdoutBuf = lines.pop() ?? ''; // keep incomplete line
        for (const line of lines) {
          const m = line.match(/Saved:\s+(\S+\.png)/i);
          if (m) {
            proc.stdout.removeListener('data', onData);
            const fullPath = path.isAbsolute(m[1]) ? m[1] : path.join(ROOT, m[1]);
            if (fs.existsSync(fullPath)) {
              try { fs.renameSync(fullPath, path.join(job.bakeDir, frame.file)); } catch {}
            }
            job.done++;
            broadcast({ type: 'nav_bake_progress', bakeId: job.id, done: job.done, total: job.total });
            resolve();
          }
        }
      };
      proc.stdout.on('data', onData);
      proc.stdin.write(`${frame.theta} ${frame.phi}\n`);
    });
  };

  // Process frames sequentially
  for (let i = 0; i < job.frames.length && !job.cancelled; i++) {
    await processNextFrame(i);
  }

  if (!proc.stdin.destroyed) proc.stdin.end();
  await new Promise(resolve => proc.on('close', resolve));

  navBakeJob = null;
  if (!job.cancelled) {
    broadcast({ type: 'nav_bake_done', bakeId: job.id, total: job.total });
  }
}

// ── Navigate helper ───────────────────────────────────────────
function buildNavArgs(msg: Partial<RenderParams>) {
  // 320×180 for fast interactive preview
  const args = ['--custom-res', '320', '180', '--ks', '--solver-mode', 'standard',
                '--intersection-hermite'];
  const theta = Number(msg.theta);
  const phi   = Number(msg.phi);
  if (Number.isFinite(theta)) args.push('--theta', String(theta));
  if (Number.isFinite(phi))   args.push('--phi',   String(phi));
  const a = Number(msg.a);
  if (Number.isFinite(a))     args.push('--a', String(a));
  // Fixed sense of the disk's orbit (+1 / -1); absent = corotating (legacy).
  const sense = Number(msg.disk_sense);
  if (sense === 1 || sense === -1) args.push('--disk-sense', String(sense));
  const diskOut = Number(msg.disk_out);
  if (Number.isFinite(diskOut) && diskOut > 0) args.push('--disk-out', String(diskOut));
  const rObs = Number(msg.r_obs);
  if (Number.isFinite(rObs) && rObs > 0) args.push('--r-obs', String(rObs));
  const fov = Number(msg.fov);
  if (Number.isFinite(fov) && fov > 0) args.push('--fov', String(fov));

  const palette = String(msg.disk_palette || 'blackbody');
  if (palette === 'interstellar') {
    args.push('--disk-interstellar');
    const p = Number(msg.interstellar_p);
    if (Number.isFinite(p)) args.push('--disk-interstellar-p', String(p));
  } else if (palette === 'stratified') {
    args.push('--disk-stratified');
  } else if (palette === 'radio') {
    args.push('--disk-radio');
  }

  const brightness = Number(msg.disk_brightness);
  if (Number.isFinite(brightness) && brightness > 0)
    args.push('--disk-brightness', String(brightness));

  if (msg.doppler_enabled === true)  args.push('--doppler');
  else if (msg.doppler_enabled === false) args.push('--no-doppler');

  if (msg.radial_term_zero_torque === true) args.push('--radial-term-zero-torque');

  const bg = typeof msg.background === 'string' ? msg.background.trim() : '';
  if (bg && bg !== 'none') {
    const bgPath = path.join(ASSETS_DIR, bg);
    if (fs.existsSync(bgPath)) {
      args.push('--bg', bgPath);
      if (msg.bg_mirror === true) args.push('--bg-mirror');
      const skyExp = Number(msg.sky_exposure);
      if (/\.hdr$/i.test(bg) && Number.isFinite(skyExp) && skyExp > 0)
        args.push('--sky-exposure', String(skyExp));
    }
  }
  return args;
}

// ── WebSocket ─────────────────────────────────────────────────
wss.on('connection', ws => {
  // Send current job status on connect
  if (activeJob) {
    ws.send(JSON.stringify({ type: 'status', running: true }));
  } else {
    ws.send(JSON.stringify({ type: 'status', running: false }));
  }
  ws.send(JSON.stringify({ type: 'queue_state', ...buildQueueSnapshot() }));

  // ── Per-connection navigate state ─────────────────────────
  let navProc: ChildProcess | null = null;
  let navDebounce: NodeJS.Timeout | null = null;

  ws.on('message', raw => {
    let msg;
    try { msg = JSON.parse(String(raw)); } catch { return; }

    if (msg.type === 'navigate') {
      if (navDebounce) { clearTimeout(navDebounce); navDebounce = null; }
      if (navProc)     { try { navProc.kill('SIGTERM'); } catch {} navProc = null; }

      navDebounce = setTimeout(() => {
        navDebounce = null;
        const navBinary = BINARY_CPU || BINARY_METAL;
        if (!navBinary) {
          if (ws.readyState === WebSocket.OPEN)
            ws.send(JSON.stringify({ type: 'nav_error', error: 'no binary available' }));
          return;
        }

        const args = buildNavArgs(msg);
        const proc = spawn(navBinary, args, { cwd: ROOT });
        navProc = proc;

        let savedFile: string | null = null;
        proc.stdout.on('data', chunk => {
          const m = chunk.toString().match(/Saved:\s+(\S+\.png)/i);
          if (m) savedFile = m[1].trim();
        });

        proc.on('close', code => {
          if (navProc === proc) navProc = null;
          if (code !== 0 || !savedFile) return;
          const fullPath = path.isAbsolute(savedFile)
            ? savedFile : path.join(ROOT, savedFile);
          if (!fs.existsSync(fullPath)) return;
          try {
            const buf = fs.readFileSync(fullPath);
            const dataUrl = 'data:image/png;base64,' + buf.toString('base64');
            if (ws.readyState === WebSocket.OPEN)
              ws.send(JSON.stringify({ type: 'nav_frame', dataUrl }));
            fs.unlinkSync(fullPath);
          } catch (err) {
            console.warn('[nav] read/send error:', (err instanceof Error ? err.message : String(err)));
          }
        });

        proc.on('error', err => {
          if (navProc === proc) navProc = null;
          console.warn('[nav] spawn error:', (err instanceof Error ? err.message : String(err)));
        });
      }, 50);
    }
  });

  ws.on('close', () => {
    if (navDebounce) { clearTimeout(navDebounce); navDebounce = null; }
    if (navProc) { try { navProc.kill('SIGTERM'); } catch {} navProc = null; }
  });
});

// One version number for everything: the one CMake stamps on the binary.
function projectVersion(): string | undefined {
  try {
    return /project\(KerrTracer VERSION (\S+)/.exec(
      fs.readFileSync(path.join(ROOT, 'CMakeLists.txt'), 'utf8'))?.[1];
  } catch { return undefined; }
}

// ── GET /api/info ─────────────────────────────────────────────
app.get('/api/info', (req, res) => {
  const backgrounds = fs.readdirSync(ASSETS_DIR)
    .filter(f => /\.(jpg|jpeg|png|hdr)$/i.test(f))
    .sort((a, b) => {
      if (a === DEFAULT_BACKGROUND) return -1;
      if (b === DEFAULT_BACKGROUND) return 1;
      return a.localeCompare(b);
    });

  const payload: ApiInfo = {
    resolutions: Object.keys(RESOLUTIONS),
    resolutionSizes: RESOLUTIONS,
    maxVideoWidth: MAX_VIDEO_WIDTH,
    backgrounds,
    backends: availableBackends(),
    version: projectVersion(),
  };
  res.json(payload);
});

// ── GET /api/status ───────────────────────────────────────────
app.get('/api/status', (req, res) => {
  const payload: ApiStatus = {
    running: !!activeJob,
    startedAtSec: activeJob?.startedAtSec ?? null,
    lastFile: latestOutputFile(),
    activeJobId: activeJob?.id ?? null,
    queuedCount: queuedJobs.length,
    recentCount: recentJobs.length,
  };
  res.json(payload);
});

// ── GET /api/queue ────────────────────────────────────────────
app.get('/api/queue', (req, res) => {
  res.json(buildQueueSnapshot());
});

// ── GET /api/renders ─────────────────────────────────────────
app.get('/api/renders', (req, res) => {
  const q = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
  const resolutionFilter = normalizeResolutionToken(req.query.resolution);
  const backendFilter = typeof req.query.backend === 'string'
    ? req.query.backend.trim().toLowerCase()
    : 'all';
  const chartFilter = typeof req.query.chart === 'string'
    ? req.query.chart.trim().toLowerCase()
    : 'all';
  const typeToken = normalizeTypeToken(req.query.type);
  const fromDate = parseDateYmd(req.query.from, false);
  const toDate = parseDateYmd(req.query.to, true);
  const limit = toBoundedInt(req.query.limit, 10, 1, 2000);
  const page = toBoundedInt(req.query.page, 1, 1, 1000000);
  const pageSize = toBoundedInt(req.query.page_size ?? req.query.pageSize, limit, 1, 200);
  const includeTotal = String(req.query.include_total ?? req.query.includeTotal ?? '') === '1'
    || req.query.page !== undefined
    || req.query.page_size !== undefined
    || req.query.pageSize !== undefined;

  let files = fs.readdirSync(OUT_DIR)
    .filter(f => /\.png$/.test(f))
    .map(f => {
      const stat = fs.statSync(path.join(OUT_DIR, f));
      return {
        name: f,
        size: stat.size,
        mtime: stat.mtime.toISOString(),
        mtimeMs: stat.mtime.getTime(),
        meta: parseRenderMeta(f),
      };
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs);

  files = files.filter(f => {
    if (q && !f.name.toLowerCase().includes(q)) return false;
    if (resolutionFilter !== 'all') {
      if (resolutionFilter === 'custom') {
        if (f.meta.resolution !== 'custom') return false;
      } else if (f.meta.resolution !== resolutionFilter) {
        return false;
      }
    }
    if (backendFilter !== 'all' && f.meta.backend !== backendFilter) return false;
    if (chartFilter !== 'all' && f.meta.chart !== chartFilter) return false;
    if (!matchesTypeFilter(f.meta, typeToken)) return false;
    if (fromDate && f.mtimeMs < fromDate.getTime()) return false;
    if (toDate && f.mtimeMs > toDate.getTime()) return false;
    return true;
  });

  if (!includeTotal) {
    files = files.slice(0, limit);
    const payload = files.map(({ mtimeMs, ...rest }) => rest);
    return res.json(payload);
  }

  const total = files.length;
  const start = (page - 1) * pageSize;
  const items = files.slice(start, start + pageSize).map(({ mtimeMs, ...rest }) => rest);
  return res.json({
    items,
    total,
    page,
    pageSize,
    totalPages: Math.max(1, Math.ceil(total / pageSize)),
    hasNext: start + pageSize < total,
    hasPrev: page > 1,
  });
});

// ── GET /api/renders/:file ────────────────────────────────────
app.get('/api/renders/:file', (req, res) => {
  const file = safeOutputFilePath(req.params.file);
  if (!file || !fs.existsSync(file)) return res.sendStatus(404);
  res.sendFile(file);
});

// ── GET /api/renders-thumb/:file ─────────────────────────────
app.get('/api/renders-thumb/:file', (req, res) => {
  const source = safeOutputFilePath(req.params.file);
  if (!source || !fs.existsSync(source)) return res.sendStatus(404);
  const sourceName = path.basename(source);
  const wRaw = Number(req.query.w);
  const width = Number.isFinite(wRaw) ? Math.max(64, Math.min(1024, Math.floor(wRaw))) : 360;
  const thumb = ensureRenderThumbnail(source, sourceName, width);
  // Short cache: thumbnails are regenerated when source mtime changes.
  res.setHeader('Cache-Control', 'public, max-age=60');
  if (thumb && fs.existsSync(thumb)) return res.sendFile(thumb);
  // Fallback path (e.g. non-macOS): serve original render.
  return res.sendFile(source);
});

// ── GET /api/live-preview/:file ───────────────────────────────
app.get('/api/live-preview/:file', (req, res) => {
  const base = path.basename(String(req.params.file || ''));
  if (!base || base !== req.params.file) return res.sendStatus(404);
  if (!/\.(png|jpg|jpeg)$/i.test(base)) return res.sendStatus(404);
  const file = path.join(THUMB_DIR, base);
  if (!fs.existsSync(file)) return res.sendStatus(404);
  res.setHeader('Cache-Control', 'no-cache');
  return res.sendFile(file);
});

// ── GET /api/geo-files ────────────────────────────────────────
app.get('/api/geo-files', (req, res) => {
  const files = fs.readdirSync(OUT_DIR)
    .filter(f => f.endsWith('.kgeo'))
    .map(f => {
      const stat = fs.statSync(path.join(OUT_DIR, f));
      return { name: f, size: stat.size, mtime: stat.mtime };
    })
    .sort((a, b) => b.mtime.getTime() - a.mtime.getTime());
  res.json(files);
});

// ── POST /api/colorize ────────────────────────────────────────
app.post('/api/colorize', (req, res) => {
  const { geoFile, exposure, gamma, tempScale } = req.body;
  if (!geoFile) return res.status(400).json({ error: 'geoFile required' });

  const geoPath = path.join(OUT_DIR, geoFile);
  if (!fs.existsSync(geoPath)) return res.status(404).json({ error: 'geo file not found' });

  const args = ['--color-only', geoPath];
  if (exposure  !== undefined) args.push('--exposure',   String(exposure));
  if (gamma     !== undefined) args.push('--gamma',      String(gamma));
  if (tempScale !== undefined) args.push('--temp-scale', String(tempScale));

  const binary = resolveBinary('cpu');
  if (!binary || !fs.existsSync(binary)) {
    return res.status(503).json({ error: 'No renderer binary found for colorize' });
  }
  const enqueued = enqueueJob({
    kind: 'colorize',
    binary,
    args,
    resolution: 'recolor',
    backend: 'cpu',
    chart: 'ks',
  });
  const queuePosition = activeJob && activeJob.id === enqueued.id
    ? 0
    : queuedJobs.findIndex(j => j.id === enqueued.id) + 1;
  res.json({
    status: queuePosition === 0 ? 'started' : 'queued',
    jobId: enqueued.id,
    queuePosition,
    args,
  } satisfies EnqueueResponse);
});

// ── POST /api/render ──────────────────────────────────────────
app.post('/api/render', (req, res) => {
  if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
    return res.status(400).json({ error: 'Expected render options as a JSON object' });
  }
  const p: Partial<RenderParams> = req.body;
  const binary = resolveBinary(p.backend || 'cpu');
  if (!binary || !fs.existsSync(binary)) {
    return res.status(503).json({ error: `No renderer binary for backend ${p.backend || 'cpu'}` });
  }

  // Build argv
  const args = [];

  // Resolution
  const res_key = p.resolution || '720p';
  const dim = RESOLUTIONS[res_key] || RESOLUTIONS['720p'];
  if (p.anim && dim.w > MAX_VIDEO_WIDTH) {
    return res.status(400).json({ error: `Un video arriva al massimo a 4K: ${res_key} è per le singole immagini` });
  }

  // Map resolution to flags
  if      (res_key === '480p')  args.push('--hd');
  else if (res_key === '720p')  args.push('--720p');
  else if (res_key === '144p' || res_key === '256p' || res_key === '512p' || res_key === '8K' || res_key === '16K') {
    args.push('--custom-res', String(dim.w), String(dim.h));
  } else if (res_key === '1080p') { /* default */ }
  else if (res_key === '2K')    args.push('--2k');
  else if (res_key === '4K')    args.push('--4k');

  if (p.bundles)  args.push('--bundles');
  if (p.anti_fireflies) args.push('--anti-fireflies');
  if (p.dopri5 === true) args.push('--dopri5');
  else if (p.dopri5 === false) args.push('--rk4');
  if (p.gpu_fp64) args.push('--gpu-fp64');
  if (p.max_steps !== undefined) {
    const v = Number(p.max_steps);
    if (Number.isFinite(v)) args.push('--max-steps', String(Math.max(1, Math.floor(v))));
  }
  if (p.step_init !== undefined) {
    const v = Number(p.step_init);
    if (Number.isFinite(v)) args.push('--step-init', String(Math.max(1e-10, v)));
  }
  if (p.integrator_tol !== undefined) {
    const v = Number(p.integrator_tol);
    if (Number.isFinite(v)) args.push('--integrator-tol', String(Math.max(1e-10, v)));
  }
  if (p.camera_spp !== undefined) {
    const v = Number(p.camera_spp);
    if (Number.isFinite(v)) args.push('--camera-spp', String(Math.max(1, Math.floor(v))));
  }
  let solverMode = 'standard';
  if (typeof p.solver_mode === 'string') {
    const m = p.solver_mode.toLowerCase();
    if (m === 'semi' || m === 'semi-analytic' || m === 'semi_analytic') solverMode = 'semi-analytic';
    else if (m === 'elliptic' || m === 'elliptic-closed' || m === 'elliptic_closed') solverMode = 'elliptic-closed';
  } else if (p.semi_analytic) {
    // Backward compatibility with older frontend payloads.
    solverMode = 'semi-analytic';
  }
  args.push('--solver-mode', solverMode);
  if (p.integration_chart === 'bl') args.push('--bl');
  else if (p.integration_chart === 'gks') args.push('--gks');
  else args.push('--ks');
  // Keep disk-ray intersection on Hermite by default for smoother event localization.
  args.push('--intersection-hermite');

  if (p.a      !== undefined) args.push('--a',       String(p.a));
  // Fixed sense of the disk's orbit (+1 / -1); absent = corotating (legacy).
  if (Number(p.disk_sense) === 1 || Number(p.disk_sense) === -1)
    args.push('--disk-sense', String(Number(p.disk_sense)));
  // disk_visible false: no accretion disk (its outer edge at 0, inside the ISCO).
  args.push('--disk-out', p.disk_visible === false ? '0'
    : String(p.disk_out !== undefined ? p.disk_out : DEFAULT_DISK_OUT));
  // White hole (CPU): the shadow is light from the past horizon.
  if (p.white_hole === true) {
    args.push('--white-hole');
    const t = Number(p.white_hole_temp), g = Number(p.white_hole_glow);
    if (Number.isFinite(t) && t > 0) args.push('--white-hole-temp', String(t));
    if (Number.isFinite(g) && g > 0) args.push('--white-hole-glow', String(g));
  }
  if (p.theta  !== undefined) args.push('--theta',   String(p.theta));
  args.push('--r-obs', String(p.r_obs !== undefined ? p.r_obs : DEFAULT_R_OBS));
  if (p.q      !== undefined && p.q  !== 0) args.push('--charge', String(p.q));
  if (p.lambda !== undefined && p.lambda !== 0) args.push('--lambda', String(p.lambda));
  if (p.fov    !== undefined && p.fov !== 30) args.push('--fov', String(p.fov));
  if (p.phi    !== undefined && p.phi !== 0)  args.push('--phi',    String(p.phi));

  // Animation flags
  if (p.anim) {
    args.push('--anim');
    if (p.anim_frames)   args.push('--frames',   String(p.anim_frames));
    if (p.anim_fps)      args.push('--fps',       String(p.anim_fps));
    if (p.anim_crf)      args.push('--crf',       String(p.anim_crf));
    if (p.anim_orbits)   args.push('--orbits',    String(p.anim_orbits));
    if (p.anim_ease)     args.push('--ease');
    if (Number(p.anim_time_scale) > 0) args.push('--time-scale', String(Number(p.anim_time_scale)));
    if (p.anim_theta_start !== undefined) args.push('--theta-start',    String(p.anim_theta_start));
    if (p.anim_theta_end   !== undefined) args.push('--theta-end',      String(p.anim_theta_end));
    if (p.anim_phi_start   !== undefined) args.push('--phi-start',      String(p.anim_phi_start));
    if (p.anim_phi_end     !== undefined) args.push('--phi-end',        String(p.anim_phi_end));
    if (p.anim_r_start     !== undefined) args.push('--r-start',        String(p.anim_r_start));
    if (p.anim_r_end       !== undefined) args.push('--r-end',          String(p.anim_r_end));
    if (p.anim_a_start     !== undefined) args.push('--a-start',        String(p.anim_a_start));
    if (p.anim_a_end       !== undefined) args.push('--a-end',          String(p.anim_a_end));
    if (p.anim_disk_start  !== undefined) args.push('--disk-out-start', String(p.anim_disk_start));
    if (p.anim_disk_end    !== undefined) args.push('--disk-out-end',   String(p.anim_disk_end));
  }

  const requestedBg = (typeof p.background === 'string' && p.background.trim().length > 0 && p.background.trim() !== 'none')
    ? p.background.trim()
    : null;
  if (requestedBg) {
    const bgPath = path.join(ASSETS_DIR, requestedBg);
    if (fs.existsSync(bgPath)) {
      args.push('--bg', bgPath);
      if (p.bg_mirror === true) args.push('--bg-mirror');
      const skyExp = Number(p.sky_exposure);
      if (/\.hdr$/i.test(requestedBg) && Number.isFinite(skyExp) && skyExp > 0)
        args.push('--sky-exposure', String(skyExp));
    } else {
      console.warn(`[render] background not found: ${requestedBg}`);
    }
  }

  // Photon rings: diagnostic views and refinement of the ring boundaries.
  if (p.ring_order_view === true) args.push('--ring-order-view');
  if (p.ring_tint === true) args.push('--ring-tint');
  if (p.ring_refine !== undefined) {
    const v = Math.floor(Number(p.ring_refine));
    if (Number.isFinite(v) && v > 1) args.push('--ring-refine', String(Math.min(16, v)));
  }

  if (p.disk_brightness !== undefined) {
    const v = Number(p.disk_brightness);
    if (Number.isFinite(v)) args.push('--disk-brightness', String(Math.max(0, v)));
  }
  if (p.disk_opacity !== undefined) {
    const v = Number(p.disk_opacity);
    if (Number.isFinite(v)) args.push('--disk-opacity', String(Math.max(0, Math.min(1, v))));
  }
  if (p.doppler_enabled === false) {
    args.push('--no-doppler');
  } else if (p.doppler_enabled === true) {
    args.push('--doppler');
  }
  if (p.disk_inner_emission_floor !== undefined) {
    const v = Number(p.disk_inner_emission_floor);
    if (Number.isFinite(v)) args.push('--disk-inner-emission-floor', String(Math.max(0, v)));
  }
  if (p.disk_inner_emission_floor_width !== undefined) {
    const v = Number(p.disk_inner_emission_floor_width);
    if (Number.isFinite(v)) args.push('--disk-inner-emission-floor-width', String(Math.max(1e-4, v)));
  }
  if (p.radial_term_zero_torque === false) {
    args.push('--no-radial-term-zero-torque');
  } else if (p.radial_term_zero_torque === true) {
    args.push('--radial-term-zero-torque');
  }
  if (p.radial_term_r3_decay === false) {
    args.push('--no-radial-term-r3');
  } else if (p.radial_term_r3_decay === true) {
    args.push('--radial-term-r3');
  }
  if (p.radial_term_relativistic === false) {
    args.push('--no-radial-term-relativistic');
  } else if (p.radial_term_relativistic === true) {
    args.push('--radial-term-relativistic');
  }
  if (p.radial_term_b_denom === false) {
    args.push('--no-radial-term-b-denom');
  } else if (p.radial_term_b_denom === true) {
    args.push('--radial-term-b-denom');
  }

  // Disk palette
  const radialProfileMode: string =
    typeof p.disk_radial_profile === 'string' ? p.disk_radial_profile : 'page_thorne';
  if (radialProfileMode === 'physical_nt' || radialProfileMode === 'physical-nt' || radialProfileMode === 'nt') {
    args.push('--disk-radial-profile', 'physical_nt');
  } else {
    args.push('--disk-radial-profile', 'page_thorne');
  }

  const paletteMode = typeof p.disk_palette === 'string' ? p.disk_palette : 'blackbody';
  if (paletteMode === 'stratified') {
    args.push('--disk-stratified');
    if (p.disk_rings !== undefined) {
      const v = Math.min(32, Math.max(1, Math.floor(Number(p.disk_rings))));
      args.push('--disk-rings', String(v));
    }
    if (p.disk_sectors !== undefined) {
      const v = Math.min(256, Math.max(1, Math.floor(Number(p.disk_sectors))));
      args.push('--disk-sectors', String(v));
    }
    if (p.disk_sigma !== undefined) {
      const v = Math.max(0.01, Number(p.disk_sigma));
      args.push('--disk-sigma', String(v));
    }
    if (p.disk_hue_offset !== undefined) {
      const v = Number(p.disk_hue_offset);
      if (Number.isFinite(v)) args.push('--disk-hue-offset', String(v));
    }
  } else if (paletteMode === 'interstellar') {
    args.push('--disk-interstellar');
    if (p.interstellar_omega0 !== undefined) {
      const v = Number(p.interstellar_omega0);
      if (Number.isFinite(v)) args.push('--disk-interstellar-omega0', String(v));
    }
    if (p.interstellar_p !== undefined) {
      const v = Number(p.interstellar_p);
      if (Number.isFinite(v)) args.push('--disk-interstellar-p', String(v));
    }
    // Artistic power-law radial profile instead of the Novikov-Thorne flux.
    if (p.interstellar_physical_profile === false) args.push('--disk-interstellar-artistic-profile');
    // Artistic exponential decay: opt-in, physically unfounded. The falloff value
    // is only meaningful when it is enabled, so only forward it then.
    if (p.interstellar_inner_glow === true) {
      args.push('--disk-interstellar-inner-glow');
      const v = Number(p.interstellar_inner_falloff_scale);
      if (Number.isFinite(v)) args.push('--disk-interstellar-inner-falloff', String(v));
    }
    if (p.interstellar_band_strength !== undefined) {
      const v = Number(p.interstellar_band_strength);
      if (Number.isFinite(v)) args.push('--disk-interstellar-band-strength', String(v));
    }
    if (p.interstellar_band_frequency !== undefined) {
      const v = Number(p.interstellar_band_frequency);
      if (Number.isFinite(v)) args.push('--disk-interstellar-band-frequency', String(v));
    }
    if (p.interstellar_band_warp !== undefined) {
      const v = Number(p.interstellar_band_warp);
      if (Number.isFinite(v)) args.push('--disk-interstellar-band-warp', String(v));
    }
    if (p.interstellar_turbulence_strength !== undefined) {
      const v = Number(p.interstellar_turbulence_strength);
      if (Number.isFinite(v)) args.push('--disk-interstellar-turbulence', String(v));
    }
    if (p.interstellar_hdr_intensity !== undefined) {
      const v = Number(p.interstellar_hdr_intensity);
      if (Number.isFinite(v)) args.push('--disk-interstellar-hdr', String(v));
    }
    if (p.interstellar_softness_in_scale !== undefined) {
      const v = Number(p.interstellar_softness_in_scale);
      if (Number.isFinite(v)) args.push('--disk-interstellar-softness-in', String(v));
    }
    if (p.interstellar_softness_out_scale !== undefined) {
      const v = Number(p.interstellar_softness_out_scale);
      if (Number.isFinite(v)) args.push('--disk-interstellar-softness-out', String(v));
    }
    if (p.interstellar_edge_transparency !== undefined) {
      const v = Number(p.interstellar_edge_transparency);
      if (Number.isFinite(v)) args.push('--disk-interstellar-edge-transparency', String(v));
    }
    if (p.interstellar_outer_r !== undefined) {
      const v = Number(p.interstellar_outer_r);
      if (Number.isFinite(v)) args.push('--disk-interstellar-outer-r', String(v));
    }
    if (p.interstellar_outer_g !== undefined) {
      const v = Number(p.interstellar_outer_g);
      if (Number.isFinite(v)) args.push('--disk-interstellar-outer-g', String(v));
    }
    if (p.interstellar_outer_b !== undefined) {
      const v = Number(p.interstellar_outer_b);
      if (Number.isFinite(v)) args.push('--disk-interstellar-outer-b', String(v));
    }
    if (p.interstellar_ramp_exponent !== undefined) {
      const v = Number(p.interstellar_ramp_exponent);
      if (Number.isFinite(v)) args.push('--disk-interstellar-ramp-exponent', String(Math.max(0, v)));
    }
    if (p.interstellar_time !== undefined) {
      const v = Number(p.interstellar_time);
      if (Number.isFinite(v)) args.push('--disk-interstellar-time', String(v));
    }
  } else if (paletteMode === 'radio' && !p.wormhole) {
    args.push('--disk-radio');
    for (const [name, value, flag, low, high] of [
      ['Indice radiale', p.radio_index ?? 6, '--radio-index', 0, 20],
      ['Indice spettrale', p.radio_spectrum ?? 1, '--radio-spectrum', -3, 3],
      ['Fascio del telescopio', p.beam ?? 0, '--beam', 0, 1000],
    ] as const) {
      if (!Number.isFinite(value) || value < low || value > high)
        return res.status(400).json({error: `${name}: valore non valido (da ${low} a ${high})`});
      args.push(flag, String(value));
    }
  } else {
    args.push('--disk-blackbody');
    if (p.disk_temp_exponent !== undefined) {
      const v = Number(p.disk_temp_exponent);
      if (Number.isFinite(v)) args.push('--disk-temp-exponent', String(Math.max(0, v)));
    }
  }

  // The black hole's texture carried by its gas, and the picture turned about the axis.
  if (!p.wormhole) {
    const flow = p.disk_flow || '', age = Number(p.disk_time ?? 0), roll = Number(p.camera_roll ?? 0);
    if (flow && !['renew', 'rigid', 'wind'].includes(flow))
      return res.status(400).json({error: 'Trama del disco non valida'});
    if (!(age >= 0 && age <= 1e6)) return res.status(400).json({error: 'Età della trama non valida'});
    if (!(Math.abs(roll) <= 360)) return res.status(400).json({error: 'Rotazione immagine non valida (±360°)'});
    if ((paletteMode === 'radio' || roll !== 0) && p.bundles)
      return res.status(400).json({error: 'La palette Radio e la rotazione dell\'immagine non funzionano con i fasci di raggi'});
    if (flow && (paletteMode === 'radio' || paletteMode === 'interstellar'))
      args.push('--disk-flow', flow, '--disk-time', String(age));
    if (roll !== 0) args.push('--camera-roll', String(roll));
  }

  // Rims and temperature of the disk: the black hole's, or the wormhole's edge.
  const edge = (p.wormhole ? p.wh_disk_edge : p.disk_edge) ?? 0;
  const diskT = p.wormhole ? 0 : (p.disk_temperature ?? 0);
  if (!Number.isFinite(edge) || edge < 0 || edge > 0.5)
    return res.status(400).json({error: 'Sfumatura del bordo non valida (da 0 a 0,5)'});
  if (!Number.isFinite(diskT) || (diskT !== 0 && (diskT < 800 || diskT > 40000)))
    return res.status(400).json({error: 'Temperatura del disco non valida (0, oppure da 800 a 40000 K)'});
  if (!p.wormhole && edge > 0 && p.bundles)
    return res.status(400).json({error: 'I bordi sfumati non funzionano con i fasci di raggi'});
  if (!p.wormhole && edge > 0) args.push('--disk-edge', String(edge));
  if (diskT > 0) args.push('--disk-temperature', String(diskT));

  const disks = p.wormhole ? (p.wh_disks ?? 'none') : 'none';
  if (!['none','a','b','both'].includes(disks))
    return res.status(400).json({error: 'Invalid wormhole disk selection'});
  const whMass = p.wormhole && p.wh_metric !== 'teo' ? (p.wh_mass ?? 0) : 0;
  if (!Number.isFinite(whMass) || whMass < 0 || whMass > 5 * (p.wh_rho ?? 1))
    return res.status(400).json({error: 'Massa del wormhole non valida (0 ≤ m ≤ 5ρ)'});
  const circular = whMass > 0 && p.wh_circular === true;
  const dnegSpin = p.wormhole && p.wh_metric !== 'teo' ? (p.wh_dneg_spin ?? 0) : 0;
  if (!Number.isFinite(dnegSpin) || Math.abs(dnegSpin) > 1)
    return res.status(400).json({error: 'Spin del wormhole non valido (|J/ρ²| ≤ 1)'});
  if (dnegSpin !== 0 && (!BINARY_CPU || (p.backend ?? 'cpu') !== 'cpu' || p.gpu_geometry))
    return res.status(400).json({error: 'Il wormhole DNEG rotante richiede la CPU'});
  // With spin the renderer finds the stable edge of each disk itself.
  const stableEdge = circular && dnegSpin === 0 ? 2 * whMass : 0;
  if (disks !== 'none') {
    if (edge > 0) args.push('--wh-disk-edge', String(edge));
    const flow = p.wh_disk_flow || '', age = Number(p.wh_disk_time ?? 0);
    if (flow && !['renew', 'rigid', 'wind'].includes(flow))
      return res.status(400).json({error: 'Trama dei dischi non valida'});
    if (!(age >= 0 && age <= 1e6)) return res.status(400).json({error: 'Età della trama non valida'});
    if (flow) args.push('--wh-disk-flow', flow);
    if (age > 0) args.push('--wh-disk-time', String(age));
    if (!BINARY_CPU || (p.backend ?? 'cpu') !== 'cpu' || p.gpu_geometry)
      return res.status(400).json({error: 'Wormhole disks require CPU'});
    for (const side of ['a','b'] as const) {
      if (disks !== 'both' && disks !== side) continue;
      const d = side === 'a' ? p.wh_a : p.wh_b;
      if (!d || !['interstellar','blackbody','stratified'].includes(d.palette))
        return res.status(400).json({error: 'Invalid disk palette'});
      const values = [d.inner,d.outer,d.brightness,d.opacity,d.temperature,d.speed,
                      d.rings,d.sectors,d.sigma,d.turbulence];
      const ranges = [[.01,1000],[.01,1000],[0,100],[0,1],[800,40000],[-.95,.95],
                      [1,512],[1,2048],[.05,3],[0,5]];
      if (values.some((v,i)=>!Number.isFinite(v) || v<ranges[i][0] || v>ranges[i][1]) ||
          !Number.isInteger(d.rings) || !Number.isInteger(d.sectors) ||
          !(Math.max(d.inner, stableEdge) > (p.wh_rho ?? 1) &&
            d.outer > Math.max(d.inner, stableEdge)))
        return res.status(400).json({error: 'Disco '+side.toUpperCase()+': verifica gola < raggio interno < raggio esterno e parametri'});
      // Presets saved before the tilt existed have neither angle.
      const tilt = [d.tilt ?? 0, d.tilt_azimuth ?? 0];
      if (tilt.some(v => !Number.isFinite(v) || Math.abs(v) > 360))
        return res.status(400).json({error: 'Disco '+side.toUpperCase()+': inclinazione non valida'});
      args.push('--wh-disk-'+side,d.palette,...values.map(String));
      if (tilt[0] !== 0) args.push('--wh-tilt-'+side,...tilt.map(String));
    }
  }
  // Wormhole: old clients without a selector retain DNEG.
  if (p.wormhole) {
    args.push('--wormhole');
    if (p.wh_metric === 'teo') {
      const spin = p.wh_spin ?? 0.5;
      if ((p.backend ?? 'cpu') !== 'cpu' || !BINARY_CPU)
        return res.status(400).json({error: 'Teo requires the CPU renderer'});
      if (!Number.isFinite(spin) || Math.abs(spin) > 1 ||
          (p.wh_rho !== undefined && (!Number.isFinite(p.wh_rho) || p.wh_rho <= 0)))
        return res.status(400).json({error: 'Invalid Teo spin or throat'});
      if (p.wh_profile !== undefined && !['original', 'spherical'].includes(p.wh_profile))
        return res.status(400).json({error: 'Unknown Teo profile'});
      args.push('--wh-metric', p.wh_profile === 'spherical' ? 'teo-spherical' : 'teo',
                '--wh-spin', String(spin));
    } else if (p.wh_metric !== undefined && p.wh_metric !== 'dneg') {
      return res.status(400).json({error: 'Unknown wormhole metric'});
    }
    if (dnegSpin !== 0) args.push('--wh-spin', String(dnegSpin));
    if (whMass > 0) args.push('--wh-mass', String(whMass));
    if (circular && disks !== 'none') args.push('--wh-disk-orbits', 'circular');
    if (circular && disks !== 'none' && p.wh_derived_flux === true) args.push('--wh-disk-flux', 'derived');
    const mouth = [p.wh_mouth_yaw ?? 0, p.wh_mouth_pitch ?? 0, p.wh_mouth_roll ?? 0];
    if (mouth.some(v => !Number.isFinite(v) || Math.abs(v) > 360))
      return res.status(400).json({error: 'Orientamento della bocca B non valido'});
    if (mouth.some(v => v !== 0)) args.push('--wh-mouth-b',...mouth.map(String));
    if (p.wh_rho     !== undefined) args.push('--wh-throat',  String(p.wh_rho));
    if (p.wh_metric !== 'teo' && p.wh_M_lens  !== undefined) args.push('--wh-lensing', String(p.wh_M_lens));
    if (p.wh_metric !== 'teo' && p.wh_a_tunnel !== undefined) args.push('--wh-tunnel',  String(p.wh_a_tunnel));
    if (typeof p.bg_b === 'string' && p.bg_b.trim().length > 0) {
      const bgBPath = path.join(ASSETS_DIR, p.bg_b.trim());
      if (fs.existsSync(bgBPath)) {
        args.push('--bg-b', bgBPath);
      } else {
        console.warn(`[render] --bg-b not found: ${p.bg_b}`);
      }
    }
  }

  // Geodesic cache for recolouring. Writing it needs the CPU geometry
  // pipeline, so the planner sends the whole frame to the CPU: it used to be
  // added to every render, and a "Metal" render from the UI never ran on the
  // GPU. Now it is asked for (save_geo), by default only on the CPU backend.
  const saveGeo = (typeof p.save_geo === 'boolean') ? p.save_geo : String(p.backend || 'cpu') === 'cpu';
  // --gpu-geometry (A4): Metal traces the frames that need the CPU only to
  // colour or export them, the .kgeo above included.
  if (p.gpu_geometry === true && String(p.backend || 'cpu') === 'metal') args.push('--gpu-geometry');
  if (!p.anim && saveGeo && disks === 'none') {
    const ts = new Date().toISOString().replace(/[^0-9]/g, '').slice(0, 15);
    const geoPath = path.join(OUT_DIR, `geo_${ts}.kgeo`);
    args.push('--geo-file', geoPath);
  }

  const enqueued = enqueueJob({
    kind: 'render',
    binary,
    args,
    resolution: res_key,
    backend: String(p.backend || 'cpu'),
    chart: p.integration_chart === 'bl' ? 'bl' : (p.integration_chart === 'gks' ? 'gks' : 'ks'),
  });
  const queuePosition = activeJob && activeJob.id === enqueued.id
    ? 0
    : queuedJobs.findIndex(j => j.id === enqueued.id) + 1;
  res.json({
    status: queuePosition === 0 ? 'started' : 'queued',
    jobId: enqueued.id,
    queuePosition,
    args,
  } satisfies EnqueueResponse);
});

// ── POST /api/verify ─────────────────────────────────────────
// Physics checks of the renderer itself: a few seconds, outside the render queue.
let verifyRunning = false;
app.post('/api/verify', (req, res) => {
  const wanted = String(req.body?.backend || 'cpu');
  if (!availableBackends().includes(wanted)) {
    return res.status(400).json({ error: `Backend ${wanted} not available` });
  }
  if (verifyRunning) return res.status(409).json({ error: 'Checks already running' });
  verifyRunning = true;
  execFile(resolveBinary(wanted)!, ['--verify-json', '-'], { cwd: ROOT, timeout: 300_000, maxBuffer: 1 << 24 },
    (error, stdout) => {
      verifyRunning = false;
      // Exit code 1 also means "a check failed": the report then says which.
      let report: VerifyReport;
      try { report = JSON.parse(stdout); }
      catch { return res.status(500).json({ error: `Checks did not finish${error ? `: ${error.message}` : ''}` }); }
      report.machine = {
        backend: wanted, cpu: os.cpus()[0]?.model.trim() || os.arch(),
        system: `${os.type()} ${os.release()} ${os.arch()}`, date: nowIso(),
      };
      res.json(report);
    });
});

// ── POST /api/cancel ─────────────────────────────────────────
app.post('/api/cancel', (req, res) => {
  const wantedId = Number(req.body?.jobId);
  const hasId = Number.isFinite(wantedId);

  if (hasId) {
    if (activeJob && activeJob.id === wantedId) {
      activeJob.cancelRequested = true;
      activeJob.proc?.kill('SIGTERM');
      if (activeJob.previewProc && !activeJob.previewProc.killed) {
        try { activeJob.previewProc.kill('SIGTERM'); } catch {}
      }
      activeJob.previewProc = null;
      persistQueueState();
      return res.json({ status: 'cancelling', jobId: wantedId, active: true });
    }
    const idx = queuedJobs.findIndex(j => j.id === wantedId);
    if (idx >= 0) {
      const [removed] = queuedJobs.splice(idx, 1);
      removed.status = 'cancelled';
      removed.finishedAt = new Date().toISOString();
      removed.code = null;
      rememberRecentJob(removed);
      persistQueueState();
      broadcastQueueSnapshot();
      return res.json({ status: 'cancelled', jobId: wantedId, active: false });
    }
    return res.status(404).json({ error: `Job ${wantedId} not found` });
  }

  if (activeJob) {
    activeJob.cancelRequested = true;
    activeJob.proc?.kill('SIGTERM');
    if (activeJob.previewProc && !activeJob.previewProc.killed) {
      try { activeJob.previewProc.kill('SIGTERM'); } catch {}
    }
    activeJob.previewProc = null;
    persistQueueState();
    return res.json({ status: 'cancelling', jobId: activeJob.id, active: true });
  }
  if (queuedJobs.length > 0) {
    const removed = queuedJobs.shift()!;
    removed.status = 'cancelled';
    removed.finishedAt = new Date().toISOString();
    removed.code = null;
    rememberRecentJob(removed);
    persistQueueState();
    broadcastQueueSnapshot();
    return res.json({ status: 'cancelled', jobId: removed.id, active: false });
  }
  return res.status(404).json({ error: 'No active or queued jobs' });
});

// ── POST /api/queue/reorder ───────────────────────────────────
app.post('/api/queue/reorder', (req, res) => {
  const jobId = Number(req.body?.jobId);
  const direction = String(req.body?.direction || '').toLowerCase();
  if (!Number.isFinite(jobId)) {
    return res.status(400).json({ error: 'jobId required' });
  }
  if (direction !== 'up' && direction !== 'down') {
    return res.status(400).json({ error: 'direction must be up or down' });
  }
  const idx = queuedJobs.findIndex(j => j.id === jobId);
  if (idx < 0) return res.status(404).json({ error: `Job ${jobId} not found in queue` });
  const newIdx = direction === 'up' ? idx - 1 : idx + 1;
  if (newIdx < 0 || newIdx >= queuedJobs.length) {
    return res.json({ status: 'noop', jobId, direction });
  }
  const tmp = queuedJobs[idx];
  queuedJobs[idx] = queuedJobs[newIdx];
  queuedJobs[newIdx] = tmp;
  persistQueueState();
  broadcastQueueSnapshot();
  return res.json({ status: 'ok', jobId, direction });
});

// ── POST /api/queue/retry ─────────────────────────────────────
app.post('/api/queue/retry', (req, res) => {
  const jobId = Number(req.body?.jobId);
  if (!Number.isFinite(jobId)) {
    return res.status(400).json({ error: 'jobId required' });
  }
  const result = enqueueFromRecentJobId(jobId);
  if ('error' in result) {
    return res.status(result.code || 400).json({ error: result.error });
  }
  const enqueued = result.enqueued;
  const queuePosition = activeJob && activeJob.id === enqueued.id
    ? 0
    : queuedJobs.findIndex(j => j.id === enqueued.id) + 1;
  return res.json({
    status: queuePosition === 0 ? 'started' : 'queued',
    action: 'retry',
    sourceJobId: jobId,
    jobId: enqueued.id,
    queuePosition,
  });
});

// ── POST /api/queue/duplicate ─────────────────────────────────
app.post('/api/queue/duplicate', (req, res) => {
  const jobId = Number(req.body?.jobId);
  if (!Number.isFinite(jobId)) {
    return res.status(400).json({ error: 'jobId required' });
  }
  const result = enqueueFromRecentJobId(jobId);
  if ('error' in result) {
    return res.status(result.code || 400).json({ error: result.error });
  }
  const enqueued = result.enqueued;
  const queuePosition = activeJob && activeJob.id === enqueued.id
    ? 0
    : queuedJobs.findIndex(j => j.id === enqueued.id) + 1;
  return res.json({
    status: queuePosition === 0 ? 'started' : 'queued',
    action: 'duplicate',
    sourceJobId: jobId,
    jobId: enqueued.id,
    queuePosition,
  });
});

// ── GET /api/nav-bakes ────────────────────────────────────────
app.get('/api/nav-bakes', (req, res) => {
  const active = navBakeJob
    ? { id: navBakeJob.id, done: navBakeJob.done, total: navBakeJob.total, running: true }
    : null;
  if (!fs.existsSync(NAV_BAKES_DIR)) return res.json({ active, bakes: [] });
  const bakes = fs.readdirSync(NAV_BAKES_DIR)
    .filter(d => fs.statSync(path.join(NAV_BAKES_DIR, d)).isDirectory())
    .map(d => {
      const mf = path.join(NAV_BAKES_DIR, d, 'manifest.json');
      if (!fs.existsSync(mf)) return null;
      try {
        const m = JSON.parse(fs.readFileSync(mf, 'utf8'));
        return { id: d, thetaStep: m.thetaStep, phiStep: m.phiStep, total: m.frames.length, createdAt: m.createdAt };
      } catch { return null; }
    })
    .filter(item => item !== null)
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  res.json({ active, bakes });
});

// ── POST /api/nav-bake ────────────────────────────────────────
app.post('/api/nav-bake', (req, res) => {
  if (req.body.cancel) {
    if (navBakeJob) {
      navBakeJob.cancelled = true;
      if (navBakeJob.currentProc) {
        try { navBakeJob.currentProc.stdin?.end(); } catch {}
        try { navBakeJob.currentProc.kill('SIGTERM'); } catch {}
      }
      navBakeJob = null;
      broadcast({ type: 'nav_bake_cancelled' });
    }
    return res.json({ status: 'cancelled' });
  }
  if (navBakeJob) return res.status(409).json({ error: 'bake already running' });

  const thetaStep = Math.max(1, Math.min(30, Number(req.body.theta_step) || 10));
  const phiStep   = Math.max(1, Math.min(30, Number(req.body.phi_step)   || 10));
  const bakeId    = Date.now().toString(36);
  const bakeDir   = path.join(NAV_BAKES_DIR, bakeId);
  fs.mkdirSync(bakeDir, { recursive: true });

  const thetaVals = [], phiVals = [];
  for (let t = thetaStep; t < 180; t += thetaStep) thetaVals.push(t);
  for (let p = 0; p < 360; p += phiStep) phiVals.push(p);
  const frames = [];
  for (const theta of thetaVals)
    for (const phi of phiVals)
      frames.push({ theta, phi, file: `t${theta}_p${phi}.png` });

  const renderParams = {
    a: req.body.a, disk_out: req.body.disk_out, r_obs: req.body.r_obs,
    fov: req.body.fov, disk_palette: req.body.disk_palette,
    disk_brightness: req.body.disk_brightness, doppler_enabled: req.body.doppler_enabled,
    radial_term_zero_torque: req.body.radial_term_zero_torque,
    interstellar_p: req.body.interstellar_p, background: req.body.background,
  };

  fs.writeFileSync(path.join(bakeDir, 'manifest.json'), JSON.stringify({
    thetaStep, phiStep, frames, renderParams, createdAt: new Date().toISOString()
  }));

  navBakeJob = { id: bakeId, bakeDir, frames, renderParams, done: 0, total: frames.length, cancelled: false, currentProc: null };
  res.json({ status: 'started', bakeId, total: frames.length });
  runNavBake(navBakeJob);
});

// ── DELETE /api/nav-bake/:id ──────────────────────────────────
app.delete('/api/nav-bake/:id', (req, res) => {
  const id = req.params.id.replace(/[^a-z0-9]/gi, '');
  const bakeDir = path.join(NAV_BAKES_DIR, id);
  if (!fs.existsSync(bakeDir)) return res.status(404).json({ error: 'not found' });
  fs.rmSync(bakeDir, { recursive: true, force: true });
  res.json({ status: 'deleted' });
});

// ── GET /api/nav-bakes/:id/:file ──────────────────────────────
app.get('/api/nav-bakes/:id/:file', (req, res) => {
  const id   = req.params.id.replace(/[^a-z0-9]/gi, '');
  const file = req.params.file.replace(/[^a-z0-9._]/gi, '');
  const full = path.join(NAV_BAKES_DIR, id, file);
  if (!fs.existsSync(full)) return res.status(404).end();
  res.sendFile(full);
});

// ── Start ─────────────────────────────────────────────────────
const PORT = process.env.PORT || 3001;
server.listen(PORT, () => {
  console.log(`KNdS Render Server → http://localhost:${PORT}`);
  console.log(`Backends: ${availableBackends().join(', ')}`);
  console.log(`CPU:   ${BINARY_CPU ?? 'not found'}`);
  console.log(`Metal: ${BINARY_METAL ?? 'not found'}`);
  if (BINARY_CUDA) console.log(`CUDA:  ${BINARY_CUDA}`);
  if (!BINARIES.length) {
    console.log(`No ${MANIFEST} found in build*/: configure and build with CMake first.`);
  }
  const sources = newestSourceMtime(ROOT);
  for (const bin of new Set([BINARY_CPU, BINARY_METAL, BINARY_CUDA].filter(Boolean))) {
    const entry = BINARIES.find(b => b.path === bin);
    if (entry && entry.mtime < sources) {
      console.log(`Warning: ${bin} is older than the sources; rebuild it.`);
    }
  }
  console.log(`Output: ${OUT_DIR}`);
});
