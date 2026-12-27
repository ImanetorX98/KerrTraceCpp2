import type {
  ApiInfo, ApiStatus, ColorizeParams, EnqueueResponse, GeoFile, NavBakeMeta,
  QueueStateResponse, RenderFile, RenderHistoryPage, RenderHistoryQuery,
  RenderParams, VerifyReport, WsMessage
} from '../../../shared/api-contract';
export type * from '../../../shared/api-contract';
import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Subject } from 'rxjs';

@Injectable({ providedIn: 'root' })
export class RenderService {
  readonly messages$ = new Subject<WsMessage>();

  private ws: WebSocket | null = null;

  constructor(private http: HttpClient) {
    this.connect();
  }

  private connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    // Use same-origin WS path so it works behind reverse proxies/tunnels
    // (e.g. Cloudflare Tunnel from phone) and in local dev via proxy.
    this.ws = new WebSocket(`${proto}://${location.host}/ws`);

    this.ws.onmessage = ev => {
      try {
        const msg: WsMessage = JSON.parse(ev.data);
        this.messages$.next(msg);
      } catch { /* ignore malformed */ }
    };

    this.ws.onclose = () => {
      setTimeout(() => this.connect(), 2000);
    };
  }

  getInfo() {
    const params = new HttpParams().set('_ts', Date.now().toString());
    return this.http.get<ApiInfo>('/api/info', { params });
  }

  getStatus() {
    const params = new HttpParams().set('_ts', Date.now().toString());
    return this.http.get<ApiStatus>('/api/status', { params });
  }

  getRenders(query: RenderHistoryQuery = {}) {
    let params = new HttpParams().set('_ts', Date.now().toString());
    Object.entries(query).forEach(([k, v]) => {
      if (v === undefined || v === null) return;
      const s = String(v).trim();
      if (!s) return;
      params = params.set(k, s);
    });
    return this.http.get<RenderFile[]>('/api/renders', { params });
  }

  getRendersPage(query: RenderHistoryQuery = {}) {
    let params = new HttpParams().set('_ts', Date.now().toString());
    Object.entries(query).forEach(([k, v]) => {
      if (v === undefined || v === null) return;
      const s = String(v).trim();
      if (!s) return;
      params = params.set(k, s);
    });
    return this.http.get<RenderHistoryPage>('/api/renders', { params });
  }

  verify(backend: string) {
    return this.http.post<VerifyReport>('/api/verify', { backend });
  }

  startRender(params: RenderParams) {
    return this.http.post<EnqueueResponse>('/api/render', params);
  }

  cancelRender(jobId?: number) {
    const body = jobId ? { jobId } : {};
    return this.http.post<{ status: string; jobId?: number; active?: boolean }>('/api/cancel', body);
  }

  getQueueState() {
    const params = new HttpParams().set('_ts', Date.now().toString());
    return this.http.get<QueueStateResponse>('/api/queue', { params });
  }

  reorderQueue(jobId: number, direction: 'up' | 'down') {
    return this.http.post<{ status: string }>('/api/queue/reorder', { jobId, direction });
  }

  retryRecentJob(jobId: number) {
    return this.http.post<{ status: string; action: 'retry'; jobId?: number; queuePosition?: number }>('/api/queue/retry', { jobId });
  }

  duplicateRecentJob(jobId: number) {
    return this.http.post<{ status: string; action: 'duplicate'; jobId?: number; queuePosition?: number }>('/api/queue/duplicate', { jobId });
  }

  getGeoFiles() {
    const params = new HttpParams().set('_ts', Date.now().toString());
    return this.http.get<GeoFile[]>('/api/geo-files', { params });
  }

  colorize(params: ColorizeParams) {
    return this.http.post<EnqueueResponse>('/api/colorize', params);
  }

  renderUrl(filename: string): string {
    return `/api/renders/${encodeURIComponent(filename)}`;
  }

  renderThumbUrl(filename: string, width = 360): string {
    const w = Math.max(64, Math.min(1024, Math.floor(width)));
    return `/api/renders-thumb/${encodeURIComponent(filename)}?w=${w}`;
  }

  livePreviewUrl(filename: string): string {
    return `/api/live-preview/${encodeURIComponent(filename)}?_ts=${Date.now()}`;
  }

  getNavBakes() {
    const params = new HttpParams().set('_ts', Date.now().toString());
    return this.http.get<{active: any, bakes: NavBakeMeta[]}>('/api/nav-bakes', { params });
  }

  startNavBake(body: Record<string, unknown>) {
    return this.http.post<{ status: string; bakeId?: string; total?: number }>('/api/nav-bake', body);
  }

  cancelNavBake() {
    return this.http.post<{ status: string }>('/api/nav-bake', { cancel: true });
  }

  deleteNavBake(id: string) {
    return this.http.delete<{ status: string }>(`/api/nav-bake/${id}`);
  }

  navBakeFrameUrl(bakeId: string, theta: number, phi: number): string {
    return `/api/nav-bakes/${bakeId}/t${theta}_p${phi}.png`;
  }

  sendWs(data: unknown): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data));
    }
  }
}
