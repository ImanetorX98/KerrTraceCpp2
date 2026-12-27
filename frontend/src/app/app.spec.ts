import { provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { App } from './app';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClientTesting()],
    }).compileComponents();
  });

  it('uses a visible shared sky and remembers explicit black separately', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.info = { backgrounds: ['black.png', 'sfondo5.jpg'], resolutions: [], backends: [] };
    app.setSceneMode('wormhole');
    expect(app.params.background).toBe('sfondo5.jpg');
    expect(app.params.bg_b).toBe('');
    app.setSceneMode('black_hole');
    expect(app.params.background).toBe('black.png');
    app.setSceneMode('wormhole');
    app.params.background = 'black.png';
    app.setSceneMode('black_hole');
    app.setSceneMode('wormhole');
    expect(app.params.background).toBe('black.png');
  });

  it('keeps the standard disk by default and gives it back after the wormhole style', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.params.disk_palette = 'interstellar';
    app.params.disk_brightness = 1.5;
    const standard = { ...app.params };
    expect(app.diskStyle).toBe('standard');
    app.setDiskStyle('wormhole');
    expect([app.params.disk_edge, app.params.disk_temperature, app.params.disk_brightness]).toEqual([0.25, 7000, 4.5]);
    expect(app.params.disk_palette).toBe('interstellar');
    app.setDiskStyle('standard');
    expect(app.params).toEqual(standard);
  });

  it('sets up the view of M87* and keeps beams away from the radio palette', () => {
    const app = TestBed.createComponent(App).componentInstance;
    expect([app.params.disk_flow, app.params.beam, app.params.camera_roll]).toEqual(['', 0, 0]);
    app.params.bundles = true;
    expect((app as any).renderSnapshot().bundles).toBe(true);
    app.viewLikeM87();
    const sent = (app as any).renderSnapshot();
    expect([sent.disk_palette, sent.disk_flow, sent.beam, sent.bundles]).toEqual(['radio', 'wind', 5.3, false]);
  });

  it('offers 8K for images only and brings a video back to 4K', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.info = { backgrounds: [], backends: [], resolutions: ['4K', '8K'], maxVideoWidth: 4096,
                 resolutionSizes: { '4K': { w: 3840, h: 2160 }, '8K': { w: 7680, h: 4320 } } };
    expect(app.resolutionChoices).toEqual(['4K', '8K']);
    app.params.resolution = '8K';
    app.setAnim(true);
    expect(app.params.resolution).toBe('4K');
    expect(app.resolutionChoices).toEqual(['4K']);
  });

  it('groups the physics checks and explains them in Italian', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    const check = { scene: 'a = 0', quantity: 'q', unit: 'M', reference: 'r', status: 'pass' as const,
                    measured: 6, expected: 6, error: 2.1e-7, tolerance: 1e-4, note: '' };
    app.verifyReport.set({ program: 'KerrTrace', version: '1', source_rev: 'x', passed: false, seconds: 3, checks: [
      { ...check, id: 'isco' }, { ...check, id: 'isco', status: 'fail' }, { ...check, id: 'new_check' }] });
    expect(app.verifyGroups().map(g => [g.title, g.checks.length])).toEqual([['Bordo interno del disco', 2], ['q', 1]]);
    expect(app.verifyCounts()).toEqual({ pass: 2, fail: 1, skipped: 0 });
    expect(app.verifyNumber(2.1e-7)).toBe('2.1e-7');
    app.postProcessTab = 'verify';
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Alcune prove non superate');
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it('turns the mirrored background off on entering the wormhole', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.params.bg_mirror = true;
    app.setSceneMode('black_hole');
    expect(app.params.bg_mirror).toBe(true);
    app.setSceneMode('wormhole');
    expect(app.params.bg_mirror).toBe(false);
    app.params.bg_mirror = true;   // still selectable by hand
    expect(app.params.bg_mirror).toBe(true);
  });

  it('keeps the disk sense of a preset, and falls back to corotating', () => {
    const app = TestBed.createComponent(App).componentInstance;
    expect(app.params.disk_sense).toBe(0);
    const load = (sense: unknown) => {
      app.presets = [{ name: 'p', createdAt: '', params: { ...app.params, disk_sense: sense } as any }];
      app.selectedPresetName = 'p';
      app.applySelectedPreset();
      return app.params.disk_sense;
    };
    expect(load(-1)).toBe(-1);
    expect(load(undefined)).toBe(0);   // a preset saved before C2
    expect(load(7)).toBe(0);
  });

  it('quality presets set the rays per pixel', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.setQuality('final');
    expect(app.params.camera_spp).toBe(16);
    expect(app.supersamplingLevels).toContain(16);
    app.setQuality('preview');
    expect(app.params.camera_spp).toBe(1);
  });

  it('a preset saved before the Teo metric and the wormhole disks loads with their defaults', () => {
    const app = TestBed.createComponent(App).componentInstance;
    const defaults = JSON.parse(JSON.stringify(app.params));
    const old: any = { ...app.params, wormhole: true, scene_mode: 'wormhole' };
    for (const k of ['wh_metric', 'wh_profile', 'wh_spin', 'wh_disks', 'wh_a', 'wh_b']) delete old[k];
    app.presets = [{ name: 'pre-teo', createdAt: '', params: old }];
    app.selectedPresetName = 'pre-teo';
    app.applySelectedPreset();
    expect(app.params.wh_metric).toBe('dneg');
    expect(app.params.wh_profile).toBe('spherical');
    expect(app.params.wh_spin).toBe(0.1);
    expect(app.params.wh_disks).toBe('none');
    expect(app.params.wh_a).toEqual(defaults.wh_a);
    expect(app.params.wh_b).toEqual(defaults.wh_b);
    expect(app.disksActive).toBe(false);   // nothing new is drawn in an old wormhole preset
  });

  it('the final quality lowers the integrator tolerance to 1e-7, the preview restores it', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.params.integrator_tol = 2e-5;
    app.setQuality('final');
    expect(app.params.integrator_tol).toBe(1e-7);
    app.setQuality('preview');
    expect(app.params.integrator_tol).toBe(2e-5);
    app.params.integrator_tol = 1e-9;   // already finer: never raised
    app.setQuality('final');
    expect(app.params.integrator_tol).toBe(1e-9);
  });

  it('the final quality runs on the CPU (FP64), the preview goes back to the GPU', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.setBackend('metal');
    app.setQuality('final');
    expect(app.params.backend).toBe('cpu');
    expect(app.isFinalQuality()).toBe(true);
    app.setQuality('preview');
    expect(app.params.backend).toBe('metal');
    expect(app.isFinalQuality()).toBe(false);
  });

  it('white hole: off by default, CPU, an old preset loads without it', () => {
    const app = TestBed.createComponent(App).componentInstance;
    expect(app.params.white_hole).toBe(false);
    expect(app.params.disk_visible).toBe(true);
    expect(app.params.white_hole_temp).toBe(4500);
    app.setBackend('metal');
    app.setWhiteHole(true);
    expect(app.params.white_hole).toBe(true);
    expect(app.params.backend).toBe('cpu');      // the white hole is traced on the CPU
    app.presets = [{ name: 'old', createdAt: '', params: { ...app.params, white_hole: undefined,
      white_hole_temp: undefined, white_hole_glow: undefined, disk_visible: undefined } as any }];
    app.selectedPresetName = 'old';
    app.applySelectedPreset();
    expect(app.params.white_hole).toBe(false);
    expect(app.params.white_hole_temp).toBe(4500);
    expect(app.params.white_hole_glow).toBe(1);
    expect(app.params.disk_visible).toBe(true);
  });

  it('shows the sky exposure for HDR skies only', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.params.background = 'starmap_2020_8k_gal.hdr';
    expect(app.isHdrBackground()).toBe(true);
    app.params.background = 'sfondo3.jpg';
    expect(app.isHdrBackground()).toBe(false);
    expect(app.params.sky_exposure).toBe(1);
  });

  it('offers the GPU geometry on Metal only, off by default (A4)', () => {
    const app = TestBed.createComponent(App).componentInstance;
    expect(app.params.gpu_geometry).toBe(false);
    app.setBackend('metal');
    expect(app.canGpuGeometry()).toBe(true);
    app.setBackend('cpu');
    expect(app.canGpuGeometry()).toBe(false);
    app.presets = [{ name: 'old', createdAt: '', params: { ...app.params, gpu_geometry: undefined } as any }];
    app.selectedPresetName = 'old';
    app.applySelectedPreset();
    expect(app.params.gpu_geometry).toBe(false);   // a preset saved before A4
  });

  it('should render title', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('KNdS Ray Tracer');
  });
});
