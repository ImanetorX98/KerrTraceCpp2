import { TestBed } from '@angular/core/testing';
import { App } from './app';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
    }).compileComponents();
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

  it('should render title', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('Hello, frontend');
  });
});
