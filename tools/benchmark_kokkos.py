"""Compare the CPU tracer and Kokkos ray kernels. Requires Pillow."""
import argparse
import csv
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageStat


def render(binary, args, folder, backend):
    folder.mkdir()
    cmd = [binary, *args, '--out-dir', str(folder)]
    if backend:
        cmd.append('--kokkos-rays')
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=1800)
    log = result.stdout
    (folder / 'render.log').write_text(log)
    result.check_returncode()
    if backend:
        for label in ('Experimental Kokkos rays', 'Kokkos phase 2'):
            if not re.search(rf'^{label}: {backend}\b', log, re.M | re.I):
                raise RuntimeError(f'{label}: expected {backend}; inspect {folder}/render.log')
        for flag, label in (('--ring-refine', 'Kokkos ring refinement'), ('--bundles', 'Kokkos Jacobi BL')):
            if flag in args and f'{label}: {backend}' not in log:
                raise RuntimeError(f'Missing {label} on {backend}: {folder}')
    elif 'Backend used: cpu' not in log or 'Experimental Kokkos rays' in log:
        raise RuntimeError(f'Unexpected CPU baseline: {folder}')
    seconds = float(re.search(r'^Time: ([\d.eE+-]+)s', log, re.M)[1])
    image, = folder.glob('*.png')
    tag = {None: 'cpu', 'Cuda': 'gpu-cuda-kokkos', 'OpenMP': 'cpu-kokkos-openmp'}[backend]
    if f'Backend used: {tag}' not in log.splitlines() or f'_{tag}_' not in image.name:
        raise RuntimeError(f'Inconsistent backend metadata: expected {tag} in {folder}')
    return seconds, image


def cases(extended, bg):
    for method in ('rk4', 'dopri5'):
        for opacity in ('1', '0.55'):
            yield method, opacity, ['--ks', '--'+method, '--disk-interstellar']
    if extended:
        yield 'bl', '1', ['--bl', '--rk4', '--disk-stratified']
        yield 'gks-charge', '1', ['--gks', '--charge', '.2', '--disk-interstellar']
        yield 'gks-lambda', '1', ['--gks', '--charge', '.2', '--lambda', '1e-6', '--disk-interstellar']
        yield 'separable', '1', ['--bl', '--semi-analytic', '--disk-interstellar']
        yield 'elliptic', '1', ['--ks', '--elliptic-closed', '--disk-blackbody']
        yield 'white', '1', ['--ks', '--white-hole', '--disk-blackbody']
        yield 'wormhole', '1', ['--wormhole', '--bg-b', str(bg.with_name('sfondo3.jpg'))]
        yield 'jacobi', '1', ['--bl', '--bundles', '--rk4', '--disk-interstellar', '--ring-refine', '2']
        yield 'rings', '1', ['--ks', '--dopri5', '--disk-interstellar', '--ring-refine', '2']


def teo_cases(bg):
    for profile in ('teo-spherical', 'teo'):
        for spin in ('-0.1', '0', '0.1', '0.5'):
            yield f'{profile}-spin{spin}', '1', [
                '--wormhole', '--wh-metric', profile, '--wh-spin', spin,
                '--bg-b', str(bg), '--step-init', '1', '--integrator-tol', '2e-5',
                '--max-steps', '60000', '--camera-spp', '1']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--backend', choices=['Cuda', 'OpenMP'], default='Cuda')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--size', type=int, nargs=2, default=[854, 480])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--teo', action='store_true', help='compare both Teo profiles at four spins')
    modes.add_argument('--extended', action='store_true', help='also test all charts and refinement')
    opts = parser.parse_args()
    if min(opts.runs, *opts.size) < 1:
        parser.error('runs and dimensions must be positive')
    binary = str(opts.binary.resolve(strict=True))
    bg = Path(__file__).resolve().parents[1] / 'assets/backgrounds/sfondo5.jpg'
    if not bg.is_file() or ((opts.extended or opts.teo) and not bg.with_name('sfondo3.jpg').is_file()):
        parser.error('Missing benchmark backgrounds')
    root = Path(tempfile.mkdtemp(prefix='kt-benchmark-', dir='.')).resolve()
    print(root, flush=True)
    with (root / 'results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method','opacity','run','cpu_s','kernel_s','max_rgb_delta','mean_rgb_delta','pixels_gt10','delta_460_373','delta_875_466'])
        scenes = teo_cases(bg) if opts.teo else cases(opts.extended, bg)
        for method, opacity, flags in scenes:
            wormhole = method == 'wormhole'
            args = [*flags, '--custom-res', *map(str, opts.size),
                    '--disk-opacity', opacity, '--disk-layers', '2',
                    '--disk-brightness', '1', '--a', '0.5', '--r-obs', '6' if wormhole else '40',
                    '--theta', '90' if wormhole else '80', '--fov', '60' if wormhole else '45',
                    '--radiance', '--bg', str(bg)]
            if opts.teo:
                args = [*flags, '--custom-res', *map(str, opts.size), '--r-obs', '15',
                        '--theta', '80', '--fov', '30', '--bg', str(bg.with_name('sfondo3.jpg'))]
            times = []
            for i in range(opts.runs+1):
                pair = {}
                for backend in ([None, opts.backend] if i%2 else [opts.backend, None]):
                    folder = root / f'{method}-{opacity}-{i}-{backend or "cpu"}'
                    pair[backend] = render(binary, args, folder, backend)
                cpu, a = pair[None]
                kernel, b = pair[opts.backend]
                with Image.open(a) as ref, Image.open(b) as got:
                    if ref.size != tuple(opts.size) or got.size != ref.size:
                        raise RuntimeError('Unexpected frame dimensions')
                    diff = ImageChops.difference(ref.convert('RGB'), got.convert('RGB'))
                peak = max(hi for lo, hi in diff.getextrema())
                mae = statistics.mean(ImageStat.Stat(diff).mean)
                if i:  # pair zero warms both backends
                    times.append((cpu,kernel))
                    red, green, blue = diff.split()
                    worst = ImageChops.lighter(red, ImageChops.lighter(green, blue))
                    count = sum(worst.histogram()[11:])
                    probes = [worst.getpixel(xy) for xy in ((460, 373), (875, 466))] if ref.size == (1280, 720) else ['', '']
                    writer.writerow([method, opacity, i, cpu, kernel, peak, mae, count, *probes])
                    stream.flush()
            print(method, opacity, 'median seconds CPU /', opts.backend,
                  *map(statistics.median, zip(*times)), flush=True)


if __name__ == '__main__':
    main()
