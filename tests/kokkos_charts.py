"""Compare complete CPU and Kokkos host frames without image dependencies."""
from pathlib import Path
import subprocess
import sys
import tempfile


def render(folder, args, kernel, radiance=True):
    cmd = [sys.argv[1], '--custom-res', '48', '27', '--r-obs', '40', '--fov', '45',
           '--disk-interstellar', '--out-dir', str(folder), *args]
    if radiance:
        cmd.append('--radiance')
    if kernel:
        cmd.append('--kokkos-rays')
    folder.mkdir()
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    log = run.stdout + run.stderr
    marker = 'Kokkos Jacobi BL:' if '--bundles' in args else 'Kokkos phase 2:'
    if run.returncode or (marker in log) != kernel or ('Kokkos phase 2:' in log) != kernel:
        raise RuntimeError(log)
    if kernel and '--bundles' in args and '--no-bundle-filter' not in args:
        if log.count('Kokkos phase 2:') != 1 or log.count('Kokkos beam refinement:') != 1:
            raise RuntimeError(f'Expected one shading pass and one fused beam grid: {log}')
    if '--elliptic-closed' in args and 'elliptic-closed fallback summary:' not in log:
        raise RuntimeError(log)
    if '--ring-refine' in args and kernel and 'Kokkos ring refinement:' not in log:
        raise RuntimeError(log)
    image, = folder.glob('*.png')
    return image.read_bytes()


for chart in (['--ks'], ['--bl'], ['--gks', '--charge', '.2'],
              ['--gks', '--charge', '.2', '--lambda', '1e-6']):
    for method in ('--rk4', '--dopri5'):
        for opacity, layers in [('1', '1'), ('.55', '1'), ('.55', '2')]:
            args = [*chart, method, '--disk-opacity', opacity, '--disk-layers', layers]
            with tempfile.TemporaryDirectory() as tmp:
                cpu = render(Path(tmp)/'cpu', args, False)
                kernel = render(Path(tmp)/'kernel', args, True)
                if cpu != kernel:
                    raise RuntimeError(f'Host frame mismatch: {args}')
            print('PASS', *args, flush=True)

# Fading rims are opaque in the middle: some rays stop at the disk, some go on.
for solver in (['--ks', '--dopri5'], ['--bl', '--rk4'], ['--bl', '--semi-analytic'],
               ['--ks', '--elliptic-closed', '--disk-blackbody']):
    for linear in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sharp = render(root/'sharp', solver, True, linear)
            args = [*solver, '--disk-edge', '.25', '--disk-temperature', '7000']
            cpu = render(root/'cpu', args, False, linear)
            kernel = render(root/'kernel', args, True, linear)
            if cpu != kernel or sharp == kernel:
                raise RuntimeError(f'Fading rims mismatch or no-op: {args}, radiance={linear}')
        print('PASS rims', *solver, 'radiance', linear, flush=True)

# Opaque Blackbody exercises direct elliptic hits; translucent disks require
# the same numerical continuation and chart as the reference tracer.
for solver in (['--bl', '--semi-analytic'], ['--bl', '--elliptic-closed'],
               ['--ks', '--elliptic-closed']):
    for palette in (['--disk-blackbody'], ['--disk-interstellar'],
                    ['--disk-interstellar', '--disk-opacity', '.55', '--disk-layers', '2']):
        args = [*solver, '--dopri5', *palette]
        with tempfile.TemporaryDirectory() as tmp:
            cpu = render(Path(tmp)/'cpu', args, False)
            kernel = render(Path(tmp)/'kernel', args, True)
            if cpu != kernel:
                raise RuntimeError(f'Solver mismatch: {args}')
        print('PASS', *args, flush=True)

# Distinct constant skies expose a missing Universe B even if both paths
# accidentally select the same texture. Exercise both observer signs.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name, rgb in [('a', bytes([255, 0, 0])), ('b', bytes([0, 0, 255]))]:
        (root/name).write_bytes(b'P6\n2 2\n255\n' + rgb*4)
    (root/'pattern').write_bytes(b'P6\n8 4\n255\n' + bytes((37*i) % 256 for i in range(96)))
    for observer in ('6', '-6'):
        args = ['--wormhole', '--r-obs', observer, '--theta', '90', '--fov', '60',
                '--bg', str(root/'a')]
        shared = render(root/f'shared{observer}', args, True)
        args.extend(['--bg-b', str(root/'b')])
        cpu = render(root/f'cpu{observer}', args, False)
        kernel = render(root/f'kernel{observer}', args, True)
        if cpu != kernel or shared == kernel:
            raise RuntimeError(f'Wormhole sky selection failed at {observer}')
        print('PASS wormhole A/B', observer, flush=True)
        # A sky with a pattern: a turn of a plain one cannot be seen.
        pattern = args[:-1] + [str(root/'pattern')]
        mouth = pattern + ['--wh-mouth-b', '70', '-25', '40']
        turned = render(root/f'turned-cpu{observer}', mouth, False)
        if (turned == render(root/f'unturned{observer}', pattern, False)
                or turned != render(root/f'turned-kernel{observer}', mouth, True)):
            raise RuntimeError(f'Mouth orientation mismatch: {observer}')
        print('PASS wormhole mouth B', observer, flush=True)
        spherical = args + ['--wh-metric', 'teo-spherical', '--wh-spin', '0.1']
        sphere = render(root/f'sphere{observer}', spherical, False)
        if sphere != render(root/f'sphereK{observer}', spherical, True) or sphere == cpu:
            raise RuntimeError(f'Spherical Teo mismatch or missing rotation: {observer}')
        for spin in ('-0.5', '0', '0.5'):
            teo = args + ['--wh-metric', 'teo', '--wh-spin', spin]
            ref = render(root/f'ref{observer}_{spin}', teo, False)
            if ref != render(root/f'teo{observer}_{spin}', teo, True):
                raise RuntimeError(f'Teo mismatch: {observer}, {spin}')

# Compare against a dark horizon too: equality alone would miss two black frames.
for solver in (['--ks', '--dopri5'], ['--bl', '--rk4'], ['--bl', '--semi-analytic'],
               ['--ks', '--elliptic-closed', '--disk-blackbody']):
    for linear in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = [*solver, '--a', '.7', '--white-hole-temp', '5200', '--white-hole-glow', '2']
            dark = render(root/'dark', args, True, linear)
            args.append('--white-hole')
            cpu = render(root/'cpu', args, False, linear)
            kernel = render(root/'kernel', args, True, linear)
            if cpu != kernel or dark == kernel:
                raise RuntimeError(f'White horizon mismatch: {args}, radiance={linear}')
            print('PASS white hole', *solver, 'radiance', linear, flush=True)

# Exercise full tiles and indexed edge retracing in both colour pipelines.
for flags in (['--bundle-edge-grid', '3'], ['--no-bundle-filter', '--disk-blackbody'],
              ['--disk-stratified', '--charge', '.2']):
    for linear in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ['--bl', '--bundles', '--rk4', *flags]
            cpu = render(root/'cpu', args, False, linear)
            kernel = render(root/'kernel', args, True, linear)
            if cpu != kernel:
                raise RuntimeError(f'Jacobi mismatch: {args}, radiance={linear}')
            print('PASS Jacobi', *flags, 'radiance', linear, flush=True)

for flag in ('--ks', '--dopri5', '--white-hole', '--bundle-edge-geometry', '--wormhole'):
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([sys.argv[1], '--kokkos-rays', '--bl', '--bundles', flag,
                              '--custom-res', '16', '9', '--out-dir', tmp],
                             capture_output=True, text=True, timeout=30)
        if not run.returncode or 'Kokkos bundles require' not in run.stderr:
            raise RuntimeError(f'Expected an explicit bundle rejection: {flag}')

# Compare with the unrefined CPU image too, so a no-op cannot pass.
for flags, grid in ((['--ks', '--dopri5'], '2'),
                    (['--bl', '--semi-analytic'], '3'),
                    (['--ks', '--elliptic-closed', '--disk-blackbody'], '2'),
                    (['--bl', '--bundles', '--rk4'], '2')):
    for linear in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = [*flags, '--a', '.7']
            base = render(root/'base', args, False, linear)
            args.extend(['--ring-refine', grid])
            cpu = render(root/'cpu', args, False, linear)
            kernel = render(root/'kernel', args, True, linear)
            if cpu != kernel or base == kernel:
                raise RuntimeError(f'Ring refinement mismatch or no-op: {args}, radiance={linear}')
            print('PASS rings', *args, 'radiance', linear, flush=True)
