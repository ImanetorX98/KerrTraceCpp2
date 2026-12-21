"""Compare complete CPU and Kokkos host frames without image dependencies."""
from pathlib import Path
import subprocess
import sys
import tempfile


def render(folder, args, kernel):
    cmd = [sys.argv[1], '--custom-res', '48', '27', '--r-obs', '40', '--fov', '45',
           '--disk-interstellar', '--radiance', '--out-dir', str(folder), *args]
    if kernel:
        cmd.append('--kokkos-rays')
    folder.mkdir()
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    log = run.stdout + run.stderr
    if run.returncode or ('Kokkos phase 2:' in log) != kernel:
        raise RuntimeError(log)
    if '--elliptic-closed' in args and 'elliptic-closed fallback summary:' not in log:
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
