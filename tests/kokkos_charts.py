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
