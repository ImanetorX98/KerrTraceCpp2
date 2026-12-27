"""Regression checks on the production binary, with temporary outputs only."""
import json
import os
from pathlib import Path
import subprocess
import re
import shutil
import sys
import tempfile

binary = str(Path(sys.argv[1]).resolve())
failures = []
def check(ok, message):
    print(('[PASS] ' if ok else '[FAIL] ') + message, flush=True)
    if not ok:
        failures.append(message)

with tempfile.TemporaryDirectory(prefix='kerrtrace-cli-') as directory:
    root = Path(directory)
    for index, (args, method, tol) in enumerate([
        (['--ks'], 'DOPRI5', 1e-9),
        (['--ks', '--rk4'], 'RK4-doubling', 1e-7),
        (['--ks', '--tol', '1e-8'], 'DOPRI5', 1e-8),
        (['--ks', '--rk4', '--integrator-tol', '2e-5'], 'RK4-doubling', 2e-5),
        (['--bl'], 'RK4-doubling', 1e-7),
        (['--wormhole'], 'DOP853', 1e-9),
        (['--wormhole', '--rk4', '--tol', '1e-8'], 'DOP853', 1e-8),
        (['--wormhole', '--wh-metric', 'teo'], 'RK4-doubling', 1e-7),
    ]):
        run = subprocess.run([binary, '--custom-res', '32', '18', '--out-dir',
                              str(root / str(index)), *args], capture_output=True, text=True, timeout=60)
        mode = next((line for line in run.stdout.splitlines() if line.startswith('Mode:')), '')
        match = re.search(r'\btol=(\S+)', mode)
        # DOPRI5 at 1e-9 is the default only for a frame planned on the CPU; a
        # GPU build tracing on Metal or CUDA keeps RK4 step doubling at 1e-7
        # (or the --tol given).
        backend = re.search(r'\bbackend=(\S+)', mode)
        if method == 'DOPRI5' and backend and backend[1] != 'cpu':
            method, tol = 'RK4-doubling', (1e-7 if tol == 1e-9 else tol)
        check(run.returncode == 0 and method in mode and match and float(match[1]) == tol,
              f'integrator and tolerance: {args} ({backend[1] if backend else "?"})')
    frames = root / 'frames'
    base = [binary, '--anim', '--frames', '1', '--custom-res', '32', '18',
            '--a', '0.5', '--theta', '80', '--phi', '15', '--r-obs', '40', '--fov', '45',
            '--bl', '--max-steps', '2000', '--frames-dir', str(frames)]
    run = subprocess.run(base + ['--no-encode'], capture_output=True, text=True, timeout=60)
    check(run.returncode == 0 and 'θ=80.0°' in run.stdout and 'φ=15.0°' in run.stdout
          and 'r=40.00' in run.stdout and 'a=0.5000' in run.stdout,
          'animation inherits finite base parameters in the production build')
    check((frames / 'frame_00000.png').exists(), 'animation writes a frame')
    run = subprocess.run([binary, '--custom-res', '32', '18', '--a', '.5', '--theta', '80',
        '--phi', '15', '--r-obs', '40', '--fov', '45', '--bl', '--max-steps', '2000'],
        capture_output=True, text=True, timeout=60)
    saved = re.findall(r'^Saved: (.+)$', run.stdout, re.MULTILINE)
    check(run.returncode == 0 and bool(saved) and Path(saved[-1]).read_bytes()
          == (frames / 'frame_00000.png').read_bytes(),
          'one-frame animation matches a still, including the requested field of view')
    if os.name != 'nt':
        fake = root / 'bin'
        fake.mkdir()
        ffmpeg = fake / 'ffmpeg'
        ffmpeg.write_text('#!/bin/sh\nexit 1\n')
        ffmpeg.chmod(0o755)
        env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ.get('PATH', ''))
        run = subprocess.run(base + ['--output', str(root / 'failed.mp4')],
                             env=env, capture_output=True, text=True, timeout=60)
        check(run.returncode != 0, 'encoding failure is reported as process failure')
        check((frames / 'frame_00000.png').exists(), 'encoding failure preserves rendered frames')
    real_ffmpeg = shutil.which('ffmpeg')
    if real_ffmpeg:
        # Quotes, spaces and dollars are literal path characters; encoding must
        # not delete unrelated files in a user-supplied frames directory.
        special = root / "frames '$ literal"
        special.mkdir()
        marker = special / 'notes.txt'
        marker.write_text('keep me')
        video = root / "video '$ literal.mp4"
        args = base.copy()
        args[-1] = str(special)
        run = subprocess.run(args + ['--output', str(video)],
                             capture_output=True, text=True, timeout=60)
        check(run.returncode == 0 and video.exists() and video.stat().st_size > 0,
              'real FFmpeg writes a video with literal special characters in paths')
        check(marker.exists() and not (special / 'frame_00000.png').exists(),
              'successful encoding removes only the consumed frames')
    disk = ['blackbody', '1.5', '6', '2', '1', '9000', '.3', '32', '128', '.5', '1']
    small = [binary, '--wormhole', '--custom-res', '8', '6', '--out-dir', str(root)]
    for extra, good, what in (
            (['--wh-disk-b', *disk, '--wh-tilt-b', '-30', '45', '--wh-mouth-b', '10', '-20', '30'], True,
             'negative tilt and mouth angles are accepted'),
            (['--wh-tilt-a', '30', '0'], False, 'a tilt without its disk is refused'),
            (['--wh-disk-a', *disk, '--wh-tilt-a', '30'], False, 'a tilt without azimuth is refused'),
            (['--wh-disk-a', *disk, '--wh-mass', '.8', '--wh-disk-orbits', 'circular'], True,
             'circular orbits with a mass are accepted'),
            (['--wh-disk-a', *disk, '--wh-disk-orbits', 'circular'], False, 'circular orbits without a mass are refused'),
            (['--wh-disk-a', *disk, '--wh-mass', '.8', '--wh-disk-orbits', 'circular',
              '--wh-disk-flux', 'derived'], True, 'a derived flux on circular orbits is accepted'),
            (['--wh-disk-a', *disk, '--wh-mass', '.8', '--wh-disk-flux', 'derived'], False,
             'a derived flux on chosen speeds is refused'),
            (['--wh-disk-a', *disk, '--wh-disk-edge', '.25'], True, 'fading rims are accepted'),
            (['--wh-disk-a', *disk, '--wh-disk-edge', '.7'], False, 'rims wider than the disk are refused'),
            (['--wh-spin', '.2'], True, 'DNEG accepts a spin'),
            (['--wh-spin', '.2', '--wh-disk-a', *disk, '--wh-mass', '.8', '--wh-disk-orbits',
              'circular', '--wh-disk-flux', 'derived'], True, 'a spinning DNEG has derived disks'),
            (['--wh-spin', '1.5'], False, 'a spin above 1 is refused'),
            (['--wh-spin', '.2', '--kokkos-rays'], False, 'a spinning DNEG is refused on Kokkos'),
            (['--wh-metric', 'teo', '--wh-mass', '.5'], False, 'a mass with the Teo metric is refused'),
            (['--wh-disk-a', *disk, '--wh-mass', '4', '--wh-disk-orbits', 'circular'], False,
             'a disk that ends inside the ISCO is refused'),
            (['--wh-mouth-b', '10', 'x', '0'], False, 'a mouth angle that is not a number is refused')):
        run = subprocess.run([*small, *extra], capture_output=True, text=True, timeout=60)
        check((run.returncode == 0) == good, what)
    hole = [binary, '--custom-res', '16', '9', '--out-dir', str(root)]
    for extra, good, what in (
            (['--disk-edge', '.25', '--disk-temperature', '7000'], True, 'the black hole takes fading rims and a temperature'),
            (['--disk-edge', '.7'], False, "a black hole's rims wider than the disk are refused"),
            (['--disk-edge', 'nan'], False, 'a rim that is not a number is refused'),
            (['--disk-temperature', '300'], False, 'a temperature below the colour ramp is refused'),
            (['--disk-radio', '--disk-time', '100', '--beam', '5', '--camera-roll', '108'], True, 'the radio disk is accepted'),
            (['--disk-interstellar', '--disk-flow', 'renew'], True, "the black hole's texture can be renewed"),
            (['--disk-time', '100'], False, 'a disk without a texture has none to carry'),
            (['--disk-radio', '--bundles'], False, 'the radio disk is refused with bundles'),
            (['--disk-radio', '--beam', '-1'], False, 'a negative beam is refused'),
            (['--wormhole', '--disk-time', '100'], False, "the black hole's texture is refused on a wormhole"),
            (['--disk-edge', '.25', '--bundles'], False, 'fading rims are refused with bundles'),
            (['--wormhole', '--disk-edge', '.25'], False, "the black hole's rims are refused on a wormhole")):
        run = subprocess.run([*hole, *extra], capture_output=True, text=True, timeout=60)
        check((run.returncode == 0) == good, what)
    # The physics checks themselves are kerrtrace.verify: here only the command.
    report = root / 'verify.json'
    run = subprocess.run([binary, '--verify', '--verify-json', str(report)], capture_output=True, text=True, timeout=120)
    checks = json.loads(report.read_text()) if report.exists() else {}
    check(run.returncode == 0 and checks.get('passed') is True and len(checks['checks']) > 30,
          '--verify passes and writes its report')
    run = subprocess.run([binary, '--verify', '--a', '.5'], capture_output=True, text=True, timeout=60)
    check(run.returncode != 0, '--verify refuses the options of a render')
    # A path through the throat: the animation is the still of a carried camera,
    # and without --frames its length is the path's.
    route = root / 'route.path'
    route.write_text('t r theta look fov\n0 3 72 0 60\n1 -3 72 90 60\n')
    away = root / 'away.path'
    away.write_text('t r\n0 40\n1 0.5\n')
    steps = root / 'steps'
    wormhole = [binary, '--wormhole', '--custom-res', '16', '9']
    run = subprocess.run([*wormhole, '--camera-path', str(route), '--fps', '3', '--no-encode',
                          '--frames-dir', str(steps)], capture_output=True, text=True, timeout=60)
    check(run.returncode == 0 and len(list(steps.glob('*.png'))) == 3, "a camera path sets the animation's length")
    run = subprocess.run([*wormhole, '--wh-camera', 'carried', '--r-obs', '-3', '--theta', '72', '--wh-look', '90',
                          '--fov', '60', '--out-dir', str(root)], capture_output=True, text=True, timeout=60)
    saved = re.findall(r'^Saved: (.+)$', run.stdout, re.MULTILINE)
    check(run.returncode == 0 and bool(saved) and (steps / 'frame_00002.png').exists()
          and Path(saved[-1]).read_bytes() == (steps / 'frame_00002.png').read_bytes(),
          "the path's last frame is the still of the carried camera")
    run = subprocess.run([*wormhole, '--camera-path', str(route), '--fps', '3', '--no-encode',
                          '--camera-top-speed', '.5', '--frames-dir', str(steps)],
                         capture_output=True, text=True, timeout=60)
    check(run.returncode == 0 and max(map(float, re.findall(r'v=([.0-9]+)c', run.stdout)), default=0) == .5,
          "the fastest point of the path has the speed asked for")
    # Motion blur: one instant is the plain frame; more are the mean of the scene while the shutter is open.
    def orbit(name, *extra):
        folder = root / name
        run = subprocess.run([binary, '--anim', '--frames', '3', '--phi-end', '30', '--no-encode', '--custom-res', '32',
                              '18', '--bg', str(chart), '--fov', '70', '--frames-dir', str(folder), *extra],
                             capture_output=True, text=True, timeout=60)
        return [p.read_bytes() for p in sorted(folder.glob('*.png'))] if run.returncode == 0 else []
    chart = root / 'chart.ppm'
    chart.write_bytes(b'P6 64 32 255\n' + b''.join(bytes([255 * (x // 2 % 2)] * 3) for _ in range(32) for x in range(64)))
    plain = orbit('sharp')
    check(len(plain) == 3 and orbit('one', '--motion-blur', '1') == plain, 'motion blur with one instant changes nothing')
    blurred = orbit('blurred', '--motion-blur', '8')
    check(len(blurred) == 3 and all(a != b for a, b in zip(blurred, plain)), 'motion blur changes the frames')
    check(orbit('wide', '--motion-blur', '8', '--shutter', '1') not in ([], blurred), 'the shutter sets the length of the blur')
    folder = root / 'auto'
    run = subprocess.run([binary, '--anim', '--frames', '3', '--phi-end', '30', '--no-encode', '--custom-res', '32',
                          '18', '--bg', str(chart), '--fov', '70', '--frames-dir', str(folder), '--motion-blur', 'auto'],
                         capture_output=True, text=True, timeout=60)
    counts = set(re.findall(r'instants=(\d+)', run.stdout))
    check(run.returncode == 0 and len(counts) == 1
          and [p.read_bytes() for p in sorted(folder.glob('*.png'))][1] == orbit('same', '--motion-blur', *counts)[1],
          'automatic motion blur is the blur with the number of instants it reports')
    # --time-scale: B's sky turns before a still camera, and nothing outruns light.
    def scaled(name, *extra):
        folder = root / name
        run = subprocess.run([*wormhole, '--no-encode', '--fps', '1', '--wh-spin', '.05', '--bg', str(chart),
                              '--frames-dir', str(folder), *extra], capture_output=True, text=True, timeout=60)
        return run, [p.read_bytes() for p in sorted(folder.glob('*.png'))]
    still = ('--anim', '--frames', '2', '--r-obs', '5')
    run, frames = scaled('unscaled', *still)
    check(run.returncode == 0 and frames[0] == frames[1], 'without a time scale the skies stand still')
    run, frames2 = scaled('scaled', *still, '--time-scale', '2')
    check(run.returncode == 0 and frames2[0] == frames[0] and frames2[1] != frames2[0],
          "with a time scale the spin turns the sky of B")
    gas = ('--wh-disk-a', 'interstellar', '1.5', '6', '3', '1', '6500', '.3', '32', '128', '.5', '1', *still,
           '--time-scale', '40')
    flows = [scaled('flow' + flow, *gas, '--wh-disk-flow', flow)[1] for flow in ('renew', 'rigid', 'wind')]
    check(len({tuple(f) for f in flows}) == 3 and scaled('flow', *gas)[1] == flows[0],
          "the three disk flows differ, and a time scale renews the texture")
    def photo(*extra):
        run = subprocess.run([*wormhole, *gas[:12], '--r-obs', '5', '--bg', str(chart), '--out-dir', str(root), *extra],
                             capture_output=True, text=True, timeout=60)
        saved = re.findall(r'^Saved: (.+)$', run.stdout, re.MULTILINE)
        return Path(saved[-1]).read_bytes() if run.returncode == 0 and saved else b''
    fresh = photo()
    check(fresh != b'' and photo('--wh-disk-time', '0', '--wh-disk-flow', 'wind') == fresh
          and photo('--wh-disk-time', '90') not in (b'', fresh), "the gas winds a still's texture for the time asked")
    slow = root / 'slow.path'
    slow.write_text('t r\n0 12\n2 4\n')
    run, _ = scaled('fast', '--camera-path', str(slow), '--time-scale', '1')
    needed = re.search(r'at least ([\d.]+)', run.stderr + run.stdout)
    check(run.returncode != 0 and bool(needed), 'a camera faster than light is refused with the scale it needs')
    run, _ = scaled('right', '--camera-path', str(slow), '--time-scale', needed[1] if needed else '0')
    check(run.returncode == 0 and 'fastest camera 0.9' in run.stdout, 'the scale it asks for is enough')
    # The geometry of a moving camera carries its Doppler factor: recoloured, it is the direct render.
    sky = root / 'sky.ppm'
    sky.write_bytes(b'P6 4 2 255\n' + bytes([90, 120, 150] * 8))
    fast = ['--custom-res', '32', '18', '--r-obs', '20', '--fov', '70', '--camera-velocity', '-.5', '0', '.2']
    kgeo = root / 'fast.kgeo'
    images = []
    for args in (fast, [*fast, '--geo-only', '--geo-file', str(kgeo)], ['--color-only', str(kgeo)]):
        run = subprocess.run([binary, *args, '--bg', str(sky), '--out-dir', str(root)],
                             capture_output=True, text=True, timeout=60)
        images += [Path(p).read_bytes() for p in re.findall(r'^Saved: (.+)$', run.stdout, re.MULTILINE)]
    check(len(images) == 2 and images[0] == images[1], "a moving camera's .kgeo recolours to the direct render")
    for extra, what in (
            (['--wormhole', '--camera-path', str(route), '--r-end', '5'], 'a path with --r-end is refused'),
            (['--wormhole', '--camera-path', str(root / 'none.path')], 'a missing path file is refused'),
            (['--camera-path', str(route)], "the look column is refused on a black hole"),
            (['--camera-path', str(away)], 'a path into the black hole is refused'),
            (['--wormhole', '--camera-path', str(route), '--camera-velocity', '-.5', '0', '0'],
             'a path with a velocity of its own is refused'),
            (['--wormhole', '--camera-top-speed', '.5'], 'a top speed without a path is refused'),
            (['--wormhole', '--camera-velocity', '-.8', '.8', '0'], 'a camera faster than light is refused'),
            (['--camera-velocity', '0', '0', '.5', '--r-obs', '1.9', '--a', '.9', '--theta', '90'],
             'a moving camera in the ergosphere is refused'),
            (['--wh-camera', 'carried'], 'a carried camera without a wormhole is refused'),
            (['--anim', '--shutter', '.5'], 'a shutter without motion blur is refused'),
            (['--anim', '--motion-blur', '0'], 'motion blur without instants is refused'),
            (['--anim', '--custom-res', '7680', '4320'], 'a video above 4K is refused'),
            (['--custom-res', '20000', '10'], 'an image wider than 16K is refused'),
            (['--wormhole', '--anim', '--wh-disk-flow', 'boil'], 'an unknown disk flow is refused'),
            (['--wh-disk-flow', 'renew'], 'a disk flow without a wormhole is refused'),
            (['--wormhole', '--wh-disk-time', '-1'], 'a negative disk time is refused'),
            (['--time-scale', '5'], 'a time scale for a still is refused'),
            (['--anim', '--time-scale', '0'], 'a time scale of zero is refused'),
            (['--wormhole', '--camera-path', str(route), '--time-scale', '50', '--camera-top-speed', '.5'],
             'a time scale with a speed of its own is refused'),
            (['--motion-blur', 'auto'], 'automatic motion blur of a still is refused')):
        run = subprocess.run([*hole, '--no-encode', '--frames-dir', str(steps), *extra],
                             capture_output=True, text=True, timeout=60)
        check(run.returncode != 0, what)

    # The CLI must not claim a successful geometry save when the path is invalid.
    run = subprocess.run([binary, '--geo-only', '--geo-file', str(root / 'missing/frame.kgeo'),
                          '--custom-res', '4', '4', '--max-steps', '20'],
                         capture_output=True, text=True, timeout=60)
    check(run.returncode != 0 and 'Geo saved:' not in run.stdout,
          'invalid output path does not produce a success message')

    # A .kgeo records the visibility settings it was traced with; --color-only
    # warns when they differ, and stays quiet when they match.
    geo = root / 'interstellar.kgeo'
    run = subprocess.run([binary, '--custom-res', '32', '18', '--a', '.5', '--max-steps', '2000',
                          '--disk-interstellar', '--geo-only', '--geo-file', str(geo)],
                         capture_output=True, text=True, timeout=60)
    check(run.returncode == 0 and geo.exists(), 'geometry-only trace writes a .kgeo')
    def recolor(*extra):
        return subprocess.run([binary, *extra, '--color-only', str(geo)],
                              capture_output=True, text=True, timeout=60)
    run = recolor('--disk-interstellar')
    check(run.returncode == 0 and 'Warning' not in run.stderr,
          'recolouring with the traced settings gives no warning')
    run = recolor()
    check(run.returncode == 0 and 'traced with palette "interstellar", now "blackbody"' in run.stderr,
          'recolouring with another palette warns that the geometry is the old one')
    run = recolor('--disk-interstellar', '--disk-interstellar-edge-transparency', '0.2')
    check(run.returncode == 0 and 'visibility.interstellar_edge_transparency is 0.2' in run.stderr
          and 'traced with 0.02' in run.stderr,
          'recolouring with another rim transparency names the setting')
    run = recolor('--disk-interstellar', '--disk-edge', '0.25')
    check(run.returncode == 0 and 'visibility.disk_edge is 0.25' in run.stderr,
          'recolouring sharp rims as fading ones names the setting')

sys.exit(bool(failures))
