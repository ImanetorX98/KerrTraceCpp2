"""kgeo_to_npy must produce a .npy whose records are the .kgeo pixels, byte for byte,
and kerr_tracer --npy must write the same .npy and .json without the tool (audit B4):
from a fresh trace (--geo-only, with or without a .kgeo), from a loaded .kgeo
(--color-only) and from a full render.

Uses only the standard library (no NumPy): the .npy header is a Python literal.

usage: kgeo_npy_regression.py <kerr_tracer> <kgeo_to_npy>
"""
import ast
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

tracer, converter = (str(Path(p).resolve()) for p in sys.argv[1:3])
failures = []


def check(ok, message):
    print(('[PASS] ' if ok else '[FAIL] ') + message, flush=True)
    if not ok:
        failures.append(message)


with tempfile.TemporaryDirectory(prefix='kerrtrace-npy-') as d:
    kgeo = Path(d) / 'frame.kgeo'
    subprocess.run([tracer, '--custom-res', '48', '27', '--a', '0.9', '--theta', '80',
                    '--r-obs', '40', '--bl', '--bundles', '--max-steps', '20000',
                    '--geo-only', '--geo-file', str(kgeo)],
                   check=True, capture_output=True, timeout=300)
    subprocess.run([converter, str(kgeo), str(Path(d) / 'frame')],
                   check=True, capture_output=True, timeout=60)
    npy = (Path(d) / 'frame.npy').read_bytes()
    meta = json.loads((Path(d) / 'frame.json').read_text())
    raw = kgeo.read_bytes()

    check(npy[:8] == b'\x93NUMPY\x01\x00', '.npy magic and version 1.0')
    hlen = struct.unpack('<H', npy[8:10])[0]
    header = ast.literal_eval(npy[10:10 + hlen].decode('latin1'))
    check((10 + hlen) % 64 == 0, 'data starts on a 64-byte boundary')
    check(header['shape'] == (27, 48) and header['fortran_order'] is False, 'shape is (H, W), C order')

    sizes = {'|u1': 1, '<f4': 4, '<u4': 4, '<f8': 8}
    itemsize = sum(sizes[f[1]] * (f[2][0] if len(f) > 2 else 1) for f in header['descr'])
    names = [f[0] for f in header['descr']]
    check(itemsize == 80, f'record is 80 bytes like GeoPixel (got {itemsize})')
    check(names[:4] == ['outcome', '_pad', 'ring_order', 'r'] and 'sky_dph_b' in names
          and names[-6:] == ['second_r', 'second_redshift', 'second_phi', 'second_hit',
                             'second_ring_order', '_pad2'] and len(names) == 24,
          'all 24 GeoPixel fields named in declaration order')

    # v7 header (same layout as v5): magic, version, byte-order tag, header bytes, record size,
    # meta size, KGeoMeta (W, H first), provenance length + JSON, records.
    version, tag, header_bytes, record_size = struct.unpack('<IIII', raw[4:20])
    check(version == 7 and tag == 0x01020304 and record_size == 80, 'v7 header, little-endian, 80-byte records')
    pixels_kgeo = raw[header_bytes:]
    check(npy[10 + hlen:] == pixels_kgeo, 'records byte-identical to the .kgeo pixels')
    W, H = struct.unpack('<II', raw[24:32])
    check((meta['W'], meta['H']) == (W, H) and meta['kgeo_version'] == version,
          'metadata sidecar matches the .kgeo header')
    prov = meta['provenance']
    check(prov['provenance_complete'] is True and prov['spacetime'] == 'knds'
          and prov['metric.a'] == 0.9 and prov['solver.bundles'] is True
          and prov['solver.chart'] == 'bl' and prov['camera.width'] == 48,
          'provenance names the metric, camera and solver it was traced with')
    check(prov['fields'].startswith('outcome:u1:0:1,_pad:u1:1:2,ring_order:u1:3:1,r:f4:4:4'), 'record schema in the provenance')

    # kerr_tracer --npy: the same two files, written by the tracer itself.
    frame_args = ['--custom-res', '48', '27', '--a', '0.9', '--theta', '80',
                  '--r-obs', '40', '--bl', '--bundles', '--max-steps', '20000']
    tool_npy, tool_json = npy, (Path(d) / 'frame.json').read_text()

    def tracer_run(args, cwd=d):
        return subprocess.run([tracer] + args, cwd=cwd, capture_output=True, text=True, timeout=300)

    r = tracer_run(frame_args + ['--geo-only', '--geo-file', str(Path(d) / 'again.kgeo'),
                                 '--npy', str(Path(d) / 'direct')])
    direct = Path(d) / 'direct.npy'
    check(r.returncode == 0 and direct.exists(), '--geo-only --npy writes the .npy')
    if direct.exists():
        check(direct.read_bytes() == tool_npy, '--npy from a fresh trace equals kgeo_to_npy, byte for byte')
        check((Path(d) / 'direct.json').read_text() == tool_json, '... and so does its .json')

    # Without --geo-file no .kgeo is written (it would go to the build's out/):
    # --npy replaces the intermediate file. A relative prefix is the cwd's.
    run_dir = Path(d) / 'run'
    run_dir.mkdir()
    r = tracer_run(frame_args + ['--geo-only', '--npy', 'only'], cwd=str(run_dir))
    check(r.returncode == 0 and (run_dir / 'only.npy').exists() and 'Geo saved' not in r.stdout,
          '--geo-only --npy without --geo-file writes the .npy and no .kgeo')

    r = tracer_run(['--color-only', str(kgeo), '--npy', str(Path(d) / 'loaded')])
    loaded = Path(d) / 'loaded.npy'
    check(r.returncode == 0 and loaded.exists() and loaded.read_bytes() == tool_npy
          and (Path(d) / 'loaded.json').read_text() == tool_json,
          '--color-only <kgeo> --npy exports the loaded file like kgeo_to_npy')

    # A full render captures its geometry for --npy alone, as it does for --geo-file.
    def full_render(extra):
        r = tracer_run(frame_args + extra, cwd=str(run_dir))
        for line in r.stdout.splitlines():   # the render's PNG lands in the build's out/
            if line.startswith('Saved: '):
                Path(line[len('Saved: '):].strip()).unlink(missing_ok=True)
        return r
    r1 = full_render(['--npy', str(Path(d) / 'full')])
    r2 = full_render(['--geo-file', str(Path(d) / 'full.kgeo')])
    full, full_kgeo = Path(d) / 'full.npy', Path(d) / 'full.kgeo'
    if r1.returncode == 0 and r2.returncode == 0 and full.exists() and full_kgeo.exists():
        fk = full_kgeo.read_bytes()
        fh = struct.unpack('<I', fk[12:16])[0]
        fn = full.read_bytes()
        fl = struct.unpack('<H', fn[8:10])[0]
        check(fn[10 + fl:] == fk[fh:], 'a full render with --npy writes the geometry it rendered')
    else:
        check(False, 'a full render with --npy writes the geometry it rendered')

    # The header says what the geometry was traced with, whichever way it was
    # written. A wormhole's full render declared Kerr's a and ISCO.
    def header(args, name):
        path = Path(d) / name
        full_render(args + ['--custom-res', '32', '18', '--geo-file', str(path)])
        # KGeoMeta at byte 24: W and H, then ten doubles
        return struct.unpack('<10d', path.read_bytes()[32:112]) if path.exists() else None
    for label, args in (('Kerr', ['--a', '0.9']),
                        ('DNEG wormhole', ['--wormhole', '--a', '0.5']),
                        ('Teo wormhole', ['--wormhole', '--wh-metric', 'teo', '--a', '0.5'])):
        only, full_h = header(args + ['--geo-only'], 'only.kgeo'), header(args, 'fullh.kgeo')
        check(only is not None and only == full_h,
              f'{label}: a full render and --geo-only write the same header')

sys.exit(1 if failures else 0)
