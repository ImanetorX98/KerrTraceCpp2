KerrTraceCpp2 prebuilt binaries
===============================

Relativistic ray tracer for Kerr black holes, white holes and wormholes.
Source, documentation and sky images: https://github.com/ImanetorX98/KerrTraceCpp2

Contents
  bin/kerr_tracer            the renderer (macOS: Metal GPU, CPU fallback;
                             Linux: CPU, OpenMP)
  bin/kgeo_to_npy            converts .kgeo geometry files to NumPy arrays
  share/kerrtrace/           the Metal shader (macOS only; keep it next to bin/)
  share/doc/KerrTracer/      licence (MIT)

Run it in place, or copy the whole directory anywhere (bin/ and share/ must
stay side by side):

  ./bin/kerr_tracer --a 0.9 --theta 80 --disk-interstellar --custom-res 640 360

The PNG goes to the current directory; --out-dir DIR or KERRTRACE_OUT_DIR=DIR
choose another. The last line, "Saved: ...", gives its path. Add a sky with
--bg <image.jpg> (an equirectangular 360-degree panorama works best; the
repository's assets/backgrounds/ has some).

macOS
  Apple Silicon (arm64), macOS 13 or newer. A browser download is quarantined and macOS
  refuses to open an unsigned binary; clear the flag once:
    xattr -dr com.apple.quarantine kerrtracecpp2-*/

Linux
  Built on Ubuntu 22.04: runs on Ubuntu 22.04+, Debian 12+ and other
  distributions with glibc 2.35 or newer. Needs the OpenMP runtime:
    sudo apt install libgomp1        (Debian/Ubuntu; usually already there)
  For an installable package see the .deb files on the same release page.
