#!/usr/bin/env python3
"""An installed KerrTraceCpp2 works outside the repository (cmake --install, Homebrew).

Installs the build into a temporary prefix, then runs the installed binary the
way Homebrew users do: through a symlink in another directory, found on the
PATH, from an unrelated working directory.
  1. bin/kerr_tracer and bin/kgeo_to_npy are installed (and, on macOS, the
     Metal shader in share/kerrtrace/);
  2. the binary renders, and a Metal build finds its shader there;
  3. --out-dir and $KERRTRACE_OUT_DIR decide where the image goes.
"""
import os
import platform
import shutil
import subprocess
import sys
import tempfile

build_dir = sys.argv[1]
failures = 0


def check(ok, description):
    global failures
    print(("[PASS] " if ok else "[FAIL] ") + description)
    if not ok:
        failures += 1


with tempfile.TemporaryDirectory() as tmp:
    prefix = os.path.join(tmp, "prefix")
    r = subprocess.run(["cmake", "--install", build_dir, "--prefix", prefix],
                       capture_output=True, text=True)
    check(r.returncode == 0, "cmake --install succeeds")
    binary = os.path.join(prefix, "bin", "kerr_tracer")
    check(os.path.isfile(binary) and os.path.isfile(os.path.join(prefix, "bin", "kgeo_to_npy")),
          "bin/kerr_tracer and bin/kgeo_to_npy are installed")
    shader = os.path.join(prefix, "share", "kerrtrace", "tracer.metal")
    if platform.system() == "Darwin":
        check(os.path.isfile(shader), "the Metal shader is installed in share/kerrtrace/")

    # Homebrew: a symlink in another bin directory, on the PATH.
    linkdir = os.path.join(tmp, "linkbin")
    os.makedirs(linkdir)
    os.symlink(binary, os.path.join(linkdir, "kerr_tracer"))
    cwd = os.path.join(tmp, "work")
    os.makedirs(cwd)
    env = dict(os.environ, PATH=linkdir + os.pathsep + os.environ.get("PATH", ""))
    env.pop("KERRTRACE_OUT_DIR", None)

    def render(extra, env_extra=None):
        e = dict(env, **(env_extra or {}))
        return subprocess.run(["kerr_tracer", "--custom-res", "32", "18"] + extra,
                              capture_output=True, text=True, cwd=cwd, env=e, timeout=300)

    flag_dir = os.path.join(tmp, "by_flag")
    r = render(["--out-dir", flag_dir])
    out = r.stdout + r.stderr
    check(r.returncode == 0, "the installed binary renders, run from the PATH through a symlink")
    check("Cannot load tracer.metal" not in out, "a Metal build finds its installed shader")
    check(os.path.isdir(flag_dir) and any(f.endswith(".png") for f in os.listdir(flag_dir)),
          "--out-dir decides where the image goes")

    env_dir = os.path.join(tmp, "by_env")
    r = render([], {"KERRTRACE_OUT_DIR": env_dir})
    check(r.returncode == 0 and os.path.isdir(env_dir)
          and any(f.endswith(".png") for f in os.listdir(env_dir)),
          "$KERRTRACE_OUT_DIR decides it when there is no --out-dir")

print("FAILED" if failures else "ALL PASSED")
sys.exit(1 if failures else 0)
