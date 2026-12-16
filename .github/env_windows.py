"""env-windows.yaml, from env.yaml: the release wheel in place of the build
tools, and CUDA's cuFFT from conda-forge in place of the toolkit.

python .github/env_windows.py env.yaml WHEEL > env-windows.yaml, WHEEL a path
or the release's URL."""

import sys

# The core and its CLI load cufft64_12.dll and carry the CUDA runtime
# linked in; cuda-version holds cuFFT to the CUDA release.yml builds with.
CUDA = ["cuda-version=13.0", "libcufft"]
# What only building or testing the package needs.
LEFT = ("maturin", "pytest")


def main(env: str, wheel: str) -> None:
    out = []
    for line in open(env, encoding="utf-8").read().splitlines():
        name = line.strip().removeprefix("- ")
        if line.startswith("    - ") and name.split("==")[0].split(" @")[0] in LEFT:
            continue
        out.append(line)
        if line == "  - pip":
            out += [f"  - {c}" for c in CUDA]
    out.append(f"    - tomo-pal @ {wheel}")
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
