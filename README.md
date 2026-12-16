# Tomo-Pal

BL7C laminography reconstruction GUI (embedded napari viewer, silx plots) and
MCP server on top of [tomoxide](https://github.com/physwkim/tomoxide) via PyO3.

Design: [docs/DESIGN.md](docs/DESIGN.md). GUI manual (Korean):
[docs/manual/README.md](docs/manual/README.md).

## Paper

Tomo-Pal and tomoxide are described in a manuscript submitted to the
*Journal of Synchrotron Radiation*: Sugeun Jo, Sangwoo Kim, Minho Kim,
Yunseo Lee, Won Bae Kim and Jun Lim, "Tomo-Pal and tomoxide: tomography,
laminography and three-dimensional spectroscopic imaging software with
gradient-ascent wobble correction".

## Install

A Rust toolchain and micromamba on Linux, Windows or macOS. Reconstruction
and alignment (`recon.*`, `align.center_sweep`, `align.tilt_scan`,
`align.center_compare`) run on an NVIDIA GPU and need the CUDA toolkit
(`nvcc` on `PATH`); that build runs its tests on Linux, and on Windows is only
built.

```sh
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)                  # micromamba; reopen the shell
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # Rust

git clone --recurse-submodules https://github.com/physwkim/Tomo-Pal.git
cd Tomo-Pal
micromamba create -f env.yaml
micromamba run -n tomo-pal maturin develop --release   # features: pyproject.toml
```

Without CUDA (macOS, or no `nvcc`), build the core without it instead; every
other op runs, and the GPU ops are refused:

```sh
micromamba run -n tomo-pal maturin develop --release -F pyo3/extension-module
```

The CUDA kernels are built for compute capability 7.5, 8.0, 8.6, 8.9, 9.0
and 12.0 (`TOMOXIDE_CUDA_ARCH`, default `75;80;86;89;90;120`, less what the
installed `nvcc` cannot target), as machine code only: a GPU of another
compute capability gets no kernel. For one, set `TOMOXIDE_CUDA_ARCH` to that
list with the GPU's own added before building; this shows it:
`nvidia-smi --query-gpu=name,compute_cap --format=csv`. A value set with
`setx` stays for every later build. CUDA 13's cuFFT supports no GPU below
7.5.

`maturin develop` installs the package editable into the `tomo-pal`
environment with the commands `tomo-pal-gui`, `tomo-pal-mcp` and
`tomo-pal`. The first `recon.run` builds the tomoxide CLI from
`lib/tomoxide` with cargo into `~/.cache/tomo-pal`, so the clone stays where
it was installed from. After a pull that moves `lib/tomoxide`, run
`git submodule update` and `maturin develop --release` again: `recon.run`
refuses a core built from another tomoxide commit.

### Windows, from a release

A release carries a Windows wheel, its CUDA core and tomoxide CLI built for
compute capability 7.5, 8.0, 8.6, 8.9, 9.0 and 12.0, and `env-windows.yaml`,
which installs it with CUDA 13.0's cuFFT from conda-forge: no toolkit,
compiler or Rust. With the NVIDIA driver R580 or newer and micromamba (step
5 below), download the release's `env-windows.yaml` and, in PowerShell:

```powershell
micromamba create -f env-windows.yaml
micromamba run -n tomo-pal tomo-pal-gui --project C:\path\to\project.toml
```

### Windows, from source

Install in this order:

1. NVIDIA driver R580 or newer: `nvidia-smi` reports CUDA Version 13.0 or
   above.
2. [Git for Windows](https://git-scm.com/download/win), keeping the PATH
   choice "Git from the command line and also from 3rd-party software".
   "Use Git and optional Unix tools" puts coreutils' `link.exe` ahead of
   MSVC's, and Rust fails to link with it. The build and `recon.run` call git
   to embed and check the tomoxide commit, so it stays on `PATH`.
3. Rust from `rustup-init.exe` at <https://rustup.rs>. With no Visual Studio
   installed it offers Visual Studio Community 2022 with the C++ build tools;
   take it, or install the VS 2022 Build Tools with "Desktop development with
   C++". Stay on 2022: nvcc refuses an MSVC newer than its release knows.
4. CUDA Toolkit 13.0 (CI builds with 13.0.2). Leave its driver out in a
   custom install when the installed one is newer.
5. micromamba from PowerShell, then open a new prompt:

   ```powershell
   Invoke-Expression ((Invoke-WebRequest -Uri https://micro.mamba.pm/install.ps1 -UseBasicParsing).Content)
   ```

nvcc compiles through Visual Studio's `cl.exe`, which is on `PATH` only in
the "x64 Native Tools Command Prompt for VS 2022" (or after its
`VC\Auxiliary\Build\vcvars64.bat`). Build there, and start the GUI there for
the first `recon.run`, which builds the tomoxide CLI:

```bat
git clone --recurse-submodules https://github.com/physwkim/Tomo-Pal.git
cd Tomo-Pal
micromamba create -f env.yaml
micromamba run -n tomo-pal maturin develop --release
micromamba run -n tomo-pal tomo-pal-gui --project C:\path\to\project.toml
```

## Run

```sh
micromamba run -n tomo-pal tomo-pal-gui --project ~/work/sample/project.toml
```

A `project.toml` that does not exist is created; without `--project` the GUI
asks for one.

## MCP

`tomo-pal-mcp` serves every op as an MCP tool over stdio. `--project` is the
project the tools act on; without it the agent opens or creates one with
`project_open`, which creates one only in the workflow it is told, as the
GUI's New project dialog does: its raw root, geometry `kind` (tomo or
lamino) and whether it is `xanes`. With a GUI open on the same project, the
`gui_*` tools show its user a tab, a viewer's zoom or a graph's range, and
work the window's buttons, fields, tables, viewers and graphs as its user
does, and `gui_screenshot` shows the agent the window.

Claude Code, for every directory:

```sh
claude mcp add tomo-pal --scope user -- \
  micromamba run -n tomo-pal tomo-pal-mcp --project /path/to/project.toml
```

or for this clone only, the repository's `.mcp.json`, with its `--project`
set to your project. `/mcp` in Claude Code shows the server connected.

Codex, `~/.codex/config.toml`:

```toml
[mcp_servers.tomo-pal]
command = "micromamba"
args = ["run", "-n", "tomo-pal", "tomo-pal-mcp",
        "--project", "/path/to/project.toml"]
startup_timeout_sec = 30
tool_timeout_sec = 60
```

## Test

```sh
micromamba run -n tomo-pal python -m pytest
cargo nextest run --no-default-features   # Rust modules without libpython
```
