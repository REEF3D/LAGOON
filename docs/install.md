# Install

LAGOON runs on macOS, Linux and Windows with Python 3.11 to 3.13.

!!! note "Before the first release"
    LAGOON is not on PyPI or conda-forge yet, and the Mac app is not out yet:
    they come with the first release. Until then, install it from GitHub (the
    first tab) or from the sources.

=== "From GitHub"

    ```bash
    python3 -m venv lagoon                # Python 3.11 or newer
    source lagoon/bin/activate            # Windows: lagoon\Scripts\activate
    pip install "lagoon-format @ git+https://github.com/REEF3D/LAGOON#subdirectory=lagoon-format" \
                "lagoon-viz @ git+https://github.com/REEF3D/LAGOON"
    lagoon                                # or: python -m lagoonviz
    ```

    On macOS, Python 3.11 or newer comes from [python.org](https://www.python.org)
    or Homebrew (the system's `python3` is too old); on Windows from python.org.

=== "pip (from the first release)"

    ```bash
    pip install lagoon-viz
    lagoon
    ```

    Best in a fresh environment (`python -m venv lagoon`, or `pipx install
    lagoon-viz`): Homebrew's Python and recent Ubuntu and Debian refuse a plain
    `pip install` outside one ("externally-managed-environment").

=== "conda / pixi (from the first release)"

    ```bash
    conda install -c conda-forge lagoon-viz
    # or, in a pixi project
    pixi add lagoon-viz
    ```

=== "Mac app (from the first release)"

    Download `LAGOON-<version>-macos-arm64.dmg` from the
    [releases](https://github.com/REEF3D/LAGOON/releases) (Macs with Apple
    silicon, M1 and later), open it and drag LAGOON into Applications. Nothing else
    is needed: Python and LAGOON are inside. If macOS says the app cannot be
    opened, open it the first time with right-click → *Open* → *Open*.

    The app's program also runs the command line tools:
    `/Applications/LAGOON.app/Contents/MacOS/LAGOON render CASE view.png` and
    `... LAGOON convert CASE`.

=== "From the sources"

    ```bash
    git clone https://github.com/REEF3D/LAGOON.git
    cd LAGOON
    pixi run lagoon            # with pixi: the same environment everywhere
    # or with pip
    pip install -e ./lagoon-format -e ".[dev]"
    ```

    On a Mac, `bash setup_lagoon.command` installs everything (uv, Python, LAGOON),
    runs the tests and makes a `LAGOON.app`.

Five commands come with it:

| Command | What it does |
| --- | --- |
| `lagoon` | the application (also `python -m lagoonviz`) |
| `lagoon serve` | LAGOON's end on a cluster, started over SSH for a case that stays there |
| `lagoon-render` | images and films without a screen, e.g. on a cluster |
| `lagoon-convert` | REEF3D output to a LAGOON store |
| `lagoon-setup` | a case's set-up (control.txt, ctrl.txt) as a figure, or its facts as text |
| `lagoon-post` | wave tank runs in a batch: spectra, reflection, spurious waves, pictures, a table |

See [Command line](reference/cli.md) for their options.

## Graphics

The 3D view draws with WebGPU: Metal on macOS, Vulkan on Linux, Direct3D 12 on
Windows. Any GPU of the last ten years does. Headless Linux machines (clusters,
CI) render with Mesa's software Vulkan driver (`mesa-vulkan-drivers` on
Debian/Ubuntu). On Linux, Qt also needs `libxcb-cursor0` (`sudo apt install
libxcb-cursor0`); without it LAGOON stops with "could not load the Qt platform
plugin xcb". Without a usable GPU the window opens with a note in place of the
3D view, and plots, figures and scripts still work.

## Optional

- **Films** (MP4) need `imageio-ffmpeg`, which pip installs with LAGOON; it brings
  its own ffmpeg.
- **Path tracing** needs [Blender](https://www.blender.org) 4.2 or newer. LAGOON
  finds it in Applications (macOS), on the `PATH`, or where `LAGOON_BLENDER`
  points. See [Cinematic looks and path tracing](guide/cinematic.md).
- **LaTeX** labels in paper figures work without LaTeX (matplotlib's mathtext);
  with a LaTeX installation, *Labels through LaTeX* sets them in real LaTeX.
- **The LAGOON format** alone, for other codes: the `lagoon-format` package (no
  dependencies); `pip install lagoon-format` from the first release on.
