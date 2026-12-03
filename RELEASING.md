# Releasing LAGOON

Two packages come out of this repository: **lagoon-viz** (the application, GPLv3,
version in `src/lagoonviz/__init__.py`) and **lagoon-format** (the data format
library, MIT, version in `lagoon-format/src/lagoon_format/__init__.py`). A tag
`v<lagoon-viz version>` releases both: the workflow `.github/workflows/release.yml`
builds them, tests the built wheels on macOS, Linux and Windows, publishes them to
PyPI (a lagoon-format version already on PyPI is skipped) and makes the GitHub
release with the changelog's section as its notes.

## Once

1. **PyPI**: with your PyPI account, add a *pending trusted publisher* for each of
   the two projects (pypi.org → Your projects → Publishing):
   project `lagoon-viz` and project `lagoon-format`, each with owner `REEF3D`,
   repository `LAGOON`, workflow `release.yml`, environment `pypi`. No token is
   stored anywhere; GitHub proves to PyPI that the upload comes from that workflow.
2. **GitHub**: Settings → Environments → New environment `pypi`. Add yourself as a
   required reviewer if every upload should wait for your click.
3. **Documentation**: Settings → Pages → Source: *GitHub Actions*. The workflow
   `docs.yml` then publishes the site at https://reef3d.github.io/LAGOON/ from every
   push to `main`.
4. Remove the stray `0001-Phase-0-foundations-of-the-LAGOON-application.patch` at
   the top of the repository (`git rm`); it is not part of the packages.

## Each release

1. **Versions**: set `__version__` in `src/lagoonviz/__init__.py` (e.g. `1.0.0rc1`,
   `1.0.0`), and in `lagoon-format/src/lagoon_format/__init__.py` if the format
   library changed (then also the `lagoon-format>=…,<…` range in `pyproject.toml`).
   The changelog needs a section `## <version>` at the top; the conda-forge recipes
   in `packaging/conda-forge/` carry the same versions. `tests/test_packaging.py`
   checks that all of this agrees.
2. **Check locally**:

   ```bash
   .venv/bin/pytest -q
   uv build --out-dir dist . && uv build --out-dir dist lagoon-format
   uvx twine check --strict dist/*
   ```

3. **Dry run** (optional): GitHub → Actions → Release → *Run workflow* on `main`.
   It builds and tests the wheels on the three systems and publishes nothing.
4. **Tag and push**:

   ```bash
   git tag -a v1.0.0rc1 -m "LAGOON 1.0.0rc1"
   git push origin main v1.0.0rc1
   ```

   The workflow refuses a tag that does not match the version or has no changelog
   section. Release candidates (`rc`, `a`, `b`) become pre-releases on GitHub, and
   `pip install lagoon-viz` keeps installing the last final version; testers use
   `pip install --pre lagoon-viz`.
5. **The Mac and Windows apps**: build the DMG (next section) and attach it to the
   GitHub release (*Edit release → Attach binaries*), and with it the two files of
   the tag's *Windows app* workflow run (artifact `LAGOON-windows`; section
   "The Windows app").
6. **Afterwards**: set the next development version (e.g. `1.0.1.dev0`) and open a
   new changelog section.

## The macOS app

A standalone `LAGOON.app` (Python, LAGOON and everything it needs inside, nothing
to install) in a DMG, for Macs with the chip of the Mac that builds it (Apple
silicon: M1 and later):

```bash
bash packaging/macos/build_app.sh
```

It needs uv and Xcode's command line tools (`xcode-select --install`). It builds
in a clean environment (`build/macos/`), makes the icon from `logo/icon_dark.png`,
packs the app with PyInstaller (`packaging/macos/LAGOON.spec`), checks that the
app starts, renders and converts a small run on its own, and writes
`dist-mac/LAGOON-<version>-macos-arm64.dmg` (about 250 MB). Blender is not inside;
the app finds an installed one as LAGOON does.

The app's program also runs the command line tools:

```bash
/Applications/LAGOON.app/Contents/MacOS/LAGOON render CASE view.png
/Applications/LAGOON.app/Contents/MacOS/LAGOON convert CASE
```

Started from the Finder, its log goes to `~/Library/Logs/LAGOON/lagoon.log`.

**Signing.** Without an Apple Developer ID the app is signed ad hoc: it runs, but
macOS stops a downloaded copy the first time; users open it with right-click →
*Open* → *Open* (or `xattr -dr com.apple.quarantine /Applications/LAGOON.app`).
With a Developer ID (Apple Developer Program), sign and notarize it, so it opens
like any app:

1. Once: in Xcode → Settings → Accounts make a *Developer ID Application*
   certificate, and store an app-specific password for the notary service:

   ```bash
   xcrun notarytool store-credentials lagoon-notary \
       --apple-id you@example.com --team-id TEAMID
   ```

2. Each release:

   ```bash
   LAGOON_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" \
   LAGOON_NOTARY_PROFILE=lagoon-notary \
   bash packaging/macos/build_app.sh
   ```

   The app is signed with the hardened runtime
   (`packaging/macos/entitlements.plist`), the DMG is sent to Apple, and the
   notarization ticket is stapled to it.

## The Windows app

A standalone LAGOON for Windows (x64): Python, LAGOON and everything it needs in one
folder with two programs, `LAGOON.exe` (the window) and `lagoon-cli.exe` (the same,
with a console, for the command line tools). Two files carry it:
`LAGOON-<version>-windows-x64.zip` (unpack anywhere, start `LAGOON.exe`) and
`LAGOON-<version>-windows-x64-setup.exe` (an installer: Start menu, uninstall under
Settings → Apps, no administrator needed).

The workflow `.github/workflows/windows-app.yml` builds both on a Windows runner,
for every `v*` tag and by hand (Actions → *Windows app* → *Run workflow*); they are
the run's artifact `LAGOON-windows`. On a Windows machine, with uv
(`winget install astral-sh.uv`) and, for the installer, Inno Setup
(`winget install JRSoftware.InnoSetup`):

```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_exe.ps1
```

It builds in a clean environment (`build\windows\`), makes the icon from
`logo/icon_dark.png`, packs the programs with PyInstaller
(`packaging/windows/LAGOON.spec`), checks that they start, convert and render a
small run (the render is skipped on a machine with no GPU adapter at all, as on the
runner), and writes both files into `dist-win\`. PyInstaller builds for the system
it runs on: the Windows app cannot be made on a Mac.

```powershell
lagoon-cli.exe render CASE view.png
lagoon-cli.exe convert CASE
```

Started from the Start menu, the log goes to `%LOCALAPPDATA%\LAGOON\lagoon.log`.

**Signing.** The programs are not signed: SmartScreen stops a downloaded copy the
first time ("Windows protected your PC"); users click *More info* → *Run anyway*.
A code-signing certificate (`signtool sign` on both `.exe` and the installer) would
remove the warning.

## conda-forge

conda-forge builds from the PyPI source packages, so it comes after a release on
PyPI; submit with a final version (1.0.0), not a release candidate.

1. The sha256 of each source package: on its PyPI page (*Download files* → *view
   hashes*), or

   ```bash
   curl -sL https://pypi.org/packages/source/l/lagoon-viz/lagoon_viz-1.0.0.tar.gz | shasum -a 256
   curl -sL https://pypi.org/packages/source/l/lagoon-format/lagoon_format-0.3.0.tar.gz | shasum -a 256
   ```

2. Put them into `packaging/conda-forge/*/recipe.yaml`, and your GitHub handle as
   the recipe maintainer.
3. Fork `github.com/conda-forge/staged-recipes`, copy both folders to `recipes/`
   (`recipes/lagoon-format/recipe.yaml`, `recipes/lagoon-viz/recipe.yaml`; one pull
   request may hold both, lagoon-format is built first) and open the pull request.
   After review, conda-forge makes a feedstock per package; its bot opens a pull
   request for every later PyPI release.

Then `conda install -c conda-forge lagoon-viz` and `pixi add lagoon-viz` work.
