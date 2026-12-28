# Reality View for macOS

A small SwiftUI drop target that runs `otrv reality` from this checkout and reads `PROGRESS n/m`
lines into a progress bar. It does not reimplement reconstruction; the Python CLI stays the source
of truth.

## Use

1. Reconstruct a window as usual (`otrv prep` + `otrv recon`), or drop a TeslaCam folder and set a run name.
2. Click **Build scene** to run `otrv reality <name> --skip-recon --no-view` (adds the road / actors / clay layer).
3. Open the replay with `otrv view <name>`.

The app embeds the checkout path at build time. Rebuild if you move the repo.

## Build

On an Apple-silicon Mac with Swift:

```sh
tools/RealityView/build.sh
```

This cannot be compiled on Linux (no Swift macOS SDK). `otrv reality` is the portable equivalent.
