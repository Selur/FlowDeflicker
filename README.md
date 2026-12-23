# FlowDeflicker — motion-compensated deflicker for AviSynth+ and VapourSynth

FlowDeflicker removes brightness and colour flicker from film scans and other footage: the pumping between frames
that comes from uneven exposure, processing or printing. It follows the picture with optical flow, so pans and moving
objects do not leave ghosts, and it keeps grain and fine detail of the original frame.

It is a port of [fabiocolor-deflicker](https://github.com/fabiocolor/fabiocolor-deflicker) 1.1 (MIT), a GPU-only OFX
plugin, to one plugin for AviSynth+ and VapourSynth that runs on the CPU (SSE2 to AVX2, NEON) or the GPU (OpenCL,
Metal). Every path gives the same output.

Original project: https://github.com/fabiocolor/fabiocolor-deflicker

## How it works

- **Motion:** dense optical flow between each pair of neighbouring frames (TV-L1 type, on a structure/texture split,
  coarse to fine, at half resolution). The flows are chained to follow each pixel up to five frames on either side.
- **Temporal mean:** the frame and its ten motion-compensated neighbours are averaged in Y/Cb/Cr. A neighbour's
  weight per pixel falls with its distance in time, with how uncertain its motion is and with how different it
  looks (a 3x3 patch of luma); luma and chroma have their own tolerance.
- **Texture recovery:** only the low frequencies of the correction (mean minus frame) are added to the frame, so
  grain and fine detail stay as they are.
- **Shots:** the window never crosses a scene change marked with `_SceneChangePrev` / `_SceneChangeNext`. Without
  these frame properties the whole clip is one shot.

Dotted lines show which parameter or frame property controls which step:

```mermaid
flowchart TD
    IN["Frame and up to 5 frames<br/>on either side"] --> SHOT["Stop at scene changes"]
    SHOT --> WORK["Y/Cb/Cr, 32 bit float"]
    WORK --> FLOW["Optical flow between<br/>neighbouring frames"]
    FLOW --> CHAIN["Follow each pixel<br/>through the window"]
    WORK --> MEAN["Weighted temporal mean"]
    CHAIN --> MEAN
    MEAN --> DIFF["Correction:<br/>mean minus frame"]
    DIFF --> LOW["Low-pass the correction<br/>(skipped at texture=0)"]
    LOW --> ADD["Frame plus correction"]

    P1(["_SceneChangePrev<br/>_SceneChangeNext"]) -.-> SHOT
    P2(["movement"]) -.-> FLOW
    P3(["motion, luma, chroma"]) -.-> MEAN
    P4(["texture"]) -.-> LOW
```

## Formats

| | AviSynth+ (3.7.3 or newer) | VapourSynth (API 4) |
|---|---|---|
| Colour | planar Y, YUV(A) 4:4:4, RGB(A); alpha is passed through | Gray, YUV 4:4:4, RGB |
| Samples | 8-16 bit integer, 32 bit float | 8-16 bit integer, 32 bit float |
| Not supported | subsampled YUV (4:2:0, 4:2:2), YUY2, packed RGB | subsampled YUV, half float |

RGB is converted to Y/Cb/Cr (BT.709) inside; YUV is used as it is. The output has the input format. Convert
subsampled YUV to 4:4:4 before the filter (and back afterwards). The clip should be progressive.

## Installation

The [releases](https://github.com/Selur/FlowDeflicker/releases) contain, per platform:

- `FlowDeflicker-<version>-<platform>.zip`: the plugin file (`FlowDeflicker.dll`, `libFlowDeflicker.so`,
  `libFlowDeflicker.dylib`) for AviSynth+ and manual VapourSynth installs; copy it into the plugin folder.
- a wheel for VapourSynth: `pip install vapoursynth_flowdeflicker-<version>-py3-none-<platform>.whl` installs the
  plugin into `site-packages/vapoursynth/plugins`, where VapourSynth loads it automatically.

Windows x64, Linux x86_64 (glibc 2.28+) and macOS arm64 (11.0+). The Windows build links its runtime statically: no
Visual C++ redistributable is needed. The GPU backends need no extra files: OpenCL comes with the graphics driver,
Metal with macOS.

## Usage

```avs
# AviSynth+
ConvertToYUV444()
FlowDeflicker()                                  # CPU, defaults
# or: FlowDeflicker(movement=1, texture=75)      # pans and handheld camera, a bit smoother
# or: FlowDeflicker(backend="opencl")            # on the preferred GPU
ConvertToYUV420()
```

```python
# VapourSynth
clip = core.resize.Bicubic(clip, format=vs.YUV444P16)
clip = core.flowdeflicker.FlowDeflicker(clip)
# or: clip = core.flowdeflicker.FlowDeflicker(clip, backend="metal")   # macOS
clip = core.resize.Bicubic(clip, format=vs.YUV420P10)
```

Scene changes: run a scene change detector that sets `_SceneChangePrev` / `_SceneChangeNext` before the filter, so
that the window stops at cuts.

Start with the defaults. Raise `movement` for pans and fast action, or set it to -1 for clips that mix both. If something moving leaves a trail, lower the
tolerance for it (`luma`, `chroma` or `motion`); if grain looks too strong, lower `texture`.

## Parameters

```
FlowDeflicker(clip, int movement, float luma, float chroma, float motion, float texture, int opt,
              string backend, int gpu)
```

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `movement` | 0 | -1, 0, 1, 2 | How far the picture moves between frames: slow, moderate, fast (coarsest flow level 32, 16 or 4 pixels); -1 (auto) chooses per pair of frames: slow, or fast where the slow flow moves more than 8 pixels on average |
| `luma` | 100 | 0-100 | Brightness tolerance: how different a neighbour's brightness may be and still be used. Lower it if moving highlights smear |
| `chroma` | 100 | 0-100 | Colour tolerance, the same for colour. Lower it if colours bleed |
| `motion` | 100 | 0-100 | Motion tolerance: how much uncertain motion is trusted. Lower it if fast motion leaves ghosts |
| `texture` | 100 | 0-100 | Texture recovery in percent. 0 returns the plain temporal mean (smoothest) |
| `opt` | -1 | -1-5 | CPU kernels: -1 best available, 0 C, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON |
| `backend` | "cpu" | "cpu", "opencl", "metal" | Where the filter runs: the CPU, the GPU with OpenCL (1.2 or newer), or the GPU with Metal (macOS only) |
| `gpu` | 0 | 0, 1, ... | GPU to use with a GPU backend. 0 is the preferred GPU (a discrete one before integrated ones, then the one with the most memory), 1 the next, and so on |

## GPU backends

- The OpenCL runtime is loaded only with `backend="opencl"`, so the plugin works on systems without one. Without a
  usable GPU the filter reports an error instead of falling back to the CPU.
- Both GPU backends run the same kernels (the Metal kernels are translated from the OpenCL ones when the filter
  starts) with the same operations in the same order as the CPU kernels. With correctly rounded division and square
  root (OpenCL) and Metal's safe math mode the result is the same as on the CPU.
- Working planes and flow fields stay on the GPU and are reused by the following frames; the GPU work of a frame is
  done one frame at a time, so more threads mainly help the CPU side.

## Building

Meson and a C++17 compiler (on macOS also Objective-C++ for the Metal backend).

```
meson setup build
meson compile -C build
meson test -C build        # SIMD kernels against C
```

Windows: `build.bat` (meson + ninja, clang-cl if found, else MSVC; static runtime). macOS builds
`libFlowDeflicker.dylib`. A VapourSynth wheel: `pip wheel .` (installs into `site-packages/vapoursynth/plugins`).

Tests: `meson test` (every instruction set of the CPU against C on random data), `test/test_flowdeflicker.py [plugin]`
(VapourSynth: formats, flicker reduction, instruction sets, scene changes, GPU backends if present, invalid
arguments), `build/bench` (single-thread timing of the phases).

## License

MIT, see `LICENSE`. The vendored AviSynth+, VapourSynth and OpenCL headers keep their own licenses (`include/`).

## Credits

- Algorithm and reference implementation: [fabiocolor-deflicker](https://github.com/fabiocolor/fabiocolor-deflicker)
  by Fabiocolor (MIT)
