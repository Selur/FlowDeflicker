# FlowDeflicker — motion-compensated deflicker for AviSynth+ and VapourSynth

FlowDeflicker removes brightness and colour flicker from film scans and other footage. It is a CPU port of
[fabiocolor-deflicker](https://github.com/fabiocolor/fabiocolor-deflicker) 1.1 (MIT), which is a GPU-only OFX plugin,
to a single plugin for AviSynth+ and VapourSynth.

## How it works

- **Motion:** dense optical flow between each pair of neighbouring frames (TV-L1 type, on a structure/texture split,
  coarse to fine, at half resolution). The flows are chained to follow each pixel up to five frames on either side.
- **Temporal mean:** the frame and its ten motion-compensated neighbours are averaged in Y/Cb/Cr. A neighbour's
  weight per pixel falls with its distance in time, with how uncertain its motion is and with how different it
  looks (a 3x3 patch of luma); luma and chroma have their own tolerance.
- **Texture recovery:** only the low frequencies of the correction (mean minus frame) are added to the frame, so
  grain and fine detail stay as they are.
- **Shots:** the window never crosses a scene change marked with `_SceneChangePrev` / `_SceneChangeNext` (for
  example from `misc.SCDetect` or `SCDetect`). Without these properties the whole clip is one shot.

## Usage

```python
clip = core.flowdeflicker.FlowDeflicker(clip, movement=0, luma=100, chroma=100, motion=100, texture=100, opt=-1,
                                        backend="cpu", gpu=0)
```

```
FlowDeflicker(clip, int movement, float luma, float chroma, float motion, float texture, int opt,
              string backend, int gpu)
```

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `movement` | 0 | 0, 1, 2 | How far the picture moves between frames: slow, moderate, fast (coarsest flow level 32, 16 or 4 pixels) |
| `luma` | 100 | 0-100 | Brightness tolerance: how different a neighbour's brightness may be and still be used. Lower it if moving highlights smear |
| `chroma` | 100 | 0-100 | Colour tolerance, the same for colour. Lower it if colours bleed |
| `motion` | 100 | 0-100 | Motion tolerance: how much uncertain motion is trusted. Lower it if fast motion leaves ghosts |
| `texture` | 100 | 0-100 | Texture recovery in percent. 0 returns the plain temporal mean (smoothest) |
| `opt` | -1 | -1-5 | CPU kernels: -1 best available, 0 C, 1 SSE2, 2 SSE4.1, 3 AVX, 4 AVX2, 5 NEON (all give the same result) |
| `backend` | "cpu" | "cpu", "opencl", "metal" | Where the filter runs: the CPU, the GPU with OpenCL (1.2 or newer), or the GPU with Metal (macOS only) |
| `gpu` | 0 | 0, 1, ... | GPU to use with a GPU backend. 0 is the preferred GPU (a discrete one before integrated ones, then the one with the most memory), 1 the next, and so on |

Formats: Gray, YUV 4:4:4 and RGB, 8-16 bit integer and 32 bit float (AviSynth+: planar, alpha is passed through).
RGB is converted to Y/Cb/Cr (BT.709) inside; YUV is used as it is. The output has the input format.

The OpenCL runtime is loaded only with `backend="opencl"`, so the plugin works without one; without a usable GPU
the filter reports an error instead of falling back to the CPU. Both GPU backends run the same kernels (the Metal
kernels are translated from the OpenCL ones when the filter starts) with the same operations in the same order as the
CPU kernels. With correctly rounded division and square root (OpenCL) and Metal's safe math mode the result is the
same as on the CPU.

## Building

```
meson setup build
meson compile -C build
```

On Windows `build.bat` builds `build\FlowDeflicker.dll` with clang-cl or MSVC. `meson test -C build` checks every
kernel tier of the CPU against the C kernels; `build/bench` times the phases on one thread.

## Licence

MIT, see [LICENSE](LICENSE). The algorithm and its reference implementation are by Fabiocolor.
