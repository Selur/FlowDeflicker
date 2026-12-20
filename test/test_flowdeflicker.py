#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""VapourSynth checks of FlowDeflicker: formats, flicker reduction, kernel tiers, scene changes, backends, invalid
arguments.

Usage: python test_flowdeflicker.py [path/to/plugin]   (without a path the installed or autoloaded plugin is used)
"""
import hashlib
import platform
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
if len(sys.argv) > 1:
    core.std.LoadPlugin(sys.argv[1])

failures = 0


def check(ok, what):
    global failures
    if not ok:
        failures += 1
        print('FAIL', what)


def synthetic(fmt, width=192, height=128, frames=12):
    """Smooth texture with noise that moves right by 1.5 pixels per frame; the brightness of each frame is scaled by
    a gain that jumps between frames (flicker)."""
    clip = core.std.BlankClip(width=width, height=height, format=fmt, length=frames)

    def fill(n, f):
        out = f.copy()
        gain = 1.0 + 0.08 * np.sin(n * 2.1)
        for p in range(out.format.num_planes):
            a = np.asarray(out[p])
            h, w = a.shape
            yy, xx = np.mgrid[0:h, 0:w]
            u = xx + 1.5 * n
            noise = np.random.default_rng(10 * n + p).normal(0, 0.01, (h, w))
            base = 0.45 + 0.2 * np.sin(u / 13.0 + p) * np.cos(yy / 17.0) + noise
            chroma = out.format.color_family == vs.YUV and p > 0
            value = (base - 0.45) * 0.3 if chroma else base * gain
            if out.format.sample_type == vs.FLOAT:
                a[...] = value.astype(np.float32)
            else:
                peak = (1 << out.format.bits_per_sample) - 1
                offset = (1 << (out.format.bits_per_sample - 1)) if chroma else 0
                a[...] = np.clip(np.round(value * peak + offset), 0, peak).astype(a.dtype)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def digest(clip):
    h = hashlib.md5()
    for f in clip.frames():
        for p in range(f.format.num_planes):
            h.update(np.ascontiguousarray(np.asarray(f[p])).tobytes())
    return h.hexdigest()


def mean_series(clip):
    """Mean of the first plane per frame, scaled to 0..1."""
    out = []
    peak = 1.0 if clip.format.sample_type == vs.FLOAT else float((1 << clip.format.bits_per_sample) - 1)
    for f in clip.frames():
        out.append(float(np.asarray(f[0]).mean()) / peak)
    return np.array(out)


def flicker(series):
    """Mean distance of each frame's mean from the mean of its two neighbours."""
    return float(np.abs(series[1:-1] - 0.5 * (series[:-2] + series[2:])).mean())


# Formats: output format and length kept, flicker reduced
for fmt in (vs.GRAY8, vs.GRAY16, vs.GRAYS, vs.YUV444P8, vs.YUV444P10, vs.YUV444PS, vs.RGB24, vs.RGB48, vs.RGBS):
    name = core.get_video_format(fmt).name
    src = synthetic(fmt)
    out = core.flowdeflicker.FlowDeflicker(src)
    check(out.format.id == src.format.id and out.num_frames == src.num_frames, name + ': format or length changed')
    before, after = flicker(mean_series(src)), flicker(mean_series(out))
    check(after < 0.5 * before, '%s: flicker not reduced (%.5f -> %.5f)' % (name, before, after))

src = synthetic(vs.RGBS)
reference = digest(core.flowdeflicker.FlowDeflicker(src))

# Kernel tiers: every tier this machine runs gives the same bits as the C kernels
c_digest = digest(core.flowdeflicker.FlowDeflicker(src, opt=0))
check(c_digest == reference, 'opt=-1 differs from opt=0')
for opt in (1, 2, 3, 4, 5):
    try:
        d = digest(core.flowdeflicker.FlowDeflicker(src, opt=opt))
    except vs.Error:
        continue  # instruction set not available here
    check(d == c_digest, 'opt=%d differs from opt=0' % opt)

# Parameters change the result
auto = digest(core.flowdeflicker.FlowDeflicker(src, movement=-1))
check(auto == digest(core.flowdeflicker.FlowDeflicker(src, movement=-1, opt=0)), 'movement=-1: opt=-1 differs from opt=0')
check(digest(core.flowdeflicker.FlowDeflicker(src, texture=0)) != reference, 'texture=0 has no effect')
check(digest(core.flowdeflicker.FlowDeflicker(src, luma=10, chroma=10)) != reference, 'luma/chroma have no effect')

# Scene change at frame 6: frames 0-5 do not depend on frames 6 and later
def cut_at(clip, n0):
    def mark(n, f):
        out = f.copy()
        out.props['_SceneChangePrev'] = 1 if n == n0 else 0
        return out
    return core.std.ModifyFrame(clip, clip, mark)

a = core.flowdeflicker.FlowDeflicker(cut_at(src, 6))
changed = core.std.Splice([src[:6], core.std.Expr(src[6:], '1 x -')])
b = core.flowdeflicker.FlowDeflicker(cut_at(changed, 6))
check(digest(a[:6]) == digest(b[:6]), 'frames before a scene change depend on frames after it')

# GPU backends: an error if the API or a GPU is missing; if one runs, its output is compared with the CPU (a note
# only: virtual GPUs of CI runners are not required to round like the CPU)
apis = ['opencl'] + (['metal'] if platform.system() == 'Darwin' else [])
for api in apis:
    try:
        d = digest(core.flowdeflicker.FlowDeflicker(src, backend=api))
        print('backend %s: %s' % (api, 'same as CPU' if d == reference else 'NOTE: differs from CPU'))
        d = digest(core.flowdeflicker.FlowDeflicker(src, backend=api, movement=-1))
        print('backend %s, movement=-1: %s' % (api, 'same as CPU' if d == auto else 'NOTE: differs from CPU'))
    except vs.Error as e:
        print('backend %s not available: %s' % (api, str(e).splitlines()[0]))

# Invalid arguments
def rejects(what, **kwargs):
    clip = kwargs.pop('clip', src)
    try:
        core.flowdeflicker.FlowDeflicker(clip, **kwargs).get_frame(0)
    except vs.Error:
        return
    check(False, what + ' accepted')

rejects('YUV 4:2:0', clip=core.std.BlankClip(format=vs.YUV420P8, width=64, height=48))
rejects('half float', clip=core.std.BlankClip(format=vs.RGBH, width=64, height=48))
rejects('movement=3', movement=3)
rejects('movement=-2', movement=-2)
rejects('luma=101', luma=101)
rejects('texture=-1', texture=-1)
rejects('opt=6', opt=6)
rejects('backend=foo', backend='foo')
rejects('gpu=-1', gpu=-1)
if platform.system() != 'Darwin':
    rejects('backend=metal outside macOS', backend='metal')

print('%d failure(s)' % failures)
sys.exit(1 if failures else 0)
