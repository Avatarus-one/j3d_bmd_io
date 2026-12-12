"""J3D joint animations (.bck, chunk ANK1): parsing, sampling and writing.

No Blender dependency.  Rotations are handled in radians (XYZ Euler, R = Rz*Ry*Rx,
the same convention as the JNT1 joint data); all tangents are "value units per frame".
"""

import heapq
import math
import struct

import numpy as np

from .common import J3DError, align, j3d_file_header, pad_to, u32, yaz0_decompress

LOOP_ONCE, LOOP_ONCE_RESET, LOOP_LOOP, LOOP_MIRROR_ONCE, LOOP_MIRROR_LOOP = range(5)
LOOP_NAMES = ["ONCE", "ONCE_RESET", "LOOP", "MIRROR_ONCE", "MIRROR_LOOP"]

# Track order inside one joint entry
TRACK_NAMES = ["scaleX", "rotX", "transX", "scaleY", "rotY", "transY", "scaleZ", "rotZ", "transZ"]
KIND_SCALE, KIND_ROT, KIND_TRANS = 0, 1, 2

ROT_UNIT = math.pi / 32768.0  # radians per raw rotation unit (before the 2**angle_mult factor)


class Track:
    """Animation curve of one component. ``keys`` = [(time, value, tangent_in, tangent_out)]."""

    def __init__(self, keys=None):
        self.keys = keys if keys else [(0.0, 0.0, 0.0, 0.0)]

    @property
    def is_constant(self):
        return len(self.keys) == 1


class Bck:
    def __init__(self):
        self.loop_mode = LOOP_LOOP
        self.angle_mult = 0
        self.duration = 1
        self.tracks = []  # tracks[joint][9]


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------

def parse_bck(data):
    data = bytes(data)
    if data[:4] == b"Yaz0":
        data = yaz0_decompress(data)
    if data[:3] != b"J3D" or data[4:8] != b"bck1":
        raise J3DError("Not a J3D bck1 animation file")
    chunks = u32(data, 12)
    off = 32
    ank = None
    for _ in range(chunks):
        tag = data[off:off + 4]
        size = u32(data, off + 4)
        if tag == b"ANK1":
            ank = off
        off += size
    if ank is None:
        raise J3DError("Missing ANK1 chunk")

    loop, mult, duration, njoints, nscale, nrot, ntrans = struct.unpack_from(">BbHHHHH", data, ank + 8)
    o_joint, o_scale, o_rot, o_trans = struct.unpack_from(">4I", data, ank + 0x14)
    scale = np.frombuffer(data, ">f4", nscale, ank + o_scale).astype(np.float64)
    rot = np.frombuffer(data, ">i2", nrot, ank + o_rot).astype(np.float64)
    trans = np.frombuffer(data, ">f4", ntrans, ank + o_trans).astype(np.float64)
    rot_unit = ROT_UNIT * (2.0 ** mult)

    bck = Bck()
    bck.loop_mode, bck.angle_mult, bck.duration = loop, mult, duration
    for j in range(njoints):
        e = ank + o_joint + j * 0x36
        raw = struct.unpack_from(">27H", data, e)
        joint_tracks = []
        for k in range(9):
            count, index, ttype = raw[k * 3:k * 3 + 3]
            kind = k % 3
            arr = (scale, rot, trans)[kind]
            unit = rot_unit if kind == KIND_ROT else 1.0
            if count == 1:
                joint_tracks.append(Track([(0.0, arr[index] * unit, 0.0, 0.0)]))
                continue
            n = 4 if ttype else 3
            keys = []
            for i in range(count):
                b = index + i * n
                t = arr[b]
                v = arr[b + 1] * unit
                tin = arr[b + 2] * unit
                tout = arr[b + 3] * unit if ttype else tin
                keys.append((float(t), float(v), float(tin), float(tout)))
            joint_tracks.append(Track(keys))
        bck.tracks.append(joint_tracks)
    return bck


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------

def sample_track(track, frames):
    """Evaluate a track (cubic Hermite, clamped outside the key range) at ``frames``."""
    frames = np.asarray(frames, dtype=np.float64)
    keys = track.keys
    if len(keys) == 1:
        return np.full(frames.shape, keys[0][1])
    t = np.array([k[0] for k in keys])
    v = np.array([k[1] for k in keys])
    tin = np.array([k[2] for k in keys])
    tout = np.array([k[3] for k in keys])
    seg = np.clip(np.searchsorted(t, frames, side="right") - 1, 0, len(keys) - 2)
    t0, t1 = t[seg], t[seg + 1]
    dt = np.maximum(t1 - t0, 1e-9)
    s = np.clip((frames - t0) / dt, 0.0, 1.0)
    s2, s3 = s * s, s * s * s
    out = ((2 * s3 - 3 * s2 + 1) * v[seg] + (-2 * s3 + 3 * s2) * v[seg + 1]
           + (s3 - 2 * s2 + s) * dt * tout[seg] + (s3 - s2) * dt * tin[seg + 1])
    out = np.where(frames <= t[0], v[0], out)
    out = np.where(frames >= t[-1], v[-1], out)
    return out


def sample(bck, frames):
    """Return an array (joints, 9, frames) of sampled values (rotations in radians)."""
    frames = np.asarray(frames, dtype=np.float64)
    out = np.zeros((len(bck.tracks), 9, len(frames)))
    for j, tracks in enumerate(bck.tracks):
        for k, tr in enumerate(tracks):
            out[j, k] = sample_track(tr, frames)
    return out


# --------------------------------------------------------------------------
# curve fitting (used when exporting)
# --------------------------------------------------------------------------

_SEGMENT_BASIS = {}


def _segment_error(v, tg, a, b):
    """Largest Hermite error inside ``[a, b]`` and the frame that should be split."""
    if b - a < 2:
        return 0.0, -1

    dt = b - a
    basis = _SEGMENT_BASIS.get(dt)

    if basis is None:
        s = np.arange(1, dt, dtype=np.float64) / dt
        basis = (s, s**2, s**3)

        # Very long clips have few segments; avoid caching huge arrays for
        # every possible segment length.
        if dt <= 1024:
            _SEGMENT_BASIS[dt] = basis

    s, s2, s3 = basis
    h = ((2 * s3 - 3 * s2 + 1) * v[a] + (-2 * s3 + 3 * s2) * v[b]
         + (s3 - 2 * s2 + s) * dt * tg[a] + (s3 - s2) * dt * tg[b])
    err = np.abs(h - v[a + 1:b])
    i = int(err.argmax())
    return float(err[i]), a + 1 + i


def fit_track(values, tolerance, const_tolerance=None, cyclic=False):
    """Build a :class:`Track` from per-frame samples, keeping as few keys as the tolerance allows."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if const_tolerance is None:
        const_tolerance = tolerance * 0.5
    if n < 2 or (v.max() - v.min()) <= const_tolerance:
        return Track([(0.0, float(v[0]), 0.0, 0.0)])
    if cyclic:
        duplicate_end = abs(v[0] - v[-1]) <= max(const_tolerance, 1e-9)
        if duplicate_end:
            # The last frame repeats the first one: period is n - 1.
            tg = np.empty(n)
            if n > 2:
                tg[1:-1] = (v[2:] - v[:-2]) / 2.0
            edge = (v[1] - v[-2]) / 2.0 if n > 2 else 0.0
            tg[0] = tg[-1] = edge
        else:
            # The whole sample range is the period; wrap across the seam.
            tg = np.empty(n)
            if n > 2:
                tg[1:-1] = (v[2:] - v[:-2]) / 2.0
            tg[0] = (v[1] - v[-1]) / 2.0
            tg[-1] = (v[0] - v[-2]) / 2.0
    else:
        tg = np.gradient(v)

    # Greedy adaptive fitting: split the worst segment at its worst frame.  A
    # heap keeps the per-segment errors so a new key only recomputes the two
    # segments it creates instead of the whole track.
    keys = {0, n - 1}
    pending = []

    def push(a, b):
        err, split = _segment_error(v, tg, a, b)
        if split >= 0 and err > tolerance:
            heapq.heappush(pending, (-err, a, b, split))

    push(0, n - 1)
    while pending:
        _err, a, b, split = heapq.heappop(pending)
        keys.add(split)
        push(a, split)
        push(split, b)
    ordered = sorted(keys)
    return Track([(float(i), float(v[i]), float(tg[i]), float(tg[i])) for i in ordered])


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------

def _choose_angle_mult(bck):
    """Smallest non-negative exponent so that every rotation value fits in an s16."""
    hi, lo = 0.0, 0.0
    for joint_tracks in bck.tracks:
        for k in (1, 4, 7):
            for _t, v, tin, tout in joint_tracks[k].keys:
                hi = max(hi, v, tin, tout)
                lo = min(lo, v, tin, tout)
    for mult in range(8):
        unit = ROT_UNIT * (2.0 ** mult)
        if hi / unit <= 32767.0 and lo / unit >= -32768.0:
            break
    else:
        worst = max(abs(hi), abs(lo))
        limit = 32767.0 * ROT_UNIT * 128.0
        raise J3DError(
            f"Rotation value {worst:.6g} rad does not fit in a BCK s16 track "
            f"(the format supports up to {limit:.6g} rad)")
    # keep the original precision setting of a parsed file when it still fits
    return max(mult, min(max(int(bck.angle_mult), 0), 7))


def write_bck(bck):
    """Serialise ``bck`` into a complete J3D1 bck1 file (bytes).

    The BCK format uses 16-bit counts and indices, and rotation key times are
    signed 16-bit integers.  Values that cannot be represented raise
    :class:`J3DError` instead of being silently clamped or overflowing.
    """
    njoints = len(bck.tracks)
    if not 0 <= njoints <= 0xFFFF:
        raise J3DError(
            f"BCK has {njoints} joints; the format supports at most 65535")
    if not 0 <= bck.duration <= 0xFFFF:
        raise J3DError(
            f"BCK duration {bck.duration} does not fit in 16 bits "
            "(the format supports 0..65535 frames)")
    if not 0 <= bck.loop_mode <= 0xFF:
        raise J3DError(
            f"BCK loop mode {bck.loop_mode} does not fit in 8 bits")

    mult = _choose_angle_mult(bck)
    unit = ROT_UNIT * (2.0 ** mult)
    arrays = ([], [], [])
    const_lookup = ({}, {}, {})
    entries = bytearray()

    def encode(kind, x):
        if kind == KIND_ROT:
            raw = int(round(float(x) / unit))
            if not -32768 <= raw <= 32767:
                raise J3DError(
                    f"Rotation value {float(x):.6g} rad does not fit in a BCK "
                    f"s16 track (angle_mult {mult})")
            return raw
        value = float(x)
        if not math.isfinite(value) or abs(value) > 3.4028235e38:
            raise J3DError(
                f"Animation value {value:.6g} does not fit in a BCK float32")
        return float(np.float32(value))

    for joint_tracks in bck.tracks:
        if len(joint_tracks) != 9:
            raise J3DError(
                f"BCK joint entries must have 9 tracks, got {len(joint_tracks)}")
        for k, tr in enumerate(joint_tracks):
            kind = k % 3
            arr = arrays[kind]
            if not tr.keys:
                raise J3DError("BCK track has no keys")
            if len(tr.keys) == 1:
                val = encode(kind, tr.keys[0][1])
                idx = const_lookup[kind].get(val)
                if idx is None:
                    idx = len(arr)
                    const_lookup[kind][val] = idx
                    arr.append(val)
                if idx > 0xFFFF:
                    raise J3DError(
                        f"BCK {TRACK_NAMES[k]} constant index {idx} does not fit "
                        "in 16 bits")
                entries += struct.pack(">HHH", 1, idx, 0)
                continue
            double = any(abs(a - b) > 1e-12 for _, _, a, b in tr.keys)
            idx = len(arr)
            if idx > 0xFFFF:
                raise J3DError(
                    f"BCK {TRACK_NAMES[k]} array starts at index {idx}, which does "
                    "not fit in 16 bits")
            if len(tr.keys) > 0xFFFF:
                raise J3DError(
                    f"BCK {TRACK_NAMES[k]} track has {len(tr.keys)} keys; the "
                    "format supports at most 65535")
            for t, v, tin, tout in tr.keys:
                time_value = float(t)
                if not math.isfinite(time_value):
                    raise J3DError("BCK key time is not finite")
                if kind == KIND_ROT:
                    key_time = int(round(time_value))
                    if not -32768 <= key_time <= 32767:
                        raise J3DError(
                            f"Rotation key time {t} does not fit in a BCK s16 "
                            "(the format supports frames -32768..32767)")
                    arr.append(key_time)
                else:
                    arr.append(time_value)
                arr.append(encode(kind, v))
                arr.append(encode(kind, tin))
                if double:
                    arr.append(encode(kind, tout))
            entries += struct.pack(">HHH", len(tr.keys), idx, 1 if double else 0)

    for kind, label in enumerate(("scale", "rotation", "translation")):
        if len(arrays[kind]) > 0xFFFF:
            raise J3DError(
                f"BCK {label} array has {len(arrays[kind])} values; the format "
                "supports at most 65535")

    o_joint = 0x40
    o_scale = align(o_joint + len(entries), 32)
    scale_b = struct.pack(f">{len(arrays[0])}f", *arrays[0])
    o_rot = align(o_scale + len(scale_b), 32)
    rot_b = struct.pack(f">{len(arrays[1])}h", *arrays[1])
    o_trans = align(o_rot + len(rot_b), 32)
    trans_b = struct.pack(f">{len(arrays[2])}f", *arrays[2])

    chunk = bytearray(b"ANK1")
    chunk += struct.pack(">IBbHHHHH", 0, bck.loop_mode, mult, bck.duration, len(bck.tracks),
                         len(arrays[0]), len(arrays[1]), len(arrays[2]))
    chunk += struct.pack(">4I", o_joint, o_scale, o_rot, o_trans)
    chunk += b"\0" * (o_joint - len(chunk))
    chunk += entries
    for off, raw in ((o_scale, scale_b), (o_rot, rot_b), (o_trans, trans_b)):
        chunk += b"\0" * (off - len(chunk))
        chunk += raw
    pad_to(chunk, 32)
    struct.pack_into(">I", chunk, 4, len(chunk))
    return j3d_file_header(b"J3D1bck1", len(chunk)) + bytes(chunk)
