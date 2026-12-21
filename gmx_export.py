"""Build the TPHD GMX2 geometry sidecar from an exported BMD."""

from __future__ import annotations

import struct

import numpy as np

from .j3d import model as j3d
from .j3d.common import J3DError


# Canonical GMX attribute order.  The position-matrix slot is stored first as a
# u32 for skinned shapes; all other attributes follow the BMD shape descriptor.
_GMX_ATTRS = (
    (j3d.VA_POS, "pos", 12),
    (j3d.VA_NRM, "nrm", 12),
    (j3d.VA_CLR0, "clr0", 4),
    (j3d.VA_CLR1, "clr1", 4),
    (j3d.VA_TEX0, "tex0", 8),
    (j3d.VA_TEX0 + 1, "tex1", 8),
    (j3d.VA_TEX0 + 2, "tex2", 8),
    (j3d.VA_TEX0 + 3, "tex3", 8),
    (j3d.VA_TEX0 + 4, "tex4", 8),
    (j3d.VA_TEX0 + 5, "tex5", 8),
    (j3d.VA_TEX0 + 6, "tex6", 8),
    (j3d.VA_TEX0 + 7, "tex7", 8),
)
_SUPPORTED_ATTRS = frozenset({0} | {attr for attr, _name, _size in _GMX_ATTRS})
_EMPTY_MESH_STRIDE = 36
_SKINNED_MESH_FLAGS = 0x00140000


def _decode_shape_groups(bmd, shape):
    """Decode one BMD shape, keeping the packet index of every record.

    Returns ``(records, triangles, groups)`` or ``None`` for an empty shape.
    This mirrors ``j3d.model._decode_shape`` but keeps packet membership so
    each GMX vertex can carry the flattened ``group * 10 + matrix_slot`` ID.
    """
    d = bmd.data
    fields = []
    for attr, typ in shape.attribs:
        if typ == 0:
            continue
        if typ == 1:
            if attr > 8:
                raise J3DError(
                    "Direct vertex attributes are not supported by GMX export")
            fields.append((f"a{attr}", "u1"))
        elif typ == 2:
            fields.append((f"a{attr}", "u1"))
        elif typ == 3:
            fields.append((f"a{attr}", ">u2"))
        else:
            raise J3DError(f"Unknown BMD shape attribute type {typ}")
    if not fields:
        return None
    vdt = np.dtype(fields)
    recs, tris, groups = [], [], []
    base = 0
    for group_index, (_table, start, size) in enumerate(shape.groups):
        pos, end = int(start), int(start) + int(size)
        group_recs = []
        while pos < end:
            op = d[pos]
            pos += 1
            if op == 0:
                continue
            prim = op & 0xF8
            n = struct.unpack_from(">H", d, pos)[0]
            pos += 2
            arr = np.frombuffer(d, vdt, n, pos)
            pos += n * vdt.itemsize
            tris.append(j3d._triangulate(prim, n, base))
            base += n
            group_recs.append(arr)
        if not group_recs:
            continue
        rec = np.concatenate(group_recs)
        recs.append(rec)
        groups.append(np.full(len(rec), group_index, np.int64))
    if not recs:
        return None
    return np.concatenate(recs), np.concatenate(tris, 0), np.concatenate(groups)


def _shape_layout(shape):
    """Return ``(layout, attr_ids)`` for one exported BMD shape."""
    ids = {int(attr) for attr, typ in shape.attribs if typ != 0}
    unsupported = ids - _SUPPORTED_ATTRS
    if unsupported:
        raise J3DError(
            "GMX export: unsupported BMD shape attributes "
            + ", ".join(f"a{attr}" for attr in sorted(unsupported)))
    if j3d.VA_POS not in ids:
        raise J3DError("GMX export: BMD shape has no position attribute")
    layout = []
    if 0 in ids:
        layout.append(("mat", 0, 4))
    for attr, name, size in _GMX_ATTRS:
        if attr in ids:
            if attr not in j3d.ATTR_SLOT:
                raise J3DError(f"GMX export: unsupported vertex attribute a{attr}")
            layout.append((name, attr, size))
    return layout


def _field_indices(rec, layout):
    """Return the canonical index tuple for every record in *rec*."""
    names = rec.dtype.names or ()
    columns = []
    for name, attr, _size in layout:
        field = f"a{attr}"
        if field not in names:
            raise J3DError(
                f"GMX export: BMD shape record has no field {field} ({name})")
        columns.append(rec[field].astype(np.int64, copy=False))
    if not columns:
        return np.zeros((len(rec), 0), np.int64)
    return np.stack(columns, axis=1)


def _gmx_normal_scale(bmd):
    """Scale parsed BMD normal values to GMX's fixed unit convention.

    J3D fixed-point normals use a 1/16384 scale for GMX's float normal path,
    while VTX1 stores them with the format's declared fraction bits (14 in
    most models, 15 in some TPHD files).  For those files the parsed normal
    array is half-length; multiplying by 2 recovers the raw/16384 values
    stock GMX files carry.  Float formats are already in that convention.
    """
    for attr, _count, typ, frac in getattr(bmd, "vtx_formats", ()) or ():
        if int(attr) == j3d.VA_NRM:
            if int(typ) != 4 and int(frac):
                return float(1 << int(frac)) / 16384.0
            return 1.0
    return 1.0


def _gmx_normal(normal, scale):
    n = np.asarray(normal, np.float64) * float(scale)
    return n


def _pack_shape_geometry(bmd, shape):
    """Build GMX vertex/index/VMAP payload for one BMD shape."""
    decoded = _decode_shape_groups(bmd, shape)
    if decoded is None:
        return None
    rec, tris, groups = decoded
    if len(tris) == 0:
        return None
    layout = _shape_layout(shape)
    attr_ids = [attr for _name, attr, _size in layout]
    has_mat = layout and layout[0][0] == "mat"
    has_nrm = j3d.VA_NRM in attr_ids
    field_ids = _field_indices(rec, layout)
    if not has_mat:
        field_ids = field_ids
    else:
        # Replace the raw a0 slot byte with the flattened shape-packet matrix
        # index (group * 10 + slot).
        field_ids[:, 0] = (groups * 10
                           + (field_ids[:, 0] // 3))

    # Unique GMX vertices are the unique combinations of every BMD attribute
    # index (including the flattened matrix index).  First occurrence order
    # matches the triangle corner scan used by stock GMX files.
    unique_lookup = {}
    vertex_keys = []
    vmap_pairs = []
    corner_indices = np.empty(len(tris) * 3, np.int64)
    flat = tris.reshape(-1)
    pos_col = None
    nrm_col = None
    for col, (_name, attr, _size) in enumerate(layout):
        if attr == j3d.VA_POS:
            pos_col = col
        elif attr == j3d.VA_NRM:
            nrm_col = col
    if pos_col is None:
        raise J3DError("GMX export: BMD shape has no position in layout")
    for out_index, rec_index in enumerate(flat):
        rec_index = int(rec_index)
        key = tuple(int(v) for v in field_ids[rec_index])
        gmx_index = unique_lookup.get(key)
        if gmx_index is None:
            gmx_index = len(vertex_keys)
            if gmx_index >= 0xFFFF:
                raise J3DError(
                    "GMX export: shape has more than 65535 unique vertices")
            unique_lookup[key] = gmx_index
            vertex_keys.append(key)
            pos_index = int(rec[f"a{j3d.VA_POS}"][rec_index])
            normal_index = (int(rec[f"a{j3d.VA_NRM}"][rec_index])
                            if has_nrm else 0)
            vmap_pairs.append((pos_index, normal_index))
        corner_indices[out_index] = gmx_index

    vertex_count = len(vertex_keys)
    index_count = len(corner_indices)
    if vertex_count == 0 or index_count == 0:
        return None
    stride = sum(size for _name, _attr, size in layout)
    flags = _SKINNED_MESH_FLAGS if has_mat else 0

    # Encode VERT in canonical layout order.
    normal_scale = _gmx_normal_scale(bmd)
    vbuf = bytearray()
    for key in vertex_keys:
        for col, (name, attr, size) in enumerate(layout):
            value = key[col]
            if attr == 0:
                vbuf += struct.pack(">I", int(value) & 0xFFFFFFFF)
            elif attr == j3d.VA_POS:
                arr = bmd.arrays.get(attr)
                if arr is None:
                    raise J3DError("GMX export: missing VTX1 position array")
                p = arr[value]
                vbuf += struct.pack(">3f", float(p[0]), float(p[1]), float(p[2]))
            elif attr == j3d.VA_NRM:
                arr = bmd.arrays.get(attr)
                if arr is None:
                    raise J3DError("GMX export: missing VTX1 normal array")
                n = _gmx_normal(arr[value], normal_scale)
                vbuf += struct.pack(">3f", float(n[0]), float(n[1]), float(n[2]))
            elif attr in (j3d.VA_CLR0, j3d.VA_CLR1):
                arr = bmd.arrays.get(attr)
                if arr is None:
                    raise J3DError("GMX export: missing VTX1 colour array")
                c = np.rint(np.clip(arr[value], 0.0, 1.0) * 255.0).astype(np.uint8)
                vbuf += c.tobytes()
            elif attr >= j3d.VA_TEX0:
                arr = bmd.arrays.get(attr)
                if arr is None:
                    raise J3DError(f"GMX export: missing VTX1 UV array a{attr}")
                uv = arr[value]
                vbuf += struct.pack(">2f", float(uv[0]), float(uv[1]))
            else:
                raise J3DError(f"GMX export: unsupported attribute a{attr}")
    if len(vbuf) != stride * vertex_count:
        raise J3DError(
            f"GMX export: internal vertex size mismatch ({len(vbuf)} != "
            f"{stride * vertex_count})")

    ibuf = np.asarray(corner_indices, dtype=">u2").tobytes()
    vmap = bytearray()
    for pos_index, normal_index in vmap_pairs:
        vmap += struct.pack(">HH", pos_index & 0xFFFF, normal_index & 0xFFFF)
    return {
        "stride": int(stride),
        "vertex_count": int(vertex_count),
        "index_count": int(index_count),
        "flags": int(flags),
        "vertices": bytes(vbuf),
        "indices": ibuf,
        "vmap": bytes(vmap),
    }


def _chunk(tag, body):
    return tag + struct.pack(">I", 8 + len(body)) + body


def _mesh_chunk(stride, vertex_count, index_count, flags):
    body = struct.pack(">IHHIIIIII", 0, int(stride), int(vertex_count),
                       0, int(index_count), 0, int(flags), 0, 0)
    return _chunk(b"MESH", body)


def _align(out, alignment):
    """Pad *out* like stock GMX files.

    A PADX chunk is inserted only when the position after where its header
    would start (``len(out) + 8``) is not aligned.  The padding then extends
    to the next aligned boundary.  When that check already matches, stock
    files omit PADX and the next chunk starts at the current position.
    """
    pos = len(out)
    header_start = pos + 8
    if header_start % alignment == 0:
        return
    aligned = ((header_start + alignment - 1) // alignment) * alignment
    size = aligned - pos
    if size < 16:
        size += alignment
    out += _chunk(b"PADX", b"\xFF" * (size - 8))


def build_gmx_from_bmd(bmd_or_data):
    """Return GMX2 geometry bytes matching the exported BMD.

    *bmd_or_data* may be a parsed :class:`j3d.model.Bmd` or the BMD file bytes.
    Each BMD shape packet has one MESH entry; the first packet of a shape holds
    the whole shape geometry and additional packets are empty placeholders, as
    in stock TPHD GMX files.
    """
    if isinstance(bmd_or_data, (bytes, bytearray, memoryview)):
        bmd = j3d.parse(bytes(bmd_or_data))
    else:
        bmd = bmd_or_data
    out = bytearray(b"GMX2" + struct.pack(">I", 8))
    for shape in bmd.shapes:
        group_count = len(shape.groups)
        if group_count == 0:
            continue
        geometry = _pack_shape_geometry(bmd, shape)
        for group_index in range(group_count):
            _align(out, 32)
            if group_index == 0 and geometry is not None:
                out += _mesh_chunk(geometry["stride"], geometry["vertex_count"],
                                   geometry["index_count"], geometry["flags"])
                _align(out, 64)
                out += _chunk(b"VERT", geometry["vertices"])
                _align(out, 32)
                out += _chunk(b"INDX", geometry["indices"])
                _align(out, 32)
                out += _chunk(b"VMAP", geometry["vmap"])
            else:
                out += _mesh_chunk(_EMPTY_MESH_STRIDE, 0, 0,
                                   _SKINNED_MESH_FLAGS)
    out += _chunk(b"ENDX", b"")
    return bytes(out)


def build_exported_bmd_gmx(bmd_or_data):
    """Alias matching ``bti_export.build_exported_bmd_gtx``."""
    return build_gmx_from_bmd(bmd_or_data)
