"""Load external TPHD GMX geometry and use it in place of BMD geometry.

GMX2 stores preprocessed vertex/index buffers for the HD renderer.  It does
not describe materials, textures, joints or even its own vertex layout: the
matching BMD supplies those.  Geometry import therefore keeps the BMD as the
model source and rebuilds its per-shape mesh data from the GMX buffers.
"""

from __future__ import annotations

import copy
import os
import struct
from pathlib import Path

import numpy as np

from .j3d import model as j3d_model
from .j3d.common import J3DError


# In a merged TPHD tree a model sits two levels below its pack root:
#   Object/Kmdl/archive/bmwr/al_face.bmd
#   Stage/F_SP108/STG_00/stg_00/bmdp/vrbox_kumo.bmd
# Do not walk further ancestors: ``<group>/geo`` is never a valid TPHD
# sidecar folder.  Split ``*.arc_dir`` extractions are not auto-searched.
MAX_GMX_ANCESTOR_DEPTH = 2


def _suffix_score(candidate, bmd_path):
    """Prefer a GMX path whose trailing folders mirror the BMD path."""
    try:
        bparts = [p.casefold() for p in Path(bmd_path).parent.parts]
        cparts = [p.casefold() for p in Path(candidate).parent.parts]
    except Exception:
        return 0
    score = 0
    for left, right in zip(reversed(bparts), reversed(cparts)):
        if left != right:
            break
        score += 1
    return score


def _find_named_in_root(root, filename, reference_path):
    """Find *filename* under *root* and pick the best path suffix match."""
    root = Path(root)
    wanted = filename.casefold()
    if root.is_file():
        return root if root.name.casefold() == wanted else None
    direct = root / filename
    if direct.is_file():
        return direct
    best = None
    best_score = -1
    try:
        for current, _dirs, files in os.walk(root):
            for file_name in files:
                if file_name.casefold() != wanted:
                    continue
                candidate = Path(current) / file_name
                score = _suffix_score(candidate, reference_path)
                if score > best_score:
                    best = candidate
                    best_score = score
    except OSError:
        return None
    return best


def _resolved_path(path):
    try:
        return Path(path).resolve()
    except OSError:
        return Path(path)


def _sidecar_roots(path):
    """Return the TPHD pack roots whose ``geo`` folder can hold *path*'s sidecar."""
    parents = path.parents
    # Split ``*.arc_dir`` extractions are out of scope for automatic lookup.
    for depth in range(3):
        if (len(parents) > depth and
                parents[depth].name.casefold().endswith(".arc_dir")):
            return []
    # Merged extraction: ``<root>/<group>/<subgroup>/<file>`` -> ``<root>``.
    if len(parents) > MAX_GMX_ANCESTOR_DEPTH:
        return [parents[MAX_GMX_ANCESTOR_DEPTH]]
    return []


def _auto_gmx_candidate(bmd_path, filename):
    """Find the TPHD geometry sidecar ``geo/.../<bmd>.gmx`` for a BMD.

    The sidecar is either directly adjacent to the BMD (``foo.bmd.gmx``) or
    below the ``geo`` folder of the TPHD pack root.  A merged pack has the
    BMD at ``<root>/<group>/<subgroup>/<file>`` (for example
    ``Kmdl/archive/bmwr/al_face.bmd`` -> ``Kmdl/geo/...``).  Intermediate
    ``archive/geo`` or ``bmwr/geo`` locations and split ``*.arc_dir``
    extractions are not searched.
    """
    path = _resolved_path(bmd_path)
    direct = Path(str(path) + ".gmx")
    if direct.is_file():
        return direct

    for root in _sidecar_roots(path):
        geo_dir = root / "geo"
        if not geo_dir.is_dir():
            continue
        found = _find_named_in_root(geo_dir, filename, path)
        if found is not None:
            return found
    return None


def _gmx_filename(bmd_path):
    return Path(bmd_path).name + ".gmx"


def find_gmx_file(bmd_path, gmx_path=None):
    """Return the GMX file for *bmd_path*.

    An explicitly supplied path is used as-is (it must be a file; it may have
    any name).  Only when no explicit path is supplied is the TPHD sidecar
    discovered automatically, with the same lookup rules as GTX.
    """
    if gmx_path:
        explicit = Path(gmx_path)
        return explicit if explicit.is_file() else None
    return _auto_gmx_candidate(bmd_path, _gmx_filename(bmd_path))


def is_gmx_file(data):
    """Whether *data* starts with the GMX2 signature."""
    return len(data) >= 8 and data[:4] == b"GMX2"


class GmxMesh:
    """One raw MESH entry from a GMX file."""

    __slots__ = ("unk0", "stride", "vertex_count", "unk1", "index_count",
                 "unk2", "flags", "unk3", "unk4", "vertices", "indices",
                 "vmap")

    def __init__(self, unk0=0, stride=0, vertex_count=0, unk1=0,
                 index_count=0, unk2=0, flags=0, unk3=0, unk4=0):
        self.unk0 = int(unk0)
        self.stride = int(stride)
        self.vertex_count = int(vertex_count)
        self.unk1 = int(unk1)
        self.index_count = int(index_count)
        self.unk2 = int(unk2)
        self.flags = int(flags)
        self.unk3 = int(unk3)
        self.unk4 = int(unk4)
        self.vertices = None
        self.indices = None
        self.vmap = None

    @property
    def empty(self):
        return self.vertex_count == 0 and self.index_count == 0


class Gmx:
    """Parsed GMX2 file: header plus its flat MESH entry list."""

    def __init__(self, header_size=8):
        self.header_size = int(header_size)
        self.meshes = []


def parse_gmx(data, label="<memory>"):
    """Parse GMX2 chunks into :class:`Gmx` without interpreting layouts."""
    data = bytes(data)
    if len(data) < 8 or data[:4] != b"GMX2":
        raise J3DError(f"{label}: not a GMX2 file")
    header_size = struct.unpack_from(">I", data, 4)[0]
    if header_size < 8 or header_size > len(data):
        raise J3DError(f"{label}: invalid GMX header size {header_size}")

    gmx = Gmx(header_size)
    current = None
    pos = header_size
    ended = False
    while pos + 8 <= len(data):
        tag = data[pos:pos + 4]
        size = struct.unpack_from(">I", data, pos + 4)[0]
        if size < 8 or pos + size > len(data):
            raise J3DError(f"{label}: invalid chunk {tag!r} size {size}")
        body = data[pos + 8:pos + size]
        pos += size
        if tag == b"PADX":
            continue
        if tag == b"ENDX":
            ended = True
            break
        if tag == b"MESH":
            if len(body) < 32:
                raise J3DError(f"{label}: truncated MESH chunk")
            fields = struct.unpack_from(">IHHIIIIII", body, 0)
            current = GmxMesh(*fields)
            gmx.meshes.append(current)
            continue
        if tag == b"VERT":
            if current is None:
                raise J3DError(f"{label}: VERT without a preceding MESH")
            expected = current.stride * current.vertex_count
            if len(body) != expected:
                raise J3DError(
                    f"{label}: VERT size {len(body)} does not match "
                    f"stride {current.stride} * count {current.vertex_count}")
            current.vertices = body
            continue
        if tag == b"INDX":
            if current is None:
                raise J3DError(f"{label}: INDX without a preceding MESH")
            if len(body) != current.index_count * 2:
                raise J3DError(
                    f"{label}: INDX size {len(body)} does not match "
                    f"indexCount {current.index_count}")
            current.indices = np.frombuffer(body, dtype=">u2").astype(
                np.int64, copy=True)
            continue
        if tag == b"VMAP":
            if current is None:
                raise J3DError(f"{label}: VMAP without a preceding MESH")
            if len(body) % 4:
                raise J3DError(f"{label}: VMAP size {len(body)} is not pairs")
            current.vmap = np.frombuffer(body, dtype=">u2").astype(
                np.int64, copy=True).reshape(-1, 2)
            continue
        raise J3DError(f"{label}: unknown GMX chunk {tag!r}")
    if not ended:
        raise J3DError(f"{label}: missing ENDX chunk")
    return gmx


# BMD shape attributes packed in GMX vertex records, in this order.  The
# position-matrix index is handled separately because it is a u32 matrix-table
# index in GMX but a u8 slot in BMD.
_GMX_ATTRS = (
    (9, "pos", ("f4", (3,)), 12),
    (10, "nrm", ("f4", (3,)), 12),
    (11, "clr0", ("u1", (4,)), 4),
    (12, "clr1", ("u1", (4,)), 4),
    (13, "tex0", ("f4", (2,)), 8),
    (14, "tex1", ("f4", (2,)), 8),
    (15, "tex2", ("f4", (2,)), 8),
    (16, "tex3", ("f4", (2,)), 8),
    (17, "tex4", ("f4", (2,)), 8),
    (18, "tex5", ("f4", (2,)), 8),
    (19, "tex6", ("f4", (2,)), 8),
    (20, "tex7", ("f4", (2,)), 8),
)
_GMX_SUPPORTED_ATTRS = frozenset({0} | {attr for attr, *_ in _GMX_ATTRS})


def _shape_layout(shape):
    """Return ``[(field, dtype, shape, size), ...]`` for a BMD shape."""
    ids = {int(attr) for attr, kind in shape.attribs if kind != 0}
    unsupported = ids - _GMX_SUPPORTED_ATTRS
    if unsupported:
        raise J3DError(
            "GMX vertex layout: unsupported BMD shape attributes "
            + ", ".join(f"a{attr}" for attr in sorted(unsupported)))
    layout = []
    if 0 in ids:
        layout.append(("mat", ">u4", (), 4))
    for attr, name, (fmt, subshape), size in _GMX_ATTRS:
        if attr not in ids:
            continue
        dtype = (">" if fmt == "f4" else "") + fmt
        layout.append((name, dtype, subshape, size))
    return layout


def _layout_dtype(layout, stride):
    names = []
    formats = []
    offsets = []
    offset = 0
    for name, fmt, subshape, size in layout:
        names.append(name)
        formats.append((fmt, subshape) if subshape else fmt)
        offsets.append(offset)
        offset += size
    if offset != stride:
        raise J3DError(
            f"GMX vertex layout size {offset} does not match stride {stride}")
    return np.dtype({
        "names": names,
        "formats": formats,
        "offsets": offsets,
        "itemsize": stride,
    })


def _effective_tables(shape):
    """Per-packet matrix tables, with BMD's persistent slot state applied."""
    state = [0] * 10
    tables = []
    for table, _start, _size in shape.groups:
        for slot, value in enumerate(table[:10]):
            if value != 0xFFFF:
                state[slot] = int(value)
        tables.append(tuple(state))
    return tables


def _map_shape_entries(bmd, gmx):
    """Map every BMD shape to its first GMX MESH entry (or None)."""
    entries = []
    cursor = 0
    for shape in bmd.shapes:
        count = len(shape.groups)
        if count == 0:
            entries.append(None)
            continue
        group_entries = gmx.meshes[cursor:cursor + count]
        if len(group_entries) != count:
            raise J3DError(
                "GMX geometry does not match the BMD shape/packet layout "
                f"(need {count} MESH entries at offset {cursor}, "
                f"found {len(group_entries)})")
        cursor += count
        first = group_entries[0]
        for extra in group_entries[1:]:
            if not extra.empty:
                raise J3DError(
                    "GMX geometry has geometry in a non-first shape packet; "
                    "only the first packet per BMD shape is supported")
        entries.append(None if first.empty else first)
    if cursor != len(gmx.meshes):
        raise J3DError(
            f"GMX has {len(gmx.meshes)} MESH entries, but the BMD layout "
            f"expects {cursor}")
    return entries


def _influence_for_drw(bmd, drw_index):
    if not bmd.drw:
        return ((0, 1.0),) if bmd.joints else ()
    if drw_index < 0 or drw_index >= len(bmd.drw):
        raise J3DError(f"GMX matrix index refers to missing DRW1 entry {drw_index}")
    weighted, index = bmd.drw[drw_index]
    if weighted:
        if index < 0 or index >= len(bmd.envelopes):
            raise J3DError(
                f"GMX matrix index refers to missing envelope {index}")
        return tuple((int(j), float(w)) for j, w in bmd.envelopes[index])
    return ((int(index), 1.0),)


def _drw_index_for_vertex(bmd, tables, mat_value):
    if mat_value is None:
        if not tables:
            if not bmd.drw:
                return 0
            raise J3DError("GMX geometry has no BMD shape packet tables")
        result = tables[0][0]
    else:
        mat_value = int(mat_value)
        group, slot = divmod(mat_value, 10)
        if group >= len(tables):
            raise J3DError(
                f"GMX matrix ID {mat_value} refers to missing BMD packet "
                f"{group}")
        result = tables[group][slot]
    if result == 0xFFFF or result >= len(bmd.drw):
        if not bmd.drw and result == 0:
            return 0
        raise J3DError(f"GMX vertex matrix refers to missing DRW1 entry {result}")
    return int(result)


def _build_shape_mesh(bmd, shape, shape_index, entry, label):
    layout = _shape_layout(shape)
    vc = entry.vertex_count
    if entry.vertices is None:
        raise J3DError(f"{label}: shape {shape_index} has no VERT chunk")
    if entry.indices is None:
        raise J3DError(f"{label}: shape {shape_index} has no INDX chunk")
    if entry.index_count % 3:
        raise J3DError(
            f"{label}: shape {shape_index} index count "
            f"{entry.index_count} is not a triangle list")
    dtype = _layout_dtype(layout, entry.stride)
    vertices = np.frombuffer(entry.vertices, dtype=dtype, count=vc).copy()
    if entry.vmap is None or len(entry.vmap) != vc:
        raise J3DError(
            f"{label}: shape {shape_index} has no per-vertex VMAP table")

    pos_array = bmd.arrays.get(j3d_model.VA_POS)
    if pos_array is None:
        raise J3DError("BMD has no VTX1 position array for GMX geometry")
    pos_ids = entry.vmap[:, 0].astype(np.int64, copy=False)
    if len(pos_ids) and (int(pos_ids.min()) < 0
                         or int(pos_ids.max()) >= len(pos_array)):
        raise J3DError(
            f"{label}: shape {shape_index} VMAP position index is outside "
            "the BMD VTX1 position array")
    normal_count = len(bmd.arrays.get(j3d_model.VA_NRM, ()))
    has_normals = "nrm" in vertices.dtype.names
    normal_ids = entry.vmap[:, 1].astype(np.int64, copy=False)
    if has_normals and normal_count and len(normal_ids) and (
            int(normal_ids.min()) < 0 or int(normal_ids.max()) >= normal_count):
        raise J3DError(
            f"{label}: shape {shape_index} VMAP normal index is outside "
            "the BMD VTX1 normal array")

    tables = _effective_tables(shape)
    names = vertices.dtype.names or ()
    if "mat" in names:
        matrix_ids = vertices["mat"].astype(np.uint64, copy=False)
    else:
        matrix_ids = None
    drw_indices = np.empty(vc, dtype=np.int64)
    for i in range(vc):
        drw_indices[i] = _drw_index_for_vertex(
            bmd, tables, int(matrix_ids[i]) if matrix_ids is not None else None)

    raw_pos = vertices["pos"].astype(np.float64, copy=True)
    if has_normals:
        raw_nrm = vertices["nrm"].astype(np.float64, copy=True)
    else:
        raw_nrm = None

    # Apply the same rigid-joint pre-transform that BMD build_mesh applies:
    # unweighted DRW1 entries are placed by their joint's world matrix;
    # weighted entries stay local and are deformed by the armature.
    for i in range(vc):
        if not bmd.drw:
            continue
        weighted, joint = bmd.drw[drw_indices[i]]
        if weighted:
            continue
        if joint < 0 or joint >= len(bmd.world):
            raise J3DError(
                f"GMX geometry refers to missing BMD joint {joint}")
        world = bmd.world[int(joint)]
        raw_pos[i] = raw_pos[i] @ world[:3, :3].T + world[:3, 3]
        if raw_nrm is not None:
            raw_nrm[i] = raw_nrm[i] @ world[:3, :3].T

    # Match BMD build_mesh's vertex order: sorted by (position index, DRW
    # index).  GMX splits vertices at attribute seams; merge_meshes() folds
    # identical variants back together while distinct GMX coordinates stay as
    # separate variants.
    order = np.lexsort((np.arange(vc), drw_indices, pos_ids))
    inverse = np.empty(vc, dtype=np.int64)
    inverse[order] = np.arange(vc, dtype=np.int64)
    pos_ids = pos_ids[order]
    normal_ids = normal_ids[order]
    drw_indices = drw_indices[order]
    raw_pos = raw_pos[order]
    if raw_nrm is not None:
        raw_nrm = raw_nrm[order]
    for name in names:
        if name not in ("pos", "nrm", "mat"):
            vertices[name] = vertices[name][order]

    faces = inverse[entry.indices.reshape(-1, 3)].astype(np.int32, copy=False)
    loops = faces.reshape(-1)
    nloops = len(loops)

    influence_sets = []
    influence_lookup = {}
    vert_influence = np.empty(vc, dtype=np.int32)
    for i in range(vc):
        infl = _influence_for_drw(bmd, int(drw_indices[i]))
        idx = influence_lookup.get(infl)
        if idx is None:
            idx = len(influence_sets)
            influence_lookup[infl] = idx
            influence_sets.append(infl)
        vert_influence[i] = idx

    mesh = j3d_model.MeshData()
    mesh.name = f"shape{shape_index}"
    mesh.shape_index = int(shape_index)
    mesh.joint = 0
    mesh.node_index = -1
    mesh.material_index = 0
    mesh.verts = raw_pos.astype(np.float32)
    mesh.vert_influence = vert_influence
    mesh.influence_sets = influence_sets
    mesh.source_vertex = pos_ids.astype(np.int32)
    mesh.faces = faces
    mesh.loop_normals = (raw_nrm[loops].astype(np.float32)
                         if raw_nrm is not None else None)
    if has_normals:
        mesh.loop_normal_indices = normal_ids[loops].astype(np.int32)
    else:
        mesh.loop_normal_indices = None
    mesh.loop_colors = [None, None]
    for color_index, attr in ((0, "clr0"), (1, "clr1")):
        if attr in names:
            mesh.loop_colors[color_index] = (
                vertices[attr][loops].astype(np.float32) / 255.0)
    mesh.loop_uvs = [None] * 8
    for tex_index in range(8):
        attr = f"tex{tex_index}"
        if attr in names:
            mesh.loop_uvs[tex_index] = vertices[attr][loops].astype(
                np.float32)
    return mesh


def extract_meshes(bmd, gmx_path):
    """Return BMD-compatible per-node :class:`MeshData` from a GMX file.

    The result can be passed to :func:`j3d.model.merge_meshes` exactly like
    the list returned by :func:`j3d.model.extract_meshes`.
    """
    path = Path(gmx_path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise J3DError(f"{path}: {exc}") from exc
    gmx = parse_gmx(raw, label=str(path))
    entries = _map_shape_entries(bmd, gmx)
    cache = {}
    meshes = []
    for node_index, node in enumerate(bmd.shape_nodes):
        joint, material, shape_index = node
        if shape_index < 0 or shape_index >= len(bmd.shapes):
            continue
        if shape_index not in cache:
            entry = entries[shape_index]
            cache[shape_index] = (
                None if entry is None else _build_shape_mesh(
                    bmd, bmd.shapes[shape_index], shape_index, entry,
                    str(path)))
        base = cache[shape_index]
        if base is None:
            continue
        mesh = copy.copy(base)
        mesh.node_index = int(node_index)
        mesh.material_index = int(material)
        mesh.joint = max(int(joint), 0)
        meshes.append(mesh)
    return meshes
