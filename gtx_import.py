"""Load external GX2 (``.gtx``) textures used by TPHD BMD/BTI files."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .j3d import gx2_texture as gx2
from .j3d import gx_texture as gx
from .j3d import model as j3d_model
from .j3d.common import J3DError
from .j3d.placeholder import placeholder_rgba


def _name_key(name):
    return str(name).casefold()


def _path_key(path):
    try:
        return str(Path(path).resolve()).casefold()
    except OSError:
        return str(path).casefold()


def _suffix_score(candidate, bmd_path):
    """Prefer a GTX path whose trailing folders mirror the BMD path."""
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


# In a merged TPHD tree a model sits two levels below its pack root:
#   Object/Kmdl/archive/bmwr/al_face.bmd
#   Stage/F_SP108/STG_00/stg_00/bmdp/vrbox_kumo.bmd
# Do not walk further ancestors: ``<group>/tex`` is never a valid TPHD
# sidecar folder.  Split ``*.arc_dir`` extractions are not auto-searched.
MAX_TEX_ANCESTOR_DEPTH = 2


def _sidecar_roots(path):
    """Return the TPHD pack roots whose ``tex`` folder can hold *path*'s sidecar."""
    parents = path.parents
    # Split ``*.arc_dir`` extractions are out of scope for automatic lookup.
    for depth in range(3):
        if (len(parents) > depth and
                parents[depth].name.casefold().endswith(".arc_dir")):
            return []
    # Merged extraction: ``<root>/<group>/<subgroup>/<file>`` -> ``<root>``.
    if len(parents) > MAX_TEX_ANCESTOR_DEPTH:
        return [parents[MAX_TEX_ANCESTOR_DEPTH]]
    return []


def _auto_gtx_candidate(bmd_path, filename):
    """Find the TPHD sidecar ``tex/.../<bmd>.gtx`` for a BMD or BTI file.

    The sidecar is either directly adjacent to the source file
    (``foo.bmd.gtx``) or below the ``tex`` folder of the TPHD pack root.
    A merged pack has the source at ``<root>/<group>/<subgroup>/<file>``
    (for example ``Kmdl/archive/bmwr/al_face.bmd`` -> ``Kmdl/tex/...``).
    Intermediate ``archive/tex`` or ``bmwr/tex`` locations and split
    ``*.arc_dir`` extractions are not searched.
    """
    path = _resolved_path(bmd_path)
    direct = Path(str(path) + ".gtx")
    if direct.is_file():
        return direct

    for root in _sidecar_roots(path):
        tex_dir = root / "tex"
        if not tex_dir.is_dir():
            continue
        found = _find_named_in_root(tex_dir, filename, path)
        if found is not None:
            return found
    return None


def _gtx_filename(bmd_path):
    return Path(bmd_path).name + ".gtx"


def find_gtx_file(bmd_path, gtx_path=None):
    """Return the GTX file for *bmd_path*.

    An explicitly supplied path is used as-is (it must be a file; it may have
    any name).  Only when no explicit path is supplied is the TPHD sidecar
    discovered automatically.
    """
    if gtx_path:
        explicit = Path(gtx_path)
        return explicit if explicit.is_file() else None
    return _auto_gtx_candidate(bmd_path, _gtx_filename(bmd_path))


def _auto_bti_gtx_candidate(bti_path, filename):
    """Find a BTI sidecar below the ``tex`` folder of its pack root.

    The BTI lives in the discovered ``texc`` folder
    (``<root>/<stage>/<room>/texc`` or
    ``<root>/<stage>/STG_00/stg_00/texc``).  Go two levels above that folder
    to reach the pack root and search only ``<root>/tex`` recursively.
    Candidates directly inside a ``texc`` folder win over other folders.
    """
    path = _resolved_path(bti_path)
    parents = path.parents
    # Do not search split ``*.arc_dir`` extractions.
    for depth in range(3):
        if (len(parents) > depth and
                parents[depth].name.casefold().endswith(".arc_dir")):
            return None

    bti_folder = path.parent  # the found texc folder
    try:
        # Two levels above the texc folder: <stage>/<room> or <stage>/<STG_00>.
        root = bti_folder.parent.parent
    except AttributeError:
        return None
    tex_root = root / "tex"
    if not tex_root.is_dir():
        return None

    best = None
    best_key = None
    try:
        for current, _dirs, files in os.walk(tex_root):
            current_dir = Path(current)
            in_texc = current_dir.name.casefold() == "texc"
            for file_name in files:
                if file_name.casefold() != filename.casefold():
                    continue
                candidate = current_dir / file_name
                score = _suffix_score(candidate, path)
                key = (0 if in_texc else 1, -score)
                if best_key is None or key < best_key:
                    best = candidate
                    best_key = key
    except OSError:
        return None
    return best


def find_gtx_for_bti(bti_path, texc_gtx_path=None):
    """Return the ``.bti.gtx`` sidecar for a TPHD BTI header stub.

    An explicit ``texc_gtx_path`` folder is authoritative: only that folder
    (or its subfolders) is searched and a missing sidecar never falls back to
    the automatic layout search.  Without it, the ``tex`` folder of the pack
    root two levels above the BTI's ``texc`` folder is searched recursively,
    preferring a ``texc`` subfolder.
    """
    filename = Path(bti_path).name + ".gtx"
    if texc_gtx_path:
        root = Path(texc_gtx_path)
        if not root.is_dir() and not root.is_file():
            return None
        return _find_named_in_root(root, filename, bti_path)
    return _auto_bti_gtx_candidate(bti_path, filename)


def is_bti_stub(data):
    """Whether *data* is a 32-byte TPHD header-only BTI stub."""
    if len(data) != gx.TEXTURE_HEADER_SIZE:
        return False
    try:
        header = gx.unpack_texture_header(data)
    except Exception:
        return False
    return header.data_offset >= len(data) or header.data_offset == 0


# --------------------------------------------------------------------------
# Texture transfer helpers
# --------------------------------------------------------------------------

def _gtx_format_to_gx(gtx_tex):
    """Pick a GC GX texture format describing a standalone GTX texture.

    BMD-loaded TPHD textures keep the format from their TEX1 header (which is
    still the original GC format and drives the existing material/sampler
    semantics).  This mapping is only for standalone GTX/BTI-stub images.
    """
    fmt = int(getattr(gtx_tex, "format", 0))
    comp = int(getattr(gtx_tex, "comp_map", 0))
    alpha_selector = comp & 0xFF
    if fmt in (gx2.GX2_BC1,):
        return gx.CMPR
    if fmt in (gx2.GX2_BC2, gx2.GX2_BC3, gx2.GX2_R8_G8_B8_A8,
               gx2.GX2_R16_G16_B16_A16, gx2.GX2_R16_G16_B16_A16_F,
               gx2.GX2_R5_G6_B5, gx2.GX2_R5_G5_B5_A1,
               gx2.GX2_R4_G4_B4_A4, gx2.GX2_A1_B5_G5_R5):
        return gx.RGBA32
    if fmt == gx2.GX2_R4_G4:
        return gx.IA4 if alpha_selector == 1 else gx.I4
    if fmt in (gx2.GX2_R8_G8, gx2.GX2_R16_G16, gx2.GX2_R16_G16_F):
        return gx.IA8 if alpha_selector == 1 else gx.I8
    if fmt in (gx2.GX2_R8, gx2.GX2_R16, gx2.GX2_R16_F,
               gx2.GX2_BC4, gx2.GX2_BC5):
        return gx.I8
    return gx.RGBA32


def _decode_gtx_level(gtx_tex):
    """Return (uint8 preview, float64 precise pixels or None)."""
    if gx2.format_needs_float(gtx_tex.format):
        values = gx2.decode_gtx_texture_float(gtx_tex)
        preview = np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)
        return preview, values
    return gx2.decode_gtx_texture(gtx_tex), None


def apply_gtx_texture(texture, gtx_tex, gtx_path, keep_format=True,
                      mark_gtx=True, source_index=None):
    """Decode *gtx_tex* into a J3D :class:`Texture` in place."""
    rgba, rgba_float = _decode_gtx_level(gtx_tex)
    height, width = rgba.shape[:2]
    texture.rgba = rgba
    texture.rgba_float = rgba_float
    texture.raw_data = None
    texture.raw_palette = None
    texture.raw_bti = None
    texture.external = not mark_gtx
    texture.external_gtx = bool(mark_gtx)
    texture.external_path = str(gtx_path)
    texture.gx2_source_path = str(gtx_path)
    texture.gx2_source_index = (int(source_index)
                                if source_index is not None else 0)
    texture.external_size = (int(width), int(height))
    texture.mip_count = max(1, int(gtx_tex.mip_levels))
    texture.gx2_format_raw = int(getattr(gtx_tex, "format_raw", gtx_tex.format))
    texture.gx2_comp_map_raw = int(getattr(gtx_tex, "comp_map", 0x00010203))
    texture.pal_enabled = 0
    texture.pal_format = 0
    texture.pal_count = 0
    if not keep_format or texture.format not in gx.BLOCK:
        texture.format = _gtx_format_to_gx(gtx_tex)
    return True


def _use_placeholder(texture):
    if texture.external_size is None:
        texture.external_size = (int(texture.rgba.shape[1]),
                                 int(texture.rgba.shape[0]))
    texture.rgba = placeholder_rgba()
    texture.rgba_float = None
    texture.raw_data = None
    texture.raw_palette = None
    texture.raw_bti = None
    texture.external_path = None
    # A missing GTX texture is still GTX-backed, never an External BTI one.
    texture.external = False
    texture.external_gtx = True


def _gtx_targets(textures):
    return [(index, texture) for index, texture in enumerate(textures)
            if getattr(texture, "external", False)
            and getattr(texture, "external_gtx", False)]


def load_for_bmd(bmd, bmd_path, gtx_path=None):
    """Load external GTX textures for a TPHD BMD; return missing names."""
    textures = list(getattr(bmd, "textures", bmd))
    targets = _gtx_targets(textures)
    if not targets:
        return []

    source_path = find_gtx_file(bmd_path, gtx_path)
    if source_path is None:
        for _index, texture in targets:
            _use_placeholder(texture)
        return [texture.name for _index, texture in targets]

    gtx_textures = gx2.parse_gtx(source_path.read_bytes(), label=str(source_path))
    missing = []
    for index, texture in targets:
        if index >= len(gtx_textures):
            _use_placeholder(texture)
            missing.append(texture.name)
            continue
        gtx_texture = gtx_textures[index]
        try:
            apply_gtx_texture(texture, gtx_texture, source_path,
                              keep_format=True, source_index=index)
        except J3DError as exc:
            raise J3DError(
                f"{source_path} texture {index} ('{texture.name}'): {exc}") from exc
    return missing


# --------------------------------------------------------------------------
# BTI header stubs / standalone GTX images
# --------------------------------------------------------------------------

def texture_from_bti_stub(data, name, gtx_path):
    """Build a :class:`Texture` for a 32-byte BTI stub from its .bti.gtx."""
    header = gx.unpack_texture_header(data)
    gtx_textures = gx2.parse_gtx(Path(gtx_path).read_bytes(), label=str(gtx_path))
    if not gtx_textures:
        raise J3DError(f"{gtx_path}: GTX file contains no textures")
    rgba, rgba_float = _decode_gtx_level(gtx_textures[0])
    height, width = rgba.shape[:2]

    texture = j3d_model.Texture(name)
    texture.format = header.format if header.format in gx.BLOCK else _gtx_format_to_gx(gtx_textures[0])
    texture.transparency = header.transparency
    texture.wrap_s, texture.wrap_t = header.wrap_s, header.wrap_t
    texture.flags10 = header.flags10
    texture.min_filter, texture.mag_filter = header.min_filter, header.mag_filter
    texture.min_lod = header.min_lod
    texture.max_lod = header.max_lod
    texture.mip_count = max(1, int(gtx_textures[0].mip_levels))
    texture.lod_bias = header.lod_bias
    texture.rgba = rgba
    texture.rgba_float = rgba_float
    texture.raw_data = None
    texture.raw_palette = None
    texture.raw_bti = None
    texture.external = True
    texture.external_gtx = True
    texture.external_size = (int(width), int(height))
    texture.external_path = str(gtx_path)
    texture.gx2_source_path = str(gtx_path)
    texture.gx2_source_index = 0
    texture.raw_bti_stub = bytes(data)
    texture.external_bti_path = None
    texture.external_gtx_path = str(gtx_path)
    texture.pal_enabled = 0
    texture.pal_format = 0
    texture.pal_count = 0
    texture.gx2_format_raw = int(getattr(gtx_textures[0], "format_raw", gtx_textures[0].format))
    texture.gx2_comp_map_raw = int(getattr(gtx_textures[0], "comp_map", 0x00010203))
    return texture


def texture_from_gtx(gtx_texture, name, gtx_path=None, index=None):
    """Build a :class:`Texture` from a standalone GtxTexture entry."""
    rgba, rgba_float = _decode_gtx_level(gtx_texture)
    height, width = rgba.shape[:2]
    fmt = _gtx_format_to_gx(gtx_texture)
    texture = j3d_model.Texture(name)
    texture.format = fmt
    texture.transparency = 2
    texture.wrap_s = 1
    texture.wrap_t = 1
    texture.min_filter = 1
    texture.mag_filter = 1
    texture.min_lod = 0
    texture.max_lod = (max(1, int(gtx_texture.mip_levels)) - 1) * 8
    texture.mip_count = max(1, int(gtx_texture.mip_levels))
    texture.lod_bias = 0
    texture.flags10 = b"\0\0\0\0"
    texture.rgba = rgba
    texture.rgba_float = rgba_float
    texture.external = False
    texture.external_gtx = True
    texture.external_size = (int(width), int(height))
    texture.external_path = str(gtx_path) if gtx_path is not None else None
    if gtx_path is not None:
        texture.gx2_source_path = str(gtx_path)
        texture.gx2_source_index = int(index) if index is not None else 0
    texture.gx2_format_raw = int(getattr(gtx_texture, "format_raw", gtx_texture.format))
    texture.gx2_comp_map_raw = int(getattr(gtx_texture, "comp_map", 0x00010203))
    return texture
