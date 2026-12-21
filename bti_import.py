"""BTI texture import for BMD external textures and standalone .bti/.gtx images."""

from __future__ import annotations

import os
from pathlib import Path

import bpy

from . import gtx_import
from .j3d import bti as bti_parser
from .j3d import gx_texture as gx
from .j3d.common import J3DError
from .j3d.placeholder import placeholder_rgba


def _show_in_image_editor(context, image):
    screens = []
    current = getattr(context, "screen", None)

    if current is not None:
        screens.append(current)

    for window in bpy.context.window_manager.windows:
        if window.screen is not None and window.screen not in screens:
            screens.append(window.screen)

    for screen in screens:
        for area in screen.areas:
            if area.type != "IMAGE_EDITOR":
                continue

            for space in area.spaces:
                if space.type == "IMAGE_EDITOR":
                    space.image = image
                    return


def _add_image_node(context, image):
    """Create an Image Texture node when the import runs from a shader editor."""
    space = getattr(context, "space_data", None)

    if space is None or getattr(space, "type", None) != "NODE_EDITOR":
        return

    if getattr(space, "tree_type", None) != "ShaderNodeTree":
        return

    tree = getattr(space, "edit_tree", None)

    if tree is None:
        return

    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.location = getattr(space, "cursor_location", (0.0, 0.0))

    for other in tree.nodes:
        other.select = False

    node.select = True
    tree.nodes.active = node


def import_bti(context, filepath, report=None):
    """Import one ``.bti`` file and return the created image datablock."""
    with open(filepath, "rb") as file:
        data = file.read()

    from . import bmd_import
    name = os.path.splitext(os.path.basename(filepath))[0] or "texture"
    if gtx_import.is_bti_stub(data):
        gtx_path = gtx_import.find_gtx_for_bti(filepath)
        if gtx_path is None:
            raise J3DError(
                f"{filepath}: external texture data is in a .gtx file, but "
                f"{os.path.basename(filepath)}.gtx was not found")
        texture = gtx_import.texture_from_bti_stub(data, name, gtx_path)
        texture.external = True
        texture.external_gtx = False
        texture.external_bti_path = str(filepath)
        texture.external_gtx_path = str(gtx_path)
    else:
        texture = bti_parser.parse_bti(data, name=name)
        texture.external_bti_path = str(filepath)
        texture.external_gtx_path = None
    image = bmd_import.create_texture_image(texture, name=name, path=filepath,
                                                store_sampler=True)

    _add_image_node(context, image)
    _show_in_image_editor(context, image)

    if report:
        width, height = image.size
        fmt = image.get("bmd_orig_format", "AUTO")
        report({"INFO"}, f"Imported texture '{image.name}' ({width}x{height}, {fmt})")

    return image


def import_gtx(context, filepath, report=None):
    """Import every texture from one GX2 ``.gtx`` file as Blender images."""
    from . import bmd_import
    from .j3d import gx2_texture as gx2

    with open(filepath, "rb") as file:
        data = file.read()

    textures = gx2.parse_gtx(data, label=filepath)
    if not textures:
        raise J3DError(f"{filepath}: Gfx2 file contains no textures")

    stem = os.path.splitext(os.path.basename(filepath))[0] or "texture"
    images = []
    for index, gtx_texture in enumerate(textures):
        name = stem if len(textures) == 1 else f"{stem}_{index}"
        texture = gtx_import.texture_from_gtx(
            gtx_texture, name, gtx_path=filepath, index=index)
        image = bmd_import.create_texture_image(
            texture, name=name, path=filepath, store_sampler=True)
        _add_image_node(context, image)
        _show_in_image_editor(context, image)
        images.append(image)
        if report:
            width, height = image.size
            fmt = image.get("bmd_orig_format", "AUTO")
            report({"INFO"},
                   f"Imported texture '{image.name}' ({width}x{height}, {fmt})")
    return images


def _name_key(name):
    return str(name).casefold()


def find_texc_directories(bmd_path):
    """Return the STG_00 ``texc`` folder for *bmd_path*, if one is used.

    The room BMD lives at ``<stage>/<room>/<room_subdir>/...``:

    1. use ``<stage>/<room>/<room_subdir>/texc`` when it exists;
    2. otherwise look for ``<stage>/STG_00/stg_00/texc``.

    Split ``*.arc_dir`` extractions and unrelated folders are not searched.
    """
    resolved = Path(bmd_path).resolve()
    parents = resolved.parents
    # Skip split archive extractions and their sibling tex/geo trees.
    for depth in range(3):
        if (len(parents) > depth and
                parents[depth].name.casefold().endswith(".arc_dir")):
            return []

    if len(parents) > 1:
        local_texc = parents[1] / "texc"
        if local_texc.is_dir():
            return [local_texc]

    if len(parents) > 1:
        # From the room subfolder, climb a few levels to the stage folder
        # (``F_SP108`` in the example) and use its STG_00/texc only.
        base = parents[1]
        ancestors = [base, *list(base.parents)[:2]]
        for ancestor in ancestors:
            stg = ancestor / "STG_00"
            if not stg.is_dir():
                continue
            texc = stg / "stg_00" / "texc"
            if texc.is_dir():
                return [texc]
            return []

    return []


def _texture_index(texc_dir):
    try:
        return {
            path.stem.casefold(): path
            for path in Path(texc_dir).iterdir()
            if path.is_file() and path.suffix.casefold() == ".bti"
        }
    except OSError:
        return {}


def find_texture_file(texc_dir, name):
    return _texture_index(texc_dir).get(_name_key(name))


def classify_bmd_textures(textures, bmd_path, texc_dir=None):
    """Split external BMD textures into BTI-backed and GTX-backed lists.

    Stripped entries (``external_gtx``) get their pixels from the model's
    ``.bmd.gtx`` sidecar, even when a same-named ``.bti`` stub exists in a
    stage ``texc`` folder; those stubs often hold lower-resolution legacy
    textures and must not override the GTX source.  Entries with
    ``imageOffset == 0`` always stay in the BTI list so Import Settings can
    report them, even when their file is missing.
    """
    textures = list(textures)
    bti_textures, gtx_textures = [], []
    for texture in textures:
        if not getattr(texture, "external", False):
            continue
        if getattr(texture, "external_gtx", False):
            gtx_textures.append(texture)
        else:
            bti_textures.append(texture)
    return bti_textures, gtx_textures


def texture_file_status(path, texc_gtx_path=None):
    """Classify a BTI candidate as ``ok``, ``missing_bti`` or ``missing_gtx``."""
    try:
        path = Path(path)
        if path.stat().st_size != gx.TEXTURE_HEADER_SIZE:
            return "ok"
        raw = path.read_bytes()
    except OSError:
        return "missing_bti"
    if not gtx_import.is_bti_stub(raw):
        return "ok"
    if gtx_import.find_gtx_for_bti(path, texc_gtx_path) is not None:
        return "ok"
    return "missing_gtx"


def texture_file_available(path, texc_gtx_path=None):
    """Whether *path* is a usable BTI, including a stub with a .bti.gtx."""
    return texture_file_status(path, texc_gtx_path) == "ok"


def _candidate_folders(bmd_path, texc_dir=None):
    """Return the texc folder(s) searched for external BTI textures.

    An explicit ``texc_dir`` is authoritative: only that folder is searched,
    never the auto-discovered one.  An empty value enables the local
    ``<room>/texc`` or ``<stage>/STG_00/stg_00/texc`` lookup.
    """
    if texc_dir:
        return [Path(texc_dir)]
    folders = []
    seen = set()
    for path in find_texc_directories(bmd_path):
        try:
            key = str(path.resolve()).casefold()
        except OSError:
            key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            folders.append(path)
    return folders


def _is_external_bti_texture(texture):
    return bool(getattr(texture, "external", False)
                and not getattr(texture, "external_gtx", False))


def apply_texture(texture, texc_dir, texc_gtx_path=None):
    path = find_texture_file(texc_dir, texture.name)
    if path is None:
        return False

    raw = Path(path).read_bytes()
    from .j3d import gx2_texture as gx2
    if gtx_import.is_bti_stub(raw):
        # TPHD stage .bti files are 32-byte headers; the pixels live in a
        # sibling .bti.gtx sidecar.  Without it this texture is missing and
        # should fall back to a placeholder / be reported by Import Settings.
        gtx_path = gtx_import.find_gtx_for_bti(path, texc_gtx_path)
        if gtx_path is None:
            return False
        try:
            gtx_textures = gx2.parse_gtx(
                gtx_path.read_bytes(), label=str(gtx_path))
            if not gtx_textures:
                raise J3DError(f"{gtx_path}: GTX file contains no textures")
            gtx_import.apply_gtx_texture(
                texture, gtx_textures[0], gtx_path,
                keep_format=True, mark_gtx=False)
            texture.external = True
            texture.external_gtx = False
            texture.external_bti_path = str(path)
            texture.external_gtx_path = str(gtx_path)
            texture.raw_bti_stub = raw
        except J3DError as exc:
            raise J3DError(f"{path}: {exc}") from exc
        return True

    try:
        parsed = bti_parser.parse_bti(raw, name=texture.name)
    except J3DError as exc:
        raise J3DError(f"{path}: {exc}") from exc

    if texture.external_size:
        expected_width, expected_height = texture.external_size
    else:
        expected_height, expected_width = texture.rgba.shape[:2]

    width, height = parsed.rgba.shape[1], parsed.rgba.shape[0]
    if (width, height) != (expected_width, expected_height):
        raise J3DError(
            f"Texture dimensions differ from the BMD header: {path} "
            f"({width}x{height} != {expected_width}x{expected_height})")

    texture.format = parsed.format
    texture.rgba = parsed.rgba
    texture.mip_count = parsed.mip_count
    texture.pal_enabled = parsed.pal_enabled
    texture.pal_format = parsed.pal_format
    texture.pal_count = parsed.pal_count
    texture.raw_data = parsed.raw_data
    texture.raw_palette = parsed.raw_palette
    texture.raw_bti = parsed.raw_bti
    texture.external_path = str(path)
    texture.external_bti_path = str(path)
    texture.external_gtx_path = None
    # Keep the sampling fields from the BMD header: they are part of the
    # material setup even when the pixels come from an external .bti.
    return True


def _common_directory(paths):
    dirs = sorted({os.path.abspath(str(path)) for path in paths if path},
                  key=str.casefold)
    if not dirs:
        return ""
    if len(dirs) == 1:
        return dirs[0]
    try:
        common = os.path.commonpath(dirs)
    except (OSError, ValueError):
        return dirs[0]
    drive, _rest = os.path.splitdrive(common)
    if not common or os.path.normcase(common) == os.path.normcase(
            drive + os.sep):
        return dirs[0]
    return common


def used_bmd_gtx_directory(textures, gtx_path=None, bmd_path=None):
    """Return the folder of the model ``.bmd.gtx`` used during import.

    This is the model's regular texture container, not an external-BTI folder,
    so it is independent of whether external .bti/.bti.gtx textures exist.
    """
    textures = list(textures)
    targets = [texture for texture in textures
               if getattr(texture, "external_gtx", False)]
    if not targets:
        return ""
    dirs = []
    for texture in targets:
        path = getattr(texture, "external_path", None)
        if path and str(path).casefold().endswith(".gtx"):
            dirs.append(os.path.dirname(os.path.abspath(str(path))))
    folder = _common_directory(dirs)
    if not folder and gtx_path:
        try:
            if os.path.isfile(str(gtx_path)):
                folder = os.path.dirname(os.path.abspath(str(gtx_path)))
        except (TypeError, ValueError, OSError):
            pass
    if not folder and bmd_path:
        try:
            source = gtx_import.find_gtx_file(bmd_path, gtx_path)
            if source is not None:
                folder = os.path.dirname(os.path.abspath(str(source)))
        except Exception:
            pass
    return folder


def used_import_directories(textures, texc_dir=None, texc_gtx_path=None):
    """Return ``(bti_dir, gtx_dir)`` actually used when importing textures.

    Both fields belong to external BTI textures: they record only folders of
    real .bti files and .bti.gtx sidecars that were actually loaded.  Models
    without external BTI textures keep them empty; the model ``.bmd.gtx``
    folder is stored separately in ``gtx_dir``.
    """
    textures = list(textures)
    bti_textures = [texture for texture in textures
                    if _is_external_bti_texture(texture)]
    bti_dirs = []
    gtx_dirs = []
    for texture in bti_textures:
        bti_path = getattr(texture, "external_bti_path", None)
        if bti_path:
            bti_dirs.append(os.path.dirname(os.path.abspath(str(bti_path))))
        gtx_path = getattr(texture, "external_gtx_path", None)
        if gtx_path:
            gtx_dirs.append(os.path.dirname(os.path.abspath(str(gtx_path))))
    bti_dir = _common_directory(bti_dirs)
    if (not bti_dir and bti_textures and texc_dir
            and os.path.isdir(str(texc_dir))):
        bti_dir = os.path.abspath(str(texc_dir))
    return bti_dir, _common_directory(gtx_dirs)


def use_placeholder(texture):
    """Replace missing external pixels with a placeholder."""
    if texture.external_size is None:
        texture.external_size = (int(texture.rgba.shape[1]), int(texture.rgba.shape[0]))
    texture.rgba = placeholder_rgba()
    texture.rgba_float = None
    texture.raw_data = None
    texture.raw_palette = None
    texture.raw_bti = None
    texture.external_path = None


def load_for_bmd(bmd, bmd_path, texc_dir=None, texc_gtx_path=None):
    """Load external textures; return the names replaced by placeholders.

    Missing textures do not abort the import: they get a placeholder
    so the model can still be imported and edited.
    """
    names = [t.name for t in bmd.textures if _is_external_bti_texture(t)]
    if not names:
        return []

    folders = _candidate_folders(bmd_path, texc_dir)
    missing = []
    for texture in bmd.textures:
        if not _is_external_bti_texture(texture):
            continue
        for folder in folders:
            if apply_texture(texture, folder, texc_gtx_path):
                break
        else:
            use_placeholder(texture)
            missing.append(texture.name)
    return missing
