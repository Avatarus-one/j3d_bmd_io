"""BMD import file-browser and Import Settings dialogs."""

import os
import struct
from pathlib import Path

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, OperatorFileListElement, PropertyGroup, UIList
from bpy_extras.io_utils import ImportHelper

from . import blender_common as bc
from . import bti_import
from . import gmx_import
from . import gtx_import
from . import bmd_import
from .j3d import gx_texture as gx
from .j3d import gx2_texture as gx2
from .j3d import model as j3d
from .j3d.common import J3DError


_PENDING_BMD_IMPORT = None
MAX_IMPORT_LIST_ROWS = 8
_UPDATING_AUTO_TEXC_GTX = False


def _set_auto_texc_gtx_path(settings, value):
    """Fill BTI.GTX Path with an auto-detected folder, marked as auto."""
    global _UPDATING_AUTO_TEXC_GTX
    if settings is None:
        return
    _UPDATING_AUTO_TEXC_GTX = True
    try:
        settings.texc_gtx_path = value or ""
        settings.texc_gtx_auto = True
    finally:
        _UPDATING_AUTO_TEXC_GTX = False


def _on_bmd_texc_dir_update(self, context):
    if _UPDATING_AUTO_TEXC_GTX:
        return
    if getattr(self, "texc_gtx_auto", False):
        _set_auto_texc_gtx_path(
            self, _suggest_texc_gtx_path(_PENDING_BMD_IMPORT, self.texc_dir))


def _on_bmd_texc_gtx_path_update(self, context):
    if _UPDATING_AUTO_TEXC_GTX:
        return
    # A manual edit (typing, pasting or the folder picker) is an override.
    self.texc_gtx_auto = False


class BMDImportSettings(PropertyGroup):
    """Paths edited by the Import Settings dialog."""

    texc_dir: StringProperty(
        name="BTI Path", default="",
        description="Path to external .bti textures (STG_00/stg_00/texc)",
        update=_on_bmd_texc_dir_update)
    texc_gtx_path: StringProperty(
        name="BTI.GTX Path", default="",
        description="Path to external TPHD .bti.gtx textures (STG_00/tex/../texc)",
        update=_on_bmd_texc_gtx_path_update)
    texc_gtx_auto: BoolProperty(default=False, options={"HIDDEN"})
    gmx_path: StringProperty(
        name="GMX Path", default="",
        description="Path to a TPHD .gmx geometry file (inside geo folder)")
    gtx_path: StringProperty(
        name="GTX Path", default="",
        description="Path to an TPHD .gtx texture file (inside tex folder)")


def _bmd_import_settings(context=None):
    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None:
        try:
            scene = bpy.context.scene
        except Exception:
            scene = None
    return (getattr(scene, "bmd_import_settings", None)
            if scene is not None else None)


def register_properties():
    bpy.types.Scene.bmd_import_settings = PointerProperty(
        type=BMDImportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_import_settings"):
        del bpy.types.Scene.bmd_import_settings


def _pending_bmd_paths():
    pending = _PENDING_BMD_IMPORT or {}
    paths = []
    for info in pending.get("files") or ():
        path = info.get("path")
        if path:
            paths.append(str(path))
    for path in pending.get("paths") or ():
        if path and str(path) not in paths:
            paths.append(str(path))
    return paths


def _pending_bmd_directory():
    """Folder of the BMD being imported (for file-browser start paths)."""
    for path in _pending_bmd_paths():
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            return folder
    return ""


def _info_is_tphd(info):
    """Whether a pending file entry belongs to a TPHD model."""
    return bool(info.get("tphd") or info.get("gtx_needed")
                or info.get("external_gtx") or info.get("gmx")
                or info.get("gmx_path"))


def _pending_is_tphd(pending, files=None):
    if pending and (pending.get("tphd") or pending.get("needs_gtx")
                    or pending.get("gmx_missing")
                    or pending.get("suggested_gmx")):
        return True
    if files is None:
        files = pending.get("files") if pending else None
    return any(_info_is_tphd(info) for info in files or ())


def _tag_import_dialog_redraw(context=None):
    try:
        context = context if context is not None else bpy.context
        windows = getattr(context.window_manager, "windows", ())
        for window in windows:
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _browse_dir_start_directory(current):
    """Starting folder for the texc folder browser."""
    current = str(current or "").strip()
    expanded = os.path.expanduser(current) if current else ""
    if expanded and os.path.isdir(expanded):
        return os.path.join(os.path.abspath(expanded), "")
    folder = _pending_bmd_directory()
    if folder and os.path.isdir(folder):
        return os.path.join(folder, "")
    return expanded


def _browse_file_start_filepath(current):
    """Starting path for the GTX file browser."""
    current = str(current or "").strip()
    expanded = os.path.expanduser(current) if current else ""
    if expanded:
        absolute = os.path.abspath(expanded)
        if os.path.isfile(absolute):
            return absolute
        if os.path.isdir(absolute):
            return os.path.join(absolute, "")
    folder = _pending_bmd_directory()
    if folder and os.path.isdir(folder):
        return os.path.join(folder, "")
    return expanded


def _browse_dialog_texc_dir(context=None):
    settings = _bmd_import_settings(context)
    if settings is not None:
        return str(settings.texc_dir or "")
    pending = _PENDING_BMD_IMPORT or {}
    return str(pending.get("dialog_texc_dir") or "")


def _selected_texc_directory(selected):
    """Return the folder chosen in the texc picker.

    The picker shows files and returns a file path when the user confirms
    while a .bti file is highlighted, or the current folder path otherwise.
    Both cases resolve to the folder that contains the textures.
    """
    selected = str(selected or "").strip()
    if not selected:
        return ""
    expanded = os.path.expanduser(selected)
    absolute = os.path.abspath(expanded)
    if os.path.isfile(absolute):
        return os.path.dirname(absolute)
    if os.path.isdir(absolute):
        return expanded
    if (not selected.endswith(("/", "\\"))
            and os.path.splitext(os.path.basename(selected))[1]):
        return os.path.dirname(expanded)
    return expanded


def _browse_dialog_texc_gtx_path(context=None):
    settings = _bmd_import_settings(context)
    if settings is not None:
        return str(settings.texc_gtx_path or "")
    pending = _PENDING_BMD_IMPORT or {}
    return str(pending.get("dialog_texc_gtx_path") or "")


def _browse_dialog_gmx_path(context=None):
    settings = _bmd_import_settings(context)
    if settings is not None:
        return str(settings.gmx_path or "")
    pending = _PENDING_BMD_IMPORT or {}
    return str(pending.get("dialog_gmx_path") or "")


def _browse_dialog_gtx_path(context=None):
    settings = _bmd_import_settings(context)
    if settings is not None:
        return str(settings.gtx_path or "")
    pending = _PENDING_BMD_IMPORT or {}
    return str(pending.get("dialog_gtx_path") or "")


class BMDImportTreeRow(PropertyGroup):
    """One flattened row of a scrollable texture list in Import Settings."""

    kind: StringProperty(default="")
    file_index: IntProperty(default=0)
    name: StringProperty(default="")
    status_text: StringProperty(default="")
    status_icon: StringProperty(default="INFO")
    resolution: StringProperty(default="")
    fmt: StringProperty(default="")


def _file_state(file_states, index):
    try:
        if 0 <= int(index) < len(file_states):
            return file_states[int(index)]
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _file_is_expanded(file_states, index):
    state = _file_state(file_states, index)
    return True if state is None else bool(state.expanded)


def _draw_import_tree_row(layout, data, item):
    row_data = item if isinstance(item, dict) else {
        "kind": item.kind,
        "file_index": item.file_index,
        "name": item.name,
        "status_text": item.status_text,
        "status_icon": item.status_icon,
        "resolution": item.resolution,
        "fmt": item.fmt,
    }
    kind = row_data.get("kind", "")
    file_states = getattr(data, "file_states", ())
    if kind == "file":
        state = _file_state(file_states, row_data.get("file_index", 0))
        expanded = True if state is None else bool(state.expanded)
        row = layout.row(align=True)
        row.alignment = "LEFT"
        if state is not None:
            row.prop(
                state, "expanded", text=row_data.get("name", ""),
                icon="TRIA_DOWN" if expanded else "TRIA_RIGHT", emboss=False)
        else:
            row.label(
                text=row_data.get("name", ""),
                icon="TRIA_DOWN" if expanded else "TRIA_RIGHT")
        return
    if kind in ("bti", "gtx"):
        # Leave enough room for clear status labels such as "Missing GTX".
        row = layout.row(align=True)
        name_col = row.split(factor=0.42)
        name_row = name_col.row(align=True)
        name_row.label(text="", icon="BLANK1")
        name_row.label(text=row_data.get("name", ""), icon="TEXTURE")
        res_col = name_col.split(factor=0.24)
        res_row = res_col.row(align=True)
        fmt_col = res_col.split(factor=0.55)
        fmt_row = fmt_col.row(align=True)
        status_col = fmt_col.split()
        res_row.label(text=row_data.get("resolution", ""))
        fmt_row.label(text=row_data.get("fmt", ""))
        status = status_col.row(align=True)
        status.alignment = "RIGHT"
        status.label(text=row_data.get("status_text", ""),
                     icon=row_data.get("status_icon") or "INFO")
        return
    row = layout.row(align=True)
    row.label(text="", icon="BLANK1")
    row.label(text=row_data.get("name", ""),
              icon=row_data.get("status_icon") or "INFO")


class _BMDImportTreeList(UIList):
    """Scrollable flattened tree: BMD file roots with texture rows below."""

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        flags = []
        for row in rows:
            if row.kind == "file":
                flags.append(self.bitflag_filter_item)
            elif _file_is_expanded(getattr(data, "file_states", ()),
                                   row.file_index):
                flags.append(self.bitflag_filter_item)
            else:
                flags.append(0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        _draw_import_tree_row(layout, data, item)


class BMD_UL_import_bti_tree(_BMDImportTreeList):
    bl_idname = "BMD_UL_import_bti_tree"


class BMD_UL_import_gtx_tree(_BMDImportTreeList):
    bl_idname = "BMD_UL_import_gtx_tree"


def _visible_import_rows(rows, file_states):
    count = 0
    for row in rows:
        if row.get("kind") == "file":
            count += 1
        elif _file_is_expanded(file_states, row.get("file_index", 0)):
            count += 1
    return count


def _draw_import_tree(layout, operator, list_id, rows_prop, active_prop,
                      rows, file_states, key):
    """Draw a scrollable template_list, with plain fallback for test layouts."""
    if hasattr(layout, "template_list"):
        collection = getattr(operator, rows_prop, None)
        can_fill = (collection is not None
                    and hasattr(collection, "clear")
                    and hasattr(collection, "add"))
        if can_fill and getattr(operator, "_import_rows_key_" + rows_prop,
                                None) != key:
            collection.clear()
            for values in rows:
                item = collection.add()
                for field, value in values.items():
                    try:
                        setattr(item, field, value)
                    except (AttributeError, TypeError):
                        pass
            try:
                setattr(operator, "_import_rows_key_" + rows_prop, key)
            except Exception:
                pass
        visible = _visible_import_rows(rows, file_states)
        layout.template_list(
            list_id, "",
            operator, rows_prop,
            operator, active_prop,
            rows=min(max(1, visible), MAX_IMPORT_LIST_ROWS),
            maxrows=MAX_IMPORT_LIST_ROWS,
        )
        return
    for values in rows:
        if (values.get("kind") != "file"
                and not _file_is_expanded(file_states,
                                          values.get("file_index", 0))):
            continue
        _draw_import_tree_row(layout, operator, values)


def _select_imported_model(context, arm):
    """Leave the imported model active and selected after a BMD import.

    Every sidebar panel resolves its target from the active/selected model.
    Making the imported armature active (orange outline) instead of only
    selected (red outline) keeps Settings, Textures and Animations on the
    file that was just imported.
    """
    if arm is None:
        return

    view_layer = context.view_layer
    for obj in view_layer.objects:
        obj.select_set(False)

    view_layer.objects.active = arm
    arm.select_set(True)



def inspect_bti(path):
    """Return ``(width, height, format_name)`` from a BTI header, or None."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(gx.TEXTURE_HEADER_SIZE)
        if len(raw) < gx.TEXTURE_HEADER_SIZE:
            return None
        header = gx.unpack_texture_header(raw)
        width = int(header.width)
        height = int(header.height)
        if width <= 0 or height <= 0:
            return None
        fmt = gx.FORMAT_NAMES.get(header.format,
                                  f"0x{int(header.format):02X}")
    except (OSError, J3DError, struct.error, ValueError, TypeError):
        return None
    return width, height, fmt


def _required_bti_names(info):
    if "bti_required" in info:
        return [str(name) for name in (info.get("bti_required") or ())]
    gtx_names = set(info.get("external_gtx") or ())
    return [str(name) for name in (info.get("external") or ())
            if name not in gtx_names]


def _suggest_texc_gtx_path(pending, texc_dir=None):
    """Return the common folder of auto-detected ``.bti.gtx`` sidecars."""
    if not pending:
        return ""
    files = pending.get("files")
    if not files:
        files = [{"path": path} for path in pending.get("paths") or ()]
    texc_dir = str(texc_dir or "").strip() or None
    sidecar_folders = []
    for info in files:
        if not _info_is_tphd(info):
            continue
        required = _required_bti_names(info)
        if not required:
            continue
        bmd_path = info.get("path", "")
        folders = bti_import._candidate_folders(bmd_path, texc_dir)
        indexes = [(folder, bti_import._texture_index(folder))
                   for folder in folders]
        for name in required:
            key = bti_import._name_key(name)
            candidates = [index[key] for _folder, index in indexes
                          if key in index]
            for bti_path in candidates:
                try:
                    if Path(bti_path).stat().st_size != gx.TEXTURE_HEADER_SIZE:
                        continue
                    raw = Path(bti_path).read_bytes()
                except OSError:
                    continue
                if not gtx_import.is_bti_stub(raw):
                    continue
                sidecar = gtx_import.find_gtx_for_bti(bti_path)
                if sidecar is not None:
                    sidecar_folders.append(
                        os.path.dirname(os.path.abspath(str(sidecar))))
                    break
    if not sidecar_folders:
        return ""
    unique = sorted(set(sidecar_folders), key=str.casefold)
    if len(unique) == 1:
        return unique[0]
    try:
        common = os.path.commonpath(unique)
    except (ValueError, OSError):
        return ""
    if not common or not os.path.isdir(common):
        return ""
    try:
        drive, _rest = os.path.splitdrive(os.path.abspath(common))
        if os.path.normcase(os.path.abspath(common)) == os.path.normcase(
                os.path.abspath(drive + os.sep)):
            return ""
    except (OSError, ValueError):
        pass
    return common


def _bti_texture_entries(bmd_path, names, texc_dir=None, texc_gtx_path=None):
    """Map each name to ``(folder, path, status)`` for the best BTI candidate."""
    folders = bti_import._candidate_folders(bmd_path, texc_dir)
    indexes = [(folder, bti_import._texture_index(folder)) for folder in folders]
    result = {}
    for name in names:
        key = bti_import._name_key(name)
        chosen = None
        fallback = None
        for folder, index in indexes:
            path = index.get(key)
            if path is None:
                continue
            state = bti_import.texture_file_status(path, texc_gtx_path)
            if state == "ok":
                chosen = (folder, path, state)
                break
            if fallback is None:
                fallback = (folder, path, state)
        result[name] = chosen if chosen is not None else fallback
    return result


def _available_bti_files(bmd_path, names, texc_dir=None, texc_gtx_path=None):
    """Map each usable BTI texture name to ``(folder, path)`` or ``None``."""
    entries = _bti_texture_entries(
        bmd_path, names, texc_dir, texc_gtx_path)
    return {
        name: ((entry[0], entry[1])
               if entry is not None and entry[2] == "ok" else None)
        for name, entry in entries.items()
    }


def bti_texture_availability(bmd_path, names, texc_dir=None,
                             texc_gtx_path=None):
    """Map each BTI texture name to the folder that provides it (or ``None``)."""
    files = _available_bti_files(
        bmd_path, names, texc_dir, texc_gtx_path)
    return {name: (entry[0] if entry is not None else None)
            for name, entry in files.items()}


def bti_texture_details(bmd_path, names, texc_dir=None, texc_gtx_path=None):
    """Map each available BTI texture name to ``(width, height, format)``."""
    files = _available_bti_files(
        bmd_path, names, texc_dir, texc_gtx_path)
    return {name: (inspect_bti(entry[1]) if entry is not None else None)
            for name, entry in files.items()}


def bti_texture_status(bmd_path, names, texc_dir=None, texc_gtx_path=None):
    """Map each BTI name to ``ok``, ``missing_bti`` or ``missing_gtx``."""
    entries = _bti_texture_entries(
        bmd_path, names, texc_dir, texc_gtx_path)
    return {name: (entry[2] if entry is not None else "missing_bti")
            for name, entry in entries.items()}


def check_bti_external_textures(bmd, bmd_path, texc_dir=None,
                                texc_gtx_path=None):
    """Return (missing_names, suggested_folder) without modifying *bmd*."""
    textures = getattr(bmd, "textures", bmd)
    bti_textures, _gtx_textures = bti_import.classify_bmd_textures(
        textures, bmd_path, texc_dir)
    names = [t.name for t in bti_textures]
    if not names:
        return [], None

    folders = bti_import._candidate_folders(bmd_path, texc_dir)
    indexes = [(folder, bti_import._texture_index(folder)) for folder in folders]

    def available(index, name):
        path = index.get(bti_import._name_key(name))
        return (path is not None
                and bti_import.texture_file_available(path, texc_gtx_path))

    missing = [
        name for name in names
        if not any(available(index, name) for _folder, index in indexes)
    ]

    if not missing:
        # Prefer a folder that has everything; external textures are normally
        # all stored in a single texc folder.  If they are split between
        # folders the loader still handles them, so do not report them missing.
        for folder, index in indexes:
            if all(available(index, name) for name in names):
                return [], folder
        return [], indexes[0][0] if indexes else None

    suggested = None
    if indexes:
        # Point the user at the folder that already contains the most matches.
        suggested = max(
            indexes,
            key=lambda item: sum(
                1 for name in names
                if available(item[1], name))
        )[0]
    return missing, suggested


def suggest_gtx_path(bmd_path):
    """Suggest a GTX file path for the Import Settings GTX Path field."""
    return gtx_import.find_gtx_file(bmd_path)


def suggest_gmx_path(bmd_path):
    """Suggest a GMX file path for the Import Settings GMX Path field."""
    return gmx_import.find_gmx_file(bmd_path)


GMX_STATUS_MISSING = "missing"
GMX_STATUS_MATCHES = "matches"
GMX_STATUS_INVALID = "invalid"
GMX_STATUS_MESSAGES = {
    GMX_STATUS_MISSING: "GMX file is missing, using BMD geometry",
    GMX_STATUS_MATCHES: "GMX file matches",
    GMX_STATUS_INVALID: "GMX file is not suitable, using BMD geometry",
}
GMX_STATUS_ICONS = {
    GMX_STATUS_MISSING: "ERROR",
    GMX_STATUS_MATCHES: "CHECKMARK",
    GMX_STATUS_INVALID: "ERROR",
}
_GMX_STATUS_CACHE = {}


def _status_file_signature(path):
    if not path:
        return (None, None, None)
    absolute = os.path.abspath(str(path))
    try:
        stat = os.stat(absolute)
    except OSError:
        return (absolute, None, None)
    return (absolute, int(stat.st_mtime_ns), int(stat.st_size))


def gmx_geometry_status(bmd_path, gmx_path=None):
    """Return the GMX Geometry status for *bmd_path* and an optional path.

    The status is one of :data:`GMX_STATUS_MISSING`,
    :data:`GMX_STATUS_MATCHES` or :data:`GMX_STATUS_INVALID`.  A GMX matches
    when it parses and its shape/packet layout, vertex layout, VMAP and matrix
    references fit the BMD (the same checks used for importing its geometry).
    """
    explicit = str(gmx_path or "").strip() or None
    try:
        source = gmx_import.find_gmx_file(bmd_path, explicit)
    except Exception:
        source = None
    key = (_status_file_signature(bmd_path), explicit,
           _status_file_signature(source) if source is not None else None)
    cached = _GMX_STATUS_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    if source is None:
        status = GMX_STATUS_MISSING
        detail = ""
        resolved = None
    else:
        resolved = str(source)
        try:
            bmd = j3d.parse(Path(bmd_path).read_bytes())
            gmx_import.extract_meshes(bmd, source)
        except Exception as exc:
            status = GMX_STATUS_INVALID
            detail = str(exc)
        else:
            status = GMX_STATUS_MATCHES
            detail = ""
    result = {
        "status": status,
        "path": resolved,
        "message": GMX_STATUS_MESSAGES[status],
        "icon": GMX_STATUS_ICONS[status],
        "detail": detail,
    }
    _GMX_STATUS_CACHE[key] = dict(result)
    return result


def gmx_geometry_statuses(files, gmx_path=None):
    """Return ``[(info, status), ...]`` for every pending BMD file."""
    result = []
    for info in files:
        path = info.get("path")
        if not path:
            continue
        result.append((info, gmx_geometry_status(path, gmx_path)))
    return result


def check_gtx_external_textures(textures, bmd_path, gtx_path=None,
                                texc_dir=None):
    """Return ``(missing_names, suggested_path)`` for GTX-backed entries."""
    textures = list(getattr(textures, "textures", textures))
    _bti_textures, gtx_textures = bti_import.classify_bmd_textures(
        textures, bmd_path, texc_dir)
    targets = [(index, texture) for index, texture in enumerate(textures)
               if any(texture is item for item in gtx_textures)]
    if not targets:
        return [], None

    source_path = gtx_import.find_gtx_file(bmd_path, gtx_path)
    suggested = str(source_path) if source_path is not None else None
    if source_path is None:
        suggested_path = suggest_gtx_path(bmd_path) if not gtx_path else None
        if suggested_path is not None:
            suggested = str(suggested_path)
        return [texture.name for _index, texture in targets], suggested
    try:
        gtx_textures = gx2.parse_gtx(
            source_path.read_bytes(), label=str(source_path))
    except (OSError, J3DError):
        return [texture.name for _index, texture in targets], suggested
    missing = [texture.name for index, texture in targets
               if index >= len(gtx_textures)]
    return missing, suggested


def gtx_extra_texture_count(textures, bmd_path, gtx_path=None):
    """Return how many textures in the GTX are not referenced by the BMD."""
    textures = list(getattr(textures, "textures", textures))
    targets = gtx_import._gtx_targets(textures)
    if not targets:
        return 0
    source_path = gtx_import.find_gtx_file(bmd_path, gtx_path)
    if source_path is None:
        return 0
    try:
        gtx_textures = gx2.parse_gtx(
            source_path.read_bytes(), label=str(source_path))
    except (OSError, J3DError):
        return 0
    # GTX entries are paired with the BMD texture indices.  A slot whose BMD
    # texture uses an external .bti stub may still have a dummy entry in the
    # GTX, but that slot belongs to the model and is not an extra texture.
    used = {index for index, _texture in targets}
    return sum(1 for index in range(len(gtx_textures))
               if index not in used and index >= len(textures))


def inspect_gtx(bmd_path, gtx_path=None):
    """Return ``(path, GtxTexture list or None)`` for dialog drawing."""
    path = gtx_import.find_gtx_file(bmd_path, gtx_path)
    if path is None:
        return None, None
    try:
        textures = gx2.parse_gtx(path.read_bytes(), label=str(path))
    except (OSError, J3DError):
        return path, None
    return path, textures


def gtx_texture_availability(bmd_path, items, gtx_path=None):
    """Map each GTX texture entry to ``True``/``False`` for dialog status."""
    _path, gtx_textures = inspect_gtx(bmd_path, gtx_path)
    result = {}
    for position, item in enumerate(items):
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            name, index = item[0], int(item[1])
        else:
            name, index = item, position
        result[name] = bool(gtx_textures is not None
                            and 0 <= index < len(gtx_textures))
    return result


def _build_bti_import_rows(bti_rows):
    rows = []
    for index, entry in enumerate(bti_rows):
        info, shown, availability = entry[:3]
        details = entry[3] if len(entry) > 3 else {}
        statuses = entry[4] if len(entry) > 4 else {}
        rows.append({
            "kind": "file",
            "file_index": index,
            "name": os.path.basename(info.get("path", "")),
        })
        if not shown:
            rows.append({
                "kind": "info",
                "file_index": index,
                "name": "No external textures",
                "status_icon": "INFO",
            })
            continue
        for name in shown:
            available = availability.get(name) is not None
            state = statuses.get(name)
            if state is None:
                state = "ok" if available else "missing_bti"
            detail = details.get(name) if available else None
            resolution = ""
            fmt = ""
            if detail is not None:
                width, height, fmt_name = detail
                resolution = f"{width}x{height}"
                fmt = fmt_name or ""
            if state == "ok" and available:
                status_text = "OK"
                status_icon = "CHECKMARK"
            elif state == "missing_gtx":
                status_text = "Missing GTX"
                status_icon = "ERROR"
            else:
                status_text = "Missing BTI"
                status_icon = "ERROR"
            rows.append({
                "kind": "bti",
                "file_index": index,
                "name": name,
                "resolution": resolution,
                "fmt": fmt,
                "status_text": status_text,
                "status_icon": status_icon,
            })
    return rows


def _build_gtx_import_rows(files, gtx_path):
    rows = []
    messages = []
    for index, info in enumerate(files):
        names = info.get("external_gtx") or ()
        items = info.get("gtx_items") or [
            [name, item_index] for item_index, name in enumerate(names)]
        if not items:
            continue
        rows.append({
            "kind": "file",
            "file_index": index,
            "name": os.path.basename(info.get("path", "")),
        })
        source_path, gtx_textures = inspect_gtx(info["path"], gtx_path)
        bmd_count = len(items)
        if gtx_textures is None:
            if source_path is None:
                messages.append(
                    f"GTX file not found (BMD textures: {bmd_count})")
            else:
                messages.append(
                    "GTX file is not a valid Gfx2 texture "
                    f"(BMD textures: {bmd_count})")
        used_indices = set()
        for name, texture_index in items:
            texture_index = int(texture_index)
            used_indices.add(texture_index)
            gtx_tex = None
            if (gtx_textures is not None
                    and 0 <= texture_index < len(gtx_textures)):
                gtx_tex = gtx_textures[texture_index]
            rows.append({
                "kind": "gtx",
                "file_index": index,
                "name": f"[{texture_index}] {name}",
                "resolution": (f"{gtx_tex.width}x{gtx_tex.height}"
                               if gtx_tex is not None else ""),
                "fmt": (gtx_tex.format_name
                        if gtx_tex is not None else ""),
                "status_text": "OK" if gtx_tex is not None else "Missing GTX",
                "status_icon": ("CHECKMARK" if gtx_tex is not None
                                else "ERROR"),
            })
        if gtx_textures is not None:
            texture_count = info.get("texture_count")
            if texture_count is None:
                texture_count = max(
                    (int(index) for _name, index in items),
                    default=-1) + 1
            for extra_index, gtx_tex in enumerate(gtx_textures):
                if (extra_index in used_indices
                        or extra_index < int(texture_count)):
                    continue
                rows.append({
                    "kind": "gtx",
                    "file_index": index,
                    "name": f"[{extra_index}] (not used by BMD)",
                    "resolution": f"{gtx_tex.width}x{gtx_tex.height}",
                    "fmt": gtx_tex.format_name,
                    "status_text": "Not used",
                    "status_icon": "ERROR",
                })
    return rows, messages


class IMPORT_OT_bmd(Operator, ImportHelper):
    """Import a BMD/BDL model or a KCL collision"""
    bl_idname = "import_scene.bmd"
    bl_label = "Import BMD/BDL/KCL"
    bl_options = {"UNDO"}

    filename_ext = ".bmd"
    filter_glob: StringProperty(default="*.bmd;*.bdl;*.kcl", options={"HIDDEN"})
    files: CollectionProperty(type=OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})

    convert_units: BoolProperty(
        name="Convert Units", default=True,
        description="Convert J3D model units to Blender units (scale 0.01).")
    import_meshes: BoolProperty(
        name="Import Meshes", default=True,
        description="Import the armature and mesh objects")
    import_shaders: BoolProperty(
        name="Import Shaders", default=True,
        description="Import MAT3/MAT4 TEV shaders")
    bone_axis: EnumProperty(name="Bone Orientation", items=bc.BONE_AXIS_ITEMS, default="X")
    import_textures: BoolProperty(name="Import Textures", default=True)
    import_shape_keys: BoolProperty(
        name="Import Shape Keys", default=True,
        description="Import compatible BLS shape keys found next to the model")
    import_animations: BoolProperty(
        name="Import Animations", default=True,
        description="Import BCK, BLK, BTP, BPK, BRK and BTK animations found "
                    "next to the model (BLK needs successfully imported BLS "
                    "shape keys)")

    def invoke(self, context, event):
        self.convert_units = bc.saved_convert_units(context)
        return ImportHelper.invoke(self, context, event)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "convert_units")
        header, body = layout.panel("bmd_import_options",
                                    default_closed=False)
        header.label(text="BMD Options")
        if body is None:
            return
        body.use_property_split = True
        bone_row = body.row()
        bone_row.enabled = self.import_meshes
        bone_row.prop(self, "bone_axis")
        body.prop(self, "import_meshes")
        body.prop(self, "import_shaders")
        body.prop(self, "import_textures")
        mesh_options = body.column()
        mesh_options.enabled = self.import_meshes
        mesh_options.prop(self, "import_shape_keys")
        mesh_options.prop(self, "import_animations")

    def execute(self, context):
        from .j3d import model as j3d
        from .j3d.common import J3DError
        global _PENDING_BMD_IMPORT

        scale = 0.01 if self.convert_units else 1.0
        paths = []
        if self.files:
            paths = [os.path.join(self.directory, f.name) for f in self.files]
        if not paths:
            paths = [self.filepath]

        kcl_paths = [p for p in paths
                     if os.path.splitext(str(p))[1].casefold() == ".kcl"]
        bmd_paths = [p for p in paths
                     if os.path.splitext(str(p))[1].casefold() != ".kcl"]
        if kcl_paths:
            from . import kcl_import
            last_kcl = None
            failed = False
            for kcl_path in kcl_paths:
                imported = kcl_import.import_kcl_file(
                    context, kcl_path, scale, self.convert_units,
                    report=self.report)
                if imported is kcl_import.KCL_IMPORT_STARTED:
                    return {"FINISHED"}
                if imported is None:
                    failed = True
                else:
                    last_kcl = imported
            if not bmd_paths:
                if last_kcl is not None:
                    bc.remember_convert_units(
                        context, self.convert_units, last_kcl)
                return ({"CANCELLED"} if failed and last_kcl is None
                        else {"FINISHED"})
        paths = bmd_paths

        if self.import_textures:
            missing = []
            suggested = None
            suggested_gtx = None
            suggested_gmx = None
            needs_gtx = False
            has_gtx_extra = False
            gmx_problem = False
            files = []
            for p in paths:
                try:
                    with open(p, "rb") as handle:
                        raw = handle.read()
                    textures = j3d.parse_textures(raw, load_data=False)
                    _unpacked, chunks = j3d._file_chunks(raw)
                    names, folder = check_bti_external_textures(textures, p)
                    gtx_names, gtx_suggested = check_gtx_external_textures(
                        textures, p)
                    gtx_extra = gtx_extra_texture_count(textures, p)
                except (OSError, J3DError) as exc:
                    self.report({"ERROR"}, f"{os.path.basename(p)}: {exc}")
                    return {"CANCELLED"}
                gmx_status = gmx_geometry_status(p)
                gmx_source = gmx_status["path"]
                gmx_ok = gmx_status["status"] == GMX_STATUS_MATCHES

                # Pending files retain every external texture and, for TPHD
                # models, index all of them in the GTX list.  The dialog keeps
                # the GTX rows stable while resolving BTI entries.
                external_names = list(dict.fromkeys(
                    t.name for t in textures if t.external))
                gtx_needed = any(
                    t.external and getattr(t, "external_gtx", False)
                    for t in textures)
                is_tphd = bool(
                    gtx_needed
                    or "MAT4" in chunks
                    or gtx_import.find_gtx_file(p) is not None
                    or gmx_source is not None)
                if is_tphd and not gmx_ok:
                    gmx_problem = True
                gtx_items = [
                    [t.name, index] for index, t in enumerate(textures)
                    if t.external
                ] if gtx_needed else []
                gtx_external_names = list(dict.fromkeys(
                    item[0] for item in gtx_items))
                if gtx_items:
                    needs_gtx = True
                if gtx_extra:
                    has_gtx_extra = True
                if gmx_source is not None and suggested_gmx is None:
                    suggested_gmx = str(gmx_source)
                files.append({
                    "path": p,
                    "texture_count": len(textures),
                    "external": external_names,
                    "external_all": external_names,
                    "bti_required": list(dict.fromkeys(
                        t.name for t in textures
                        if t.external and not getattr(t, "external_gtx", False))),
                    "gtx_needed": gtx_needed,
                    "tphd": is_tphd,
                    "gmx": gmx_source is not None,
                    "gmx_path": str(gmx_source) if gmx_source is not None else "",
                    "gmx_ok": gmx_ok,
                    "gmx_status": gmx_status["status"],
                    "gmx_message": gmx_status["message"],
                    "external_gtx": gtx_external_names,
                    "gtx_items": gtx_items,
                    "missing": names,
                    "missing_gtx": gtx_names,
                })
                for name in list(names) + list(gtx_names):
                    if name not in missing:
                        missing.append(name)
                if suggested is None and folder is not None:
                    suggested = folder
                if gtx_items and suggested_gtx is None and gtx_suggested is not None:
                    suggested_gtx = gtx_suggested

            if (missing or has_gtx_extra or gmx_problem) and not bpy.app.background:
                _PENDING_BMD_IMPORT = {
                    "paths": paths,
                    "scale": scale,
                    "bone_axis": self.bone_axis,
                    "import_textures": self.import_textures,
                    "import_meshes": self.import_meshes,
                    "import_shaders": self.import_shaders,
                    "import_shape_keys": self.import_shape_keys,
                    "import_animations": self.import_animations,
                    "convert_units": self.convert_units,
                    "files": files,
                    "missing": missing,
                    "suggested": suggested,
                    "suggested_gtx": suggested_gtx,
                    "suggested_gmx": suggested_gmx,
                    "needs_gtx": needs_gtx,
                    "gmx_missing": gmx_problem,
                    "gmx_problem": gmx_problem,
                    "tphd": any(info.get("tphd") for info in files),
                }
                try:
                    bpy.ops.import_scene.bmd_texc("INVOKE_DEFAULT")
                except RuntimeError as exc:
                    # The dialog could not be shown; keep going with placeholders.
                    consumed = _PENDING_BMD_IMPORT is None
                    _PENDING_BMD_IMPORT = None
                    if consumed:
                        return {"FINISHED"}
                    self.report({"WARNING"},
                                "Import Settings could not be shown; missing external "
                                f"textures will use placeholders: {exc}")
                else:
                    return {"FINISHED"}

        last_arm = None
        for p in paths:
            try:
                arm = bmd_import.import_bmd(
                    context, p, scale, self.bone_axis,
                    self.import_textures, report=self.report,
                    import_meshes=self.import_meshes,
                    import_shaders=self.import_shaders)
            except J3DError as exc:
                self.report({"ERROR"}, f"{os.path.basename(p)}: {exc}")
                return {"CANCELLED"}

            last_arm = arm

            bls_imported = None
            if self.import_meshes and self.import_shape_keys:
                from . import bls_import
                bls_imported = bls_import.import_shape_keys_for_bmd(
                    context, arm, p, scale, report=self.report)

            if self.import_meshes and self.import_animations:
                from . import anim_import_ui
                try:
                    count = anim_import_ui.import_animations_for_bmd(
                        context, arm, p, scale, report=self.report,
                        bls_ok=bool(bls_imported))
                except Exception as exc:
                    self.report({"WARNING"},
                                f"{os.path.basename(p)}: animation import "
                                f"failed: {exc}")
                else:
                    if count:
                        self.report(
                            {"INFO"},
                            f"{os.path.basename(p)}: imported {count} "
                            "animation file(s)")

        _select_imported_model(context, last_arm)
        bc.remember_convert_units(context, self.convert_units, last_arm)
        return {"FINISHED"}


class BMDImportFileState(PropertyGroup):
    expanded: BoolProperty(default=True)


class IMPORT_OT_bmd_texc(Operator):
    bl_idname = "import_scene.bmd_texc"
    bl_label = "Import Settings"
    bl_description = ("Choose the folder that contains the external .bti/.gtx "
                      "textures")
    bl_options = {"UNDO", "INTERNAL"}

    texc_dir: StringProperty(
        name="BTI Path", subtype="DIR_PATH", default="",
        description="Path to external .bti textures (STG_00/stg_00/texc)")
    texc_gtx_path: StringProperty(
        name="BTI.GTX Path", subtype="DIR_PATH", default="",
        description="Path to external TPHD .bti.gtx textures (STG_00/tex/../texc)")
    gmx_path: StringProperty(
        name="GMX Path", subtype="FILE_PATH", default="",
        description="Path to a TPHD .gmx geometry file (inside geo folder)")
    gtx_path: StringProperty(
        name="GTX Path", subtype="FILE_PATH", default="",
        description="Path to an TPHD .gtx texture file (inside tex folder)")
    file_states: CollectionProperty(type=BMDImportFileState, options={"HIDDEN"})
    bti_tree_rows: CollectionProperty(type=BMDImportTreeRow,
                                      options={"HIDDEN"})
    gtx_tree_rows: CollectionProperty(type=BMDImportTreeRow,
                                      options={"HIDDEN"})
    active_bti_row: IntProperty(default=0, min=0)
    active_gtx_row: IntProperty(default=0, min=0)

    @classmethod
    def poll(cls, context):
        return bool(_PENDING_BMD_IMPORT)

    def invoke(self, context, _event):
        pending = _PENDING_BMD_IMPORT
        files = []
        if pending:
            files = pending.get("files") or [
                {"path": path} for path in pending.get("paths", ())]
        suggested_texc = (str(pending["suggested"])
                           if pending and pending.get("suggested") else "")
        # GTX files are per-BMD.  Pre-fill the field for a single file; in a
        # batch leave it empty so each model resolves its own sidecar unless
        # the user explicitly chooses an override.
        suggested_gmx = (
            str(pending["suggested_gmx"])
            if pending and pending.get("suggested_gmx") and len(files) == 1
            else "")
        suggested_gtx = (
            str(pending["suggested_gtx"])
            if pending and pending.get("suggested_gtx") and len(files) == 1
            else "")
        suggested_texc_gtx = (
            _suggest_texc_gtx_path(pending, suggested_texc)
            if _pending_is_tphd(pending, files) else "")
        self.texc_dir = suggested_texc
        self.texc_gtx_path = suggested_texc_gtx
        self.gmx_path = suggested_gmx
        self.gtx_path = suggested_gtx
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.texc_gtx_auto = False
            settings.texc_dir = suggested_texc
            settings.texc_gtx_path = ""
            settings.gmx_path = suggested_gmx
            settings.gtx_path = suggested_gtx
            _set_auto_texc_gtx_path(settings, suggested_texc_gtx)
        if pending is not None:
            pending["dialog_paths"] = True
        self.file_states.clear()
        for _info in files:
            self.file_states.add()
        return context.window_manager.invoke_props_dialog(
            self, width=560, confirm_text="Import")

    def draw(self, context):
        layout = self.layout
        pending = _PENDING_BMD_IMPORT

        if not pending:
            layout.label(text="No pending BMD import", icon="ERROR")
            return

        files = pending.get("files")
        if not files:
            # Compatibility with a pending import created before the tree was added.
            files = [{
                "path": path,
                "external": list(pending.get("missing", ())),
                "external_gtx": [],
                "gtx_items": [],
                "missing": list(pending.get("missing", ())),
                "missing_gtx": [],
            } for path in pending.get("paths", ())]
        # Keep the source lists stable: typing BTI Path or GTX Path changes
        # availability statuses, never the set of entries in either section.
        files = [dict(info) for info in files]

        settings = _bmd_import_settings(context) if context is not None else None
        path_source = settings if settings is not None else self
        texc_dir = str(getattr(path_source, "texc_dir", "") or "").strip()
        texc_gtx_path = str(
            getattr(path_source, "texc_gtx_path", "") or "").strip()
        gmx_path = str(getattr(path_source, "gmx_path", "") or "").strip()
        gtx_path = str(getattr(path_source, "gtx_path", "") or "").strip()
        is_tphd = _pending_is_tphd(pending, files)
        if not is_tphd:
            texc_gtx_path = ""
            gmx_path = ""

        # Resolve which BTI rows are relevant right now: only entries that
        # explicitly require BTI (imageOffset == 0).  Stripped TPHD entries
        # are supplied by the .bmd.gtx sidecar even if matching .bti stubs
        # exist in a stage texc folder, so they belong only to the GTX list.
        bti_rows = []
        for info in files:
            full_external = list(info.get("external_all")
                                 or info.get("external") or ())
            entries = _bti_texture_entries(
                info["path"], full_external, texc_dir or None,
                texc_gtx_path or None)
            availability = {
                name: (entry[0] if entry is not None
                       and entry[2] == "ok" else None)
                for name, entry in entries.items()
            }
            details = {
                name: (inspect_bti(entry[1]) if entry is not None
                       and entry[2] == "ok" else None)
                for name, entry in entries.items()
            }
            statuses = {
                name: (entry[2] if entry is not None else "missing_bti")
                for name, entry in entries.items()
            }
            if "bti_required" in info:
                required = set(info.get("bti_required") or ())
            else:
                required = (set(info.get("external") or ())
                            - set(info.get("external_gtx") or ()))
            shown = [name for name in full_external if name in required]
            bti_rows.append((info, shown, availability, details, statuses))

        has_bti = any(shown for _info, shown, *_rest in bti_rows)
        has_gtx = any(info.get("gtx_needed", bool(info.get("external_gtx")))
                      or info.get("missing_gtx")
                      for info in files)
        row_key = (
            id(pending),
            tuple(info.get("path", "") for info in files),
            tuple(tuple(info.get("external_all")
                        or info.get("external") or ()) for info in files),
            tuple(tuple(tuple(item) for item in (info.get("gtx_items") or ()))
                  for info in files),
            tuple(info.get("texture_count") for info in files),
            texc_dir,
            texc_gtx_path,
            gmx_path,
            gtx_path,
        )

        if is_tphd:
            section = layout.box()
            section.label(text="GMX Geometry", icon="MESH_ICOSPHERE")
            section.label(text="External geometry from .gmx file:")
            statuses = gmx_geometry_statuses(files, gmx_path or None)
            if len(statuses) == 1:
                _info, status = statuses[0]
                section.label(text=status["message"], icon=status["icon"])
            else:
                for info, status in statuses:
                    section.label(
                        text=f"{os.path.basename(info.get('path', ''))}: "
                             f"{status['message']}",
                        icon=status["icon"])
            field = section.column()
            field.use_property_split = True
            row = field.row(align=True)
            row.prop(path_source, "gmx_path")
            if hasattr(row, "operator"):
                row.operator("import_scene.bmd_select_gmx", text="",
                             icon="FILEBROWSER")

        if has_gtx:
            section = layout.box()
            section.label(text="GTX Textures", icon="PACKAGE")
            section.label(text="This BMD file requires textures from external .gtx file:")
            gtx_model_rows, gtx_messages = _build_gtx_import_rows(
                files, gtx_path or None)
            if gtx_model_rows:
                _draw_import_tree(
                    section, self,
                    "BMD_UL_import_gtx_tree", "gtx_tree_rows", "active_gtx_row",
                    gtx_model_rows, getattr(self, "file_states", ()),
                    row_key + ("gtx",),
                )
            for message in gtx_messages:
                section.label(text=message, icon="INFO")
            section.separator()
            field = section.column()
            field.use_property_split = True
            row = field.row(align=True)
            row.prop(path_source, "gtx_path")
            if hasattr(row, "operator"):
                row.operator("import_scene.bmd_select_gtx", text="",
                             icon="FILEBROWSER")

        if has_bti:
            section = layout.box()
            section.label(text="External Textures", icon="TEXTURE")
            section.label(text="This BMD file requires external textures:")
            bti_model_rows = _build_bti_import_rows(bti_rows)
            _draw_import_tree(
                section, self,
                "BMD_UL_import_bti_tree", "bti_tree_rows", "active_bti_row",
                bti_model_rows, getattr(self, "file_states", ()),
                row_key + ("bti",),
            )
            section.separator()
            field = section.column()
            field.use_property_split = True
            row = field.row(align=True)
            row.prop(path_source, "texc_dir")
            if hasattr(row, "operator"):
                row.operator("import_scene.bmd_select_texc", text="",
                             icon="FILEBROWSER")
            if is_tphd:
                row = field.row(align=True)
                row.prop(path_source, "texc_gtx_path")
                if hasattr(row, "operator"):
                    row.operator("import_scene.bmd_select_texc_gtx", text="",
                                 icon="FILEBROWSER")

    def execute(self, context):
        global _PENDING_BMD_IMPORT
        from .j3d.common import J3DError

        pending = _PENDING_BMD_IMPORT
        if not pending:
            self.report({"ERROR"}, "No pending BMD import")
            return {"CANCELLED"}

        settings = _bmd_import_settings(context)
        is_tphd = _pending_is_tphd(pending, pending.get("files"))
        if pending.get("dialog_paths") and settings is not None:
            texc_value = str(settings.texc_dir or "")
            texc_gtx_value = str(settings.texc_gtx_path or "")
            gmx_value = str(settings.gmx_path or "")
            gtx_value = str(settings.gtx_path or "")
        else:
            texc_value = str(getattr(self, "texc_dir", "") or "")
            texc_gtx_value = str(getattr(self, "texc_gtx_path", "") or "")
            gmx_value = str(getattr(self, "gmx_path", "") or "")
            gtx_value = str(getattr(self, "gtx_path", "") or "")
        if settings is not None:
            settings.texc_gtx_auto = False
            settings.texc_dir = ""
            settings.texc_gtx_path = ""
            settings.gmx_path = ""
            settings.gtx_path = ""

        texc_dir = texc_value.strip() or None
        if texc_dir and not os.path.isdir(texc_dir):
            self.report({"WARNING"},
                        f"texc folder not found: {texc_dir}; missing textures will use "
                        "placeholders")

        texc_gtx_dir = texc_gtx_value.strip() or None
        if not is_tphd:
            texc_gtx_dir = None
        elif texc_gtx_dir and not os.path.isdir(texc_gtx_dir):
            self.report({"WARNING"},
                        f"texc GTX folder not found: {texc_gtx_dir}; missing "
                        ".bti.gtx sidecars will use placeholders")

        gmx_path = gmx_value.strip() or None
        if not is_tphd:
            gmx_path = None
        elif gmx_path and not os.path.isfile(gmx_path):
            self.report({"WARNING"},
                        f"GMX file not found: {gmx_path}; BMD geometry will be used")

        gtx_path = gtx_value.strip() or None
        if gtx_path and not os.path.isfile(gtx_path):
            self.report({"WARNING"},
                        f"GTX file not found: {gtx_path}; missing textures will use "
                        "placeholders")

        last_arm = None
        for path in pending["paths"]:
            try:
                arm = bmd_import.import_bmd(
                    context, path, pending["scale"], pending["bone_axis"],
                    pending["import_textures"], report=self.report,
                    texc_dir=texc_dir, gtx_path=gtx_path,
                    texc_gtx_path=texc_gtx_dir, gmx_path=gmx_path,
                    import_meshes=pending.get("import_meshes", True),
                    import_shaders=pending.get("import_shaders", True))
            except J3DError as exc:
                _PENDING_BMD_IMPORT = None
                self.report({"ERROR"}, f"{os.path.basename(path)}: {exc}")
                return {"CANCELLED"}

            last_arm = arm

            bls_imported = None
            if (pending.get("import_meshes", True)
                    and pending.get("import_shape_keys", True)):
                from . import bls_import
                bls_imported = bls_import.import_shape_keys_for_bmd(
                    context, arm, path, pending["scale"],
                    report=self.report)

            if (pending.get("import_meshes", True)
                    and pending.get("import_animations", True)):
                from . import anim_import_ui
                try:
                    count = anim_import_ui.import_animations_for_bmd(
                        context, arm, path, pending["scale"],
                        report=self.report,
                        bls_ok=bool(bls_imported))
                except Exception as exc:
                    self.report({"WARNING"},
                                f"{os.path.basename(path)}: animation import "
                                f"failed: {exc}")
                else:
                    if count:
                        self.report(
                            {"INFO"},
                            f"{os.path.basename(path)}: imported {count} "
                            "animation file(s)")

        _PENDING_BMD_IMPORT = None
        _select_imported_model(context, last_arm)
        bc.remember_convert_units(
            context, pending.get("convert_units", True), last_arm)
        return {"FINISHED"}

    def cancel(self, context):
        global _PENDING_BMD_IMPORT
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.texc_gtx_auto = False
            settings.texc_dir = ""
            settings.texc_gtx_path = ""
            settings.gmx_path = ""
            settings.gtx_path = ""
        _PENDING_BMD_IMPORT = None


class IMPORT_OT_bmd_select_texc(Operator):
    bl_idname = "import_scene.bmd_select_texc"
    bl_label = "Select texc Folder"
    bl_description = "Choose the folder that contains the external .bti textures"
    bl_options = {"INTERNAL"}

    # Using ``filepath`` (instead of ``directory`` alone) keeps the file list
    # visible so the .bti files can be seen while choosing their folder.
    filepath: StringProperty(name="BTI Path", subtype="DIR_PATH")

    def invoke(self, context, _event):
        self.filepath = _browse_dir_start_directory(
            _browse_dialog_texc_dir(context))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.texc_dir = _selected_texc_directory(
                getattr(self, "filepath", ""))
        _tag_import_dialog_redraw(context)
        return {"FINISHED"}


class IMPORT_OT_bmd_select_texc_gtx(Operator):
    bl_idname = "import_scene.bmd_select_texc_gtx"
    bl_label = "Select texc GTX Folder"
    bl_description = ("Choose the folder containing the .bti.gtx sidecars for "
                      "TPHD .bti stubs")
    bl_options = {"INTERNAL"}

    filepath: StringProperty(name="BTI.GTX Path", subtype="DIR_PATH")

    def invoke(self, context, _event):
        self.filepath = _browse_dir_start_directory(
            _browse_dialog_texc_gtx_path(context))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.texc_gtx_path = _selected_texc_directory(
                getattr(self, "filepath", ""))
        _tag_import_dialog_redraw(context)
        return {"FINISHED"}


class IMPORT_OT_bmd_select_gmx(Operator):
    bl_idname = "import_scene.bmd_select_gmx"
    bl_label = "Select GMX File"
    bl_description = "Select the external TPHD .gmx geometry file"
    bl_options = {"INTERNAL"}

    filename_ext = ".gmx"
    filter_glob: StringProperty(default="*.gmx", options={"HIDDEN"})
    filepath: StringProperty(name="GMX Path", subtype="FILE_PATH")

    def invoke(self, context, _event):
        self.filepath = _browse_file_start_filepath(
            _browse_dialog_gmx_path(context))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.gmx_path = str(self.filepath or "")
        _tag_import_dialog_redraw(context)
        return {"FINISHED"}


class IMPORT_OT_bmd_select_gtx(Operator):
    bl_idname = "import_scene.bmd_select_gtx"
    bl_label = "Select GTX File"
    bl_description = "Select the external TPHD .gtx texture file"
    bl_options = {"INTERNAL"}

    filename_ext = ".gtx"
    filter_glob: StringProperty(default="*.gtx", options={"HIDDEN"})
    filepath: StringProperty(name="GTX Path", subtype="FILE_PATH")

    def invoke(self, context, _event):
        self.filepath = _browse_file_start_filepath(
            _browse_dialog_gtx_path(context))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _bmd_import_settings(context)
        if settings is not None:
            settings.gtx_path = str(self.filepath or "")
        _tag_import_dialog_redraw(context)
        return {"FINISHED"}


CLASSES = (
    BMDImportFileState,
    BMDImportTreeRow,
    BMDImportSettings,
    BMD_UL_import_bti_tree,
    BMD_UL_import_gtx_tree,
    IMPORT_OT_bmd_select_texc,
    IMPORT_OT_bmd_select_texc_gtx,
    IMPORT_OT_bmd_select_gmx,
    IMPORT_OT_bmd_select_gtx,
    IMPORT_OT_bmd,
    IMPORT_OT_bmd_texc,
)
