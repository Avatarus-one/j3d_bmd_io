"""Export dialog for J3D BMD models (BMD, GMX, GTX, shape-key BLS), KCL and PLC."""

from __future__ import annotations

import json
import os

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList

from . import blender_common as bc
from . import bmd_export, bmd_metadata, bls_export, kcl_export
from .j3d.common import J3DError


_KEY_SELECTION_PROP = "bmd_bls_export_keys"
_SYNCING = False
MAX_TREE_ROWS = 12
_VALIDATION_CACHE = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_settings(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    return getattr(scene, "bmd_model_export_settings", None)


def _tag_redraw(context=None):
    try:
        context = context or bpy.context
        for window in getattr(context.window_manager, "windows", ()):
            for area in window.screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _redraw_callback(self, context):
    _tag_redraw(context)


def _make_path_changed(field_name):
    def callback(self, context):
        if not _SYNCING:
            arm = bpy.data.objects.get(getattr(self, "name", ""))
            if arm is not None:
                try:
                    value = str(getattr(self, field_name, "") or "").strip()
                    if field_name == "archive_dir":
                        bc._set_bmd_model_path(arm, "archive_dir", value)
                    elif field_name == "folder":
                        bc._set_bmd_model_field(
                            arm, "folder",
                            value or bc.BMD_FOLDER_DEFAULT)
                    elif field_name in ("gmx_dir", "gtx_dir"):
                        bc._set_bmd_model_path(arm, field_name, value)
                    elif field_name == "bls_name":
                        mesh_obj = bpy.data.objects.get(
                            str(getattr(self, "mesh_name", "") or ""))
                        if mesh_obj is not None and mesh_obj.type == "MESH":
                            bc.set_bmd_bls_name(mesh_obj, value)
                    elif field_name in ("kcl_dir", "plc_dir"):
                        mesh_obj = bpy.data.objects.get(
                            str(getattr(self, "mesh_name", "")
                                or getattr(self, "name", "") or ""))
                        if mesh_obj is not None and mesh_obj.type == "MESH":
                            bc._store_kcl_model_path(
                                mesh_obj, field_name, value)
                except Exception:
                    pass
        _tag_redraw(context)
    return callback


_archive_dir_changed = _make_path_changed("archive_dir")
_folder_changed = _make_path_changed("folder")
_gmx_dir_changed = _make_path_changed("gmx_dir")
_gtx_dir_changed = _make_path_changed("gtx_dir")
_bls_name_changed = _make_path_changed("bls_name")
_kcl_dir_changed = _make_path_changed("kcl_dir")
_plc_dir_changed = _make_path_changed("plc_dir")


def _model_include_changed(self, context):
    global _SYNCING
    if _SYNCING:
        return
    value = bool(self.include)
    previous = _SYNCING
    _SYNCING = True
    try:
        self.bmd_include = value
        if self.is_kcl:
            self.kcl_include = value
            if self.has_plc:
                self.plc_include = value
        if self.is_wiiu:
            self.gmx_include = value
            self.gtx_include = value
        if self.has_bls:
            self.bls_include = value
        for key in self.keys:
            key.include = value
    finally:
        _SYNCING = previous
    _tag_redraw(context)


def _stored_key_selection(target):
    if target is None:
        return {}
    raw = target.get(_KEY_SELECTION_PROP)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(name): bool(value) for name, value in data.items()}


def _store_all_key_selections(settings):
    if settings is None:
        return
    for model in settings.models:
        if not model.has_bls:
            continue
        mesh_obj = bpy.data.objects.get(model.mesh_name)
        if mesh_obj is None or mesh_obj.type != "MESH":
            continue
        data = {item.name: bool(item.include) for item in model.keys}
        try:
            mesh_obj[_KEY_SELECTION_PROP] = json.dumps(
                data, separators=(",", ":"))
        except Exception:
            pass


def _key_include_changed(self, context):
    if _SYNCING:
        return
    _store_all_key_selections(_get_settings(context))
    _tag_redraw(context)


def _safe_stem(name):
    stem = str(name or "").strip() or "shape_keys"
    for char in '<>:"/\\|?*':
        stem = stem.replace(char, "_")
    return stem


def _normalized_bls_filename(text):
    text = str(text or "").strip()
    if not text:
        return "shape_keys.bls"
    stem = text[:-4] if text.lower().endswith(".bls") else text
    return f"{_safe_stem(stem)}.bls"


def _default_base_name(target):
    if target is None or target.data is None:
        return ""
    shape_keys = target.data.shape_keys
    if shape_keys is not None and len(shape_keys.key_blocks):
        return shape_keys.key_blocks[0].name
    name = target.data.name or target.name
    return f"{name}__base"


def _bmd_armatures(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return []
    return sorted(
        (obj for obj in scene.objects
         if obj.type == "ARMATURE" and bc.is_bmd_object(obj)),
        key=lambda obj: obj.name)


def _model_meshes(arm, context=None):
    if arm is None:
        return []
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    objects = scene.objects if scene is not None else bpy.data.objects
    meshes = [obj for obj in objects
              if obj.type == "MESH" and bc.is_bmd_object(obj)
              and bc.target_armature(obj) is arm]
    meshes.sort(key=lambda obj: obj.name)
    return meshes


def _kcl_meshes(context=None):
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return []
    return sorted(
        (obj for obj in scene.objects
         if obj.type == "MESH" and bc.is_kcl_object(obj)),
        key=lambda obj: obj.name)


def has_exportable_models(context=None):
    """True when the scene has at least one exportable BMD model or KCL mesh."""
    for arm in _bmd_armatures(context):
        if _model_meshes(arm, context):
            return True
    return bool(_kcl_meshes(context))


def _mesh_has_imported_plc(mesh_obj):
    """Whether this KCL mesh was imported with an accompanying PLC file."""
    if mesh_obj is None:
        return False
    try:
        return "kcl_plc_codes" in mesh_obj
    except Exception:
        return False


def _kcl_mesh_object(model):
    name = str(getattr(model, "mesh_name", "") or
               getattr(model, "name", "") or "")
    return bpy.data.objects.get(name) if name else None


def _kcl_stem_for_model(model, mesh_obj=None):
    if mesh_obj is None:
        mesh_obj = _kcl_mesh_object(model)
    raw = mesh_obj.name if mesh_obj is not None else str(model.name or "")
    return bc.strip_blender_suffix(raw)


def _kcl_filename_for_model(model, mesh_obj=None):
    return _kcl_stem_for_model(model, mesh_obj) + ".kcl"


def _plc_filename_for_model(model, mesh_obj=None):
    return _kcl_stem_for_model(model, mesh_obj) + ".plc"


def _shape_key_mesh(meshes):
    for mesh_obj in meshes:
        if mesh_obj.data is None:
            continue
        shape_keys = mesh_obj.data.shape_keys
        if shape_keys is not None and len(shape_keys.key_blocks) >= 2:
            return mesh_obj
    return None


def _model_bmd_filename(arm, meshes=None, context=None):
    if not meshes:
        meshes = _model_meshes(arm, context)
    raw = meshes[0].name if meshes else (arm.name if arm is not None else "model")
    stem = bc.strip_blender_suffix(raw)
    if stem.casefold().endswith(".bmd"):
        stem = stem[:-4]
    return f"{stem}.bmd"


def _bls_filename_for_model(model, mesh_obj=None):
    if mesh_obj is None:
        mesh_obj = bpy.data.objects.get(model.mesh_name)
    text = str(model.bls_name or "").strip()
    if not text:
        if mesh_obj is not None:
            text = mesh_obj.name
        else:
            text = model.name
    return _normalized_bls_filename(text)


def _abs_path(text):
    text = str(text or "").strip()
    if not text:
        return ""
    return os.path.abspath(os.path.expanduser(text))


def _browse_dir_start_directory(current, context=None):
    current = str(current or "").strip()
    expanded = os.path.expanduser(current) if current else ""
    if expanded:
        absolute = os.path.abspath(expanded)
        if os.path.isdir(absolute):
            return os.path.join(absolute, "")
    from . import bti_export
    folder = bti_export.export_path_fallback(context)
    if folder and os.path.isdir(folder):
        return os.path.join(os.path.abspath(folder), "")
    return expanded


def _selected_export_directory(selected):
    selected = str(selected or "").strip()
    if not selected:
        return ""
    expanded = os.path.expanduser(selected)
    absolute = os.path.abspath(expanded)
    if os.path.isdir(absolute):
        return expanded
    if os.path.isfile(absolute):
        return os.path.dirname(absolute)
    if (not selected.endswith(("/", "\\"))
            and os.path.splitext(os.path.basename(selected))[1]):
        return os.path.dirname(expanded)
    return expanded


def _default_base_name_for(model, mesh_obj):
    name = str(model.base_name or "").strip()
    return name or _default_base_name(mesh_obj)


def _validation_key(mesh_obj, key_names, base_name, convert_units, metadata_key):
    mesh = mesh_obj.data if mesh_obj is not None else None
    shape_keys = mesh.shape_keys if mesh is not None else None
    return (
        mesh_obj.as_pointer() if mesh_obj is not None else 0,
        mesh.as_pointer() if mesh is not None else 0,
        len(mesh.vertices) if mesh is not None else 0,
        len(shape_keys.key_blocks) if shape_keys is not None else 0,
        tuple(key_names),
        base_name,
        bool(convert_units),
        metadata_key,
    )


def _cached_validation(mesh_obj, key_names, base_name, convert_units=True,
                       metadata_key=None):
    key = _validation_key(mesh_obj, key_names, base_name, convert_units,
                          metadata_key)
    if key not in _VALIDATION_CACHE:
        if len(_VALIDATION_CACHE) >= 128:
            _VALIDATION_CACHE.clear()
        try:
            errors = bls_export.validate_export(
                mesh_obj, key_names, base_name, convert_units)
        except Exception as exc:
            errors = [f"Validation failed: {exc}"]
        _VALIDATION_CACHE[key] = tuple(errors)
    return _VALIDATION_CACHE[key]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class BMD_ExportKeyItem(PropertyGroup):
    name: StringProperty()
    include: BoolProperty(
        name="Export key",
        description="Include this shape key in the BLS file",
        default=True,
        update=_key_include_changed,
        options=set(),
    )


class BMD_ExportModelItem(PropertyGroup):
    name: StringProperty()
    mesh_name: StringProperty()
    bmd_filename: StringProperty()
    include: BoolProperty(
        name="Export model", default=True,
        update=_model_include_changed, options=set())
    expanded: BoolProperty(
        name="Expanded", default=True, update=_redraw_callback,
        options=set())
    is_kcl: BoolProperty(default=False, options=set())
    has_plc: BoolProperty(default=False, options=set())
    kcl_include: BoolProperty(
        name="Export KCL", default=True, update=_redraw_callback,
        options=set())
    plc_include: BoolProperty(
        name="Export PLC", default=False, update=_redraw_callback,
        options=set())
    bmd_include: BoolProperty(
        name="Export BMD", default=True, update=_redraw_callback,
        options=set())
    gmx_include: BoolProperty(
        name="Export GMX", default=True, update=_redraw_callback,
        options=set())
    gtx_include: BoolProperty(
        name="Export GTX", default=True, update=_redraw_callback,
        options=set())
    bls_include: BoolProperty(
        name="Export BLS", default=True, update=_redraw_callback,
        options=set())
    bls_expanded: BoolProperty(
        name="BLS Expanded", default=True, update=_redraw_callback,
        options=set())
    is_wiiu: BoolProperty(default=False, options=set())
    has_bls: BoolProperty(default=False, options=set())
    base_name: StringProperty(default="")
    base_include: BoolProperty(
        name="Base key", default=True, options=set())
    archive_dir: StringProperty(
        name="Archive Path", default="", update=_archive_dir_changed,
        options=set())
    folder: StringProperty(
        name="BMD Subfolder", default="", update=_folder_changed,
        options=set())
    gmx_dir: StringProperty(
        name="GMX Path", default="", update=_gmx_dir_changed,
        options=set())
    gtx_dir: StringProperty(
        name="GTX Path", default="", update=_gtx_dir_changed,
        options=set())
    bls_name: StringProperty(
        name="BLS Name", default="", update=_bls_name_changed,
        options=set())
    kcl_dir: StringProperty(
        name="KCL Path", default="", update=_kcl_dir_changed,
        options=set())
    plc_dir: StringProperty(
        name="PLC Path", default="", update=_plc_dir_changed,
        options=set())
    keys: CollectionProperty(type=BMD_ExportKeyItem)


class BMD_ExportTreeRow(PropertyGroup):
    kind: StringProperty()
    model_index: IntProperty(default=0)
    key_index: IntProperty(default=-1)


class BMD_ExportSettings(PropertyGroup):
    models: CollectionProperty(type=BMD_ExportModelItem)
    tree_rows: CollectionProperty(type=BMD_ExportTreeRow)
    active_tree_row: IntProperty(default=0, min=0)


def _rebuild_tree_rows(settings):
    settings.tree_rows.clear()
    for model_index, model in enumerate(settings.models):
        row = settings.tree_rows.add()
        row.kind = "model"
        row.model_index = model_index
        if model.is_kcl:
            row = settings.tree_rows.add()
            row.kind = "kcl"
            row.model_index = model_index
            if model.has_plc:
                row = settings.tree_rows.add()
                row.kind = "plc"
                row.model_index = model_index
            continue
        row = settings.tree_rows.add()
        row.kind = "bmd"
        row.model_index = model_index
        if model.is_wiiu:
            for kind in ("gmx", "gtx"):
                row = settings.tree_rows.add()
                row.kind = kind
                row.model_index = model_index
        if model.has_bls:
            row = settings.tree_rows.add()
            row.kind = "bls"
            row.model_index = model_index
            row = settings.tree_rows.add()
            row.kind = "base"
            row.model_index = model_index
            for key_index in range(len(model.keys)):
                row = settings.tree_rows.add()
                row.kind = "key"
                row.model_index = model_index
                row.key_index = key_index
    if settings.active_tree_row >= len(settings.tree_rows):
        settings.active_tree_row = max(0, len(settings.tree_rows) - 1)


def _populate_models(settings, context):
    global _SYNCING
    if settings is None:
        return
    _store_all_key_selections(settings)
    previous = _SYNCING
    _SYNCING = True
    try:
        settings.models.clear()
        settings.tree_rows.clear()
        for arm in _bmd_armatures(context):
            meshes = _model_meshes(arm, context)
            bls_mesh = _shape_key_mesh(meshes)
            model = settings.models.add()
            model.name = arm.name
            target_mesh = bls_mesh or (meshes[0] if meshes else None)
            model.mesh_name = target_mesh.name if target_mesh is not None else ""
            model.bmd_filename = _model_bmd_filename(arm, meshes, context)
            model.include = True
            model.expanded = True
            model.bmd_include = True
            model.gmx_include = True
            model.gtx_include = True
            model.bls_include = True
            model.bls_expanded = False
            model.is_wiiu = bc.bmd_profile_value(arm) == "WiiU"
            model.has_bls = bls_mesh is not None
            model.base_name = _default_base_name(bls_mesh) if bls_mesh is not None else ""
            model.base_include = True

            archive = bc.bmd_import_archive_dir(arm)
            folder = bc.bmd_folder_value(arm) or bc.BMD_FOLDER_DEFAULT
            bmd_dir = os.path.join(archive, folder) if archive else ""
            model.archive_dir = archive
            model.folder = folder
            model.gmx_dir = bc.bmd_import_gmx_dir(arm) or bmd_dir
            model.gtx_dir = bc.bmd_import_bmd_gtx_dir(arm) or bmd_dir
            if bls_mesh is not None:
                model.bls_name = (bc.bmd_bls_name_value(bls_mesh)
                                  or bls_mesh.name)
                stored = _stored_key_selection(bls_mesh)
                for block in bls_mesh.data.shape_keys.key_blocks[1:]:
                    item = model.keys.add()
                    item.name = block.name
                    item.include = stored.get(block.name, True)
            else:
                model.bls_name = ""
        for mesh_obj in _kcl_meshes(context):
            model = settings.models.add()
            model.name = mesh_obj.name
            model.mesh_name = mesh_obj.name
            model.is_kcl = True
            model.include = True
            model.expanded = True
            model.kcl_include = True
            model.has_plc = _mesh_has_imported_plc(mesh_obj)
            model.plc_include = bool(model.has_plc)
            model.kcl_dir = bc.kcl_dir_value(mesh_obj)
            model.plc_dir = (bc.plc_dir_value(mesh_obj)
                             if model.has_plc else "")
        _rebuild_tree_rows(settings)
        settings.active_tree_row = 0
    finally:
        _SYNCING = previous


def _visible_tree_rows(settings):
    count = 0
    for model in settings.models:
        count += 1
        if not model.expanded:
            continue
        if model.is_kcl:
            count += 1  # .kcl
            if model.has_plc:
                count += 1  # .plc
            continue
        count += 1  # model.bmd
        if model.is_wiiu:
            count += 2  # .bmd.gmx + .bmd.gtx
        if model.has_bls:
            count += 1  # bls file
            if model.bls_expanded:
                count += 1  # base key
                count += len(model.keys)
    return count


# ---------------------------------------------------------------------------
# Tree UI
# ---------------------------------------------------------------------------

def _indent(row, level):
    for _ in range(max(0, int(level))):
        row.label(text="", icon="BLANK1")


def _draw_path_browse(path_row, target, model_name):
    if not hasattr(path_row, "operator"):
        return
    try:
        op = path_row.operator(
            "export_scene.bmd_select_path", text="", icon="FILEBROWSER")
        if op is not None:
            if hasattr(op, "target"):
                op.target = target
            if hasattr(op, "model_name"):
                op.model_name = model_name
    except Exception:
        pass


class BMD_UL_export_tree(UIList):
    bl_idname = "BMD_UL_export_tree"

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        flags = []
        for row in rows:
            visible = True
            if row.kind != "model":
                if not (0 <= row.model_index < len(data.models)):
                    visible = False
                else:
                    model = data.models[row.model_index]
                    if not model.expanded:
                        visible = False
                    elif row.kind in ("base", "key") and not model.bls_expanded:
                        visible = False
            flags.append(self.bitflag_filter_item if visible else 0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        settings = data
        if not (0 <= item.model_index < len(settings.models)):
            return
        model = settings.models[item.model_index]
        if item.kind == "model":
            row = layout.row(align=True)
            split = row.split(factor=0.5, align=True)
            left = split.column(align=True)
            left_row = left.row(align=True)
            left_row.alignment = "LEFT"
            check = left_row.row(align=True)
            check.prop(model, "include", text="")
            left_row.prop(
                model, "expanded", text="",
                icon="TRIA_DOWN" if model.expanded else "TRIA_RIGHT",
                emboss=False)
            left_row.label(
                text=model.name,
                icon="MESH_DATA" if model.is_kcl else "OUTLINER_OB_ARMATURE")
            right = split.column(align=True)
            if model.is_kcl:
                return
            path_row = right.row(align=True)
            path_row.prop(model, "archive_dir", text="")
            _draw_path_browse(path_row, "archive_dir", model.name)
            return

        if item.kind in ("kcl", "plc"):
            row = layout.row(align=True)
            split = row.split(factor=0.5, align=True)
            left = split.column(align=True)
            left_row = left.row(align=True)
            left_row.alignment = "LEFT"
            _indent(left_row, 1)
            field_map = {"kcl": "kcl_include", "plc": "plc_include"}
            check = left_row.row(align=True)
            check.enabled = bool(model.include)
            check.prop(model, field_map[item.kind], text="")
            if item.kind == "kcl":
                left_row.label(text=_kcl_filename_for_model(model),
                               icon="CUBE")
            else:
                left_row.label(text=_plc_filename_for_model(model),
                               icon="LINENUMBERS_ON")
            right = split.column(align=True)
            path_row = right.row(align=True)
            field = "kcl_dir" if item.kind == "kcl" else "plc_dir"
            path_row.prop(model, field, text="")
            _draw_path_browse(path_row, field, model.name)
            return

        if item.kind in ("bmd", "gmx", "gtx", "bls"):
            row = layout.row(align=True)
            split = row.split(factor=0.5, align=True)
            left = split.column(align=True)
            left_row = left.row(align=True)
            left_row.alignment = "LEFT"
            _indent(left_row, 1)
            field_map = {"bmd": "bmd_include", "gmx": "gmx_include",
                         "gtx": "gtx_include", "bls": "bls_include"}
            check = left_row.row(align=True)
            check.enabled = bool(model.include)
            check.prop(model, field_map[item.kind], text="")
            if item.kind == "bls":
                left_row.prop(
                    model, "bls_expanded", text="",
                    icon="TRIA_DOWN" if model.bls_expanded else "TRIA_RIGHT",
                    emboss=False)
            if item.kind == "bmd":
                left_row.label(text=model.bmd_filename, icon="ARMATURE_DATA")
            elif item.kind == "gmx":
                left_row.label(text=model.bmd_filename + ".gmx",
                               icon="MESH_ICOSPHERE")
            elif item.kind == "gtx":
                left_row.label(text=model.bmd_filename + ".gtx",
                               icon="PACKAGE")
            else:
                left_row.label(text=_bls_filename_for_model(model),
                               icon="SHAPEKEY_DATA")

            right = split.column(align=True)
            path_row = right.row(align=True)
            path_map = {"bmd": "folder", "gmx": "gmx_dir",
                        "gtx": "gtx_dir", "bls": "bls_name"}
            field = path_map[item.kind]
            path_row.prop(model, field, text="")
            if item.kind in ("gmx", "gtx"):
                _draw_path_browse(path_row, field, model.name)
            return

        if item.kind == "base":
            row = layout.row(align=True)
            row.enabled = bool(model.include and model.bls_include)
            _indent(row, 2)
            check = row.row(align=True)
            check.enabled = False
            check.prop(model, "base_include", text="")
            row.label(text=model.base_name, icon="SHAPEKEY_DATA")
            return

        if item.kind == "key":
            if not (0 <= item.key_index < len(model.keys)):
                return
            key = model.keys[item.key_index]
            row = layout.row(align=True)
            row.enabled = bool(model.include and model.bls_include)
            _indent(row, 2)
            check = row.row(align=True)
            check.enabled = bool(model.include and model.bls_include)
            check.prop(key, "include", text="")
            row.label(text=key.name, icon="SHAPEKEY_DATA")


# ---------------------------------------------------------------------------
# Path browser
# ---------------------------------------------------------------------------

def _find_model_item(settings, name):
    if settings is None or not name:
        return None
    for model in settings.models:
        if model.name == name:
            return model
    return None


class BMD_OT_bmd_export_path_browse(Operator):
    bl_idname = "export_scene.bmd_select_path"
    bl_label = "Select Export Path"
    bl_description = "Choose an export folder"
    bl_options = {"INTERNAL"}

    filepath: StringProperty(name="Export Path", subtype="DIR_PATH")
    target: StringProperty(default="", options={"HIDDEN"})
    model_name: StringProperty(default="", options={"HIDDEN"})

    def invoke(self, context, _event):
        settings = _get_settings(context)
        model = _find_model_item(settings, self.model_name)
        current = ""
        if (model is not None
                and self.target in {"archive_dir", "gmx_dir", "gtx_dir",
                                    "kcl_dir", "plc_dir"}):
            current = str(getattr(model, self.target, "") or "")
        if not current and model is not None and model.is_kcl:
            mesh_obj = _kcl_mesh_object(model)
            if mesh_obj is not None:
                source = str(mesh_obj.get("kcl_source", "") or "")
                if source and os.path.isdir(os.path.dirname(source)):
                    current = os.path.dirname(source)
        self.filepath = _browse_dir_start_directory(current, context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _get_settings(context)
        model = _find_model_item(settings, self.model_name)
        if (model is not None
                and self.target in {"archive_dir", "gmx_dir", "gtx_dir",
                                    "kcl_dir", "plc_dir"}):
            setattr(model, self.target,
                    _selected_export_directory(self.filepath))
        _tag_redraw(context)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Validation / export
# ---------------------------------------------------------------------------

def _bls_validation_errors(settings, context):
    errors = []
    for model in settings.models:
        if not (model.include and model.has_bls and model.bls_include):
            continue
        mesh_obj = bpy.data.objects.get(model.mesh_name)
        if (mesh_obj is None or mesh_obj.type != "MESH"
                or not bc.is_bmd_object(mesh_obj)):
            errors.append(f"{model.name}: Incorrect target")
            continue
        _indices, normal_count, position_offset, status, message = (
            bmd_metadata.read_normal_metadata(mesh_obj))
        if status != bmd_metadata.OK:
            errors.append(f"{model.name}: {message}")
        names = [item.name for item in model.keys if item.include]
        base_name = _default_base_name_for(model, mesh_obj)
        metadata_key = (status, position_offset, normal_count)
        convert_units = bc.saved_convert_units(context, mesh_obj)
        for error in _cached_validation(
                mesh_obj, names, base_name, convert_units, metadata_key):
            errors.append(f"{model.name}: {error}")
    return errors


def _conflicting_bls_paths(settings, context):
    if settings is None:
        return []
    seen = set()
    conflicts = []
    for model in settings.models:
        if not (model.include and model.has_bls and model.bls_include):
            continue
        archive = _abs_path(model.archive_dir)
        if not archive:
            continue
        mesh_obj = bpy.data.objects.get(model.mesh_name)
        if (mesh_obj is None or mesh_obj.type != "MESH"
                or not bc.is_bmd_object(mesh_obj)):
            continue
        path = os.path.join(
            archive, "bls", _bls_filename_for_model(model, mesh_obj))
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            if path not in conflicts:
                conflicts.append(path)
        else:
            seen.add(key)
    return conflicts


def _model_paths(model):
    archive = _abs_path(model.archive_dir)
    folder = str(model.folder or "").strip() or bc.BMD_FOLDER_DEFAULT
    if os.path.isabs(os.path.expanduser(folder)):
        bmd_dir = _abs_path(folder)
    else:
        bmd_dir = (os.path.join(archive, folder) if archive else "")
    gmx_dir = _abs_path(model.gmx_dir) if str(model.gmx_dir or "").strip() else bmd_dir
    gtx_dir = _abs_path(model.gtx_dir) if str(model.gtx_dir or "").strip() else bmd_dir
    return archive, folder, bmd_dir, gmx_dir, gtx_dir


def _job_output_paths(model, arm, context):
    archive, folder, bmd_dir, gmx_dir, gtx_dir = _model_paths(model)
    bmd_filename = model.bmd_filename or _model_bmd_filename(arm, None, context)
    paths = {
        "bmd": os.path.join(bmd_dir, bmd_filename) if bmd_dir else "",
        "gmx": (os.path.join(gmx_dir, bmd_filename + ".gmx")
                if gmx_dir else ""),
        "gtx": (os.path.join(gtx_dir, bmd_filename + ".gtx")
                if gtx_dir else ""),
    }
    return archive, folder, bmd_dir, gmx_dir, gtx_dir, bmd_filename, paths


def _remember_model_paths(model, arm, archive, folder, gmx_dir=None,
                          gtx_dir=None):
    try:
        if archive:
            bc._set_bmd_model_path(arm, "archive_dir", archive)
            model.archive_dir = archive
        folder = str(folder or "").strip() or bc.BMD_FOLDER_DEFAULT
        bc._set_bmd_model_field(arm, "folder", folder)
        model.folder = folder
        if model.is_wiiu:
            if gmx_dir is not None and gmx_dir:
                bc._set_bmd_model_path(arm, "gmx_dir", gmx_dir)
                model.gmx_dir = gmx_dir
            if gtx_dir is not None and gtx_dir:
                bc._set_bmd_model_path(arm, "gtx_dir", gtx_dir)
                model.gtx_dir = gtx_dir
    except Exception:
        pass


def _remember_kcl_paths(model, mesh_obj, kcl_dir=None, plc_dir=None):
    global _SYNCING
    previous = _SYNCING
    _SYNCING = True
    try:
        if kcl_dir:
            bc._store_kcl_model_path(mesh_obj, "kcl_dir", kcl_dir)
            model.kcl_dir = kcl_dir
        if plc_dir:
            bc._store_kcl_model_path(mesh_obj, "plc_dir", plc_dir)
            model.plc_dir = plc_dir
    except Exception:
        pass
    finally:
        _SYNCING = previous


def _perform_export(settings, operator, context):
    if settings is None:
        operator.report({"ERROR"}, "Export settings are unavailable")
        return {"CANCELLED"}
    _store_all_key_selections(settings)
    errors = []
    jobs = []
    bls_jobs = []
    kcl_jobs = []
    seen_paths = set()

    for model in settings.models:
        if not model.include:
            continue
        if model.is_kcl:
            mesh_obj = _kcl_mesh_object(model)
            if (mesh_obj is None or mesh_obj.type != "MESH"
                    or not bc.is_kcl_object(mesh_obj)):
                errors.append(f"{model.name}: Incorrect target")
                continue
            need_kcl = bool(model.kcl_include)
            need_plc = bool(model.has_plc and model.plc_include)
            if not (need_kcl or need_plc):
                continue
            kcl_dir = _abs_path(model.kcl_dir)
            plc_dir = _abs_path(model.plc_dir) if need_plc else ""
            kcl_filename = _kcl_filename_for_model(model, mesh_obj)
            plc_filename = _plc_filename_for_model(model, mesh_obj)
            kcl_path = (os.path.join(kcl_dir, kcl_filename)
                        if kcl_dir else "")
            plc_path = (os.path.join(plc_dir, plc_filename)
                        if plc_dir else "")
            if need_kcl and not kcl_path:
                errors.append(f"{model.name}: Select a KCL path")
                continue
            if need_plc and not plc_path:
                errors.append(f"{model.name}: Select a PLC path")
                continue
            if need_kcl:
                key = os.path.normcase(os.path.abspath(kcl_path))
                if key in seen_paths:
                    errors.append(
                        f"{model.name}: duplicate output file {kcl_filename}")
                    need_kcl = False
                else:
                    seen_paths.add(key)
            if need_plc:
                key = os.path.normcase(os.path.abspath(plc_path))
                if key in seen_paths:
                    errors.append(
                        f"{model.name}: duplicate output file {plc_filename}")
                    need_plc = False
                else:
                    seen_paths.add(key)
            if not (need_kcl or need_plc):
                continue
            kcl_jobs.append({
                "model": model,
                "mesh": mesh_obj,
                "kcl": need_kcl,
                "plc": need_plc,
                "kcl_path": kcl_path,
                "plc_path": plc_path,
                "kcl_filename": kcl_filename,
                "plc_filename": plc_filename,
                "kcl_dir": kcl_dir,
                "plc_dir": plc_dir,
                "scale": (100.0 if bc.saved_convert_units(context, mesh_obj)
                          else 1.0),
            })
            continue
        arm = bpy.data.objects.get(model.name)
        if arm is None or arm.type != "ARMATURE" or not bc.is_bmd_object(arm):
            errors.append(f"{model.name}: Incorrect target")
            continue
        meshes = _model_meshes(arm, context)
        if not meshes:
            errors.append(f"{model.name}: No meshes to export")
            continue

        need_bmd = bool(model.bmd_include)
        need_gmx = bool(model.is_wiiu and model.gmx_include)
        need_gtx = bool(model.is_wiiu and model.gtx_include)
        need_bls = bool(model.has_bls and model.bls_include)
        if not (need_bmd or need_gmx or need_gtx or need_bls):
            continue

        archive, folder, bmd_dir, gmx_dir, gtx_dir, bmd_filename, paths = (
            _job_output_paths(model, arm, context))
        bmd_path = paths["bmd"]
        gmx_path = paths["gmx"]
        gtx_path = paths["gtx"]
        if need_bls and not archive:
            errors.append(f"{model.name}: Select an archive path")
            continue
        if ((need_bmd and not bmd_path)
                or (need_gmx and not gmx_path)
                or (need_gtx and not gtx_path)):
            errors.append(f"{model.name}: Select an archive path")
            continue
        if need_bmd:
            key = os.path.normcase(os.path.abspath(bmd_path))
            if key in seen_paths:
                errors.append(
                    f"{model.name}: duplicate output file {os.path.basename(bmd_path)}")
                need_bmd = False
            else:
                seen_paths.add(key)
        if need_gmx:
            if not gmx_path:
                errors.append(f"{model.name}: Select a GMX path")
                need_gmx = False
            else:
                key = os.path.normcase(os.path.abspath(gmx_path))
                if key in seen_paths:
                    errors.append(
                        f"{model.name}: duplicate output file {os.path.basename(gmx_path)}")
                    need_gmx = False
                else:
                    seen_paths.add(key)
        if need_gtx:
            if not gtx_path:
                errors.append(f"{model.name}: Select a GTX path")
                need_gtx = False
            else:
                key = os.path.normcase(os.path.abspath(gtx_path))
                if key in seen_paths:
                    errors.append(
                        f"{model.name}: duplicate output file {os.path.basename(gtx_path)}")
                    need_gtx = False
                else:
                    seen_paths.add(key)

        bls_job = None
        if need_bls:
            mesh_obj = bpy.data.objects.get(model.mesh_name)
            if (mesh_obj is None or mesh_obj.type != "MESH"
                    or not bc.is_bmd_object(mesh_obj)):
                errors.append(f"{model.name}: Incorrect target")
            else:
                _indices, normal_count, position_offset, status, message = (
                    bmd_metadata.read_normal_metadata(mesh_obj))
                if status != bmd_metadata.OK:
                    errors.append(f"{model.name}: {message}")
                names = [item.name for item in model.keys if item.include]
                base_name = _default_base_name_for(model, mesh_obj)
                convert_units = bc.saved_convert_units(context, mesh_obj)
                metadata_key = (status, position_offset, normal_count)
                val_errors = _cached_validation(
                    mesh_obj, names, base_name, convert_units, metadata_key)
                for error in val_errors:
                    errors.append(f"{model.name}: {error}")
                if not val_errors:
                    bls_filename = _bls_filename_for_model(model, mesh_obj)
                    bls_path = os.path.join(archive, "bls", bls_filename)
                    key = os.path.normcase(os.path.abspath(bls_path))
                    if key in seen_paths:
                        errors.append(
                            f"{model.name}: duplicate output file {bls_filename}")
                    else:
                        seen_paths.add(key)
                        bls_job = {
                            "model": model,
                            "mesh": mesh_obj,
                            "path": bls_path,
                            "names": names,
                            "base_name": base_name,
                            "convert_units": convert_units,
                            "filename": bls_filename,
                        }

        if need_bmd or need_gmx or need_gtx:
            jobs.append({
                "model": model,
                "arm": arm,
                "meshes": meshes,
                "bmd": need_bmd,
                "gmx": need_gmx,
                "gtx": need_gtx,
                "bmd_path": bmd_path,
                "bmd_dir": bmd_dir,
                "gmx_dir": gmx_dir,
                "gtx_dir": gtx_dir,
                "archive": archive,
                "folder": folder,
                "gmx_path": gmx_path,
                "gtx_path": gtx_path,
            })
        if bls_job is not None:
            bls_jobs.append(bls_job)

    if errors:
        for error in errors:
            operator.report({"ERROR"}, error)
        return {"CANCELLED"}
    if not jobs and not bls_jobs and not kcl_jobs:
        operator.report({"ERROR"}, "Select at least one file to export")
        return {"CANCELLED"}

    written = 0
    export_errors = []

    for job in jobs:
        model = job["model"]
        arm = job["arm"]
        meshes = job["meshes"]
        if job["bmd"]:
            try:
                parent = os.path.dirname(os.path.abspath(job["bmd_path"]))
                if parent:
                    os.makedirs(parent, exist_ok=True)
            except OSError as exc:
                export_errors.append(f"{model.name}: {exc}")
                continue
        owner = arm if arm is not None else (meshes[0] if meshes else None)
        scale = 100.0 if bc.saved_convert_units(context, owner) else 1.0
        formats = bc.ensure_vertex_formats(owner) if owner is not None else None
        if formats is not None:
            position_format = formats.position_format
            normal_format = formats.normal_format
            uv_format = formats.uv_format
            position_frac = formats.position_frac
            normal_frac = formats.normal_frac
            uv_frac = formats.uv_frac
        else:
            position_format = normal_format = uv_format = "AUTO"
            position_frac, normal_frac, uv_frac = 6, 14, 14
        view_layer = getattr(context, "view_layer", None)
        previous_active = None
        previous_selected = []
        succeeded = False
        if view_layer is not None:
            previous_active = view_layer.objects.active
            previous_selected = [obj for obj in view_layer.objects
                                 if obj.select_get()]
        try:
            if view_layer is not None:
                for obj in view_layer.objects:
                    obj.select_set(False)
                arm.select_set(True)
                for mesh_obj in meshes:
                    mesh_obj.select_set(True)
                view_layer.objects.active = arm
            bmd_export.export_bmd(
                context, job["bmd_path"], scale, True, False, True,
                operator.report, False, False,
                position_format, normal_format, uv_format,
                position_frac, normal_frac, uv_frac,
                write_bmd=job["bmd"], write_gtx=job["gtx"],
                write_gmx=job["gmx"],
                gtx_directory=job["gtx_dir"],
                gmx_directory=job["gmx_dir"])
            for kind in ("bmd", "gmx", "gtx"):
                path = job.get(f"{kind}_path", "")
                if job[kind] and path and os.path.isfile(path):
                    written += 1
            succeeded = True
        except (bmd_export.ExportError, J3DError, OSError) as exc:
            export_errors.append(f"{model.name}: {exc}")
        except Exception as exc:
            export_errors.append(f"{model.name}: {exc}")
        finally:
            if view_layer is not None:
                for obj in view_layer.objects:
                    try:
                        obj.select_set(obj in previous_selected)
                    except Exception:
                        pass
                view_layer.objects.active = previous_active

        if succeeded:
            _remember_model_paths(
                model, arm, job["archive"], job["folder"],
                job["gmx_dir"], job["gtx_dir"])

    for job in kcl_jobs:
        model = job["model"]
        mesh_obj = job["mesh"]
        try:
            kcl_attrs = None
            if job["kcl"]:
                kcl_attrs = kcl_export.export_kcl_for_objects(
                    context, [mesh_obj], job["kcl_path"],
                    scale=job["scale"], apply_modifiers=True,
                    report=operator.report)
                written += 1
                _remember_kcl_paths(
                    model, mesh_obj, kcl_dir=job["kcl_dir"])
            if job["plc"]:
                kcl_export.export_plc(
                    job["plc_path"], mesh_obj, attrs=kcl_attrs,
                    report=operator.report)
                written += 1
                _remember_kcl_paths(
                    model, mesh_obj, plc_dir=job["plc_dir"])
        except (kcl_export.KclExportError, J3DError, OSError) as exc:
            export_errors.append(f"{model.name}: {exc}")
        except Exception as exc:
            export_errors.append(f"{model.name}: {exc}")

    for job in bls_jobs:
        model = job["model"]
        mesh_obj = job["mesh"]
        try:
            bls_dir = os.path.dirname(os.path.abspath(job["path"]))
            if bls_dir:
                os.makedirs(bls_dir, exist_ok=True)
            old_filename = bc.bmd_bls_name_value(mesh_obj)
            bls_export.export_bls(
                mesh_obj, job["path"], job["names"],
                convert_units=job["convert_units"],
                base_name=job["base_name"])
            new_stem = bc.bmd_bls_stem(job["filename"])
            if new_stem != old_filename:
                bc.set_bmd_bls_name(mesh_obj, new_stem)
            model.bls_name = new_stem
            arm = bpy.data.objects.get(model.name)
            if arm is not None:
                archive, folder, _bmd_dir, gmx_dir, gtx_dir = _model_paths(model)
                _remember_model_paths(
                    model, arm, archive, folder, gmx_dir, gtx_dir)
            written += 1
        except Exception as exc:
            export_errors.append(f"{model.name}: {exc}")

    if export_errors:
        for error in export_errors:
            operator.report({"ERROR"}, f"Export failed: {error}")
        return {"CANCELLED"}
    if not written:
        operator.report({"ERROR"}, "Nothing was exported")
        return {"CANCELLED"}
    operator.report({"INFO"}, f"Exported {written} file(s)")
    return {"FINISHED"}


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

class EXPORT_OT_bmd(Operator):
    """Export BMD models, BLS Shape keys, WiiU GMX/GTX files and KCL/PLC collision."""

    bl_idname = "export_scene.bmd"
    bl_label = "Export Scene"
    bl_options = set()

    @classmethod
    def poll(cls, context):
        return has_exportable_models(context)

    def invoke(self, context, _event):
        settings = _get_settings(context)
        if settings is None:
            self.report({"ERROR"}, "Export settings are unavailable")
            return {"CANCELLED"}
        _populate_models(settings, context)
        return context.window_manager.invoke_props_dialog(
            self, width=640, confirm_text="Export")

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        settings = _get_settings(context)

        if settings is None:
            layout.label(text="Export settings are unavailable", icon="ERROR")
            return

        if not settings.models:
            layout.label(text="No BMD models or KCL meshes in the scene",
                         icon="INFO")
            return

        visible = _visible_tree_rows(settings)
        rows = min(max(4, visible), MAX_TREE_ROWS)
        layout.template_list(
            "BMD_UL_export_tree", "",
            settings, "tree_rows",
            settings, "active_tree_row",
            rows=rows,
            maxrows=MAX_TREE_ROWS,
        )

        if not any(model.include for model in settings.models):
            layout.label(text="Select at least one model to export",
                         icon="ERROR")
            return

        for error in _bls_validation_errors(settings, context):
            layout.label(text=error, icon="ERROR")

        conflicts = _conflicting_bls_paths(settings, context)
        if conflicts:
            names = ", ".join(os.path.basename(path)
                              for path in conflicts[:4])
            layout.label(text=f"Conflicting file names: {names}",
                         icon="ERROR")

    def execute(self, context):
        settings = _get_settings(context)
        if settings is None:
            self.report({"ERROR"}, "Export settings are unavailable")
            return {"CANCELLED"}
        if not settings.models:
            _populate_models(settings, context)
        return _perform_export(settings, self, context)


def register_properties():
    bpy.types.Scene.bmd_model_export_settings = PointerProperty(
        type=BMD_ExportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_model_export_settings"):
        del bpy.types.Scene.bmd_model_export_settings


CLASSES = (
    BMD_ExportKeyItem,
    BMD_ExportModelItem,
    BMD_ExportTreeRow,
    BMD_ExportSettings,
    BMD_UL_export_tree,
    BMD_OT_bmd_export_path_browse,
    EXPORT_OT_bmd,
)
