"""Settings dialog for exporting external J3D textures (``.bti``)."""

from __future__ import annotations

import os
import types
import uuid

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
from . import bti_export
from .j3d.common import J3DError


_BTI_STATUS = {
    "new": ("New", "EXPORT"),
    "update": ("Modified", "FILE_REFRESH"),
    "unchanged": ("Up to date", "FILE_TICK"),
    "conflict": ("Conflict", "ERROR"),
    "error": ("Error", "ERROR"),
    "no_folder": ("Select folder", "INFO"),
}

MAX_BTI_TREE_ROWS = 12
_EXPORT_PATH_FIELDS = ("directory", "gtx_directory")
_SYNCING_EXPORT_SETTINGS = False


def _profile_for_operator(operator, context):
    value = getattr(operator, "_export_profile", None)
    if value in ("GC", "WiiU"):
        return value
    try:
        return bti_export.export_profile_for_context(context)
    except Exception:
        return "GC"


def _state_get(collection, index):
    try:
        if 0 <= int(index) < len(collection):
            return collection[int(index)]
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _image_state_key(image):
    """Cheap export-relevant state of an image for plan cache invalidation."""
    name = str(getattr(image, "name", ""))
    try:
        props = image.bmd
        external = bool(props.external)
        fmt = str(props.format)
        gx2 = str(props.gx2_format)
        comp = str(props.gx2_comp_map)
        mips = int(props.mip_count)
    except Exception:
        # Plain test doubles without BMD settings keep the legacy key shape.
        return name
    try:
        size = tuple(int(v) for v in image.size)
    except Exception:
        size = ()
    return (name, external, fmt, gx2, comp, mips, size,
            bool(getattr(image, "is_dirty", False)))


def _tag_export_dialog_redraw(context=None):
    """Ask all Blender windows to repaint the export props dialog."""
    try:
        context = context if context is not None else bpy.context
        windows = getattr(getattr(context, "window_manager", None),
                          "windows", ())
        for window in windows:
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _export_path_changed(self, context):
    """Invalidate cached plans whenever a legacy path property changes."""
    try:
        self._plan_key = None
        self._plans = None
    except Exception:
        pass
    _tag_export_dialog_redraw(context)


def _export_settings_path_changed(self, context):
    if _SYNCING_EXPORT_SETTINGS:
        return
    _tag_export_dialog_redraw(context)


class BMDExportModelPath(PropertyGroup):
    """Per-model Export Textures path fields for the active dialog."""

    name: StringProperty(default="")
    directory: StringProperty(
        name=".bti Export Path", default="",
        update=_export_settings_path_changed)
    gtx_directory: StringProperty(
        name=".bti.gtx Export Path", default="",
        update=_export_settings_path_changed)


class BMDExportSettings(PropertyGroup):
    """Persistent Export Textures path fields used by the folder browser."""

    directory: StringProperty(
        default="", update=_export_settings_path_changed)
    gtx_directory: StringProperty(
        default="", update=_export_settings_path_changed)
    model_paths: CollectionProperty(type=BMDExportModelPath)
    session_token: StringProperty(default="", options={"HIDDEN"})


def _bti_export_settings(context=None):
    scene = getattr(context, "scene", None) if context is not None else None
    if scene is None:
        try:
            scene = bpy.context.scene
        except Exception:
            scene = None
    return (getattr(scene, "bmd_export_settings", None)
            if scene is not None else None)


def register_properties():
    bpy.types.Scene.bmd_export_settings = PointerProperty(
        type=BMDExportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_export_settings"):
        del bpy.types.Scene.bmd_export_settings


def _is_runtime_operator(operator):
    return callable(getattr(operator, "as_pointer", None)) and hasattr(
        operator, "bl_rna")


def _export_path_state(operator, context):
    """Path property owner for the active dialog (or the fake test object)."""
    if _is_runtime_operator(operator):
        settings = _bti_export_settings(context)
        token = str(getattr(operator, "session_token", "") or "")
        if (settings is not None and token
                and str(settings.session_token or "") == token):
            return settings
    return operator


def _sync_export_settings(settings, operator):
    global _SYNCING_EXPORT_SETTINGS
    _SYNCING_EXPORT_SETTINGS = True
    try:
        for field in _EXPORT_PATH_FIELDS:
            setattr(settings, field, str(getattr(operator, field, "") or ""))
    finally:
        _SYNCING_EXPORT_SETTINGS = False


def _path_text(path_source, field):
    return str(getattr(path_source, field, "") or "").strip()


def _groups_have_external_textures(groups):
    for group in groups or ():
        for image in group.get("images") or ():
            if bti_export._image_external(image):
                return True
    return False


def _group_key(group):
    arm = group.get("arm") if isinstance(group, dict) else None
    if arm is not None:
        return arm.name
    return str(group.get("label") or "") if isinstance(group, dict) else ""


def _group_profile(group):
    if isinstance(group, dict):
        profile = group.get("profile")
        if profile in ("GC", "WiiU"):
            return profile
        arm = group.get("arm")
        if arm is not None:
            try:
                return "WiiU" if bc.bmd_profile_value(arm) == "WiiU" else "GC"
            except Exception:
                pass
    return "GC"


def _model_export_fallback(arm):
    """Per-model fallback: last exported BMD folder, then bmd_source."""
    if arm is None:
        return ""
    try:
        last = str(bc.last_export_path(arm, "bmd") or "").strip()
    except Exception:
        last = ""
    if last:
        path = os.path.abspath(os.path.expanduser(last))
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if folder:
            return folder
    try:
        source = str(arm.get("bmd_source", "") or "").strip()
    except Exception:
        source = ""
    if source:
        folder = os.path.dirname(os.path.abspath(os.path.expanduser(source)))
        if folder:
            return folder
    return ""


def _default_bti_directory(group):
    arm = group.get("arm") if isinstance(group, dict) else None
    if arm is not None:
        folder = bc.bmd_import_bti_dir(arm)
        if folder:
            return folder
    for image in (group.get("images") or ()) if isinstance(group, dict) else ():
        path = image.get("bmd_bti_path")
        if path:
            return os.path.dirname(os.path.abspath(str(path)))
    for image in (group.get("images") or ()) if isinstance(group, dict) else ():
        path = image.get("bmd_external_path")
        if path and not str(path).casefold().endswith(".gtx"):
            return os.path.dirname(os.path.abspath(str(path)))
    return _model_export_fallback(arm)


def _default_bti_gtx_directory(group):
    arm = group.get("arm") if isinstance(group, dict) else None
    if arm is not None:
        folder = bc.bmd_import_gtx_dir(arm)
        if folder:
            return folder
    for image in (group.get("images") or ()) if isinstance(group, dict) else ():
        path = image.get("bmd_external_path")
        if path and str(path).casefold().endswith(".bti.gtx"):
            return os.path.dirname(os.path.abspath(str(path)))
    return _model_export_fallback(arm)


def _default_group_paths(group):
    profile = _group_profile(group)
    has_external = _groups_have_external_textures([group])
    bti = _default_bti_directory(group)
    bti_gtx = _default_bti_gtx_directory(group)
    if profile == "WiiU":
        return {
            "directory": bti if has_external else "",
            "gtx_directory": bti_gtx if has_external else "",
        }
    return {
        "directory": bti,
        "gtx_directory": "",
    }


def _path_entry_values(entry):
    return {
        "directory": str(getattr(entry, "directory", "") or "").strip(),
        "gtx_directory": str(getattr(entry, "gtx_directory", "") or "").strip(),
    }


def _runtime_export_settings(operator, context):
    if not _is_runtime_operator(operator):
        return None
    settings = _bti_export_settings(context)
    token = str(getattr(operator, "session_token", "") or "")
    if (settings is not None and token
            and str(settings.session_token or "") == token):
        return settings
    return None


def _model_path_store(operator, context, create=False):
    settings = _runtime_export_settings(operator, context)
    if settings is not None:
        return settings.model_paths
    store = getattr(operator, "model_paths", None)
    if store is None and create:
        store = []
        try:
            operator.model_paths = store
        except Exception:
            return None
    return store


def _find_model_path_entry(store, name):
    if store is None or not name:
        return None
    for entry in store:
        if str(getattr(entry, "name", "") or "") == name:
            return entry
    return None


def _add_model_path_entry(store, name, values):
    if store is None:
        return None
    if hasattr(store, "add"):
        entry = store.add()
        entry.name = name
        entry.directory = values.get("directory", "")
        entry.gtx_directory = values.get("gtx_directory", "")
        return entry
    entry = types.SimpleNamespace(
        name=name,
        directory=values.get("directory", ""),
        gtx_directory=values.get("gtx_directory", ""))
    store.append(entry)
    return entry


def _init_model_paths(operator, context, groups):
    store = _model_path_store(operator, context, create=True)
    if store is None:
        return
    try:
        store.clear()
    except Exception:
        try:
            del store[:]
        except Exception:
            pass
    for group in groups or ():
        _add_model_path_entry(store, _group_key(group),
                              _default_group_paths(group))


_MODEL_PATH_CACHE = {}


def _operator_cache_key(operator):
    try:
        pointer = getattr(operator, "as_pointer", None)
        if callable(pointer):
            return ("ptr", int(pointer()))
    except Exception:
        pass
    return ("id", id(operator))


def _cache_model_path_entries(operator, entries):
    _MODEL_PATH_CACHE[_operator_cache_key(operator)] = list(entries or ())


def _model_path_entries(operator, context, groups):
    store = _model_path_store(operator, context, create=True)
    entries = []
    for group in groups or ():
        name = _group_key(group)
        entry = _find_model_path_entry(store, name)
        if entry is None:
            entry = _add_model_path_entry(
                store, name, _default_group_paths(group))
        entries.append(entry)
    _cache_model_path_entries(operator, entries)
    return entries


def _entry_by_model_name(operator, context, model_name):
    """Find a path entry without relying on operator Python attributes.

    UIList.draw_item may receive a fresh wrapper for the operator struct that
    does not carry custom Python attributes such as ``_groups``; resolve the
    entry by model name from the scene settings or the operator-pointer cache.
    """
    if not model_name:
        return None
    store = _model_path_store(operator, context, create=False)
    entry = _find_model_path_entry(store, model_name)
    if entry is not None:
        return entry
    cached = _MODEL_PATH_CACHE.get(_operator_cache_key(operator))
    return _find_model_path_entry(cached, model_name)


def _browse_dir_start_directory(current, context=None, model_name=""):
    """Start folder for Export Textures path browsers."""
    current = str(current or "").strip()
    expanded = os.path.expanduser(current) if current else ""
    if expanded:
        absolute = os.path.abspath(expanded)
        if os.path.isdir(absolute):
            return os.path.join(absolute, "")
    folder = ""
    if model_name:
        try:
            arm = bpy.data.objects.get(model_name)
        except Exception:
            arm = None
        folder = _model_export_fallback(arm)
    if not folder:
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


def _draw_export_path(layout, path_source, field, text):
    row = layout.row(align=True)
    row.prop(path_source, field, text=text)
    if hasattr(row, "operator"):
        try:
            op = row.operator("export_scene.bti_select_dir", text="",
                              icon="FILEBROWSER")
            if op is not None and hasattr(op, "target"):
                op.target = field
        except Exception:
            pass


class BMD_OT_bti_select_dir(Operator):
    bl_idname = "export_scene.bti_select_dir"
    bl_label = "Select Export Folder"
    bl_description = "Choose an export folder"
    bl_options = {"INTERNAL"}

    filepath: StringProperty(name="Export Path", subtype="DIR_PATH")
    target: StringProperty(default="", options={"HIDDEN"})
    model_name: StringProperty(default="", options={"HIDDEN"})

    def invoke(self, context, _event):
        settings = _bti_export_settings(context)
        current = ""
        model_name = str(getattr(self, "model_name", "") or "")
        if settings is not None and self.target in _EXPORT_PATH_FIELDS:
            entry = (_find_model_path_entry(settings.model_paths, model_name)
                     if model_name else None)
            if entry is not None:
                current = str(getattr(entry, self.target, "") or "")
            elif not model_name:
                current = str(getattr(settings, self.target, "") or "")
        self.filepath = _browse_dir_start_directory(
            current, context, model_name)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _bti_export_settings(context)
        if settings is not None and self.target in _EXPORT_PATH_FIELDS:
            selected = _selected_export_directory(self.filepath)
            model_name = str(getattr(self, "model_name", "") or "")
            entry = (_find_model_path_entry(settings.model_paths, model_name)
                     if model_name else None)
            if entry is not None:
                setattr(entry, self.target, selected)
            elif not model_name:
                setattr(settings, self.target, selected)
        _tag_export_dialog_redraw(context)
        return {"FINISHED"}


class BMDExportGroupState(PropertyGroup):
    expanded: BoolProperty(default=True)
    selected: BoolProperty(default=True)
    bti_stubs_selected: BoolProperty(default=True)
    bti_stubs_expanded: BoolProperty(default=True)
    external_selected: BoolProperty(default=True)
    external_expanded: BoolProperty(default=True)


class BMDExportTextureState(PropertyGroup):
    selected: BoolProperty(default=True)
    stub_selected: BoolProperty(default=True)
    external_selected: BoolProperty(default=True)


class BMDExportTreeRow(PropertyGroup):
    kind: StringProperty()
    section: StringProperty()
    group_index: IntProperty()
    texture_index: IntProperty()
    label: StringProperty()
    enabled: BoolProperty(default=True)
    status_text: StringProperty()
    status_icon: StringProperty(default="INFO")
    model_name: StringProperty(default="")
    path_field: StringProperty(default="")


class BMD_UL_bti_tree(UIList):
    """Flattened texture export tree with scrolling."""

    bl_idname = "BMD_UL_bti_tree"

    @staticmethod
    def _group_state(data, index):
        return _state_get(getattr(data, "group_states", ()), index)

    @staticmethod
    def _section_expanded(state, section):
        if state is None:
            return True
        field = {
            "bti_stubs": "bti_stubs_expanded",
            "external": "external_expanded",
        }.get(section)
        if field is None:
            return True
        return bool(getattr(state, field, True))

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        flags = []
        for row in rows:
            if row.kind == "group":
                flags.append(self.bitflag_filter_item)
                continue
            state = self._group_state(data, row.group_index)
            if state is not None and not state.expanded:
                flags.append(0)
                continue
            if row.kind == "section":
                flags.append(self.bitflag_filter_item)
            elif row.kind == "texture":
                flags.append(self.bitflag_filter_item)
            elif row.kind in ("bti_stub", "bti_gtx"):
                if self._section_expanded(state, row.section):
                    flags.append(self.bitflag_filter_item)
                else:
                    flags.append(0)
            else:
                flags.append(self.bitflag_filter_item)
        return flags, []

    @staticmethod
    def _draw_status(row, item):
        status = row.row()
        status.alignment = "RIGHT"
        status.label(text=item.status_text, icon=item.status_icon or "INFO")

    @staticmethod
    def _indent(row, level):
        for _ in range(max(0, int(level))):
            row.label(text="", icon="BLANK1")

    @staticmethod
    def _group(data, index):
        groups = getattr(data, "_groups", None) or ()
        try:
            index = int(index)
        except (TypeError, ValueError):
            return None
        return groups[index] if 0 <= index < len(groups) else None

    @staticmethod
    def _path_entry(data, context, model_name):
        return _entry_by_model_name(data, context, model_name)

    @staticmethod
    def _draw_path_field(path_row, entry, field, model_name):
        if entry is not None:
            path_row.prop(entry, field, text="")
        if hasattr(path_row, "operator"):
            try:
                op = path_row.operator(
                    "export_scene.bti_select_dir", text="",
                    icon="FILEBROWSER")
                if op is not None:
                    if hasattr(op, "target"):
                        op.target = field
                    if hasattr(op, "model_name"):
                        op.model_name = model_name
            except Exception:
                pass

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        if item.kind == "group":
            state = self._group_state(data, item.group_index)
            path_field = getattr(item, "path_field", "")
            model_name = getattr(item, "model_name", "")
            if path_field:
                row = layout.row(align=True)
                split = row.split(factor=0.5, align=True)
                left = split.column(align=True)
                left_row = left.row(align=True)
                left_row.alignment = "LEFT"
                if state is not None:
                    check = left_row.row()
                    check.enabled = bool(item.enabled)
                    check.prop(state, "selected", text="")
                    left_row.prop(
                        state, "expanded", text="",
                        icon="TRIA_DOWN" if state.expanded else "TRIA_RIGHT",
                        emboss=False)
                left_row.label(text=item.label,
                               icon="OUTLINER_OB_ARMATURE")
                right = split.column(align=True)
                path_row = right.row(align=True)
                entry = self._path_entry(data, context, model_name)
                self._draw_path_field(
                    path_row, entry, path_field, model_name)
                return

            row = layout.row(align=True)
            row.alignment = "LEFT"
            if state is not None:
                check = row.row()
                check.enabled = bool(item.enabled)
                check.prop(state, "selected", text="")
                row.prop(
                    state, "expanded", text="",
                    icon="TRIA_DOWN" if state.expanded else "TRIA_RIGHT",
                    emboss=False)
            row.label(text=item.label, icon="OUTLINER_OB_ARMATURE")
            return

        state = self._group_state(data, item.group_index)
        if item.kind == "section":
            return self._draw_section(
                context, layout, data, state, item)

        group_selected = True if state is None else bool(state.selected)
        row = layout.row(align=True)
        if item.kind == "texture":
            tex_state = _state_get(getattr(data, "texture_states", ()),
                                   item.texture_index)
            active = bool(group_selected and item.enabled)
            row.active = active
            self._indent(row, 1)
            check = row.row()
            check.enabled = active
            if tex_state is not None:
                check.prop(tex_state, "selected", text="")
            row.label(text=item.label, icon="TEXTURE")
            self._draw_status(row, item)
            return
        if item.kind in ("bti_stub", "bti_gtx"):
            section = ("bti_stubs_selected" if item.kind == "bti_stub"
                       else "external_selected")
            section_expanded = self._section_expanded(
                state, "bti_stubs" if item.kind == "bti_stub" else "external")
            section_selected = (True if state is None
                                else bool(getattr(state, section, True)))
            active = bool(group_selected and section_selected
                          and item.enabled)
            row.active = active
            self._indent(row, 2)
            tex_state = _state_get(getattr(data, "texture_states", ()),
                                   item.texture_index)
            check = row.row()
            check.enabled = active
            if tex_state is not None:
                field = ("stub_selected" if item.kind == "bti_stub"
                         else "external_selected")
                check.prop(tex_state, field, text="")
            row.label(text=item.label)
            self._draw_status(row, item)
            return
        # Unknown/info row: no checkbox.
        row.active = bool(group_selected and item.enabled)
        self._indent(row, 2)
        row.label(text=item.label, icon=item.status_icon or "INFO")

    @classmethod
    def _draw_section(cls, context, layout, data, state, item):
        row = layout.row(align=True)
        split = row.split(factor=0.5, align=True)
        left = split.column(align=True)
        left_row = left.row(align=True)
        left_row.alignment = "LEFT"
        cls._indent(left_row, 1)
        fields = {
            "bti_stubs": ("bti_stubs_selected", "bti_stubs_expanded"),
            "external": ("external_selected", "external_expanded"),
        }.get(item.section)
        if state is not None and fields is not None:
            selected_field, expanded_field = fields
            expanded = bool(getattr(state, expanded_field, True))
            check = left_row.row()
            check.enabled = bool(item.enabled) and bool(state.selected)
            check.prop(state, selected_field, text="")
            left_row.prop(
                state, expanded_field, text=item.label,
                icon="TRIA_DOWN" if expanded else "TRIA_RIGHT",
                emboss=False)
        else:
            left_row.label(text=item.label, icon="TRIA_DOWN")

        right = split.column(align=True)
        path_row = right.row(align=True)
        path_field = getattr(item, "path_field", "")
        model_name = getattr(item, "model_name", "")
        field = path_field or {
            "bti_stubs": "directory",
            "external": "gtx_directory",
        }.get(item.section)
        if field:
            entry = cls._path_entry(data, context, model_name)
            cls._draw_path_field(path_row, entry, field, model_name)


def _group_plans_key(groups, entries):
    result = []
    for group, entry in zip(groups or (), entries or ()):
        values = _path_entry_values(entry) if entry is not None else {}
        result.append((
            _group_key(group),
            _group_profile(group),
            values.get("directory", ""),
            values.get("gtx_directory", ""),
            tuple(_image_state_key(image)
                  for image in group.get("images") or ()),
        ))
    return tuple(result)


def _build_group_plans(groups, entries):
    plans = []
    seen_targets_by_dir = {}
    seen_sources_by_dir = {}
    for group, entry in zip(groups or (), entries or ()):
        profile = _group_profile(group)
        values = (_path_entry_values(entry) if entry is not None
                  else {"directory": "", "gtx_directory": ""})
        directory = values["directory"]
        if profile == "WiiU":
            plan = bti_export.wiiu_groups_plan(
                [group], directory, values["gtx_directory"],
                with_payload=False)[0]
            plans.append(plan)
            continue
        directory_key = (os.path.normcase(os.path.abspath(directory))
                         if directory else "")
        seen_target = seen_targets_by_dir.setdefault(directory_key, {})
        seen_source = seen_sources_by_dir.setdefault(directory_key, {})
        plans.append(bti_export.bti_export_plan(
            group.get("images") or (), directory, with_payload=False,
            seen_target=seen_target, seen_source=seen_source,
            profile="GC", gtx_directory=None))
    return plans


class EXPORT_OT_bti(Operator):
    """Export textures as .bti/.gtx files."""

    bl_idname = "export_scene.bti"
    bl_label = "Export Textures"
    # Like the animation export: REGISTER would leave a redo popup with this
    # dialog's layout in the bottom-left corner after exporting.
    bl_options = set()

    # Kept for script/RNA compatibility; the dialog uses per-model fields.
    directory: StringProperty(
        name=".bti Export Path", subtype="DIR_PATH", default="",
        description="Folder for the .bti files (stubs for the WiiU profile)",
        update=_export_settings_path_changed)
    gtx_directory: StringProperty(
        name=".bti.gtx Export Path", subtype="DIR_PATH", default="",
        description="Folder for the external .bti.gtx sidecars (WiiU profile)",
        update=_export_settings_path_changed)
    session_token: StringProperty(default="", options={"HIDDEN"})
    group_states: CollectionProperty(type=BMDExportGroupState,
                                     options={"HIDDEN"})
    texture_states: CollectionProperty(type=BMDExportTextureState,
                                       options={"HIDDEN"})
    tree_rows: CollectionProperty(type=BMDExportTreeRow, options={"HIDDEN"})
    active_tree_row: IntProperty(default=0, min=0)

    @classmethod
    def poll(cls, context):
        return bti_export.has_exportable_textures()

    def invoke(self, context, _event):
        if not bti_export.has_exportable_textures():
            self.report({"ERROR"}, "No textures to export")
            return {"CANCELLED"}
        if _is_runtime_operator(self):
            settings = _bti_export_settings(context)
            if settings is not None:
                token = uuid.uuid4().hex
                self.session_token = token
                settings.session_token = token
        self._refresh_groups(context)
        return context.window_manager.invoke_props_dialog(
            self, width=600, confirm_text="Export")

    def _refresh_groups(self, context=None):
        """Rebuild the mixed-profile list and its per-model path entries."""
        self._groups = bti_export.scene_bti_export_groups()
        self.group_states.clear()
        self.texture_states.clear()
        multi_model = len(self._groups) > 1
        total = 0
        for group in self._groups:
            state = self.group_states.add()
            if multi_model:
                # With several models keep the model rows expanded but fold
                # every nested section on dialog open (as in Export BLS).
                state.bti_stubs_expanded = False
                state.external_expanded = False
            images = group.get("images") or ()
            total += len(images)
            for _image in images:
                self.texture_states.add()
        self._last_group_selected = [True] * len(self._groups)
        self._last_texture_selected = [True] * total
        self._last_wiiu_sections = {
            "bti_stubs": [True] * len(self._groups),
            "external": [True] * len(self._groups),
        }
        self._last_export_eligibility = None
        self._plan_key = None
        self._plans = None
        self.tree_rows.clear()
        self.active_tree_row = 0
        _init_model_paths(self, context, self._groups)

    @staticmethod
    def _texture_offsets(groups):
        offsets = []
        index = 0
        for group in groups:
            offsets.append((index, index + len(group["images"])))
            index += len(group["images"])
        return offsets

    @staticmethod
    def _entry_enabled(entry):
        return entry.get("status") in ("new", "update")

    @staticmethod
    def _status_for_entry(entry):
        return _BTI_STATUS.get(entry.get("status"), ("?", "INFO"))

    def _rebuild_tree_rows(self, groups, plans):
        self.tree_rows.clear()
        offsets = self._texture_offsets(groups)
        for gi, group in enumerate(groups):
            group_row = self.tree_rows.add()
            group_row.kind = "group"
            group_row.section = ""
            group_row.group_index = gi
            group_row.texture_index = 0
            group_row.label = group["label"]
            group_row.enabled = True
            group_row.status_text = ""
            group_row.status_icon = "INFO"
            group_row.model_name = _group_key(group)
            profile = _group_profile(group)
            group_row.path_field = "directory" if profile == "GC" else ""
            plan = plans[gi] if gi < len(plans) else None
            if profile == "WiiU":
                plan = plan if isinstance(plan, dict) else {}
                stubs = plan.get("bti_stubs") or []
                external = plan.get("external_textures") or []
                group_row.enabled = bool(
                    any(self._entry_enabled(entry) for entry in stubs)
                    or any(self._entry_enabled(entry) for entry in external))
                if stubs:
                    row = self.tree_rows.add()
                    row.kind = "section"
                    row.section = "bti_stubs"
                    row.group_index = gi
                    row.texture_index = 0
                    row.label = "BTI stubs"
                    row.model_name = group_row.model_name
                    row.path_field = "directory"
                    row.enabled = any(self._entry_enabled(entry)
                                      for entry in stubs)
                    row.status_text = ""
                    row.status_icon = "INFO"
                    for entry in stubs:
                        row = self.tree_rows.add()
                        row.kind = "bti_stub"
                        row.section = "bti_stubs"
                        row.group_index = gi
                        row.texture_index = self._texture_index_for_image(
                            groups, gi, entry["image"].name, offsets)
                        row.label = entry["filename"]
                        row.enabled = self._entry_enabled(entry)
                        text, icon = self._status_for_entry(entry)
                        row.status_text = text
                        row.status_icon = icon
                if external:
                    row = self.tree_rows.add()
                    row.kind = "section"
                    row.section = "external"
                    row.group_index = gi
                    row.texture_index = 0
                    row.label = "External Textures"
                    row.model_name = group_row.model_name
                    row.path_field = "gtx_directory"
                    row.enabled = any(self._entry_enabled(entry)
                                      for entry in external)
                    row.status_text = ""
                    row.status_icon = "INFO"
                    for entry in external:
                        row = self.tree_rows.add()
                        row.kind = "bti_gtx"
                        row.section = "external"
                        row.group_index = gi
                        row.texture_index = self._texture_index_for_image(
                            groups, gi, entry["image"].name, offsets)
                        row.label = entry["filename"]
                        row.enabled = self._entry_enabled(entry)
                        text, icon = self._status_for_entry(entry)
                        row.status_text = text
                        row.status_icon = icon
                continue

            entries = plan if isinstance(plan, list) else []
            group_row.enabled = any(self._entry_enabled(entry)
                                    for entry in entries)
            start = offsets[gi][0]
            for ti, entry in enumerate(entries):
                row = self.tree_rows.add()
                row.kind = "texture"
                row.section = "gc"
                row.group_index = gi
                row.texture_index = start + ti
                row.label = entry.get("filename") or entry.get("name", "")
                row.enabled = self._entry_enabled(entry)
                text, icon = self._status_for_entry(entry)
                row.status_text = text
                row.status_icon = icon
        if self.active_tree_row >= len(self.tree_rows):
            self.active_tree_row = max(0, len(self.tree_rows) - 1)

    def _texture_index_for_image(self, groups, gi, image_name, offsets):
        group = groups[gi] if 0 <= gi < len(groups) else {}
        start = offsets[gi][0] if gi < len(offsets) else 0
        for index, image in enumerate(group.get("images") or ()):
            if image.name == image_name:
                return start + index
        return start

    def _rebuild_wiiu_tree_rows(self, groups, plans):
        self._rebuild_tree_rows(groups, plans)

    def _apply_group_toggles(self, groups, plans):
        last_values = getattr(self, "_last_group_selected", None)
        if last_values is None or len(last_values) != len(groups):
            last_values = [True] * len(groups)
            self._last_group_selected = last_values
        total = sum(len(group.get("images") or ()) for group in groups)
        last_textures = getattr(self, "_last_texture_selected", None)
        if last_textures is None or len(last_textures) != total:
            last_textures = [True] * total
            self._last_texture_selected = last_textures
        offsets = self._texture_offsets(groups)
        for index, group in enumerate(groups):
            if _group_profile(group) != "GC":
                continue
            if index >= len(self.group_states):
                continue
            state = self.group_states[index]
            start, end = offsets[index]
            if state.selected == last_values[index]:
                if not state.selected:
                    for ti in range(start, min(end, len(self.texture_states))):
                        self.texture_states[ti].selected = False
                        if ti < len(last_textures):
                            last_textures[ti] = False
                continue
            entries = (plans[index]
                       if index < len(plans) and isinstance(plans[index], list)
                       else [])
            for ti in range(start, min(end, len(self.texture_states))):
                entry = (entries[ti - start]
                         if ti - start < len(entries) else None)
                value = bool(state.selected and entry is not None
                             and self._entry_enabled(entry))
                self.texture_states[ti].selected = value
                if ti < len(last_textures):
                    last_textures[ti] = value
            last_values[index] = state.selected

    def _sync_texture_states(self, groups, plans):
        offsets = self._texture_offsets(groups)
        total = offsets[-1][1] if offsets else 0
        last_values = getattr(self, "_last_texture_selected", None)
        if last_values is None or len(last_values) != total:
            last_values = [True] * total
            self._last_texture_selected = last_values
        identities = {}
        for gi, group in enumerate(groups):
            if _group_profile(group) != "GC":
                continue
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            selected = bool(state.selected) if state is not None else False
            entries = (plans[gi]
                       if gi < len(plans) and isinstance(plans[gi], list)
                       else [])
            start, end = offsets[gi]
            for offset in range(end - start):
                ti = start + offset
                entry = entries[offset] if offset < len(entries) else None
                active = bool(selected and entry is not None
                              and self._entry_enabled(entry))
                if not active:
                    if (ti < len(self.texture_states)
                            and self.texture_states[ti].selected):
                        self.texture_states[ti].selected = False
                    if ti < len(last_values):
                        last_values[ti] = False
                elif entry.get("identity") is not None:
                    identities.setdefault(entry["identity"], []).append(ti)
        for indices in identities.values():
            new_value = None
            for ti in indices:
                if (ti < len(self.texture_states) and ti < len(last_values)
                        and self.texture_states[ti].selected != last_values[ti]):
                    new_value = self.texture_states[ti].selected
                    break
            if new_value is None:
                continue
            for ti in indices:
                if ti < len(self.texture_states):
                    self.texture_states[ti].selected = new_value
                if ti < len(last_values):
                    last_values[ti] = new_value

    def _apply_wiiu_toggles(self, groups, plans):
        if len(getattr(self, "_last_group_selected", ())) != len(groups):
            self._last_group_selected = [True] * len(groups)
        sections = getattr(self, "_last_wiiu_sections", None)
        if sections is None:
            sections = {
                "bti_stubs": [True] * len(groups),
                "external": [True] * len(groups),
            }
            self._last_wiiu_sections = sections
        for key in ("bti_stubs", "external"):
            if len(sections.get(key, ())) != len(groups):
                sections[key] = [True] * len(groups)
        offsets = self._texture_offsets(groups)
        for gi, group in enumerate(groups):
            if _group_profile(group) != "WiiU":
                continue
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            if state is None:
                continue
            start, _end = offsets[gi]
            external_positions = []
            for offset, image in enumerate(group.get("images") or ()):
                if bti_export._image_external(image):
                    external_positions.append(start + offset)
            last_root = self._last_group_selected[gi]
            if bool(state.selected) != last_root:
                value = bool(state.selected)
                state.bti_stubs_selected = value
                state.external_selected = value
                for ti in external_positions:
                    if ti < len(self.texture_states):
                        tex_state = self.texture_states[ti]
                        tex_state.stub_selected = value
                        tex_state.external_selected = value
                for key in ("bti_stubs", "external"):
                    sections[key][gi] = value
                self._last_group_selected[gi] = value
            for section, state_field, texture_field in (
                    ("bti_stubs", "bti_stubs_selected", "stub_selected"),
                    ("external", "external_selected", "external_selected")):
                value = bool(getattr(state, state_field, True))
                if value != sections[section][gi]:
                    for ti in external_positions:
                        if ti < len(self.texture_states):
                            setattr(self.texture_states[ti],
                                    texture_field, value)
                    sections[section][gi] = value

    def _enforce_export_eligibility(self, groups, plans, profile=None):
        """Disable/uncheck files whose status is not exportable per model."""
        prev = getattr(self, "_last_export_eligibility", None)
        if prev is None:
            prev = {}
        new = {}
        offsets = self._texture_offsets(groups)
        for gi, group in enumerate(groups):
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            if state is None:
                continue
            group_profile = _group_profile(group)
            if group_profile == "WiiU":
                plan = (plans[gi]
                        if gi < len(plans) and isinstance(plans[gi], dict)
                        else {})
                stubs = plan.get("bti_stubs") or []
                external = plan.get("external_textures") or []
                stubs_elig = any(self._entry_enabled(entry)
                                 for entry in stubs)
                external_elig = any(self._entry_enabled(entry)
                                    for entry in external)
                group_elig = bool(stubs_elig or external_elig)
                group_key = ("group", gi)
                new[group_key] = group_elig
                if not group_elig:
                    state.selected = False
                elif prev.get(group_key) is not True:
                    state.selected = True
                section_specs = (
                    ("bti_stubs", stubs_elig, "bti_stubs_selected"),
                    ("external", external_elig, "external_selected"),
                )
                for section, own_elig, state_field in section_specs:
                    effective = bool(own_elig and state.selected)
                    section_key = ("section", gi, section)
                    new[section_key] = effective
                    if not effective:
                        setattr(state, state_field, False)
                    elif prev.get(section_key) is not True:
                        setattr(state, state_field, True)
                for entries, section, state_field, texture_field, kind_key in (
                        (stubs, "bti_stubs", "bti_stubs_selected",
                         "stub_selected", "stub"),
                        (external, "external", "external_selected",
                         "external_selected", "external")):
                    parent_on = bool(getattr(state, state_field, True))
                    for entry in entries:
                        image = entry.get("image")
                        if image is None:
                            continue
                        ti = self._texture_index_for_image(
                            groups, gi, image.name, offsets)
                        tex_state = (self.texture_states[ti]
                                     if ti < len(self.texture_states)
                                     else None)
                        effective = bool(
                            self._entry_enabled(entry) and state.selected
                            and parent_on)
                        key = (kind_key, gi, image.name)
                        new[key] = effective
                        if tex_state is None:
                            continue
                        if not effective:
                            setattr(tex_state, texture_field, False)
                        elif prev.get(key) is not True:
                            setattr(tex_state, texture_field, True)
                continue

            entries = (plans[gi]
                       if gi < len(plans) and isinstance(plans[gi], list)
                       else [])
            group_elig = any(self._entry_enabled(entry)
                             for entry in entries)
            group_key = ("group", gi)
            new[group_key] = group_elig
            if not group_elig:
                state.selected = False
            elif prev.get(group_key) is not True:
                state.selected = True
            start = offsets[gi][0] if gi < len(offsets) else 0
            for offset, entry in enumerate(entries):
                ti = start + offset
                tex_state = (self.texture_states[ti]
                             if ti < len(self.texture_states) else None)
                if tex_state is None:
                    continue
                effective = bool(self._entry_enabled(entry)
                                 and state.selected)
                key = ("gc", gi, offset)
                new[key] = effective
                if not effective:
                    tex_state.selected = False
                elif prev.get(key) is not True:
                    tex_state.selected = True
        self._last_export_eligibility = new

    def _selected_image_names(self, groups):
        if groups is None or len(self.texture_states) == 0:
            return None
        selected = set()
        offsets = self._texture_offsets(groups)
        for gi, group in enumerate(groups):
            if _group_profile(group) != "GC":
                continue
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            if state is not None and not state.selected:
                continue
            start, _end = offsets[gi]
            for offset, image in enumerate(group.get("images") or ()):
                ti = start + offset
                if (ti < len(self.texture_states)
                        and self.texture_states[ti].selected):
                    selected.add(image.name)
        return selected

    def _selected_group_images(self, groups, gi):
        if not (0 <= gi < len(groups)):
            return set()
        state = (self.group_states[gi]
                 if gi < len(self.group_states) else None)
        if state is not None and not state.selected:
            return set()
        offsets = self._texture_offsets(groups)
        start, _end = offsets[gi]
        selected = set()
        for offset, image in enumerate(groups[gi].get("images") or ()):
            ti = start + offset
            if (ti < len(self.texture_states)
                    and self.texture_states[ti].selected):
                selected.add(image.name)
        return selected

    def _selected_wiiu_group_items(self, groups, plans, gi):
        stub_names = set()
        external_names = set()
        if not (0 <= gi < len(groups)):
            return stub_names, external_names
        state = (self.group_states[gi]
                 if gi < len(self.group_states) else None)
        if state is None or not state.selected:
            return stub_names, external_names
        offsets = self._texture_offsets(groups)
        plan = (plans[gi]
                if gi < len(plans) and isinstance(plans[gi], dict) else {})
        if bool(getattr(state, "bti_stubs_selected", True)):
            for entry in plan.get("bti_stubs") or ():
                if not self._entry_enabled(entry):
                    continue
                ti = self._texture_index_for_image(
                    groups, gi, entry["image"].name, offsets)
                tex_state = (self.texture_states[ti]
                             if ti < len(self.texture_states) else None)
                if tex_state is None or bool(
                        getattr(tex_state, "stub_selected", True)):
                    stub_names.add(entry["image"].name)
        if bool(getattr(state, "external_selected", True)):
            for entry in plan.get("external_textures") or ():
                if not self._entry_enabled(entry):
                    continue
                ti = self._texture_index_for_image(
                    groups, gi, entry["image"].name, offsets)
                tex_state = (self.texture_states[ti]
                             if ti < len(self.texture_states) else None)
                if tex_state is None or bool(
                        getattr(tex_state, "external_selected", True)):
                    external_names.add(entry["image"].name)
        return stub_names, external_names

    def _selected_wiiu_items(self, groups, plans):
        if groups is None:
            return None, None
        stub_names = set()
        external_names = set()
        for gi, group in enumerate(groups):
            if _group_profile(group) != "WiiU":
                continue
            stubs, external = self._selected_wiiu_group_items(
                groups, plans, gi)
            stub_names.update(stubs)
            external_names.update(external)
        return stub_names, external_names

    def _refresh_plans(self, context, groups):
        entries = _model_path_entries(self, context, groups)
        key = _group_plans_key(groups, entries)
        if (getattr(self, "_plan_key", None) != key
                or getattr(self, "_plans", None) is None):
            self._plans = _build_group_plans(groups, entries)
            self._plan_key = key
            self._rebuild_tree_rows(groups, self._plans)
        plans = self._plans or []
        self._apply_group_toggles(groups, plans)
        self._sync_texture_states(groups, plans)
        self._apply_wiiu_toggles(groups, plans)
        self._enforce_export_eligibility(groups, plans)
        return plans, entries

    def draw(self, context):
        layout = self.layout
        groups = getattr(self, "_groups", None)
        if groups is None:
            self._refresh_groups(context)
            groups = self._groups
        plans, _entries = self._refresh_plans(context, groups)
        if not groups:
            layout.label(text="No textures found in the scene", icon="INFO")
            return

        visible = 0
        for gi, group in enumerate(groups):
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            visible += 1
            if state is not None and not state.expanded:
                continue
            plan = plans[gi] if gi < len(plans) else None
            if _group_profile(group) == "WiiU":
                plan = plan if isinstance(plan, dict) else {}
                if plan.get("bti_stubs"):
                    visible += 1
                    if (state is None
                            or bool(getattr(state, "bti_stubs_expanded", True))):
                        visible += len(plan["bti_stubs"])
                if plan.get("external_textures"):
                    visible += 1
                    if (state is None
                            or bool(getattr(state, "external_expanded", True))):
                        visible += len(plan["external_textures"])
            else:
                entries = plan if isinstance(plan, list) else []
                visible += len(entries)

        rows = min(max(1, visible), MAX_BTI_TREE_ROWS)
        layout.template_list(
            "BMD_UL_bti_tree", "",
            self, "tree_rows",
            self, "active_tree_row",
            rows=rows,
            maxrows=MAX_BTI_TREE_ROWS,
        )

    def _refresh_plans_for_execute(self, *args, **kwargs):
        groups = kwargs.get("groups")
        context = kwargs.get("context")
        if groups is None:
            for arg in reversed(args):
                if isinstance(arg, (list, tuple)):
                    groups = arg
                    break
        if groups is None:
            groups = getattr(self, "_groups", None)
        if context is None:
            context = bpy.context
        if groups is None:
            return None
        return self._refresh_plans(context, groups)[0]

    def execute(self, context):
        settings = _bti_export_settings(context)
        groups = getattr(self, "_groups", None)
        total_images = (sum(len(group.get("images") or ()) for group in groups)
                        if groups is not None else -1)
        if (groups is None or len(self.group_states) != len(groups)
                or len(self.texture_states) != total_images):
            self._refresh_groups(context)
            groups = self._groups
        plans, entries = self._refresh_plans(context, groups)
        if (settings is not None
                and str(getattr(self, "session_token", "") or "")
                and settings.session_token == self.session_token):
            settings.session_token = ""
        jobs = []
        for gi, group in enumerate(groups):
            state = (self.group_states[gi]
                     if gi < len(self.group_states) else None)
            if state is None or not state.selected:
                continue
            entry = entries[gi] if gi < len(entries) else None
            values = (_path_entry_values(entry) if entry is not None
                      else {"directory": "", "gtx_directory": ""})
            arm = group.get("arm")
            fallback = _model_export_fallback(arm)
            profile = _group_profile(group)
            if profile == "WiiU":
                bti_dir = values["directory"] or fallback
                bti_gtx = values["gtx_directory"] or fallback
                if not bti_dir:
                    self.report(
                        {"ERROR"},
                        f"{group['label']}: Select a .bti export path")
                    return {"CANCELLED"}
                if not bti_gtx:
                    self.report(
                        {"ERROR"},
                        f"{group['label']}: Select a .bti.gtx export path")
                    return {"CANCELLED"}
                stubs, external = (
                    self._selected_wiiu_group_items(groups, plans, gi))
                if not stubs and not external:
                    continue
                jobs.append({
                    "group": group,
                    "profile": "WiiU",
                    "directory": bti_dir,
                    "gtx_directory": bti_gtx,
                    "selected_stubs": stubs,
                    "selected_external": external,
                })
            else:
                directory = values["directory"] or fallback
                if not directory:
                    self.report(
                        {"ERROR"},
                        f"{group['label']}: Select a .bti export path")
                    return {"CANCELLED"}
                selected = self._selected_group_images(groups, gi)
                if not selected:
                    continue
                jobs.append({
                    "group": group,
                    "profile": "GC",
                    "directory": directory,
                    "selected": selected,
                })

        if not jobs:
            self.report({"ERROR"}, "Select at least one texture to export")
            return {"CANCELLED"}
        try:
            bti_export.export_bti_group_jobs(context, jobs, self.report)
        except (bti_export.ExportError, J3DError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


CLASSES = (
    BMDExportModelPath,
    BMDExportSettings,
    BMDExportGroupState,
    BMDExportTextureState,
    BMDExportTreeRow,
    BMD_UL_bti_tree,
    BMD_OT_bti_select_dir,
    EXPORT_OT_bti,
)
