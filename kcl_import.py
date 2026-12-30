"""Blender glue for importing Twilight Princess collision files (``room.kcl`` + ``room.plc``).

Every collision attribute becomes a material carrying the matching row of the companion
``room.plc`` in its ``plc_codes`` property.  Export assigns compact attribute indices from the order
of the occupied KCL material slots, so painting faces with a KCL material changes their collision
type.  Faces without a KCL material (or any material) export with attribute 0.
"""

import colorsys
import json
import os

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, IntProperty,
                      PointerProperty, StringProperty)
from bpy.types import Operator, PropertyGroup, UIList

from . import blender_common as bc
from .j3d import kcl
from .j3d.common import J3DError

_PENDING_KCL_IMPORT = None
KCL_IMPORT_STARTED = object()
MAX_KCL_IMPORT_LIST_ROWS = 8


def _colour(index):
    r, g, b = colorsys.hsv_to_rgb((index * 0.61803398875) % 1.0, 0.55, 0.85)
    return r, g, b, 1.0


_THROUGH_BITS = [(14, "object"), (15, "camera"), (16, "link"), (17, "arrow"), (18, "hookshot-stick"),
                 (19, "boomerang"), (20, "rope"), (21, "horse-no-entry"), (22, "shadow"), (23, "bomb")]


def _describe(code):
    """Readable summary of a PLC entry (field layout from sBgPc / dBgPc in the Dusklight source)."""
    c0, c1, c2, c3, c4 = code
    ignored = [n for b, n in _THROUGH_BITS if c0 >> b & 1]
    ignored += [n for b, n in ((24, "iron-ball"), (25, "attack")) if c1 >> b & 1]
    return {
        "ignored_by": ", ".join(ignored) or "-",   # these query types pass through the polygon
        "exit": c0 & 0x3F,
        "ground_code": c1 >> 19 & 0x1F,
        "wall_code": c1 >> 8 & 0xF,
        "att0": c1 >> 12 & 0xF,
        "att1": c1 >> 16 & 0x7,
        "special": c0 >> 24 & 0xF,
        "room_cam": c2 >> 8 & 0xFF,
        "room_path": c2 >> 16 & 0xFF,
        "room_info": c4 & 0xFF,
    }


def _plc_candidates(kcl_path):
    """Return PLC search paths: same folder first, then sibling ``plc`` folder."""
    absolute = os.path.abspath(kcl_path)
    folder = os.path.dirname(absolute)
    filename = os.path.splitext(os.path.basename(absolute))[0] + ".plc"
    return [
        os.path.join(folder, filename),
        os.path.join(os.path.dirname(folder), "plc", filename),
    ]


def _plc_path(kcl_path, plc_path=""):
    if plc_path and os.path.isfile(plc_path):
        return os.path.abspath(plc_path)
    for candidate in _plc_candidates(kcl_path):
        if os.path.isfile(candidate):
            return candidate
    return ""


class KCLImportSettings(PropertyGroup):
    plc_path: StringProperty(
        name="PLC Path", default="",
        description="Path to the collision attribute table (.plc)")


class KCLImportTreeRow(PropertyGroup):
    """One row of the scrollable KCL material/PLC list in Import Settings."""

    kind: StringProperty(default="")
    name: StringProperty(default="")
    status_text: StringProperty(default="")
    status_icon: StringProperty(default="INFO")


def _pending_kcl_directory():
    """Folder of the KCL being imported (for the PLC browser start path)."""
    pending = _PENDING_KCL_IMPORT or {}
    filepath = str(pending.get("filepath") or "").strip()
    if not filepath:
        return ""
    folder = os.path.dirname(os.path.abspath(filepath))
    return folder if os.path.isdir(folder) else ""


def _browse_plc_start_filepath(current):
    """Start path for the PLC file browser, like the BMD import pickers."""
    current = str(current or "").strip()
    expanded = os.path.expanduser(current) if current else ""
    if expanded:
        absolute = os.path.abspath(expanded)
        if os.path.isfile(absolute):
            return absolute
        if os.path.isdir(absolute):
            return os.path.join(absolute, "")
    folder = _pending_kcl_directory()
    if folder:
        return os.path.join(folder, "")
    return expanded


def _kcl_import_rows(pending, codes):
    """Build the root KCL and material/extra-PLC rows for the dialog."""
    filepath = str(pending.get("filepath") or "")
    rows = [{
        "kind": "file",
        "name": os.path.basename(filepath) if filepath else "KCL",
        "status_text": "",
        "status_icon": "INFO",
    }]
    used_indices = set()
    for item in pending.get("materials") or []:
        index = int(item.get("index", 0))
        used_indices.add(index)
        name = item.get("name") or f"KCL_{index}"
        ok = codes is not None and index < len(codes)
        rows.append({
            "kind": "entry",
            "name": name,
            "status_text": "OK" if ok else "Missing",
            "status_icon": "CHECKMARK" if ok else "ERROR",
        })
    if codes is not None:
        for extra_index in range(len(codes)):
            if extra_index in used_indices:
                continue
            rows.append({
                "kind": "entry",
                "name": f"[{extra_index}] (not used by KCL)",
                "status_text": "Not used",
                "status_icon": "ERROR",
            })
    return rows


def _draw_kcl_file_row(layout, operator, name):
    expanded = bool(getattr(operator, "expanded", True))
    row = layout.row(align=True)
    row.alignment = "LEFT"
    row.prop(
        operator, "expanded", text=name,
        icon="TRIA_DOWN" if expanded else "TRIA_RIGHT", emboss=False)


def _draw_kcl_import_row(layout, operator, values):
    if values.get("kind") == "file":
        _draw_kcl_file_row(layout, operator, values.get("name", ""))
        return
    row = layout.row(align=True)
    row.label(text="", icon="BLANK1")
    row.label(text=values.get("name", ""), icon="MATERIAL")
    status = row.row(align=True)
    status.alignment = "RIGHT"
    status.label(text=values.get("status_text", ""),
                 icon=values.get("status_icon") or "INFO")


class BMD_UL_import_kcl_tree(UIList):
    """Scrollable KCL tree: the KCL root row with material/extra-PLC rows."""

    bl_idname = "BMD_UL_import_kcl_tree"

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        expanded = bool(getattr(data, "expanded", True))
        flags = []
        for row in rows:
            if row.kind == "file" or expanded:
                flags.append(self.bitflag_filter_item)
            else:
                flags.append(0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        if item.kind == "file":
            _draw_kcl_file_row(layout, data, item.name)
            return
        row = layout.row(align=True)
        row.label(text="", icon="BLANK1")
        row.label(text=item.name, icon="MATERIAL")
        status = row.row(align=True)
        status.alignment = "RIGHT"
        status.label(text=item.status_text, icon=item.status_icon or "INFO")


def _draw_kcl_import_rows(layout, operator, rows, key):
    """Draw the KCL tree in a scrollable list with a test fallback."""
    expanded = bool(getattr(operator, "expanded", True))
    if hasattr(layout, "template_list"):
        collection = getattr(operator, "kcl_tree_rows", None)
        can_fill = (collection is not None
                    and hasattr(collection, "clear")
                    and hasattr(collection, "add"))
        if can_fill and getattr(operator, "_kcl_rows_key", None) != key:
            collection.clear()
            for values in rows:
                item = collection.add()
                for field in ("kind", "name", "status_text", "status_icon"):
                    try:
                        setattr(item, field, values.get(field, ""))
                    except (AttributeError, TypeError):
                        pass
            try:
                operator._kcl_rows_key = key
            except Exception:
                pass
        visible = len(rows) if expanded else 1
        layout.template_list(
            "BMD_UL_import_kcl_tree", "",
            operator, "kcl_tree_rows",
            operator, "active_kcl_row",
            rows=min(max(1, visible), MAX_KCL_IMPORT_LIST_ROWS),
            maxrows=MAX_KCL_IMPORT_LIST_ROWS,
        )
        return
    for values in rows:
        if values.get("kind") != "file" and not expanded:
            continue
        _draw_kcl_import_row(layout, operator, values)


def _kcl_import_settings(context=None):
    context = context if context is not None else bpy.context
    scene = getattr(context, "scene", None)
    return getattr(scene, "kcl_import_settings", None) if scene is not None else None


def register_properties():
    bpy.types.Scene.kcl_import_settings = PointerProperty(type=KCLImportSettings)


def unregister_properties():
    if hasattr(bpy.types.Scene, "kcl_import_settings"):
        del bpy.types.Scene.kcl_import_settings


def _inspect_plc(plc_path):
    """Return ``(resolved_path, codes_or_None, error_or_None)`` for the dialog."""
    if not plc_path:
        return None, None, None
    resolved = os.path.abspath(plc_path)
    if not os.path.isfile(resolved):
        return resolved, None, f"PLC file not found: {resolved}"
    try:
        with open(resolved, "rb") as handle:
            codes = kcl.read_plc_codes(handle.read())
    except (OSError, J3DError) as exc:
        return resolved, None, f"PLC ignored: {exc}"
    return resolved, codes, None


def _kcl_materials(kcl_path):
    """Return the KCL_<n> materials used by *kcl_path*."""
    with open(kcl_path, "rb") as handle:
        data = kcl.parse(handle.read())
    attrs = np.asarray(data.attrs)
    if not attrs.size:
        return []
    return [
        {"index": int(value), "name": f"KCL_{int(value)}"}
        for value in np.unique(attrs)
    ]


def import_kcl(context, filepath, scale=0.01, plc_file="", report=None):
    with open(filepath, "rb") as f:
        data = kcl.parse(f.read())
    codes = []
    plc = _plc_path(filepath, plc_file)
    has_plc = False
    if plc:
        _resolved, loaded, plc_error = _inspect_plc(plc)
        if plc_error:
            if report:
                report({"WARNING"}, plc_error)
        elif loaded is not None:
            codes = loaded
            has_plc = True

    # J3D (+Y up) -> Blender (+Z up); the rotation keeps the winding order and the normals
    pts = data.tris.reshape(-1, 3) @ bc.C[:3, :3].T * scale
    keys = np.round(pts / max(scale, 1e-9) * 100.0).astype(np.int64)      # weld at 0.01 J3D units
    _u, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    verts = pts[first]
    faces = inverse.reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces, attrs = faces[good], data.attrs[good]          # welding can collapse sliver triangles

    base = os.path.splitext(os.path.basename(filepath))[0]
    mesh = bpy.data.meshes.new(base)
    # Blender rejects two faces that reuse the exact same vertex indices.
    # Duplicate prisms (or overlapping prisms with another attribute) get
    # their own vertex copies so they stay real editable faces.
    mesh_verts = verts.astype(np.float32).tolist()
    polygon_faces = []
    polygon_attrs = []
    seen_faces = set()
    for face, attr in zip(faces.tolist(), attrs.tolist()):
        key = tuple(sorted(face))
        if key in seen_faces:
            base_index = len(mesh_verts)
            for vertex_index in face:
                mesh_verts.append(list(mesh_verts[vertex_index]))
            polygon_faces.append(
                [base_index, base_index + 1, base_index + 2])
        else:
            seen_faces.add(key)
            polygon_faces.append(face)
        polygon_attrs.append(attr)
    mesh.from_pydata(mesh_verts, [], polygon_faces)

    used = sorted(set(int(a) for a in attrs))
    slot_of = {a: i for i, a in enumerate(used)}
    for a in used:
        mat = bpy.data.materials.new(f"KCL_{a}")
        mat.diffuse_color = _colour(a)
        if a < len(codes):
            mat["plc_codes"] = " ".join(f"{c:08X}" for c in codes[a])
            for k, v in _describe(codes[a]).items():
                mat[f"plc_{k}"] = v
        mesh.materials.append(mat)
    mesh.polygons.foreach_set(
        "material_index",
        np.array([slot_of[int(a)] for a in polygon_attrs], np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()

    obj = bpy.data.objects.new(base, mesh)
    context.collection.objects.link(obj)
    for o in list(context.view_layer.objects.selected):
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    obj.display_type = "SOLID"
    obj["kcl_source"] = os.path.abspath(filepath)
    obj["kcl_scale"] = float(scale)
    obj["kcl_area_min"] = list(data.area_min)
    obj["kcl_area_size"] = list(data.area_size)
    obj["kcl_block_shift"] = int(data.block_shift)
    obj["kcl_thickness"] = float(data.thickness)
    kcl_dir = os.path.dirname(os.path.abspath(filepath))
    if has_plc:
        bc.store_kcl_settings(
            obj, kcl_dir=kcl_dir,
            plc_dir=os.path.dirname(os.path.abspath(plc)))
        obj["kcl_plc_codes"] = json.dumps(
            [[int(v) & 0xFFFFFFFF for v in code] for code in codes],
            separators=(",", ":"))
    else:
        bc.store_kcl_settings(obj, kcl_dir=kcl_dir)
    if report:
        extra = f", {data.skipped} degenerate prisms dropped" if data.skipped else ""
        report({"INFO"}, f"Imported {len(faces)} collision triangles with {len(used)} attributes{extra}")
    return obj
def _draw_kcl_import_dialog(layout, operator, pending, context=None):
    if not pending:
        layout.label(text="No pending KCL import", icon="ERROR")
        return

    context = context if context is not None else bpy.context
    settings = _kcl_import_settings(context)
    plc_path = (settings.plc_path if settings is not None
                else getattr(operator, "plc_path", "")).strip()

    filepath = pending.get("filepath", "")
    section = layout.box()
    section.label(text="PLC File", icon="FILE")
    section.label(text="This KCL file requires an external .plc attribute table:")

    _resolved, codes, error = _inspect_plc(plc_path)
    rows = _kcl_import_rows(pending, codes)
    rows_key = (
        id(pending),
        tuple((values["kind"], values["name"], values["status_text"],
               values["status_icon"]) for values in rows),
    )
    _draw_kcl_import_rows(section, operator, rows, rows_key)

    if error:
        section.label(text=error, icon="ERROR")

    section.separator()
    field = section.column()
    row = field.row(align=True)
    split = row.split(factor=0.28)
    label_col = split.row(align=True)
    label_col.alignment = "RIGHT"
    label_col.label(text="PLC Path")
    value_col = split.row(align=True)
    if settings is not None:
        value_col.prop(settings, "plc_path", text="")
    value_col.operator("import_scene.kcl_select_plc", text="",
                       icon="FILEBROWSER")


class IMPORT_OT_kcl_select_plc(Operator):
    bl_idname = "import_scene.kcl_select_plc"
    bl_label = "Select PLC File"
    bl_description = "Select the collision attribute table (.plc)"
    bl_options = {"INTERNAL"}

    filename_ext = ".plc"
    filter_glob: StringProperty(default="*.plc", options={"HIDDEN"})
    filepath: StringProperty(name="PLC Path", subtype="FILE_PATH")

    def invoke(self, context, event):
        settings = _kcl_import_settings(context)
        current = (settings.plc_path if settings is not None
                   else getattr(self, "filepath", ""))
        self.filepath = _browse_plc_start_filepath(current)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = _kcl_import_settings(context)
        if settings is not None:
            settings.plc_path = self.filepath
        return {"FINISHED"}


class IMPORT_OT_kcl_settings(Operator):
    bl_idname = "import_scene.kcl_settings"
    bl_label = "Import Settings"
    bl_description = "Choose the PLC file for the KCL collision mesh"
    bl_options = {"UNDO", "INTERNAL"}

    expanded: BoolProperty(name="Expanded", default=True)
    kcl_tree_rows: CollectionProperty(type=KCLImportTreeRow,
                                      options={"HIDDEN"})
    active_kcl_row: IntProperty(default=0, min=0)

    @classmethod
    def poll(cls, context):
        return bool(_PENDING_KCL_IMPORT)

    def invoke(self, context, _event):
        pending = _PENDING_KCL_IMPORT
        settings = _kcl_import_settings(context)
        if settings is not None:
            settings.plc_path = (str(pending.get("suggested_plc") or "")
                                 if pending else "")
        self.expanded = True
        try:
            self.kcl_tree_rows.clear()
            self.active_kcl_row = 0
        except Exception:
            pass
        return context.window_manager.invoke_props_dialog(
            self, width=560, confirm_text="Import")

    def draw(self, context):
        _draw_kcl_import_dialog(self.layout, self, _PENDING_KCL_IMPORT, context)

    def execute(self, context):
        global _PENDING_KCL_IMPORT
        pending = _PENDING_KCL_IMPORT
        if not pending:
            self.report({"ERROR"}, "No pending KCL import")
            return {"CANCELLED"}

        settings = _kcl_import_settings(context)
        plc_path = (settings.plc_path if settings is not None else "").strip()
        if plc_path and not os.path.isfile(plc_path):
            self.report({"WARNING"},
                        f"PLC file not found: {plc_path}; importing without PLC attributes")
            plc_path = ""
        elif not plc_path:
            self.report({"WARNING"},
                        "No PLC file selected; importing without PLC attributes")

        try:
            obj = import_kcl(
                context, pending["filepath"], pending["scale"], plc_path,
                self.report)
        except (OSError, J3DError) as exc:
            _PENDING_KCL_IMPORT = None
            self.report({"ERROR"}, f"{os.path.basename(pending['filepath'])}: {exc}")
            return {"CANCELLED"}

        _PENDING_KCL_IMPORT = None
        if obj is not None and "bmd_convert_units" in obj:
            del obj["bmd_convert_units"]
        bc.remember_convert_units(context, pending.get("convert_units", True), obj)
        return {"FINISHED"}

    def cancel(self, context):
        global _PENDING_KCL_IMPORT
        _PENDING_KCL_IMPORT = None


def import_kcl_file(context, filepath, scale=0.01, convert_units=True,
                    report=None):
    """Import a ``.kcl`` path selected through the merged BMD import dialog.

    Returns the imported mesh object, ``None`` on failure, or
    :data:`KCL_IMPORT_STARTED` when the missing-PLC Import Settings dialog was
    opened (its Execute imports the file).
    """
    global _PENDING_KCL_IMPORT
    plc = _plc_path(filepath)
    if not plc and not bpy.app.background:
        try:
            materials = _kcl_materials(filepath)
        except (OSError, J3DError) as exc:
            if report:
                report({"ERROR"},
                       f"{os.path.basename(filepath)}: {exc}")
            return None
        _PENDING_KCL_IMPORT = {
            "filepath": os.path.abspath(filepath),
            "scale": scale,
            "convert_units": convert_units,
            "materials": materials,
            "suggested_plc": "",
        }
        try:
            bpy.ops.import_scene.kcl_settings("INVOKE_DEFAULT")
        except RuntimeError as exc:
            consumed = _PENDING_KCL_IMPORT is None
            _PENDING_KCL_IMPORT = None
            if consumed:
                return KCL_IMPORT_STARTED
            if report:
                report({"WARNING"},
                       "Import Settings could not be shown; importing without "
                       f"PLC attributes: {exc}")
        else:
            return KCL_IMPORT_STARTED
    elif not plc and report:
        report({"WARNING"},
               f"PLC file not found automatically for "
               f"{os.path.basename(filepath)}; importing without PLC attributes")
    try:
        obj = import_kcl(context, filepath, scale, plc, report)
    except (OSError, J3DError) as exc:
        if report:
            report({"ERROR"}, f"{os.path.basename(filepath)}: {exc}")
        return None
    if obj is not None and "bmd_convert_units" in obj:
        del obj["bmd_convert_units"]
    bc.remember_convert_units(context, convert_units, obj)
    return obj

