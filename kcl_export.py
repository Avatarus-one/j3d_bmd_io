"""Blender glue for exporting Twilight Princess collision files (``room.kcl`` + ``room.plc``).

KCL area bounds, octree visualization and object initialization live here because they feed the
exported KCL header.  Attribute indices are assigned at export time from the order of the used KCL
material slots; PLC files are written from each material's ``plc_codes`` value.
"""

import math
import os

import bpy
import numpy as np
from bpy.types import Operator

from . import blender_common as bc
from . import kcl_material
from .j3d import kcl
from .j3d.common import J3DError

class KclExportError(Exception):
    pass


KCL_NO_MESH_ERROR = (
    "No mesh objects to export (select the collision mesh or untick "
    "'Selected Only'). Initialize custom meshes as KCL first.")


def _kcl_export_scale(obj):
    """KCL units per Blender unit for *obj*."""
    if "kcl_source" in obj:
        try:
            scale = float(obj.get("kcl_scale", 1.0))
            if scale > 0.0:
                return 1.0 / scale
        except (TypeError, ValueError):
            pass
        return 1.0
    convert = bc.bmd_convert_units_value(obj)
    return 100.0 if (True if convert is None else bool(convert)) else 1.0


def _kcl_blender_scale(obj):
    """Blender units per raw KCL unit for *obj*."""
    if "kcl_source" in obj:
        try:
            scale = float(obj.get("kcl_scale", 1.0))
            if scale > 0.0:
                return scale
        except (TypeError, ValueError):
            pass
        return 1.0
    return 1.0 / _kcl_export_scale(obj)


def _mesh_world_points(obj, context=None):
    """World-space vertex coordinates of *obj*, using modifiers when possible."""
    mesh = obj.data
    evaluated = None
    if context is not None:
        try:
            depsgraph = context.evaluated_depsgraph_get()
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
        except Exception:
            evaluated = None
            mesh = obj.data
    try:
        if mesh is None or not len(mesh.vertices):
            return np.zeros((0, 3), np.float64)
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        mat = np.array(obj.matrix_world, np.float64)
        return co @ mat[:3, :3].T + mat[:3, 3]
    finally:
        if evaluated is not None:
            evaluated.to_mesh_clear()


def set_auto_kcl_area(obj, context=None):
    """Fit kcl_area_min, kcl_area_size and kcl_block_shift to the mesh bounds."""
    if obj is None or obj.type != "MESH":
        return False
    points = _mesh_world_points(obj, context)
    if not len(points):
        return False
    scale = _kcl_export_scale(obj)
    kcl_points = points @ bc.C_INV[:3, :3].T * scale
    lo = kcl_points.min(axis=0)
    hi = kcl_points.max(axis=0)
    amin, size, shift = kcl.auto_area(lo, hi)
    obj["kcl_area_min"] = [float(value) for value in amin]
    obj["kcl_area_size"] = [int(value) for value in size]
    obj["kcl_block_shift"] = int(shift)
    update_kcl_area_visual(obj, context)
    return True


def rescale_kcl_area_for_units(obj, before, after):
    """Rescale stored area bounds when Convert Units changes on a custom KCL."""
    if obj is None or "kcl_source" in obj:
        return False
    if "kcl_area_min" not in obj and "kcl_area_size" not in obj:
        return set_auto_kcl_area(obj)
    old_scale = 100.0 if before else 1.0
    new_scale = 100.0 if after else 1.0
    factor = new_scale / old_scale
    if abs(factor - 1.0) < 1e-12:
        return False
    amin = [float(value) * factor for value in bc.kcl_area_min_value(obj)]
    sizes = []
    min_size = bc.KCL_AREA_SIZE_VALUES[0]
    max_size = bc.KCL_AREA_SIZE_VALUES[-1]
    for old_size in bc.kcl_area_size_value(obj):
        scaled = max(float(min_size), float(old_size) * factor)
        value = max(min_size, int(math.ceil(scaled - 1e-9)))
        value = 1 << (value - 1).bit_length()
        sizes.append(min(value, max_size))
    shift = bc.kcl_block_shift_value(obj)
    shift += int(round(math.log2(factor)))
    max_shift = max(bc.KCL_MIN_AREA_EXP,
                    int(math.floor(math.log2(min(sizes)))))
    shift = max(bc.KCL_MIN_AREA_EXP,
                min(max_shift, bc.KCL_MAX_AREA_EXP, shift))
    obj["kcl_area_min"] = amin
    obj["kcl_area_size"] = sizes
    obj["kcl_block_shift"] = int(shift)
    update_kcl_area_visual(obj)
    return True


def update_kcl_area_visual(obj, context=None):
    """Create, update or remove the child Empty cube showing the KCL area."""
    if obj is None or obj.type != "MESH":
        return None
    visuals = [child for child in obj.children
               if child.type == "EMPTY" and child.get("kcl_area_visual")]
    if not bc.kcl_visualize_area_value(obj):
        for area in visuals:
            bpy.data.objects.remove(area, do_unlink=True)
        return None
    area = visuals[0] if visuals else None
    for extra in visuals[1:]:
        bpy.data.objects.remove(extra, do_unlink=True)
    if area is None:
        area = bpy.data.objects.new("area", None)
        area["kcl_area_visual"] = True
        collections = list(getattr(obj, "users_collection", ()) or ())
        if not collections:
            ctx = context or bpy.context
            collection = getattr(ctx, "collection", None)
            if collection is None:
                scene = getattr(ctx, "scene", None)
                collection = getattr(scene, "collection", None)
            if collection is not None:
                collections = [collection]
        for collection in collections:
            collection.objects.link(area)
    area.empty_display_type = "CUBE"
    area.empty_display_size = 1.0
    area.show_in_front = True
    area.parent = obj
    area.matrix_parent_inverse = obj.matrix_world.inverted()
    amin = np.array(bc.kcl_area_min_value(obj), np.float64)
    size = np.array(bc.kcl_area_size_value(obj), np.float64)
    factor = _kcl_blender_scale(obj)
    linear = bc.C[:3, :3]
    center = linear @ (amin + size * 0.5) * factor
    # Blender's CUBE empty displays a 2-unit cube at display_size 1.
    dims = np.abs(linear @ size) * factor * 0.5
    area.location = tuple(float(value) for value in center)
    area.scale = tuple(float(value) for value in dims)
    return area


def _selected_kcl_meshes(context):
    objs = []
    active = getattr(context, "active_object", None)
    candidates = []
    if active is not None:
        candidates.append(active)
    candidates.extend(list(getattr(context, "selected_objects", ()) or ()))
    for obj in candidates:
        if (obj is not None and obj.type == "MESH"
                and bc.is_kcl_object(obj)
                and all(obj != existing for existing in objs)):
            objs.append(obj)
    return objs


def _selected_kcl_mesh(context):
    objs = _selected_kcl_meshes(context)
    return objs[0] if objs else None


class BMD_OT_kcl_set_auto_area(Operator):
    bl_idname = "bmd.kcl_set_auto_area"
    bl_label = "Set Auto Area"
    bl_description = "Fit the KCL area bounds, size and block shift to selected KCL meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _selected_kcl_mesh(context) is not None

    def execute(self, context):
        objs = _selected_kcl_meshes(context)
        if not objs:
            self.report({"ERROR"}, "The KCL mesh has no vertices to fit")
            return {"CANCELLED"}
        fitted = 0
        for obj in objs:
            try:
                if set_auto_kcl_area(obj, context):
                    fitted += 1
            except Exception:
                pass
        if not fitted:
            self.report({"ERROR"}, "The KCL mesh has no vertices to fit")
            return {"CANCELLED"}
        return {"FINISHED"}


def initialize_as_kcl(obj, context=None):
    """Mark a custom mesh as a KCL collision mesh."""
    if obj is None or obj.type != "MESH":
        return None

    if "kcl_thickness" not in obj:
        obj["kcl_thickness"] = 1.0
    if bc.KCL_MODEL_PROP not in obj:
        bc.store_kcl_settings(obj)
    if "bmd_convert_units" not in obj:
        obj["bmd_convert_units"] = True
    set_auto_kcl_area(obj, context)
    try:
        obj.update_tag()
    except Exception:
        pass
    return obj


def kcl_export_objects(context, use_selection=True):
    """Return ``(meshes, valid)`` for a KCL export."""
    if use_selection:
        selected = list(getattr(context, "selected_objects", ()) or ())

        if not selected:
            return [], False

        meshes = []
        valid = True

        for obj in selected:
            if obj.type == "MESH" and bc.is_kcl_object(obj):
                meshes.append(obj)
            else:
                valid = False

        return meshes, bool(valid and meshes)

    scene = getattr(context, "scene", None)
    meshes = []

    if scene is not None:
        meshes = [
            obj for obj in scene.objects
            if obj.type == "MESH" and obj.visible_get()
            and bc.is_kcl_object(obj)
        ]

    return meshes, bool(meshes)

def _sync_edit_mesh(obj):
    """Flush pending Edit Mode changes so material checks see current faces."""
    if obj is not None and getattr(obj, "mode", "") == "EDIT":
        try:
            obj.update_from_editmode()
        except Exception:
            pass


def material_slots_in_use(obj):
    """Material slot indices referenced by at least one polygon of *obj*."""
    _sync_edit_mesh(obj)
    mesh = getattr(obj, "data", None)
    if mesh is None or not len(mesh.polygons):
        return []
    polymat = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", polymat)
    return [int(value) for value in np.unique(polymat)]


def material_attribute_map(obj, used_slots=None):
    """Assign compact attribute indices to occupied KCL material slots.

    Materials are numbered in material-slot order, starting at 0.  Slots
    without polygons and non-KCL materials are skipped and take no index.
    Returns ``(slot_to_attribute, material_to_attribute)``.
    """
    if used_slots is None:
        used_slots = material_slots_in_use(obj)
    used = {int(value) for value in used_slots}
    slot_attrs = {}
    material_attrs = {}
    for index, slot in enumerate(getattr(obj, "material_slots", ()) or ()):
        if index not in used:
            continue
        material = getattr(slot, "material", None)
        if not kcl_material.is_kcl_material(material):
            continue
        attr = material_attrs.get(material)
        if attr is None:
            attr = len(material_attrs)
            material_attrs[material] = attr
        slot_attrs[index] = attr
    return slot_attrs, material_attrs


def _attribute_of(obj, mesh, poly_materials):
    """Attribute index per polygon from occupied KCL materials of its slots."""
    slot_attrs, _material_attrs = material_attribute_map(
        obj, {int(value) for value in poly_materials})
    out = np.zeros(len(poly_materials), np.int64)
    for i, slot_index in enumerate(poly_materials):
        out[i] = slot_attrs.get(int(slot_index), 0)
    return out


def _used_materials(obj):
    slots = list(getattr(obj, "material_slots", ()) or ())
    materials = []
    for index in material_slots_in_use(obj):
        material = slots[index].material if 0 <= index < len(slots) else None
        materials.append(material)
    return materials


def mesh_can_export_plc(obj):
    """True when every occupied polygon material on *obj* is a KCL material."""
    materials = _used_materials(obj)
    return bool(materials) and all(
        kcl_material.is_kcl_material(material) for material in materials)


_ZERO_PLC_CODE = (0, 0, 0, 0, 0)


def _parse_plc_code(text):
    tokens = str(text or "").replace(",", " ").split()
    if len(tokens) != 5:
        return None
    try:
        return tuple(int(token, 16) & 0xFFFFFFFF for token in tokens)
    except (TypeError, ValueError):
        try:
            return tuple(int(token) & 0xFFFFFFFF for token in tokens)
        except (TypeError, ValueError):
            return None


def plc_codes_for_object(obj, attrs=None):
    """Build the PLC entry list for *obj* from its occupied KCL materials.

    Material ``plc_codes`` values are placed at the same compact attribute
    indices assigned by :func:`material_attribute_map`.  Missing rows are
    filled with zero codes up to the highest attribute index used by the mesh.
    """
    if obj is None:
        raise KclExportError("No KCL mesh for PLC export")
    _slot_attrs, material_attrs = material_attribute_map(obj)
    codes = []
    for material, attr in material_attrs.items():
        while len(codes) <= attr:
            codes.append(_ZERO_PLC_CODE)
        raw_code = material.get("plc_codes") if hasattr(material, "get") else None
        if raw_code:
            code = _parse_plc_code(raw_code)
            if code is not None:
                codes[attr] = code
    max_index = len(codes) - 1
    for value in attrs or ():
        try:
            max_index = max(max_index, int(value))
        except (TypeError, ValueError):
            pass
    if attrs is None:
        mesh = getattr(obj, "data", None)
        if mesh is not None and len(mesh.polygons):
            polymat = np.empty(len(mesh.polygons), np.int32)
            mesh.polygons.foreach_get("material_index", polymat)
            for value in _attribute_of(obj, mesh, polymat):
                max_index = max(max_index, int(value))
    while len(codes) <= max_index:
        codes.append(_ZERO_PLC_CODE)
    return codes


def export_plc(filepath, obj, attrs=None, report=None):
    """Write one PLC file for the KCL mesh object(s)."""
    if isinstance(obj, (list, tuple)):
        objects = list(obj)
    else:
        objects = [obj] if obj is not None else []
    if not objects:
        raise KclExportError("No KCL mesh for PLC export")
    codes = plc_codes_for_object(
        objects[0], attrs if len(objects) == 1 else None)
    for extra in objects[1:]:
        extra_codes = plc_codes_for_object(extra, None)
        if len(extra_codes) > len(codes):
            codes.extend([_ZERO_PLC_CODE] * (len(extra_codes) - len(codes)))
        for index, code in enumerate(extra_codes):
            if code != _ZERO_PLC_CODE:
                codes[index] = code
    blob = kcl.write_plc(codes)
    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            raise KclExportError(
                f"Cannot create the PLC folder: {exc}") from exc
    try:
        with open(filepath, "wb") as handle:
            handle.write(blob)
    except OSError as exc:
        raise KclExportError(
            f"Cannot write '{filepath}': {exc}") from exc
    if report:
        report({"INFO"}, f"Wrote {len(codes)} PLC entries ({len(blob)} bytes) to "
                         f"{os.path.basename(filepath)}")
    return len(codes)


def export_kcl_for_objects(context, objs, filepath, scale=100.0,
                           apply_modifiers=True, report=None):
    """Export explicit KCL mesh objects to one KCL file."""
    objs = list(objs or ())
    if not objs:
        raise KclExportError(KCL_NO_MESH_ERROR)
    depsgraph = context.evaluated_depsgraph_get()
    tris, attrs = [], []
    template = None
    thickness = None
    for obj in objs:
        if thickness is None:
            thickness = bc.kcl_thickness_value(obj)
        eval_obj = obj.evaluated_get(depsgraph) if apply_modifiers else obj
        mesh = eval_obj.to_mesh() if apply_modifiers else obj.data
        try:
            mesh.calc_loop_triangles()
            nt = len(mesh.loop_triangles)
            if nt == 0:
                continue
            vidx = np.empty(nt * 3, np.int32)
            mesh.loop_triangles.foreach_get("vertices", vidx)
            pidx = np.empty(nt, np.int32)
            mesh.loop_triangles.foreach_get("polygon_index", pidx)
            co = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", co)
            mat = np.array(obj.matrix_world, np.float64)
            co = co.reshape(-1, 3).astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]
            co = co @ bc.C_INV[:3, :3].T * scale
            tri_block = co[vidx].reshape(-1, 3, 3)
            polymat = np.empty(len(mesh.polygons), np.int32)
            mesh.polygons.foreach_get("material_index", polymat)
            attr_block = _attribute_of(obj, mesh, polymat)[pidx]
            tris.append(tri_block)
            attrs.append(attr_block)
        finally:
            if apply_modifiers:
                eval_obj.to_mesh_clear()
        if template is None and "kcl_area_min" in obj:
            template = kcl.KclData()
            template.area_min = bc.kcl_area_min_value(obj)
            template.area_size = bc.kcl_area_size_value(obj)
            template.block_shift = bc.kcl_block_shift_value(obj)
            template.thickness = thickness
    if not tris:
        raise KclExportError("The selected meshes contain no faces")
    tris = np.concatenate(tris)
    attrs = np.concatenate(attrs)
    blob = kcl.write(tris, attrs, template, thickness=thickness)
    parent = os.path.dirname(os.path.abspath(filepath))
    if parent:
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            raise KclExportError(
                f"Cannot create the KCL folder: {exc}") from exc
    try:
        with open(filepath, "wb") as f:
            f.write(blob)
    except OSError as exc:
        raise KclExportError(
            f"Cannot write '{filepath}': {exc}") from exc
    bc.remember_export(objs[0], "kcl", filepath)
    if report:
        report({"INFO"}, f"Wrote {len(tris)} collision triangles ({len(blob)} bytes) to "
                         f"{os.path.basename(filepath)}")
    return [int(value) for value in np.unique(attrs)]


def export_kcl(context, filepath, scale=100.0, use_selection=True,
               apply_modifiers=True, report=None):
    objs, valid = kcl_export_objects(context, use_selection)
    if not valid:
        raise KclExportError(KCL_NO_MESH_ERROR)
    return export_kcl_for_objects(
        context, objs, filepath, scale=scale,
        apply_modifiers=apply_modifiers, report=report)
