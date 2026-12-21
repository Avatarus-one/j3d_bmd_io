"""Shared helpers for the Blender import / export operators."""

import json
import math
import os
from dataclasses import dataclass

import numpy as np
import bpy
from bpy.props import (BoolProperty, BoolVectorProperty, CollectionProperty,
                       EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, IntVectorProperty, PointerProperty,
                       StringProperty)
from bpy.types import PropertyGroup

from .j3d import gx_texture as gx
from .j3d import gx2_texture as gx2
from .j3d import material as mat3


_AUTO_ARM = object()


def context_model_object(context):
    """The active armature/mesh, or the first selected one."""
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type in {"ARMATURE", "MESH"}:
        return obj
    for obj in getattr(context, "selected_objects", ()) or ():
        if obj.type in {"ARMATURE", "MESH"}:
            return obj
    return None


# Single custom property storing model-level BMD metadata (JSON):
#   {"target": "GC"|"WiiU", "material_version": "MAT3"|"MAT4", "folder": "bmdr"}
BMD_MODEL_PROP = "bmd_settings"
KCL_MODEL_PROP = "kcl_settings"

# Keys written by the BMD importer/exporter.  ``bmd_vtx`` and
# ``j3d_animations`` are intentionally absent: older builds created those
# empty groups on every object, so they are not proof that an object is BMD.
BMD_ARMATURE_KEYS = frozenset({
    "bmd_bone_names", "bmd_vtx_formats", "bmd_inf_flags",
    "bmd_sub_version", "bmd_scale", "bmd_bone_axis", "bmd_textures",
    "bmd_texture_keys", BMD_MODEL_PROP,
})
BMD_MESH_KEYS = frozenset({
    "bmd_shape_nodes",
})
# Last datablock name seen by the add-on.  It is copied with the material, so a
# name mismatch also reveals a copy while still preserving duplicate internal
# names on import (foo, foo.001, ...).
MATERIAL_LAST_NAME_PROP = "bmd_last_name"
# Original datablock name recorded on copies made for another model.
MATERIAL_COPY_OF_PROP = "bmd_copy_of"


def bmd_scale_value(obj):
    """Return the stored BMD scale, or None for a custom object."""
    if obj is None:
        return None

    raw = obj.get("bmd_scale")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass

    return None


def bmd_convert_units_value(obj):
    """Return a custom object's remembered Convert Units value, or None."""
    if obj is None:
        return None

    raw = obj.get("bmd_convert_units")
    if raw is not None:
        return bool(raw)

    return None


def _bmd_scale_get(self):
    try:
        return float(self.get("bmd_scale", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _bmd_convert_units_get(self):
    raw = self.get("bmd_convert_units")
    return True if raw is None else bool(raw)


_BROADCASTING_EXPORT_SETTING = False


def _export_setting_model_for_object(obj):
    if obj is None:
        return None
    if obj.type == "MESH":
        if is_kcl_object(obj):
            return obj
        arm = target_armature(obj)
        if arm is not None and is_bmd_object(arm):
            return arm
        return obj if is_bmd_object(obj) else None
    if obj.type == "ARMATURE" and is_bmd_object(obj):
        return obj
    return None


def _export_selected_targets(source, any_kind=False):
    """Export Settings owners selected with *source* (active model read/write).

    Returns [] when *source* is not the active/selected export target.
    """
    if source is None or getattr(source, "type", None) not in {"MESH", "ARMATURE"}:
        return []
    source_is_kcl = bool(source.type == "MESH" and is_kcl_object(source))
    if not source_is_kcl and not is_bmd_object(source):
        return []
    context = bpy.context
    targets = []

    def add(obj):
        if obj is None:
            return
        target = None
        if any_kind:
            if obj.type == "MESH" and is_kcl_object(obj):
                target = obj
            else:
                target = _export_setting_model_for_object(obj)
        elif source_is_kcl:
            if obj.type == "MESH" and is_kcl_object(obj):
                target = obj
        else:
            if obj.type == "MESH" and is_kcl_object(obj):
                return
            target = _export_setting_model_for_object(obj)
            if (target is not None and target.type == "MESH"
                    and is_kcl_object(target)):
                target = None
        if target is not None and all(target != existing for existing in targets):
            targets.append(target)

    add(getattr(context, "active_object", None))
    for obj in getattr(context, "selected_objects", ()) or ():
        add(obj)
    if not any(source == target for target in targets):
        return []
    return targets


def _propagate_export_setting(source, attr, value, kcl_only=False, any_kind=False):
    global _BROADCASTING_EXPORT_SETTING
    if _BROADCASTING_EXPORT_SETTING:
        return
    targets = _export_selected_targets(source, any_kind=any_kind)
    if len(targets) <= 1:
        return
    previous = _BROADCASTING_EXPORT_SETTING
    _BROADCASTING_EXPORT_SETTING = True
    try:
        for target in targets:
            if target == source:
                continue
            if kcl_only and not (target.type == "MESH" and is_kcl_object(target)):
                continue
            try:
                setattr(target, attr, value)
            except Exception:
                pass
    finally:
        _BROADCASTING_EXPORT_SETTING = previous


def _vertex_format_owner(settings):
    try:
        pointer = settings.as_pointer()
    except Exception:
        pointer = None
    context = bpy.context
    candidates = []
    active = getattr(context, "active_object", None)
    if active is not None:
        candidates.append(active)
    candidates.extend(list(getattr(context, "selected_objects", ()) or ()))
    extra = []
    for obj in candidates:
        if getattr(obj, "type", None) == "MESH":
            arm = target_armature(obj)
            if arm is not None:
                extra.append(arm)
    candidates.extend(extra)
    seen = set()
    for obj in candidates:
        key = obj.name
        if key in seen:
            continue
        seen.add(key)
        try:
            candidate = getattr(obj, "bmd_vtx", None)
        except Exception:
            continue
        if candidate is None:
            continue
        try:
            if pointer is not None and candidate.as_pointer() == pointer:
                return obj
            if candidate == settings:
                return obj
        except Exception:
            continue
    return None


def _propagate_vertex_format(settings, prop, value):
    global _BROADCASTING_EXPORT_SETTING
    if _BROADCASTING_EXPORT_SETTING:
        return
    source = _vertex_format_owner(settings)
    if source is None:
        return
    targets = _export_selected_targets(source)
    if len(targets) <= 1:
        return
    previous = _BROADCASTING_EXPORT_SETTING
    _BROADCASTING_EXPORT_SETTING = True
    try:
        for target in targets:
            if target == source:
                continue
            try:
                target_settings = ensure_vertex_formats(
                    target, read_only=False)
            except Exception:
                target_settings = None
            if target_settings is None:
                continue
            try:
                if getattr(target_settings, prop, None) != value:
                    setattr(target_settings, prop, value)
            except Exception:
                pass
    finally:
        _BROADCASTING_EXPORT_SETTING = previous


def _make_vertex_format_update(prop_name):
    def update(self, _context):
        _propagate_vertex_format(self, prop_name, getattr(self, prop_name))
    return update


def _bmd_convert_units_set(self, value):
    before = _bmd_convert_units_get(self)
    _store_convert_units(self, value)
    after = _bmd_convert_units_get(self)
    if before != after and is_kcl_object(self) and "kcl_source" not in self:
        from . import kcl_export
        kcl_export.rescale_kcl_area_for_units(self, before, after)
    if bmd_scale_value(self) is None and not is_kcl_object(self):
        _propagate_export_setting(self, "bmd_convert_units", bool(value))


def kcl_thickness_value(obj):
    """Return the KCL prism thickness stored on an object."""
    if obj is None:
        return 1.0
    try:
        value = float(obj.get("kcl_thickness", 1.0))
    except (TypeError, ValueError):
        return 1.0
    return value if math.isfinite(value) and value >= 0.0 else 1.0


def _kcl_thickness_get(self):
    return kcl_thickness_value(self)


def _kcl_thickness_set(self, value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return
    if not math.isfinite(value):
        return
    self["kcl_thickness"] = max(0.0, value)


def kcl_area_min_value(obj):
    """Return raw KCL area minimum coordinates (J3D units)."""
    if obj is None:
        return (0.0, 0.0, 0.0)
    try:
        raw = list(obj.get("kcl_area_min", (0.0, 0.0, 0.0)))[:3]
        values = [float(v) for v in raw]
    except (TypeError, ValueError):
        return (0.0, 0.0, 0.0)
    while len(values) < 3:
        values.append(0.0)
    return tuple(values)


KCL_MIN_AREA_EXP = 2
KCL_MAX_AREA_EXP = 20
KCL_AREA_SIZE_VALUES = tuple(1 << exp
                             for exp in range(KCL_MIN_AREA_EXP,
                                              KCL_MAX_AREA_EXP + 1))
KCL_AREA_SIZE_ITEMS = tuple(
    (str(value), str(value),
     f"{value} KCL units (2^{exp})")
    for exp, value in enumerate(KCL_AREA_SIZE_VALUES, KCL_MIN_AREA_EXP))


def _normalize_kcl_area_size(raw):
    try:
        raw = list(raw)[:3]
    except TypeError:
        raw = [KCL_AREA_SIZE_VALUES[0]] * 3
    values = []
    for item in raw:
        try:
            value = max(1, int(round(float(item))))
        except (TypeError, ValueError):
            value = 1
        if value & (value - 1):
            value = 1 << (value - 1).bit_length()
        values.append(max(KCL_AREA_SIZE_VALUES[0],
                          min(KCL_AREA_SIZE_VALUES[-1], value)))
    while len(values) < 3:
        values.append(KCL_AREA_SIZE_VALUES[0])
    return tuple(values)


def kcl_area_size_value(obj):
    """Return raw KCL area sizes, normalised to powers of two."""
    if obj is None:
        return (1, 1, 1)
    try:
        raw = obj.get("kcl_area_size", (1, 1, 1))
    except Exception:
        raw = (1, 1, 1)
    return _normalize_kcl_area_size(raw)


def kcl_block_shift_value(obj):
    if obj is None:
        return 13
    try:
        return max(KCL_MIN_AREA_EXP,
                   min(KCL_MAX_AREA_EXP,
                       int(obj.get("kcl_block_shift", 13))))
    except (TypeError, ValueError):
        return 13


def _clamp_kcl_block_shift(obj):
    sizes = kcl_area_size_value(obj)
    max_shift = max(KCL_MIN_AREA_EXP,
                    min(len(bin(size)) - 3 for size in sizes))
    shift = min(kcl_block_shift_value(obj), max_shift)
    obj["kcl_block_shift"] = shift
    return shift


def kcl_visualize_area_value(obj):
    if obj is None:
        return False
    try:
        return bool(obj.get("kcl_visualize_area", False))
    except Exception:
        return False


def _notify_kcl_area_changed(obj):
    try:
        from . import kcl_export
        kcl_export.update_kcl_area_visual(obj)
    except Exception:
        pass


def _kcl_area_min_get(self):
    return kcl_area_min_value(self)


def _kcl_area_min_set(self, value):
    try:
        values = [float(v) for v in list(value)[:3]]
    except (TypeError, ValueError):
        return
    while len(values) < 3:
        values.append(0.0)
    self["kcl_area_min"] = values
    _notify_kcl_area_changed(self)


def _kcl_area_size_get(self):
    return kcl_area_size_value(self)


def _kcl_area_size_set(self, value):
    try:
        raw = list(value)[:3]
    except (TypeError, ValueError):
        return
    self["kcl_area_size"] = list(_normalize_kcl_area_size(raw))
    _clamp_kcl_block_shift(self)
    _notify_kcl_area_changed(self)


def _kcl_area_size_from_enum(value):
    if isinstance(value, int):
        if not 0 <= value < len(KCL_AREA_SIZE_VALUES):
            return None
        return KCL_AREA_SIZE_VALUES[value]
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size in KCL_AREA_SIZE_VALUES else None


def _make_kcl_area_axis_get(index):
    def getter(self):
        size = kcl_area_size_value(self)[index]
        try:
            return KCL_AREA_SIZE_VALUES.index(size)
        except ValueError:
            return 0
    return getter


def _make_kcl_area_axis_set(index):
    def setter(self, value):
        size = _kcl_area_size_from_enum(value)
        if size is None:
            return
        values = list(kcl_area_size_value(self))
        values[index] = size
        self["kcl_area_size"] = values
        _clamp_kcl_block_shift(self)
        _notify_kcl_area_changed(self)
    return setter


def _kcl_block_shift_get(self):
    return kcl_block_shift_value(self)


def _kcl_block_shift_set(self, value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return
    self["kcl_block_shift"] = max(KCL_MIN_AREA_EXP,
                                  min(KCL_MAX_AREA_EXP, value))


def _kcl_block_size_items(self, context):
    max_size = min(kcl_area_size_value(self)) if self is not None else \
        KCL_AREA_SIZE_VALUES[-1]
    items = []
    for exp in range(KCL_MIN_AREA_EXP, KCL_MAX_AREA_EXP + 1):
        value = 1 << exp
        if value > max_size:
            break
        items.append((str(value), str(value),
                      f"Root octree block size {value} KCL units (2^{exp})"))
    return items or [("4", "4", "Root octree block size 4 KCL units (2^2)")]


def _kcl_block_size_get(self):
    items = _kcl_block_size_items(self, None)
    current = str(1 << kcl_block_shift_value(self))
    for index, item in enumerate(items):
        if str(item[0]) == current:
            return index
    return max(0, len(items) - 1)


def _kcl_block_size_set(self, value):
    items = _kcl_block_size_items(self, None)
    if isinstance(value, int):
        if not 0 <= value < len(items):
            return
        size = int(items[value][0])
    else:
        try:
            size = int(value)
        except (TypeError, ValueError):
            return
        if str(size) not in {str(item[0]) for item in items}:
            return
    if size not in KCL_AREA_SIZE_VALUES or size > min(kcl_area_size_value(self)):
        return
    self["kcl_block_shift"] = size.bit_length() - 1


def _kcl_visualize_area_get(self):
    return kcl_visualize_area_value(self)


def _kcl_visualize_area_set(self, value):
    value = bool(value)
    self["kcl_visualize_area"] = value
    _notify_kcl_area_changed(self)
    if is_kcl_object(self):
        _propagate_export_setting(
            self, "kcl_visualize_area", value, kcl_only=True)


def _bmd_string_get(name):
    def getter(self):
        value = self.get(name)
        return "" if value is None else str(value)

    return getter


def _bmd_int_get(name):
    def getter(self):
        try:
            return int(self.get(name, 0))
        except (TypeError, ValueError):
            return 0

    return getter


def _has_bmd_texture_list(obj):
    if "bmd_texture_list" not in obj:
        return False

    try:
        return len(obj.bmd_texture_list) > 0
    except Exception:
        return False


def _has_loaded_vertex_formats(obj):
    if "bmd_vtx" not in obj:
        return False

    try:
        return bool(obj.bmd_vtx.loaded)
    except Exception:
        return False


def is_bmd_armature(obj):
    """True for armatures that carry BMD data written by this add-on."""
    if obj is None or obj.type != "ARMATURE":
        return False

    if bmd_scale_value(obj) is not None:
        return True

    if any(key in obj for key in BMD_ARMATURE_KEYS):
        return True

    if _has_loaded_vertex_formats(obj):
        return True

    return _has_bmd_texture_list(obj)


def is_bmd_mesh(obj):
    """True for meshes that are part of a BMD model.

    A mesh is BMD when it carries BMD metadata itself or is deformed by a BMD
    armature.  An empty ``bmd_vtx``/``j3d_animations`` group left by an older
    build is not enough; a ``bmd_vtx`` group that was actually initialized is.
    """
    if obj is None or obj.type != "MESH":
        return False

    if bmd_scale_value(obj) is not None:
        return True

    if any(key in obj for key in BMD_MESH_KEYS):
        return True

    if _has_loaded_vertex_formats(obj):
        return True

    mesh = obj.data

    if mesh is not None:
        if "bmd_normal_meta" in mesh:
            return True

        if mesh.attributes.get("bmd_node") is not None:
            return True

    arm = target_armature(obj)
    return arm is not None and is_bmd_armature(arm)


def is_bmd_object(obj):
    """True when *obj* is an imported or explicitly initialized BMD model."""
    if obj is None:
        return False

    if obj.type == "ARMATURE":
        return is_bmd_armature(obj)

    if obj.type == "MESH":
        return is_bmd_mesh(obj)

    return False


def is_kcl_object(obj):
    """True when *obj* is an imported or explicitly initialized KCL mesh."""
    if obj is None or obj.type != "MESH":
        return False

    return ("kcl_source" in obj or "kcl_thickness" in obj
            or "kcl_area_min" in obj or KCL_MODEL_PROP in obj)


def is_bmd_material(mat):
    """True when a material carries the add-on's BMD metadata."""
    if mat is None:
        return False
    # Materials from the removed simple-preview creation are ordinary custom
    # materials now, even if an older scene stored MAT3 metadata on them.
    if mat.get("bmd_simple"):
        return False
    return any(key in mat for key in (
        "bmd_material", "bmd_name", "bmd_shader_active"))


def material_preview_supported(material):
    """True when material-animation previews support *material*."""
    return is_bmd_material(material)


def is_bmd_image(image):
    """True when an image carries BMD metadata or is in a BMD texture list."""
    if image is None:
        return False

    for key in image.keys():
        if str(key).startswith("bmd_"):
            return True

    for obj in bpy.data.objects:
        if obj.type not in {"MESH", "ARMATURE"} or not is_bmd_object(obj):
            continue

        try:
            for slot in obj.bmd_texture_list:
                if slot.image == image:
                    return True
        except Exception:
            pass

    return False


def _store_convert_units(obj, value):
    if obj is None:
        return

    if is_kcl_object(obj) and "kcl_source" in obj:
        return

    if bmd_scale_value(obj) is not None:
        return

    obj["bmd_convert_units"] = bool(value)


def remember_convert_units(context, value, obj=None):
    """Store the last Convert Units choice on a custom mesh/armature.

    Imported models use ``bmd_scale`` and are left untouched.  A BMD model
    keeps one value on its armature; standalone custom meshes keep it on the
    mesh.  ``context`` is kept for call-site symmetry; nothing is stored on the
    scene.
    """
    if obj is None:
        return

    if obj.type == "MESH":
        if is_kcl_object(obj):
            _store_convert_units(obj, value)
            return

        arm = target_armature(obj)

        if arm is not None:
            _store_convert_units(arm, value)
        else:
            _store_convert_units(obj, value)
    elif obj.type == "ARMATURE":
        _store_convert_units(obj, value)


def saved_convert_units(context, obj=_AUTO_ARM):
    """Convert Units default for a model.

    A mesh/armature with ``bmd_scale`` uses that imported value.  For a custom
    model, BLK/BLS read the armature's stored ``bmd_convert_units``; a
    standalone mesh uses its own value.  Default is True.
    """
    if obj is _AUTO_ARM:
        obj = context_model_object(context)
    candidates = []
    if obj is not None:
        candidates.append(obj)
        if getattr(obj, "type", None) == "MESH":
            arm = target_armature(obj)
            if arm is not None and arm is not obj:
                candidates.append(arm)
    stored = None
    for candidate in candidates:
        if is_kcl_object(candidate) and "kcl_source" in candidate:
            kcl_scale = candidate.get("kcl_scale")

            if kcl_scale is not None:
                try:
                    return abs(float(kcl_scale) - 1.0) > 1e-6
                except (TypeError, ValueError):
                    pass

        scale = bmd_scale_value(candidate)
        if scale is not None:
            return abs(float(scale) - 1.0) > 1e-6

        if stored is None:
            value = bmd_convert_units_value(candidate)
            if value is not None:
                stored = value
    return True if stored is None else stored


VERTEX_FORMAT_ITEMS = [
    ("F32", "Float32", "Write as float32"),
    ("S16", "s16", "Write as signed 16-bit"),
]


# These are export settings shown in the J3D sidebar, not animatable scene
# parameters: options=set() removes "Insert Keyframe" from their context menu.
class BMD_VertexFormatSettings(PropertyGroup):
    """Per-model vertex formats shown in the 3D View BMD panel."""

    loaded: BoolProperty(default=False, options=set())
    position_format: EnumProperty(
        name="Positions", items=VERTEX_FORMAT_ITEMS, default="F32",
        update=_make_vertex_format_update("position_format"), options=set())
    position_frac: IntProperty(
        name="Fraction", default=6, min=0, max=15,
        description="Fraction bits for 16-bit positions",
        update=_make_vertex_format_update("position_frac"), options=set())
    normal_format: EnumProperty(
        name="Normals", items=VERTEX_FORMAT_ITEMS, default="F32",
        update=_make_vertex_format_update("normal_format"), options=set())
    normal_frac: IntProperty(
        name="Fraction", default=14, min=0, max=15,
        description="Fraction bits for 16-bit normals",
        update=_make_vertex_format_update("normal_frac"), options=set())
    uv_format: EnumProperty(
        name="UVs", items=VERTEX_FORMAT_ITEMS, default="F32",
        update=_make_vertex_format_update("uv_format"), options=set())
    uv_frac: IntProperty(
        name="Fraction", default=14, min=0, max=15,
        description="Fraction bits for 16-bit UVs",
        update=_make_vertex_format_update("uv_frac"), options=set())


def vertex_format_choice(fmt, default_frac):
    if not fmt:
        return "F32", default_frac
    _components, typ, frac = fmt
    if typ == 3:
        return "S16", int(frac)
    return "F32", default_frac


def apply_vertex_formats(obj, formats):
    """Copy imported BMD ``vtx_formats`` into the object's format settings."""
    global _BROADCASTING_EXPORT_SETTING
    settings = getattr(obj, "bmd_vtx", None)
    if settings is None:
        return None
    table = {}
    for attr, components, typ, frac in formats:
        table[int(attr)] = (int(components), int(typ), int(frac))
    previous = _BROADCASTING_EXPORT_SETTING
    _BROADCASTING_EXPORT_SETTING = True
    try:
        settings.position_format, settings.position_frac = vertex_format_choice(
            table.get(9), 6)
        settings.normal_format, settings.normal_frac = vertex_format_choice(
            table.get(10), 14)
        uv_attr = next((attr for attr in range(13, 21) if attr in table), 13)
        settings.uv_format, settings.uv_frac = vertex_format_choice(
            table.get(uv_attr), 14)
        settings.loaded = True
    finally:
        _BROADCASTING_EXPORT_SETTING = previous
    return settings


def ensure_vertex_formats(obj, read_only=False):
    """Return the object's format settings, initializing them from the import.

    During a panel draw Blender forbids writing ID properties, so ``read_only``
    returns the current values (defaults) without initializing ``loaded`` and
    without creating the group on an object that does not have it yet.
    """
    if read_only and "bmd_vtx" not in obj:
        return None

    settings = getattr(obj, "bmd_vtx", None)
    if settings is None:
        return None
    if not settings.loaded:
        if read_only:
            return settings
        raw = obj.get("bmd_vtx_formats")
        if raw:
            try:
                table = json.loads(raw) if isinstance(raw, str) else raw
                formats = [(int(attr), *value) for attr, value in table.items()]
                apply_vertex_formats(obj, formats)
            except (TypeError, ValueError, AttributeError):
                settings.loaded = True
        else:
            settings.loaded = True
    return settings


def initialize_vertex_formats():
    """Initialize ``bmd_vtx`` on BMD objects imported by an older build.

    Objects without BMD metadata are left untouched; this function must not
    turn every mesh/armature in the file into a J3D object.
    """
    for obj in bpy.data.objects:
        if obj.type not in {"MESH", "ARMATURE"}:
            continue
        if obj.library is not None or obj.override_library is not None:
            continue
        if not is_bmd_object(obj):
            continue

        # A skinned mesh uses the armature's vertex-format settings; only a
        # standalone mesh needs its own bmd_vtx group.
        if obj.type == "MESH":
            arm = target_armature(obj)

            if arm is not None and is_bmd_object(arm):
                continue

        settings = getattr(obj, "bmd_vtx", None)
        if settings is None or settings.loaded:
            continue
        raw = obj.get("bmd_vtx_formats")
        if not raw:
            settings.loaded = True
            continue
        try:
            table = json.loads(raw) if isinstance(raw, str) else raw
            formats = [(int(attr), *value) for attr, value in table.items()]
            apply_vertex_formats(obj, formats)
        except Exception:
            settings.loaded = True


def export_stem(path, fallback=""):
    """File stem of *path*, or *fallback* when the path is empty."""
    if path:
        return os.path.splitext(os.path.basename(str(path)))[0]
    return fallback


_SHARED_EXPORT_KINDS = {"bmd", "kcl"}


def _export_prop(kind, prefix="bmd_last_export"):
    """Property name for the last export path of *kind*.

    BMD and KCL share one field (a model and its collision mesh are exported
    to the same place); BLS keeps its own field.  Animation export remembers
    only its Export Folder, not per-file paths.
    """
    if kind in _SHARED_EXPORT_KINDS:
        return prefix
    return f"{prefix}_{kind}"


def _export_metadata_owner(obj):
    """Object carrying bmd_settings for the shared export path field."""
    if obj is None:
        return None
    if getattr(obj, "type", None) == "MESH":
        arm = target_armature(obj)
        if arm is not None and _bmd_model_data(arm):
            return arm
    return obj


def last_export_path(obj, kind):
    if obj is None:
        return ""
    if kind in _SHARED_EXPORT_KINDS:
        owner = _export_metadata_owner(obj)
        data = _bmd_model_data(owner)
        return str(data.get("bmd_last_export", "") or "")
    return str(obj.get(_export_prop(kind), "") or "")


def last_export_stem(obj, kind):
    return export_stem(last_export_path(obj, kind), "")


def animation_label(action):
    """User-facing animation name for an action."""
    if action is None:
        return ""

    name = action.get("j3d_animation_name")

    if name:
        return str(name)

    source = action.get("bmd_source")

    if source:
        return export_stem(source, action.name)

    return action.name


def animation_label_by_name(action_name):
    action = bpy.data.actions.get(action_name) if action_name else None
    return animation_label(action) if action is not None else str(action_name or "")


def remember_export(obj, kind, filepath):
    if obj is None or not filepath:
        return
    try:
        if kind in _SHARED_EXPORT_KINDS:
            owner = _export_metadata_owner(obj)
            data = _bmd_model_data(owner)
            data["bmd_last_export"] = os.path.abspath(filepath)
            _store_bmd_model_data(owner, data)
        else:
            obj[_export_prop(kind)] = os.path.abspath(filepath)
        if getattr(obj, "type", None) == "MESH":
            scene = getattr(bpy.context, "scene", None)
            if scene is not None:
                scene[_export_prop(kind, "bmd_last_export_mesh")] = obj.name
    except Exception:
        pass


def last_export_mesh(kind):
    """The mesh used by the last export of *kind*, if it still exists."""
    scene = getattr(bpy.context, "scene", None)
    if scene is not None:
        name = scene.get(_export_prop(kind, "bmd_last_export_mesh"))
        if name:
            obj = bpy.data.objects.get(str(name))
            if obj is not None and obj.type == "MESH":
                return obj
    if kind in _SHARED_EXPORT_KINDS:
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            owner = _export_metadata_owner(obj)
            if str(_bmd_model_data(owner).get("bmd_last_export", "") or ""):
                return obj
        return None
    key = _export_prop(kind)
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.get(key):
            return obj
    return None


def first_scene_mesh(context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return None
    return next((o for o in scene.objects if o.type == "MESH"), None)


def export_target_mesh(context, kind):
    """Mesh for export defaults.

    Priority: the selected mesh (or the selected armature's mesh), then the
    mesh used by the last export of this format, then the first mesh in the
    scene.
    """
    active = getattr(context, "active_object", None)
    arm = active if active is not None and active.type == "ARMATURE" else None
    if arm is None:
        arm = next((o for o in getattr(context, "selected_objects", ()) or ()
                    if o.type == "ARMATURE"), None)
    mesh = model_mesh(context, arm)
    if mesh is not None:
        return mesh
    mesh = last_export_mesh(kind)
    if mesh is not None:
        return mesh
    return first_scene_mesh(context)


@dataclass(frozen=True)
class TargetCandidate:
    """One object that can receive an imported animation.

    ``object`` is what the dialog shows (and what the user selects).
    ``target`` is what actually receives the data (an armature for BCK, a mesh
    for BLK, ...).  ``capacity`` is the number of joints/keys available.
    ``data`` is an optional format-specific payload (for example the BLS path
    of a mesh) that can be reused without parsing the file again.
    """

    object: object
    target: object
    capacity: int
    data: object = None


def target_priority(required, candidate):
    """Return the candidate's priority for *required* units, or None.

    An exact capacity is the best match.  A larger capacity is allowed, but
    the priority drops with the difference; a smaller capacity cannot hold the
    animation and is skipped.
    """
    if required <= 0 or required > candidate.capacity:
        return None

    difference = candidate.capacity - required
    return 1.0 / (1.0 + difference)


def find_best_target(required, candidates):
    """Return the highest-priority candidate for *required*, or None.

    Ties keep the first candidate, so callers can put the selected object
    first to make it win against equivalent objects.
    """
    best = None
    best_priority = -1.0

    for candidate in candidates:
        value = target_priority(required, candidate)
        if value is not None and value > best_priority:
            best = candidate
            best_priority = value

    return best


def assign_targets(items, candidates):
    """Assign ``(key, required)`` items to their best candidates.

    ``candidates`` can be collected once and reused for a whole batch; this is
    the entry point for a future multi-file import that distributes animations
    across meshes automatically.
    """
    return [
        (key, find_best_target(required, candidates))
        for key, required in items
    ]


def export_model_objects(context, use_selection=True):
    """Return ``(armature, meshes)`` for a BMD export."""
    objs = (context.selected_objects if use_selection
            else [o for o in context.scene.objects if o.visible_get()])
    meshes = [o for o in objs if o.type == "MESH"]
    meshes.sort(key=lambda o: (o.get("bmd_shape_index", 1e9),
                               o.get("bmd_order", 1e9), o.name))
    armatures = [o for o in objs if o.type == "ARMATURE"]
    for mesh in meshes:
        arm = target_armature(mesh)
        if arm is not None and arm not in armatures:
            armatures.append(arm)
    arm = armatures[0] if len(armatures) == 1 else None
    return arm, meshes


BMD_NO_MESH_ERROR = (
    "No mesh objects to export (select the meshes, or disable "
    "'Selected Only'). Initialize custom meshes as BMD first.")


def bmd_export_objects(context, use_selection=True):
    """Return ``(armatures, meshes, valid)`` for a BMD export.

    Only BMD armatures and meshes deformed by them are accepted.  With
    ``use_selection`` every selected object must belong to that model; an
    unrelated selection makes the export invalid.  Without it, all BMD models
    in the scene are collected and unrelated meshes are skipped.
    """
    scene = getattr(context, "scene", None)
    selected = list(getattr(context, "selected_objects", ()) or ())

    if use_selection:
        if not selected:
            return [], [], False

        meshes = []
        selected_meshes = set()
        selected_armatures = []
        valid = True

        for obj in selected:
            if obj.type == "ARMATURE":
                if is_bmd_object(obj):
                    if obj not in selected_armatures:
                        selected_armatures.append(obj)
                else:
                    valid = False
            elif obj.type == "MESH":
                arm = target_armature(obj)

                if (is_bmd_object(obj) and arm is not None
                        and is_bmd_object(arm)):
                    if obj not in selected_meshes:
                        meshes.append(obj)
                        selected_meshes.add(obj)
                else:
                    valid = False
            else:
                valid = False

        if scene is not None:
            for arm in selected_armatures:
                for obj in scene.objects:
                    if (obj.type == "MESH" and obj not in selected_meshes
                            and target_armature(obj) is arm
                            and is_bmd_object(obj)):
                        meshes.append(obj)
                        selected_meshes.add(obj)
    else:
        valid = True
        meshes = []
        selected_meshes = set()

        if scene is not None:
            for obj in scene.objects:
                if (obj.type != "MESH" or not obj.visible_get()
                        or not is_bmd_object(obj)):
                    continue

                arm = target_armature(obj)

                if arm is not None and is_bmd_object(arm):
                    meshes.append(obj)
                    selected_meshes.add(obj)

    armatures = []

    for mesh in meshes:
        arm = target_armature(mesh)

        if arm is not None and arm not in armatures:
            armatures.append(arm)

    if use_selection:
        for arm in selected_armatures:
            if arm not in armatures:
                armatures.append(arm)

    if not valid or not meshes or not armatures:
        return [], [], False

    meshes.sort(key=lambda o: (o.get("bmd_shape_index", 1e9),
                               o.get("bmd_order", 1e9), o.name))
    return armatures, meshes, True


def model_mesh(context, owner=None):
    """Selected mesh, or the first mesh deformed by *owner* (an armature)."""
    obj = getattr(context, "active_object", None)
    if obj is not None and obj.type == "MESH":
        return obj
    for selected in getattr(context, "selected_objects", ()) or ():
        if selected.type == "MESH":
            return selected
    if owner is not None:
        for candidate in context.scene.objects:
            if candidate.type == "MESH" and target_armature(candidate) == owner:
                return candidate
    return None

# --- coordinate systems -------------------------------------------------------
# J3D: +Y up, +Z forward.  Blender: +Z up, -Y forward.   p_blender = C @ p_j3d
C = np.array([[1, 0, 0, 0],
              [0, 0, -1, 0],
              [0, 1, 0, 0],
              [0, 0, 0, 1]], dtype=np.float64)
C_INV = C.T.copy()

# Optional bone-frame correction: Blender bones point along their local +Y while
# Maya/J3D skeletons usually run along the joint's +X axis.  v_joint = R_FIX @ v_bone
R_FIX = np.array([[0, 1, 0, 0],
                  [-1, 0, 0, 0],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]], dtype=np.float64)
R_FIX_INV = R_FIX.T.copy()

BONE_AXIS_ITEMS = [
    ("X", "X-forward (nicer bones)", "Bone Y axis follows the joint X axis, as in Maya skeletons"),
    ("NONE", "Joint axes (exact)", "Bone axes are identical to the J3D joint axes"),
]

# Formats the exporter can encode.
EXPORT_FORMAT_ITEMS = [
    ("CMPR", "CMPR",
     "4-bit block compression (DXT1-like); 1-bit transparency. Smallest files."),
    ("RGB5A3", "RGB5A3",
     "16-bit: RGB555 opaque, or RGB444 + 3-bit alpha."),
    ("RGBA32", "RGBA32",
     "32-bit RGBA8888; 8-bit alpha. Largest."),
    ("RGB565", "RGB565",
     "16-bit RGB565, no alpha."),
    ("IA8", "IA8",
     "16-bit grayscale + 8-bit alpha."),
    ("IA4", "IA4",
     "8-bit grayscale + 4-bit alpha."),
    ("I8", "I8",
     "8-bit grayscale, no alpha."),
    ("I4", "I4",
     "4-bit grayscale, no alpha."),
]

# Indexed formats: all are re-encoded from any image with the octree quantizer.
PALETTE_FORMAT_ITEMS = [
    ("C4", "C4", "4-bit indexed, 16 colors (octree-quantized RGBA)."),
    ("C8", "C8", "8-bit indexed, 256 colors (octree-quantized RGBA)."),
    ("C14X2", "C14X2", "14-bit indexed, 16,384 colors (octree-quantized RGBA)."),
]

IMAGE_FORMAT_ITEMS = list(EXPORT_FORMAT_ITEMS + PALETTE_FORMAT_ITEMS)
EXPORT_FORMAT_NAMES = {item[0] for item in EXPORT_FORMAT_ITEMS}
PALETTE_FORMAT_NAMES = {item[0] for item in PALETTE_FORMAT_ITEMS}
ENCODABLE_PALETTE_NAMES = {"C4", "C8", "C14X2"}

FORMAT_ITEMS = list(IMAGE_FORMAT_ITEMS)

PROFILE_ITEMS = [
    ("GC", "GC", "Export to GameCube"),
    ("WiiU", "WiiU", "Export to WiiU"),
]
PROFILE_NAMES = {"GC", "WiiU"}

MATERIAL_VERSION_ITEMS = [
    ("MAT3", "MAT3", "GameCube material chunk version (MAT3)"),
    ("MAT4", "MAT4", "Wii U / TPHD material chunk version (MAT4)"),
]
MATERIAL_VERSION_NAMES = {"MAT3", "MAT4"}


def normalize_material_version(value):
    """Return a supported material chunk version identifier."""
    text = str(value or "").upper()
    return text if text in MATERIAL_VERSION_NAMES else "MAT3"


# Recognised BMD archive subfolder names used by the game resource loaders.
# Twilight Princess / TPHD tags follow dRes_info_c::loadResource.
TP_BMD_FOLDERS = frozenset({
    "bmda", "bmde", "bmdg", "bmdl", "bmdp", "bmdr", "bmdv",
    "bmwe", "bmwr",
})
# The Wind Waker resource loader uses BMD/BDL directory tags instead.
WW_BMD_FOLDERS = frozenset({
    "bmd", "bmdc", "bmdm", "bmds", "bsmd", "bdl", "bdlm", "bdlc", "bdli",
})
BMD_FOLDER_NAMES = (TP_BMD_FOLDERS | WW_BMD_FOLDERS)
BMD_FOLDER_DEFAULT = "bmdr"


def imported_bmd_folder(filepath):
    """Recognised BMD folder name containing *filepath*, or None."""
    if not filepath:
        return None
    try:
        folder = os.path.basename(
            os.path.dirname(os.path.abspath(str(filepath)))).strip()
    except (TypeError, ValueError, OSError):
        return None
    key = folder.casefold()
    return key if key in BMD_FOLDER_NAMES else None


def imported_bmd_archive_dir(filepath):
    """Parent of a recognised BMD folder (the archive folder), or None."""
    if not filepath:
        return None
    try:
        bmd_folder = os.path.dirname(os.path.abspath(str(filepath)))
    except (TypeError, ValueError, OSError):
        return None
    if os.path.basename(bmd_folder).strip().casefold() not in BMD_FOLDER_NAMES:
        return None
    return os.path.dirname(bmd_folder) or None


def _bmd_model_data(obj):
    """Return the decoded combined model metadata dictionary for *obj*."""
    if obj is None:
        return {}
    try:
        raw = obj.get(BMD_MODEL_PROP)
    except Exception:
        return {}
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _store_bmd_model_data(obj, data):
    obj[BMD_MODEL_PROP] = json.dumps(
        data, separators=(",", ":"), sort_keys=True)


def _set_bmd_model_field(obj, key, value):
    data = _bmd_model_data(obj)
    data[key] = value
    _store_bmd_model_data(obj, data)


def _kcl_settings_data(obj):
    """Return the decoded combined KCL metadata dictionary for *obj*."""
    if obj is None:
        return {}
    try:
        raw = obj.get(KCL_MODEL_PROP)
    except Exception:
        return {}
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _store_kcl_settings_data(obj, data):
    obj[KCL_MODEL_PROP] = json.dumps(
        data, separators=(",", ":"), sort_keys=True)


def store_kcl_settings(obj, kcl_dir=None, plc_dir=None):
    """Store KCL import directories in the object's ``kcl_settings``."""
    if obj is None:
        return
    data = _kcl_settings_data(obj)
    for key, value in (("kcl_dir", kcl_dir), ("plc_dir", plc_dir)):
        if value is None:
            continue
        text = str(value).strip()
        if text:
            data[key] = os.path.abspath(os.path.expanduser(text))
        else:
            data.pop(key, None)
    _store_kcl_settings_data(obj, data)


def store_bmd_model_metadata(obj, profile=None, material_version=None,
                             folder=None, archive_dir=None, bti_dir=None,
                             bti_gtx_dir=None, gtx_dir=None, gmx_dir=None,
                             target=None):
    """Store imported BMD model metadata in one combined custom property."""
    if obj is None:
        return
    if target is not None:
        profile = target
    data = _bmd_model_data(obj)
    if profile is not None:
        profile = str(profile)
        if profile in PROFILE_NAMES:
            data["target"] = profile
    if material_version is not None:
        data["material_version"] = normalize_material_version(material_version)
    if folder is not None:
        text = str(folder).strip()
        if text:
            data["folder"] = text
    if archive_dir is not None:
        text = (os.path.abspath(str(archive_dir))
                if str(archive_dir).strip() else "")
        if text:
            data["archive_dir"] = text
    for key, value in (("bti_dir", bti_dir), ("bti_gtx_dir", bti_gtx_dir),
                       ("gtx_dir", gtx_dir), ("gmx_dir", gmx_dir)):
        if value is None:
            continue
        text = os.path.abspath(str(value)) if str(value).strip() else ""
        if text:
            data[key] = text
    _store_bmd_model_data(obj, data)


def bmd_import_archive_dir(obj):
    """Archive folder (parent of the BMD folder) recorded at import time."""
    return str(_bmd_model_data(obj).get("archive_dir") or "")


def bmd_bls_stem(name):
    """Return a BLS name without a ``.bls`` extension or folder."""
    text = str(name or "").strip()
    if not text:
        return ""
    text = os.path.basename(text)
    if text.casefold().endswith(".bls"):
        text = text[:-4]
    return text.strip()


def bmd_bls_name_value(obj):
    """First imported BLS name (without extension) stored on the model."""
    owner = _export_metadata_owner(obj)
    if owner is None:
        return ""
    return bmd_bls_stem(_bmd_model_data(owner).get("bls_name", ""))


def set_bmd_bls_name(obj, name):
    """Store the BLS name without extension in the model's ``bmd_settings``."""
    owner = _export_metadata_owner(obj)
    if owner is None:
        return
    text = bmd_bls_stem(name)
    data = _bmd_model_data(owner)
    old = str(data.get("bls_name", "") or "")
    if text:
        if text == old:
            return
        data["bls_name"] = text
    else:
        if not old and "bls_name" not in data:
            return
        data.pop("bls_name", None)
    _store_bmd_model_data(owner, data)


def resolve_bmd_bls_path(obj):
    """Resolve the stored ``bls_name`` to an existing BLS file, if any."""
    name = bmd_bls_name_value(obj)
    if not name:
        return ""
    filename = name if name.casefold().endswith(".bls") else name + ".bls"
    owner = _export_metadata_owner(obj)
    candidates = []
    archive = bmd_import_archive_dir(owner)
    if archive:
        candidates.append(os.path.join(archive, "bls", filename))
    sources = []
    for source_obj in (owner, obj):
        if source_obj is None:
            continue
        source = str(source_obj.get("bmd_source", "") or "").strip()
        if source and source not in sources:
            sources.append(source)
    for source in sources:
        folder = os.path.dirname(os.path.abspath(source))
        candidates.append(os.path.join(folder, filename))
    seen = set()
    for path in candidates:
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            continue
        seen.add(key)
        if os.path.isfile(path):
            return os.path.abspath(path)
    return ""


def bmd_import_bti_dir(obj):
    """Folder used at import time for the external ``.bti`` textures."""
    return str(_bmd_model_data(obj).get("bti_dir") or "")


def bmd_import_gtx_dir(obj):
    """Folder used at import time for external ``.bti.gtx`` sidecars."""
    return str(_bmd_model_data(obj).get("bti_gtx_dir") or "")


def bmd_import_bmd_gtx_dir(obj):
    """Folder used at import time for the model's ``.bmd.gtx`` sidecar."""
    return str(_bmd_model_data(obj).get("gtx_dir") or "")


def bmd_import_gmx_dir(obj):
    """Folder used at import time for the model's ``.bmd.gmx`` geometry."""
    return str(_bmd_model_data(obj).get("gmx_dir") or "")


def bmd_folder_value(obj):
    """Return the editable BMD folder stored on a model armature."""
    if obj is None:
        return BMD_FOLDER_DEFAULT
    raw = _bmd_model_data(obj).get("folder")
    text = str(raw).strip() if raw is not None else ""
    return text or BMD_FOLDER_DEFAULT


def _bmd_folder_get(self):
    return bmd_folder_value(self)


def _bmd_folder_set(self, value):
    text = str(value or "").strip()
    _set_bmd_model_field(self, "folder", text or BMD_FOLDER_DEFAULT)
    _propagate_export_setting(self, "bmd_folder", bmd_folder_value(self))


def _bmd_model_path(obj, key):
    if obj is None:
        return ""
    return str(_bmd_model_data(obj).get(key) or "")


def _set_bmd_model_path(obj, key, value):
    text = str(value or "").strip()
    data = _bmd_model_data(obj)
    if text:
        text = os.path.abspath(os.path.expanduser(text))
        data[key] = text
    else:
        data.pop(key, None)
    _store_bmd_model_data(obj, data)


def archive_dir_value(obj):
    return _bmd_model_path(obj, "archive_dir")


def gmx_dir_value(obj):
    return _bmd_model_path(obj, "gmx_dir")


def gtx_dir_value(obj):
    return _bmd_model_path(obj, "gtx_dir")


def bti_dir_value(obj):
    return _bmd_model_path(obj, "bti_dir")


def bti_gtx_dir_value(obj):
    return _bmd_model_path(obj, "bti_gtx_dir")


def kcl_dir_value(obj):
    return str(_kcl_settings_data(obj).get("kcl_dir") or "")


def plc_dir_value(obj):
    return str(_kcl_settings_data(obj).get("plc_dir") or "")


def _store_kcl_model_path(obj, key, value):
    text = str(value or "").strip()
    data = _kcl_settings_data(obj)
    if text:
        data[key] = os.path.abspath(os.path.expanduser(text))
    else:
        data.pop(key, None)
    _store_kcl_settings_data(obj, data)


def anim_dir_value(obj):
    return _bmd_model_path(obj, "anim_dir")


def _archive_dir_get(self):
    return archive_dir_value(self)


def _archive_dir_set(self, value):
    _set_bmd_model_path(self, "archive_dir", value)
    _propagate_export_setting(self, "archive_dir", archive_dir_value(self))


def _gmx_dir_get(self):
    return gmx_dir_value(self)


def _gmx_dir_set(self, value):
    _set_bmd_model_path(self, "gmx_dir", value)
    _propagate_export_setting(self, "gmx_dir", gmx_dir_value(self))


def _gtx_dir_get(self):
    return gtx_dir_value(self)


def _gtx_dir_set(self, value):
    _set_bmd_model_path(self, "gtx_dir", value)
    _propagate_export_setting(self, "gtx_dir", gtx_dir_value(self))


def _bti_dir_get(self):
    return bti_dir_value(self)


def _bti_dir_set(self, value):
    _set_bmd_model_path(self, "bti_dir", value)
    _propagate_export_setting(self, "bti_dir", bti_dir_value(self))


def _bti_gtx_dir_get(self):
    return bti_gtx_dir_value(self)


def _bti_gtx_dir_set(self, value):
    _set_bmd_model_path(self, "bti_gtx_dir", value)
    _propagate_export_setting(self, "bti_gtx_dir", bti_gtx_dir_value(self))


def _kcl_dir_get(self):
    return kcl_dir_value(self)


def _kcl_dir_set(self, value):
    _store_kcl_model_path(self, "kcl_dir", value)


def _plc_dir_get(self):
    return plc_dir_value(self)


def _plc_dir_set(self, value):
    _store_kcl_model_path(self, "plc_dir", value)


def _anim_dir_get(self):
    return anim_dir_value(self)


def _anim_dir_set(self, value):
    _set_bmd_model_path(self, "anim_dir", value)
    _propagate_export_setting(self, "anim_dir", anim_dir_value(self))


def _bls_name_get(self):
    return bmd_bls_name_value(self)


def _bls_name_set(self, value):
    set_bmd_bls_name(self, value)
    _propagate_export_setting(self, "bls_name", bmd_bls_name_value(self))


def bmd_material_version_value(obj):
    """Return the MAT chunk version stored on a BMD model armature."""
    if obj is None:
        return "MAT3"
    return normalize_material_version(
        _bmd_model_data(obj).get("material_version"))


def _bmd_material_version_get(self):
    return 1 if bmd_material_version_value(self) == "MAT4" else 0


def _bmd_material_version_set(self, value):
    if isinstance(value, int):
        value = "MAT4" if value == 1 else "MAT3"
    value = normalize_material_version(value)
    _set_bmd_model_field(self, "material_version", value)
    _propagate_export_setting(self, "bmd_material_version", value)


def bmd_profile_value(obj):
    """Return the export target stored on a BMD model."""
    if obj is None:
        return "GC"
    raw = _bmd_model_data(obj).get("target")
    value = str(raw) if raw is not None else "GC"
    return value if value in PROFILE_NAMES else "GC"


def _bmd_profile_get(self):
    value = bmd_profile_value(self)
    return 1 if value == "WiiU" else 0


def _bmd_profile_set(self, value):
    if isinstance(value, int):
        value = "WiiU" if value == 1 else "GC"
    value = str(value)
    if value in PROFILE_NAMES:
        data = _bmd_model_data(self)
        data["target"] = value
        # New/custom models have no imported MAT version yet; WiiU/TPHD
        # defaults to MAT4.  Imported models keep their stored version.
        if value == "WiiU" and "material_version" not in data:
            data["material_version"] = "MAT4"
        _store_bmd_model_data(self, data)
        _propagate_export_setting(self, "bmd_profile", value)


# GX2 format list (UNORM surface format ids used by Gfx2/GX2Texture).
_GX2_FORMAT_DESCRIPTIONS = {
    "R8": "8-bit single-channel; with Channel Map used as grayscale/intensity, "
          "no alpha channel.",
    "R4_G4": "8-bit: two 4-bit channels; used for intensity + alpha masks.",
    "R16": "16-bit single-channel UNORM (R16).",
    "R16_F": "16-bit single-channel float (R16F).",
    "R8_G8": "16-bit: two 8-bit channels (R8 + G8), e.g. intensity + alpha.",
    "R5_G6_B5": "16-bit RGB565, no alpha.",
    "R5_G5_B5_A1": "16-bit: RGB555 + 1-bit alpha.",
    "R4_G4_B4_A4": "16-bit: RGBA4444 with 4-bit alpha.",
    "A1_B5_G5_R5": "16-bit: 1-bit alpha + BGR555.",
    "R16_G16": "32-bit: two 16-bit channels (R16 + G16).",
    "R16_G16_F": "32-bit: two 16-bit float channels (RG16F).",
    "R32": "32-bit single-channel UNORM (R32).",
    "R32_F": "32-bit single-channel float (R32F).",
    "R24_X8": "32-bit: 24-bit UNORM R + 8-bit unused padding.",
    "R11_G11_B10": "32-bit packed unsigned float (R11G11B10F).",
    "R10_G10_B10_A2": "32-bit packed 10/10/10-bit UNORM + 2-bit alpha.",
    "A2_B10_G10_R10": "32-bit packed 2-bit alpha + 10/10/10-bit UNORM.",
    "G8_X24": "32-bit: 8-bit G + 24-bit unused padding.",
    "R32_G32": "64-bit: two 32-bit UNORM channels.",
    "R32_G32_F": "64-bit: two 32-bit float channels.",
    "R8_G8_B8_A8": "32-bit RGBA8888; 8-bit alpha. Largest uncompressed "
                   "colour format.",
    "R16_G16_B16_A16": "64-bit: RGBA16161616 UNORM, 16-bit per channel.",
    "R16_G16_B16_A16_F": "64-bit: half-float RGBA, 16-bit float per channel.",
    "R32_G32_B32_A32": "128-bit: four 32-bit UNORM channels.",
    "R32_G32_B32_A32_F": "128-bit: four 32-bit float channels.",
    "BC1": "4-bit block compression (DXT1/BC1); 1-bit transparency. "
           "Smallest files.",
    "BC2": "8-bit block compression (DXT3/BC2); explicit 4-bit alpha.",
    "BC3": "8-bit block compression (DXT5/BC3); interpolated 8-bit alpha.",
    "BC4": "4-bit single-channel block compression (BC4); grayscale/intensity.",
    "BC5": "8-bit two-channel block compression (BC5); two independent channels.",
}
GX2_FORMAT_ITEMS = [
    (name, name, _GX2_FORMAT_DESCRIPTIONS.get(
        name, f"GX2 surface format {name}"))
    for _format_id, name in sorted(gx2.GX2_FORMAT_NAMES.items())
]
GX2_FORMAT_KEY_BY_ID = {
    int(format_id): name for format_id, name in gx2.GX2_FORMAT_NAMES.items()
}
GX2_FORMAT_ID_BY_KEY = {
    name: int(format_id) for format_id, name in gx2.GX2_FORMAT_NAMES.items()
}

GX2_COMP_MAP_ITEMS = [
    ("RGBA", "RGBA", "RGB from GX2 R/G/B, alpha from A"),
    ("INTENSITY", "Intensity",
     "All channels sample R (GC I4/I8-style intensity mask)"),
    ("INTENSITY_ALPHA", "Intensity + Alpha",
     "RGB sample R, alpha samples G (GC IA4/IA8-style mask)"),
    ("RGB_OPAQUE", "RGB (opaque)", "RGB from GX2 R/G/B, alpha is constant 1"),
    ("CUSTOM", "Custom", "Custom raw comp_map stored on the image"),
]
GX2_COMP_MAP_RAW = {
    "RGBA": 0x00010203,
    "INTENSITY": 0x00000000,
    "INTENSITY_ALPHA": 0x00000001,
    "RGB_OPAQUE": 0x00010205,
}
GX2_COMP_MAP_KEY_BY_RAW = {
    raw: key for key, raw in GX2_COMP_MAP_RAW.items()
}

# Sensible automatic channel mapping for each GX2 surface format. Formats with
# multiple equally valid interpretations keep a manual override (see the UI).
GX2_DEFAULT_CHANNEL_MAPS = {
    "R8": ("INTENSITY", 0x00000000),
    "R4_G4": ("INTENSITY_ALPHA", 0x00000001),
    "R16": ("INTENSITY", 0x00000000),
    "R16_F": ("INTENSITY", 0x00000000),
    "R8_G8": ("INTENSITY_ALPHA", 0x00000001),
    "R5_G6_B5": ("RGB_OPAQUE", 0x00010205),
    "R5_G5_B5_A1": ("RGBA", 0x00010203),
    "R4_G4_B4_A4": ("RGBA", 0x00010203),
    "A1_B5_G5_R5": ("RGBA", 0x00010203),
    "R32": ("INTENSITY", 0x00000000),
    "R32_F": ("INTENSITY", 0x00000000),
    "R16_G16": ("INTENSITY_ALPHA", 0x00000001),
    "R16_G16_F": ("INTENSITY_ALPHA", 0x00000001),
    "R24_X8": ("INTENSITY", 0x00000000),
    "R11_G11_B10": ("RGB_OPAQUE", 0x00010205),
    "R10_G10_B10_A2": ("RGBA", 0x00010203),
    "R8_G8_B8_A8": ("RGBA", 0x00010203),
    "A2_B10_G10_R10": ("RGBA", 0x00010203),
    "G8_X24": ("CUSTOM", 0x01010105),
    "R32_G32": ("INTENSITY_ALPHA", 0x00000001),
    "R32_G32_F": ("INTENSITY_ALPHA", 0x00000001),
    "R16_G16_B16_A16": ("RGBA", 0x00010203),
    "R16_G16_B16_A16_F": ("RGBA", 0x00010203),
    "R32_G32_B32_A32": ("RGBA", 0x00010203),
    "R32_G32_B32_A32_F": ("RGBA", 0x00010203),
    "BC1": ("RGBA", 0x00010203),
    "BC2": ("RGBA", 0x00010203),
    "BC3": ("RGBA", 0x00010203),
    "BC4": ("INTENSITY", 0x00000000),
    "BC5": ("INTENSITY_ALPHA", 0x00000001),
}


def default_gx2_channel_map(format_name):
    """Return ``(preset_key, raw_comp_map)`` for a GX2 format name."""
    return GX2_DEFAULT_CHANNEL_MAPS.get(str(format_name),
                                       ("RGBA", 0x00010203))


def gx2_format_key(raw_format):
    """Return the GX2 format enum key for a full raw format value."""
    low = int(raw_format) & 0xFF
    return GX2_FORMAT_KEY_BY_ID.get(low, "R8_G8_B8_A8")


def gx2_comp_map_key(raw_comp):
    return GX2_COMP_MAP_KEY_BY_RAW.get(int(raw_comp), "CUSTOM")


def gx2_settings_for_gx_format(fmt):
    """Best GX2 (format id, comp_map) equivalent for a GC GX format."""
    fmt = int(fmt)
    if fmt in (gx.I4, gx.I8):
        return gx2.GX2_R8, 0x00000000
    if fmt == gx.IA4:
        return gx2.GX2_R4_G4, 0x00000001
    if fmt == gx.IA8:
        return gx2.GX2_R8_G8, 0x00000001
    if fmt == gx.RGB565:
        return gx2.GX2_R5_G6_B5, 0x00010205
    if fmt == gx.CMPR:
        return gx2.GX2_BC1, 0x00010203
    if fmt in (gx.RGB5A3, gx.RGBA32, gx.C4, gx.C8, gx.C14X2):
        return gx2.GX2_R8_G8_B8_A8, 0x00010203
    return gx2.GX2_R8_G8_B8_A8, 0x00010203


def gx_format_for_gx2(raw_format, raw_comp, fallback=None):
    """Best GC GX format for a GX2 format + comp_map pair."""
    fmt = int(raw_format) & 0xFF
    comp = int(raw_comp)
    if fmt == gx2.GX2_R8:
        return gx.IA8 if comp == 1 else gx.I8
    if fmt == gx2.GX2_R4_G4:
        return gx.IA4 if comp == 1 else gx.I4
    if fmt == gx2.GX2_R8_G8:
        if comp == 0:
            return gx.I8
        return gx.IA8
    if fmt in (gx2.GX2_R16, gx2.GX2_R16_F):
        return gx.I8
    if fmt in (gx2.GX2_R16_G16, gx2.GX2_R16_G16_F):
        return gx.IA8
    if fmt == gx2.GX2_R5_G6_B5:
        return gx.RGB565
    if fmt in (gx2.GX2_R5_G5_B5_A1, gx2.GX2_R4_G4_B4_A4,
               gx2.GX2_A1_B5_G5_R5):
        return gx.RGB5A3
    if fmt == gx2.GX2_BC1:
        return gx.CMPR
    if fmt == gx2.GX2_BC4:
        return gx.I8
    if fmt == gx2.GX2_BC5:
        return gx.IA8
    if comp == 0:
        return gx.I8
    if comp == 1:
        return gx.IA8
    if fmt in (gx2.GX2_R8_G8_B8_A8, gx2.GX2_BC2, gx2.GX2_BC3,
               gx2.GX2_R16_G16_B16_A16,
               gx2.GX2_R16_G16_B16_A16_F):
        return gx.RGBA32
    if fallback is not None and int(fallback) in gx.BLOCK:
        return int(fallback)
    return gx.RGBA32


def ensure_texture_format_settings(texture, profile=None):
    """Fill both GX and GX2 settings on a parsed J3D texture.

    Existing GTX-backed textures keep the real GX2 descriptor values.  For a
    WiiU BMD import, the GC-format field is also set to the closest GX
    equivalent so the GC profile has sensible values; GC imports derive GX2
    defaults from the original GC format.
    """
    fmt = int(getattr(texture, "format", gx.CMPR))
    raw_fmt = getattr(texture, "gx2_format_raw", None)
    comp = getattr(texture, "gx2_comp_map_raw", None)
    if raw_fmt is not None and comp is not None:
        raw_fmt = int(raw_fmt)
        comp = int(comp)
        if profile == "WiiU":
            inverse = gx_format_for_gx2(raw_fmt, comp, fallback=fmt)
            if inverse is not None:
                texture.format = int(inverse)
    else:
        raw_fmt, comp = gx2_settings_for_gx_format(fmt)
    texture.gx2_format_raw = int(raw_fmt)
    texture.gx2_comp_map_raw = int(comp)
    texture.gx2_format = gx2_format_key(raw_fmt)
    texture.gx2_comp_map = gx2_comp_map_key(comp)
    return texture


def detect_bmd_profile(bmd, filepath=None):
    """Choose the initial cosmetic profile for an imported BMD model."""
    textures = getattr(bmd, "textures", ()) or ()
    if any(getattr(t, "external", False) and getattr(t, "external_gtx", False)
           for t in textures):
        return "WiiU"
    if str(getattr(bmd, "material_version", "")) == "MAT4":
        return "WiiU"
    if filepath:
        try:
            from . import gmx_import, gtx_import
            if gtx_import.find_gtx_file(filepath) is not None:
                return "WiiU"
            if gmx_import.find_gmx_file(filepath) is not None:
                return "WiiU"
        except Exception:
            pass
    return "GC"


def image_format_allowed(image, fmt):
    """C4, C8 and C14X2 can be encoded for any image."""
    if fmt not in PALETTE_FORMAT_NAMES:
        return True
    if fmt in ENCODABLE_PALETTE_NAMES:
        return True
    return str(image.get("bmd_orig_format", "")) == fmt

WRAP_ITEMS = [
    ("0", "Clamp", "Clamp to edge"),
    ("1", "Repeat", "Repeat the texture"),
    ("2", "Mirror", "Mirror the texture"),
]
MIN_FILTER_ITEMS = [
    ("0", "Nearest", "Nearest neighbour"),
    ("1", "Linear", "Linear"),
    ("2", "Nearest Mipmap Nearest", "Nearest mipmap, nearest texel"),
    ("3", "Linear Mipmap Nearest", "Nearest mipmap, linear texel"),
    ("4", "Nearest Mipmap Linear", "Linear mipmap, nearest texel"),
    ("5", "Linear Mipmap Linear", "Trilinear"),
]
MAG_FILTER_ITEMS = [
    ("0", "Nearest", "Nearest neighbour"),
    ("1", "Linear", "Linear"),
]

RENDER_ITEMS = [
    (mat3.RENDER_OPAQUE, "Opaque", "Writes color with no blending"),
    (mat3.RENDER_CUTOUT, "Cutout", "Opaque blend with an alpha compare"),
    (mat3.RENDER_TRANSLUCENT, "Translucent", "Standard source-alpha blending"),
    (mat3.RENDER_ADDITIVE, "Additive", "Adds the source color to the framebuffer"),
    (mat3.RENDER_SUBTRACT, "Subtract", "Subtracts the source color from the framebuffer"),
    (mat3.RENDER_REPLACE, "Replace", "Replaces the framebuffer with the source color"),
]

FOG_TYPE_ITEMS = [
    ("0", "None", "Fog is disabled"),
    ("1", "Unknown", "Reserved GX fog type"),
    ("2", "Perspective Linear", "Linear fog for a perspective projection"),
    ("3", "Perspective Exp", "Exponential fog for a perspective projection"),
    ("4", "Perspective Exp2", "Squared exponential fog for a perspective projection"),
    ("5", "Orthographic Linear", "Linear fog for an orthographic projection"),
    ("6", "Orthographic Exp", "Exponential fog for an orthographic projection"),
    ("7", "Orthographic Exp2", "Squared exponential fog for an orthographic projection"),
]
FOG_DEFAULT_ADJUST = (1.0, 1.00390625, 1.01171875, 1.0234375,
                      1.03515625, 1.05078125, 1.0703125, 1.08984375,
                      1.11328125, 1.140625)
FOG_DEFAULT_COLOR = (0.3764705882352941, 0.3764705882352941,
                     0.3764705882352941, 1.0)

INDIRECT_FORMAT_ITEMS = [
    ("0", "High (8 bit)", "Full precision."),
    ("1", "Medium (5 bit)", "Packed channels with less precision."),
    ("2", "Low (4 bit)", "Packed channels with less precision."),
    ("3", "Lowest (3 bit)", "Packed channels with least precision."),
]
INDIRECT_BIAS_ITEMS = [
    ("0", "None", "Do not shift the sampled offset"),
    ("1", "Horizontal", "Shift the horizontal offset by -0.5"),
    ("2", "Vertical", "Shift the vertical offset by -0.5"),
    ("3", "Horizontal + Vertical",
     "Shift the horizontal and vertical offsets by -0.5"),
    ("4", "Depth", "Shift the depth offset by -0.5"),
    ("5", "Horizontal + Depth",
     "Shift the horizontal and depth offsets by -0.5"),
    ("6", "Vertical + Depth",
     "Shift the vertical and depth offsets by -0.5"),
    ("7", "All", "Shift all sampled offsets by -0.5"),
]
# Keep the disabled entry first and the three offset entries next so existing
# .blend files keep their saved enum indices.  The remaining values are the
# GX S-scale (5-7) and T-scale (9-11) forms of the same three matrix slots.
INDIRECT_MATRIX_ITEMS = [
    ("0", "None", "Indirect matrix disabled"),
    ("1", "Matrix 0", "Use indirect matrix 0 as a UV offset"),
    ("2", "Matrix 1", "Use indirect matrix 1 as a UV offset"),
    ("3", "Matrix 2", "Use indirect matrix 2 as a UV offset"),
    ("5", "Matrix 0 (S)", "Scale coordinates by the S sample with matrix 0"),
    ("6", "Matrix 1 (S)", "Scale coordinates by the S sample with matrix 1"),
    ("7", "Matrix 2 (S)", "Scale coordinates by the S sample with matrix 2"),
    ("9", "Matrix 0 (T)", "Scale coordinates by the T sample with matrix 0"),
    ("10", "Matrix 1 (T)", "Scale coordinates by the T sample with matrix 1"),
    ("11", "Matrix 2 (T)", "Scale coordinates by the T sample with matrix 2"),
]
# Dropdown values for active effects.  ``matrix_id`` keeps the full list
# (including None) for old-file compatibility; the editor stores this one.
INDIRECT_MATRIX_CHOICES = [
    ("1", "Matrix 0", "Use indirect matrix 0"),
    ("2", "Matrix 1", "Use indirect matrix 1"),
    ("3", "Matrix 2", "Use indirect matrix 2"),
]
INDIRECT_MATRIX_MODES = ("OFFSET", "S", "T")
INDIRECT_MATRIX_MODE_ITEMS = [
    ("OFFSET", "Offset",
     "Add the matrix result to both texture coordinates"),
    ("S", "S",
     "Scale both coordinates by the sampled S value"),
    ("T", "T",
     "Scale both coordinates by the sampled T value"),
]
# Raw GX IndTexMtxId values: Off (0), offset matrices (1-3),
# S-scale matrices (5-7) and T-scale matrices (9-11).
INDIRECT_ACTIVE_MATRIX_IDS = frozenset((1, 2, 3, 5, 6, 7, 9, 10, 11))


def indirect_matrix_is_active(value):
    """True when *value* is a usable GX IndTexMtxId (not Off)."""
    try:
        return int(value) in INDIRECT_ACTIVE_MATRIX_IDS
    except (TypeError, ValueError):
        return False


def indirect_matrix_mode(value):
    """GX scale mode (``OFFSET``, ``S`` or ``T``) for a raw IndTexMtxId."""
    try:
        raw = int(value)
    except (TypeError, ValueError):
        return "OFFSET"
    if 5 <= raw <= 7:
        return "S"
    if 9 <= raw <= 11:
        return "T"
    return "OFFSET"


def normalize_indirect_matrix_mode(value):
    """Return a supported matrix mode identifier (default ``OFFSET``)."""
    mode = str(value or "OFFSET").upper()
    return mode if mode in INDIRECT_MATRIX_MODES else "OFFSET"


def indirect_matrix_slot(value, default=1):
    """1-based matrix slot (1-3) selected by a raw IndTexMtxId."""
    try:
        raw = int(value)
    except (TypeError, ValueError):
        return default
    if 1 <= raw <= 3:
        return raw
    if 5 <= raw <= 7:
        return raw - 4
    if 9 <= raw <= 11:
        return raw - 8
    return default


def indirect_matrix_id(mode, slot):
    """Raw IndTexMtxId combining a matrix mode with slot 1-3."""
    mode = normalize_indirect_matrix_mode(mode)
    try:
        slot = max(1, min(3, int(slot)))
    except (TypeError, ValueError):
        slot = 1
    if mode == "S":
        return slot + 4
    if mode == "T":
        return slot + 8
    return slot
INDIRECT_SCALE_ITEMS = [
    (str(index), f"{1 << index}x", f"Multiply the sample by {1 << index}")
    for index in range(9)
]
INDIRECT_MATRIX_SCALE_ITEMS = [
    (str(exponent),
     (f"1/{1 << -exponent}x" if exponent < 0
      else ("1x" if exponent == 0 else f"{1 << exponent}x")),
     f"Scale the indirect matrix by 2^{exponent}")
    for exponent in range(-16, 16)
]
INDIRECT_MATRIX_PRESET_ITEMS = [
    ("CUSTOM", "Custom", "Edit the horizontal/vertical coefficients manually"),
    ("IDENTITY", "Identity",
     "Horizontal and vertical pass through unchanged"),
    ("FLIP_S", "Flip Horizontal", "Invert the horizontal direction"),
    ("FLIP_T", "Flip Vertical", "Invert the vertical direction"),
    ("ROTATE90", "Rotate 90°", "Rotate the indirect sample axes"),
    ("ROTATE180", "Rotate 180°", "Invert both directions"),
    ("SWAP", "Swap Axes", "Swap the horizontal and vertical axes"),
]
INDIRECT_STAGE_ITEMS = [
    ("0", "Stage 0", "Indirect stage slot 0"),
    ("1", "Stage 1", "Indirect stage slot 1"),
    ("2", "Stage 2", "Indirect stage slot 2"),
    ("3", "Stage 3", "Indirect stage slot 3"),
]
INDIRECT_TEXMAP_ITEMS = [
    *[(str(index), f"Texture Slot {index}", f"Use texture slot {index}")
      for index in range(8)],
    ("255", "None", "No texture"),
]
INDIRECT_WRAP_ITEMS = [
    ("0", "Off", "Do not wrap the sampled coordinate"),
    ("1", "256", "Wrap the sampled coordinate at 256"),
    ("2", "128", "Wrap the sampled coordinate at 128"),
    ("3", "64", "Wrap the sampled coordinate at 64"),
    ("4", "32", "Wrap the sampled coordinate at 32"),
    ("5", "16", "Wrap the sampled coordinate at 16"),
    ("6", "0", "Force the sampled coordinate to zero"),
]
def indirect_alpha_items(self, context):
    """Bump-alpha channel labels for the current indirect format."""
    fmt = str(getattr(self, "format", "0"))
    if fmt == "0":
        channels = (
            ("Off", "Do not use bump alpha from this stage"),
            ("Alpha",
             "Read bump alpha from the texture alpha channel"),
            ("Blue",
             "Read bump alpha from the texture blue channel"),
            ("Green",
             "Read bump alpha from the texture green channel"),
        )
    else:
        channels = (
            ("Off", "Do not use bump alpha from this stage"),
            ("Red",
             "Read bump alpha from the texture red channel"),
            ("Alpha",
             "Read bump alpha from the texture alpha channel"),
            ("Blue",
             "Read bump alpha from the texture blue channel"),
        )
    return [(str(index), label, description)
            for index, (label, description) in enumerate(channels)]

BTP_SLOT_COUNT = 8
BPK_TRACK_DESCRIPTION = "BPK animation: MAT3 material color"
BPK_COLOR_PATH = "bmd_bpk_color"
BRK_TRACK_DESCRIPTION = "BRK animation: TEV register and konst colors"
BRK_COLOR_PREFIX = "bmd_brk_"
BRK_TRACK_LABELS = ("C0", "C1", "C2", "C3", "K0", "K1", "K2", "K3")
BRK_TRACK_COUNT = len(BRK_TRACK_LABELS)
BTK_NORMAL_MATRIX_COUNT = 10
BTK_POST_MATRIX_COUNT = 20
# Normal matrices occupy 0..9; post texture matrices use 10..29 so one native
# property namespace and one track index space cover both tables.
BTK_MATRIX_COUNT = BTK_NORMAL_MATRIX_COUNT + BTK_POST_MATRIX_COUNT
BTK_TRACK_DESCRIPTION = "BTK animation: texture matrix SRT"

MATERIAL_TRACK_ITEMS = [
    ("BTP", "Texture Index", ""),
    ("BPK", "Material Color", BPK_TRACK_DESCRIPTION),
    ("BRK", "TEV Colors", BRK_TRACK_DESCRIPTION),
    ("BTK", "Texture Matrix", BTK_TRACK_DESCRIPTION),
]


# One custom property per BTK matrix that actually has a track.  It stores
# location.xy, rotation, scale.xy, center.xyz and the unused TTK1 W/U/V tracks:
# [loc_x, loc_y, rotation, scale_x, scale_y,
#  center_x, center_y, center_z, loc_w, rot_u, rot_v, scale_w]
BTK_VALUE_SIZE = 12
BTK_VALUE_DEFAULT = (0.0, 0.0, 0.0, 1.0, 1.0,
                     0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0)
BTK_VALUE_PARTS = {
    "loc": (0, 2),
    "rot": (2, 1),
    "scale": (3, 2),
    "center": (5, 3),
    "locw": (8, 1),
    "rotu": (9, 1),
    "rotv": (10, 1),
    "scalew": (11, 1),
}
def btk_value_key(index):
    """Custom property holding one BTK matrix value vector."""
    index = max(0, min(BTK_MATRIX_COUNT - 1, int(index)))
    return f"bmd_btk_{index}"


def btk_curve_path(index):
    """F-curve / driver data path of one BTK value vector."""
    return f'["{btk_value_key(index)}"]'


def btk_curve_index(path):
    """BTK matrix index of a value-vector curve path, or ``None``."""
    if not isinstance(path, str):
        return None
    prefix = '["bmd_btk_'
    if not path.startswith(prefix) or not path.endswith('"]'):
        return None
    try:
        index = int(path[len(prefix):-2])
    except ValueError:
        return None
    return index if 0 <= index < BTK_MATRIX_COUNT else None


def btk_values(material, index):
    """Current vector of one BTK matrix, without creating the property."""
    values = list(BTK_VALUE_DEFAULT)
    if material is None:
        return values
    raw = material.get(btk_value_key(index))
    if raw is None:
        return values
    try:
        stored = [float(value) for value in raw][:BTK_VALUE_SIZE]
    except (TypeError, ValueError):
        return values
    values[:len(stored)] = stored
    return values


def set_btk_values(material, index, values):
    """Store one BTK matrix vector; the property appears only for real tracks."""
    if material is None:
        return
    result = list(BTK_VALUE_DEFAULT)
    for slot, value in enumerate(list(values)[:BTK_VALUE_SIZE]):
        try:
            result[slot] = float(value)
        except (TypeError, ValueError):
            pass
    material[btk_value_key(index)] = result


def clear_btk_values(material, index):
    if material is not None:
        material.pop(btk_value_key(index), None)


def btk_is_post(index):
    """True for the 10..29 post-texture-matrix index range."""
    return int(index) >= BTK_NORMAL_MATRIX_COUNT


def btk_matrix_slot(index):
    """MAT3 slot (0..9 normal, 0..19 post) for a track index."""
    index = int(index)
    return index - BTK_NORMAL_MATRIX_COUNT if btk_is_post(index) else index


def brk_color_path(table, index):
    """Custom property for one BRK register/konst color."""
    table = "k" if str(table).lower().startswith("k") else "c"
    index = max(0, min(3, int(index)))
    return f"{BRK_COLOR_PREFIX}{table}{index}"


def brk_curve_path(table, index):
    """F-curve / driver data path of one BRK color."""
    return f'["{brk_color_path(table, index)}"]'


def brk_curve_item(path):
    """``(table, index)`` of a BRK color curve path, or ``None``."""
    if not isinstance(path, str):
        return None
    prefix = '["bmd_brk_'
    if not path.startswith(prefix) or not path.endswith('"]'):
        return None
    rest = path[len(prefix):-2]
    if len(rest) != 2 or rest[0] not in ("c", "k") or not rest[1].isdigit():
        return None
    return rest[0], int(rest[1])


def brk_values(material, table, index):
    """Current BRK color, without creating its custom property."""
    table = "k" if str(table).lower().startswith("k") else "c"
    default = (1.0, 1.0, 1.0, 1.0) if table == "k" else (0.0, 0.0, 0.0, 1.0)
    if material is None:
        return default
    raw = material.get(brk_color_path(table, index))
    if raw is None:
        return default
    try:
        values = [float(value) for value in raw][:4]
    except (TypeError, ValueError):
        return default
    return tuple(values + [1.0] * (4 - len(values)))


def set_brk_values(material, table, index, values):
    """Store one BRK color; the property appears only for real tracks.

    C registers keep their signed s16 range so a negative component survives
    key insertion; the color widget wraps it to the engine byte for display.
    K registers go through GXColor and stay clamped to 0..1.
    """
    if material is None:
        return
    table = "k" if str(table).lower().startswith("k") else "c"
    result = [0.0, 0.0, 0.0, 1.0]
    for slot, value in enumerate(list(values)[:4]):
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if table == "k":
            result[slot] = max(0.0, min(1.0, value))
        else:
            result[slot] = max(-32768.0 / 255.0,
                               min(32767.0 / 255.0, value))
    material[brk_color_path(table, index)] = result


def clear_brk_values(material, table, index):
    if material is not None:
        material.pop(brk_color_path(table, index), None)


def brk_track_item(number):
    """``(table, index)`` for a 0..7 BRK color track number."""
    number = max(0, min(BRK_TRACK_COUNT - 1, int(number)))
    return ("c" if number < 4 else "k", number % 4)


def brk_track_number(table, index):
    """0..7 BRK color track number for ``(table, index)``."""
    offset = 0 if str(table).lower().startswith("c") else 4
    return offset + max(0, min(3, int(index)))


def brk_track_label(number):
    try:
        number = int(number)
    except (TypeError, ValueError):
        number = 0
    return BRK_TRACK_LABELS[max(0, min(BRK_TRACK_COUNT - 1, number))]


def auto_key_enabled(context=None):
    """Blender's Auto Keying toggle."""
    context = context or bpy.context
    settings = getattr(context, "tool_settings", None)
    return bool(settings is not None
                and getattr(settings, "use_keyframe_insert_auto", False))


def animation_playing():
    """True while any Blender window plays animation back."""
    try:
        windows = bpy.context.window_manager.windows
    except Exception:
        windows = ()
    for window in windows:
        screen = getattr(window, "screen", None)
        if screen is not None and getattr(screen, "is_animation_playing",
                                          False):
            return True
    screen = getattr(bpy.context, "screen", None)
    return bool(screen is not None
                and getattr(screen, "is_animation_playing", False))



def btp_index_prop(slot):
    """Animated Texture Index property for a material texture slot."""
    slot = max(0, min(BTP_SLOT_COUNT - 1, int(slot)))
    return "btp_texture_index" if slot == 0 else f"btp_texture_index_{slot}"


def btp_index_paths(slot):
    """F-curve paths that animate the Texture Index of *slot*."""
    slot = max(0, min(BTP_SLOT_COUNT - 1, int(slot)))
    paths = [f"bmd.{btp_index_prop(slot)}"]
    if slot == 0:
        paths.append('["bmd_btp_index"]')
    return paths


def btp_curve_slot_from_path(path):
    """Material texture slot animated by an F-curve path, or ``None``."""
    if path in ("bmd.btp_texture_index", '["bmd_btp_index"]'):
        return 0
    if path.startswith("bmd.btp_texture_index_"):
        suffix = path[len("bmd.btp_texture_index_"):]
        if suffix.isdigit() and 0 <= int(suffix) < BTP_SLOT_COUNT:
            return int(suffix)
    return None


def btp_curve_slots(action):
    """Material texture slots animated by *action*'s BTP curves."""
    slots = set()
    try:
        curves = list(action.fcurves)
    except Exception:
        return slots
    for curve in curves:
        slot = btp_curve_slot_from_path(curve.data_path)
        if slot is not None:
            slots.add(slot)
    return slots


def material_curve_format(path):
    """Animation format of a material F-curve path, or ``None``.

    All material formats share one action per material and clip, so callers
    must look at the curve itself to tell them apart.  New formats extend this
    function; the registry and the material tools stay format-agnostic.
    """
    if btp_curve_slot_from_path(path) is not None:
        return "BTP"
    if path == BPK_COLOR_PATH:
        return "BPK"
    if brk_curve_item(path) is not None:
        return "BRK"
    if btk_curve_index(path) is not None:
        return "BTK"
    return None


def clear_material_curves(action, fmt):
    """Remove every curve of *fmt* from a shared material action."""
    if action is None:
        return 0
    removed = 0
    try:
        curves = list(action.fcurves)
    except Exception:
        return 0
    for curve in curves:
        if material_curve_format(curve.data_path) == fmt:
            action.fcurves.remove(curve)
            removed += 1
    if removed and fmt == "BRK":
        try:
            from . import brk_preview
            brk_preview.invalidate_curves()
        except Exception:
            pass
    return removed


def _fcurve_slope(fcurve, frame, step=0.5):
    """Value-per-frame slope of an F-curve around *frame*."""
    left = float(fcurve.evaluate(float(frame) - step))
    right = float(fcurve.evaluate(float(frame) + step))
    return (right - left) / (2.0 * step)


def _fcurve_key_slope(point, other, use_left):
    """Value-per-frame slope from a Bezier handle, with a neighbour fallback."""
    handle = point.handle_left if use_left else point.handle_right
    dx = float(handle[0] - point.co[0])
    if abs(dx) > 1e-6:
        return float(handle[1] - point.co[1]) / dx
    if other is not None:
        dx = float(other.co[0] - point.co[0])
        if abs(dx) > 1e-6:
            return float(other.co[1] - point.co[1]) / dx
    return 0.0


def export_curve_keys(fcurve, start, end=None):
    """Keys of *fcurve* clipped to ``start..end`` with boundary keys.

    Returns ``[(absolute_frame, value, tangent_in, tangent_out)]``.  When the
    curve has keys outside the exported range, keys at the range boundaries
    are sampled from the curve so its shape is preserved without exporting
    the outside keys themselves.  A key exactly on a boundary keeps its own
    Bezier tangents.
    """
    if fcurve is None:
        return []
    try:
        points = sorted(fcurve.keyframe_points, key=lambda point: point.co[0])
    except Exception:
        return []
    if not points:
        return []
    start = int(start)
    if end is None:
        limit = int(round(points[-1].co[0]))
    else:
        limit = int(end)
    limit = max(start, limit)
    times = [int(round(point.co[0])) for point in points]
    has_outside = any(time < start or time > limit for time in times)
    keys = {}
    for index, point in enumerate(points):
        absolute = times[index]
        if absolute < start or absolute > limit:
            continue
        previous = points[index - 1] if index > 0 else None
        following = points[index + 1] if index + 1 < len(points) else None
        keys[absolute] = (
            absolute,
            float(point.co[1]),
            _fcurve_key_slope(point, previous or following, True),
            _fcurve_key_slope(point, following or previous, False))
    if has_outside:
        for frame in (start, limit):
            if frame in keys:
                continue
            slope = _fcurve_slope(fcurve, frame)
            keys[frame] = (frame, float(fcurve.evaluate(frame)), slope, slope)
    return [keys[frame] for frame in sorted(keys)]


def set_format_action_prop(action, fmt, key, value):
    """Store a per-format value on an action."""
    if action is None or not fmt:
        return
    action[f"{key}_{fmt.lower()}"] = value


def _material_btp_slot_changed(self, context, slot):
    material = self.id_data
    if material is None:
        return
    try:
        from . import btp_preview
        value = int(getattr(self, btp_index_prop(slot)))
        screen = getattr(context, "screen", None) if context is not None else None
        if getattr(screen, "is_animation_playing", False):
            # Playback writes this property from the animation system.  Swapping
            # the node image here would modify data and tag the depsgraph in the
            # middle of the evaluation; the frame handler swaps it once instead.
            return
        if not btp_preview.updates_suppressed():
            if auto_key_enabled(context):
                btp_preview.auto_key(material, value, slot, context)
                btp_preview.show_index(material, value, slot)
            else:
                btp_preview.set_track_value(material, value, slot)
    except Exception:
        pass


def _material_btp_index_changed(self, context):
    _material_btp_slot_changed(self, context, 0)


def _make_btp_index_update(slot):
    def update(self, context):
        _material_btp_slot_changed(self, context, slot)
    return update


def _material_track_tex_no_changed(self, context):
    """Move the track's animation when its material slot is edited."""
    material = self.id_data
    if material is None:
        return
    try:
        from . import btp_preview
        if "bmd_prev_tex_no" not in self:
            # Tracks from older files have no history; the first edit cannot
            # know the previous slot, so remember the current one.
            self["bmd_prev_tex_no"] = int(self.tex_no)
            return
        old = int(self["bmd_prev_tex_no"])
        new = int(self.tex_no)
        if old != new:
            if not btp_preview.retarget_slot(material, old, new):
                self["bmd_prev_tex_no"] = old
                self.tex_no = old
                return
        self["bmd_prev_tex_no"] = int(self.tex_no)
    except Exception:
        pass


def _material_bpk_color_changed(self, context):
    material = self.id_data
    if material is None:
        return
    try:
        from . import bpk_preview
        screen = getattr(context, "screen", None) if context is not None else None
        if getattr(screen, "is_animation_playing", False):
            # The action writes this property during playback; the frame
            # handler mirrors it to the preview nodes once instead.
            return
        if bpk_preview.updates_suppressed():
            return
        if auto_key_enabled(context):
            bpk_preview.auto_key(material, tuple(self.bmd_bpk_color), context)
        else:
            bpk_preview.set_track_value(material, tuple(self.bmd_bpk_color))
    except Exception:
        pass


def _material_blend_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_blend_props(self.id_data)
        blender_mat.schedule_shading_update(self.id_data)
    except Exception:
        pass


def _material_alpha_compare_changed(self, context):
    try:
        from . import blender_mat
        blender_mat.write_alpha_compare_props(self.id_data)
        blender_mat.schedule_shading_update(self.id_data)
    except Exception:
        pass


def _material_alpha_ref_changed(self, context, index):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_alpha_compare_props(self.id_data)
        if not blender_mat.update_alpha_compare_ref(self.id_data, index):
            blender_mat.schedule_shading_update(self.id_data)
    except Exception:
        pass


def _material_alpha_ref0_changed(self, context):
    _material_alpha_ref_changed(self, context, 0)


def _material_alpha_ref1_changed(self, context):
    _material_alpha_ref_changed(self, context, 1)


def _material_frontface_culling_changed(self, context):
    try:
        from . import blender_mat
        blender_mat.schedule_frontface_update(self.id_data)
    except Exception:
        pass


def _material_depth_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_depth_props(self.id_data)
    except Exception:
        pass


def _material_dither_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_dither_props(self.id_data)
        blender_mat.apply_material_dither(self.id_data)
    except Exception:
        pass


def _material_fog_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_fog_props(self.id_data)
    except Exception:
        pass


def _material_nbt_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_nbt_props(self.id_data)
    except Exception:
        pass


def _material_color_channels_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        if blender_mat.write_color_channel_props(self.id_data):
            blender_mat.schedule_tev_rewire(self.id_data)
    except Exception:
        pass


def _material_ambient_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_ambient_props(self.id_data)
    except Exception:
        pass


def _material_lights_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.write_light_props(self.id_data)
    except Exception:
        pass


def _material_indirect_changed(self, context):
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.schedule_indirect_update(self.id_data)
    except Exception:
        pass


def _indirect_matrix_choice_changed(self, context):
    """Matrix dropdown: selecting a matrix enables the effect."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.begin_sync()
        try:
            mode = normalize_indirect_matrix_mode(
                getattr(self, "matrix_mode", "OFFSET"))
            try:
                slot = int(self.matrix_choice)
            except (TypeError, ValueError):
                slot = 1
            self.matrix_mode = mode
            self.matrix_id = str(indirect_matrix_id(mode, slot))
            self.enabled = True
        finally:
            blender_mat.end_sync()
        blender_mat.schedule_indirect_update(self.id_data)
    except Exception:
        pass


def _indirect_matrix_mode_changed(self, context):
    """Mode switch: keep the matrix slot and update the raw GX matrix id."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.begin_sync()
        try:
            mode = normalize_indirect_matrix_mode(self.matrix_mode)
            try:
                slot = int(self.matrix_choice)
            except (TypeError, ValueError):
                slot = 1
            self.matrix_mode = mode
            self.matrix_id = str(indirect_matrix_id(mode, slot))
            self.enabled = True
        finally:
            blender_mat.end_sync()
        blender_mat.schedule_indirect_update(self.id_data)
    except Exception:
        pass


def _indirect_matrix_scale_changed(self, context):
    """Scale dropdown: mirror the multiplier into the raw exponent."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.begin_sync()
        try:
            self.exponent = int(self.matrix_scale)
            preset = blender_mat.indirect_matrix_preset(self.matrix)
            if self.matrix_preset != preset:
                self.matrix_preset = preset
        finally:
            blender_mat.end_sync()
        blender_mat.schedule_indirect_update(self.id_data)
    except Exception:
        pass


def _indirect_matrix_values_changed(self, context):
    """Keep the preset in step with the matrix coefficients."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        preset = blender_mat.indirect_matrix_preset(self.matrix)
        if self.matrix_preset != preset:
            blender_mat.begin_sync()
            try:
                self.matrix_preset = preset
            finally:
                blender_mat.end_sync()
        _material_indirect_changed(self, context)
    except Exception:
        pass


def _indirect_matrix_preset_changed(self, context):
    """Fill the matrix with one of the common shapes at the current scale."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        preset = str(self.matrix_preset)
        shapes = {
            "IDENTITY": (1.0, 0.0, 0.0, 1.0),
            "FLIP_S": (-1.0, 0.0, 0.0, 1.0),
            "FLIP_T": (1.0, 0.0, 0.0, -1.0),
            "ROTATE90": (0.0, -1.0, 1.0, 0.0),
            "ROTATE180": (-1.0, 0.0, 0.0, -1.0),
            "SWAP": (0.0, 1.0, 1.0, 0.0),
        }
        shape = shapes.get(preset)
        if shape is None:
            return
        scale = 2.0 ** int(self.exponent)
        a, b, c, d = shape
        values = (a / scale, b / scale, 0.0,
                  c / scale, d / scale, 0.0)
        blender_mat.begin_sync()
        try:
            self.matrix = values
        finally:
            blender_mat.end_sync()
        blender_mat.schedule_indirect_update(self.id_data)
    except Exception:
        pass


def _indirect_enabled_changed(self, context):
    """Enabled checkbox: off means matrix None, on restores the dropdown."""
    try:
        from . import blender_mat
        if blender_mat.sync_suppressed():
            return
        blender_mat.begin_sync()
        try:
            if self.enabled:
                if not indirect_matrix_is_active(self.matrix_id):
                    mode = normalize_indirect_matrix_mode(self.matrix_mode)
                    try:
                        slot = int(self.matrix_choice)
                    except (TypeError, ValueError):
                        slot = 1
                    self.matrix_mode = mode
                    self.matrix_id = str(indirect_matrix_id(mode, slot))
            else:
                self.matrix_id = "0"
        finally:
            blender_mat.end_sync()
        _material_indirect_changed(self, context)
    except Exception:
        pass


def _brk_display_color(raw, table):
    """Engine-visible 0..1 preview of raw BRK components.

    C registers wrap both negative components and values above 255 to their
    low byte; K registers are plain GXColor bytes.  The color widget shows the
    same value, so its swatch matches the material preview nodes.
    """
    values = []
    for value in list(raw)[:4]:
        try:
            component = int(round(float(value)))
        except (TypeError, ValueError):
            component = 0
        if table == "k":
            component = max(0, min(255, component))
        else:
            component &= 0xFF
        values.append(component / 255.0)
    values += [1.0] * (4 - len(values))
    return tuple(values)


def _brk_track_color_get(self):
    """Display the current TEV color of this track as an RGBA swatch."""
    table, index = brk_track_item(self.brk_no)
    material = self.id_data
    try:
        from . import brk_preview
        raw = brk_preview.current_color(material, table, index)
        return _brk_display_color(raw, table)
    except Exception:
        return (1.0, 1.0, 1.0, 1.0) if table == "k" else (0.0, 0.0, 0.0, 1.0)


def _brk_track_color_set(self, value):
    """Key the edited TEV color on the current frame of this track."""
    table, index = brk_track_item(self.brk_no)
    material = self.id_data
    if material is None:
        return
    incoming = list(value)[:4]
    incoming += [1.0] * (4 - len(incoming))
    try:
        from . import brk_preview
        old_raw = brk_preview.current_color(material, table, index)
        # Map the widget's 0..1 range onto the current 256-wide C band.  For
        # band -1, 0.0/0.5/1.0 become -256/-128/-1; for band 1, 0.5 is 384.
        raw = []
        for channel in range(4):
            try:
                value = int(round(
                    max(0.0, min(1.0, float(incoming[channel]))) * 255.0))
            except (TypeError, ValueError):
                value = 255
            if table != "k":
                try:
                    band = int(float(old_raw[channel]) // 256.0)
                except (TypeError, ValueError):
                    band = 0
                value += band * 256
            raw.append(value)
        raw = tuple(raw)
        if table == "k":
            # Konst colors go through GXColor, so the engine clamps them.
            raw = tuple(max(0.0, min(255.0, component)) for component in raw)
        if auto_key_enabled(bpy.context):
            brk_preview.auto_key(
                material, "kColor" if table == "k" else "tevColor",
                index, raw, bpy.context)
        else:
            brk_preview.set_track_value(material, table, index, raw)
    except Exception:
        pass


def _btk_track_value(track, part):
    offset, count = BTK_VALUE_PARTS[part]
    material = track.id_data
    if material is not None and material.get(btk_value_key(track.btk_no)) is None:
        try:
            from . import btk_preview
            location, rotation, scale, center = btk_preview.current_values(
                material, int(track.btk_no))
            values = list(BTK_VALUE_DEFAULT)
            values[0:2] = [float(value) for value in location]
            values[2] = float(rotation)
            values[3:5] = [float(value) for value in scale]
            values[5:8] = [float(value) for value in center]
        except Exception:
            values = btk_values(material, track.btk_no)
    else:
        values = btk_values(material, track.btk_no)
    if count == 1:
        return float(values[offset])
    return tuple(values[offset:offset + count])


def _btk_track_get(part):
    def get(self):
        return _btk_track_value(self, part)
    return get


def _btk_track_set(part):
    def set(self, value):
        material = self.id_data
        index = int(self.btk_no)
        offset, count = BTK_VALUE_PARTS[part]
        values = btk_values(material, index)
        if count == 1:
            values[offset] = float(value)
        else:
            values[offset:offset + count] = [float(item) for item in value]
        set_btk_values(material, index, values)
        try:
            from . import btk_preview
            if btk_preview.updates_suppressed():
                return
            current = btk_preview.current_values(material, index)
            if part == "center":
                btk_preview.refresh(material, index, current)
            elif auto_key_enabled(bpy.context):
                btk_preview.auto_key(material, index, current, bpy.context)
            else:
                btk_preview.set_track_value(material, index, current)
        except Exception:
            pass
    return set


class BMDMaterialTrack(PropertyGroup):
    """One animatable material field shown in the Material Animation box."""
    type: EnumProperty(name="Track", items=MATERIAL_TRACK_ITEMS, default="BTP",
                       options=set())
    tex_no: IntProperty(
        name="Texture Slot", default=0, min=0, max=7,
        description="Material texture slot (texNo) this BTP track drives",
        update=_material_track_tex_no_changed, options=set())
    brk_no: IntProperty(
        name="TEV Color", default=0, min=0, max=BRK_TRACK_COUNT - 1,
        description="TEV register/konst color this BRK track animates",
        options=set())
    btk_no: IntProperty(
        name="Texture Matrix", default=0, min=0, max=BTK_MATRIX_COUNT - 1,
        description="Texture matrix this BTK track animates",
        options=set())
    location: FloatVectorProperty(
        name="Location", size=2, soft_min=-10.0, soft_max=10.0,
        get=_btk_track_get("loc"), set=_btk_track_set("loc"),
        description=BTK_TRACK_DESCRIPTION, options=set())
    rotation: FloatProperty(
        name="Rotation", subtype="ANGLE",
        soft_min=math.radians(-180.0), soft_max=math.radians(180.0),
        get=_btk_track_get("rot"), set=_btk_track_set("rot"),
        description=BTK_TRACK_DESCRIPTION, options=set())
    scale: FloatVectorProperty(
        name="Scale", size=2, soft_min=-10.0, soft_max=10.0,
        get=_btk_track_get("scale"), set=_btk_track_set("scale"),
        description=BTK_TRACK_DESCRIPTION, options=set())
    center: FloatVectorProperty(
        name="Center", size=3, soft_min=-10.0, soft_max=10.0,
        get=_btk_track_get("center"), set=_btk_track_set("center"),
        description="Texture-space pivot of this matrix", options=set())
    color: FloatVectorProperty(
        name="TEV Color", size=4, subtype="COLOR",
        min=0.0, max=1.0,
        default=(0.0, 0.0, 0.0, 1.0),
        description=("Current TEV register/konst color; C registers may hold "
                     "signed s10 values, use the Raw button for exact entry"),
        get=_brk_track_color_get, set=_brk_track_color_set, options=set())


def _shader_color_update(prop, kind, index):
    def update(self, context):
        from . import blender_mat
        blender_mat.write_shader_color_local(
            self.id_data, kind, index, getattr(self, prop))
    return update


def _shader_matrix_part_update(part):
    def update(self, context):
        from . import blender_mat
        if blender_mat._SHADER_SYNCING:
            return
        path = self.path_from_id()
        name = path.rsplit(".", 1)[-1]
        if not name.startswith("tex"):
            return
        try:
            index = int(name[3:])
        except (TypeError, ValueError):
            return
        blender_mat.write_shader_matrix_part(
            self.id_data, index, part, getattr(self, part))
    return update


TEX_SWAP_TABLE_ITEMS = [
    ("0", "R", "Take the red channel"),
    ("1", "G", "Take the green channel"),
    ("2", "B", "Take the blue channel"),
    ("3", "A", "Take the alpha channel"),
]


def _shader_swap_table_part_update(part):
    def update(self, context):
        from . import blender_mat
        if blender_mat._SHADER_SYNCING:
            return
        name = self.path_from_id().rsplit(".", 1)[-1]
        if not name.startswith("swap"):
            return
        try:
            index = int(name[4:])
        except ValueError:
            return
        blender_mat.write_swap_table_part(
            self.id_data, index, part, getattr(self, part))
    return update


TEX_EFFECT_ITEMS = [
    ("0", "None",
     "No effect. Uses only the texture matrix."),
    ("1", "Env Map (Basic)",
     "Basic environment map. Uses the view direction; the effect matrix is ignored."),
    ("2", "Proj Map (Basic)",
     "Basic projection. Uses the effect matrix on model positions."),
    ("3", "ViewProj Map (Basic)",
     "Basic projection. Uses the effect matrix on camera-space positions."),
    ("4", "Effect 4",
     "Unknown effect. Uses the effect matrix without model or camera transform."),
    ("5", "Effect 5",
     "Unknown effect. Uses the effect matrix with model rotation only."),
    ("6", "Env Map (Old)",
     "Older environment map. Uses the view direction and texture matrix."),
    ("7", "Env Map",
     "Environment map. Uses the view direction and texture matrix."),
    ("8", "Proj Map",
     "Projects world positions with the effect matrix."),
    ("9", "ViewProj Map",
     "Projects camera-space positions with the effect matrix."),
    ("10", "Env Map Old (Effect Mtx)",
     "Older environment map combined with the effect matrix."),
    ("11", "Env Map (Effect Mtx)",
     "Environment map combined with the effect matrix."),
]
TEX_PROJECTION_ITEMS = [
    ("0", "Matrix 3x4", ""),
    ("1", "Matrix 2x4", ""),
]
ALPHA_COMPARE_ITEMS = [
    ("0", "×", "Alpha compare is always false."),
    ("1", "<", "Alpha < reference."),
    ("3", "≤", "Alpha <= reference."),
    ("2", "=", "Alpha == reference."),
    ("5", "≠", "Alpha != reference."),
    ("6", "≥", "Alpha >= reference."),
    ("4", ">", "Alpha > reference."),
    ("7", "✓", "Alpha compare is always true."),
]
DEPTH_FUNC_ITEMS = [
    ("0", "×", "Depth test never passes."),
    ("1", "<", "Pass when the fragment is nearer."),
    ("3", "≤", "Pass when the fragment is nearer or equal."),
    ("2", "=", "Pass when the depth is equal."),
    ("5", "≠", "Pass when the depth is different."),
    ("6", "≥", "Pass when the fragment is farther or equal."),
    ("4", ">", "Pass when the fragment is farther."),
    ("7", "✓", "Depth test always passes."),
]
ALPHA_OP_ITEMS = [
    ("0", "AND", "Both comparisons must pass."),
    ("1", "OR", "Either comparison may pass."),
    ("2", "XOR", "Exactly one comparison must pass."),
    ("3", "XNOR", "Both comparisons must have the same result."),
]
BLEND_MODE_ITEMS = [
    ("0", "None", "No blending"),
    ("1", "Blend", "Standard framebuffer blending"),
    ("2", "Logic", "Logical color operation"),
    ("3", "Subtract", "Framebuffer minus source"),
    ("4", "Maximum", "Larger of source and destination"),
    ("5", "Minimum", "Smaller of source and destination"),
]
# The GX blend factor fields share numeric codes 0..7, but codes 2/3 are
# context-dependent: the source field selects the destination colour and the
# destination field selects the source colour (see Dolphin BlendMode factors).
BLEND_SOURCE_FACTOR_ITEMS = [
    ("0", "Zero", "Zero"),
    ("1", "One", "One"),
    ("2", "Destination Color", "Destination color"),
    ("3", "Inverse Destination Color", "One minus destination color"),
    ("4", "Source Alpha", "Source alpha"),
    ("5", "Inverse Source Alpha", "One minus source alpha"),
    ("6", "Destination Alpha", "Destination alpha"),
    ("7", "Inverse Destination Alpha", "One minus destination alpha"),
]
BLEND_DESTINATION_FACTOR_ITEMS = [
    ("0", "Zero", "Zero"),
    ("1", "One", "One"),
    ("2", "Source Color", "Source color"),
    ("3", "Inverse Source Color", "One minus source color"),
    ("4", "Source Alpha", "Source alpha"),
    ("5", "Inverse Source Alpha", "One minus source alpha"),
    ("6", "Destination Alpha", "Destination alpha"),
    ("7", "Inverse Destination Alpha", "One minus destination alpha"),
]
BLEND_FACTOR_ITEMS = BLEND_DESTINATION_FACTOR_ITEMS
BLEND_LOGIC_ITEMS = [
    ("0", "Clear", "Clear"),
    ("1", "And", "Source AND destination"),
    ("2", "And Reverse", "Source AND NOT destination"),
    ("3", "Copy", "Copy source"),
    ("4", "And Inverted", "NOT source AND destination"),
    ("5", "No Operation", "No operation"),
    ("6", "Exclusive Or", "Source XOR destination"),
    ("7", "Or", "Source OR destination"),
    ("8", "Nor", "NOT (source OR destination)"),
    ("9", "Equivalent", "NOT (source XOR destination)"),
    ("10", "Invert", "NOT destination"),
    ("11", "Or Reverse", "Source OR NOT destination"),
    ("12", "Or Inverted", "NOT source OR destination"),
    ("13", "Nand", "NOT (source AND destination)"),
    ("14", "Set", "Set"),
]
COLOR_SOURCE_ITEMS = [
    ("0", "Register", "Use the material or ambient register color"),
    ("1", "Vertex", "Use the vertex color"),
]
DIFFUSE_FUNCTION_ITEMS = [
    ("0", "None", "No diffuse lighting"),
    ("1", "Signed", "Signed diffuse lighting"),
    ("2", "Clamped", "Clamped diffuse lighting"),
]
ATTENUATION_FUNCTION_ITEMS = [
    ("2", "None", "No attenuation"),
    ("0", "Specular", "Specular attenuation"),
    ("1", "Spot", "Spot-light attenuation"),
]


def tex_effect_used_rows(effect):
    """Rows of the effect matrix read by a TexEffect (2 or 3)."""
    try:
        effect = int(effect)
    except (TypeError, ValueError):
        return 2
    # Only the non-Basic projection effects read the third (Z) row.
    return 3 if effect in (8, 9, 11) else 2


TEX_SOURCE_KIND_ITEMS = [
    ("UV", "UV", "Transform a UV channel"),
    ("POS", "Position", "Generate coordinates from the vertex position"),
    ("NORMAL", "Normal", "Generate coordinates from the vertex normal"),
    ("BINORMAL", "Binormal", "Generate coordinates from the binormal"),
    ("TANGENT", "Tangent", "Generate coordinates from the tangent"),
]
def tex_effect_uses_matrix(effect):
    """False for effects whose calculation ignores ProjectionMatrix."""
    # 1 (EnvMap Basic) uses J3DGetTextureMtxOld and ignores the stored
    # effect matrix, just like 0, 6 and 7.
    try:
        return int(effect) not in (0, 1, 6, 7)
    except (TypeError, ValueError):
        return True


class BMDShaderMatrix(PropertyGroup):
    """Mapping-style Location / Rotation / Scale plus constant Center."""

    location: FloatVectorProperty(
        name="Location", size=2, default=(0.0, 0.0),
        soft_min=-10.0, soft_max=10.0,
        update=_shader_matrix_part_update("location"), options=set())
    rotation: FloatProperty(
        name="Rotation", subtype="ANGLE", default=0.0,
        soft_min=math.radians(-180.0), soft_max=math.radians(180.0),
        update=_shader_matrix_part_update("rotation"), options=set())
    scale: FloatVectorProperty(
        name="Scale", size=2, default=(1.0, 1.0),
        soft_min=-10.0, soft_max=10.0,
        update=_shader_matrix_part_update("scale"), options=set())
    center: FloatVectorProperty(
        name="Center", size=3, default=(0.5, 0.5, 0.5),
        soft_min=-10.0, soft_max=10.0,
        description="Texture-space pivot of this matrix",
        update=_shader_matrix_part_update("center"), options=set())
    projection: EnumProperty(
        name="Projection", items=TEX_PROJECTION_ITEMS, default="1",
        description="GX texture-matrix type",
        update=_shader_matrix_part_update("projection"), options=set())
    effect: EnumProperty(
        name="Effect", items=TEX_EFFECT_ITEMS, default="0",
        description="GX texture-matrix effect (TexEffect)",
        update=_shader_matrix_part_update("effect"), options=set())
    maya: BoolProperty(
        name="Maya SRT", default=False,
        description="Use the Maya SRT calculation instead of Softimage",
        update=_shader_matrix_part_update("maya"), options=set())
    matrix: FloatVectorProperty(
        name="Effect Matrix", size=16,
        default=(1.0, 0.0, 0.0, 0.0,
                 0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0,
                 0.0, 0.0, 0.0, 1.0),
        description="Effect/projection matrix used by projection texGen effects",
        update=_shader_matrix_part_update("matrix"), options=set())


class BMDTevSwapTable(PropertyGroup):
    """One GX TEV colour swap table: which channel feeds R, G, B and A."""

    r: EnumProperty(
        name="R", items=TEX_SWAP_TABLE_ITEMS, default="0",
        description="Source channel written to red",
        update=_shader_swap_table_part_update("r"), options=set())
    g: EnumProperty(
        name="G", items=TEX_SWAP_TABLE_ITEMS, default="1",
        description="Source channel written to green",
        update=_shader_swap_table_part_update("g"), options=set())
    b: EnumProperty(
        name="B", items=TEX_SWAP_TABLE_ITEMS, default="2",
        description="Source channel written to blue",
        update=_shader_swap_table_part_update("b"), options=set())
    a: EnumProperty(
        name="A", items=TEX_SWAP_TABLE_ITEMS, default="3",
        description="Source channel written to alpha",
        update=_shader_swap_table_part_update("a"), options=set())


class BMDShaderParams(PropertyGroup):
    """Editable MAT3 parameter values shown in the BMD Material panel.

    The values live in the material's active MAT3 JSON; these properties are
    mirrored from it before drawing and write back on edit, so shader export
    and BMD export always see the edited values.
    """

    mat_color: FloatVectorProperty(
        name="Material Color 0", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("mat_color", "matColor", 0), options=set())
    mat_color_1: FloatVectorProperty(
        name="Material Color 1", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("mat_color_1", "matColor", 1),
        options=set())
    c0: FloatVectorProperty(
        name="C0", size=4, subtype="COLOR", min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0),
        update=_shader_color_update("c0", "tevColor", 0), options=set())
    c1: FloatVectorProperty(
        name="C1", size=4, subtype="COLOR", min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0),
        update=_shader_color_update("c1", "tevColor", 1), options=set())
    c2: FloatVectorProperty(
        name="C2", size=4, subtype="COLOR", min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0),
        update=_shader_color_update("c2", "tevColor", 2), options=set())
    c3: FloatVectorProperty(
        name="Prev", size=4, subtype="COLOR", min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0),
        update=_shader_color_update("c3", "tevColor", 3), options=set())
    k0: FloatVectorProperty(
        name="K0", size=4, subtype="COLOR", min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("k0", "kColor", 0), options=set())
    k1: FloatVectorProperty(
        name="K1", size=4, subtype="COLOR", min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("k1", "kColor", 1), options=set())
    k2: FloatVectorProperty(
        name="K2", size=4, subtype="COLOR", min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("k2", "kColor", 2), options=set())
    k3: FloatVectorProperty(
        name="K3", size=4, subtype="COLOR", min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_shader_color_update("k3", "kColor", 3), options=set())
    tex0: PointerProperty(type=BMDShaderMatrix)
    tex1: PointerProperty(type=BMDShaderMatrix)
    tex2: PointerProperty(type=BMDShaderMatrix)
    tex3: PointerProperty(type=BMDShaderMatrix)
    tex4: PointerProperty(type=BMDShaderMatrix)
    tex5: PointerProperty(type=BMDShaderMatrix)
    tex6: PointerProperty(type=BMDShaderMatrix)
    tex7: PointerProperty(type=BMDShaderMatrix)
    tex8: PointerProperty(type=BMDShaderMatrix)
    tex9: PointerProperty(type=BMDShaderMatrix)
    tex10: PointerProperty(type=BMDShaderMatrix)
    tex11: PointerProperty(type=BMDShaderMatrix)
    tex12: PointerProperty(type=BMDShaderMatrix)
    tex13: PointerProperty(type=BMDShaderMatrix)
    tex14: PointerProperty(type=BMDShaderMatrix)
    tex15: PointerProperty(type=BMDShaderMatrix)
    tex16: PointerProperty(type=BMDShaderMatrix)
    tex17: PointerProperty(type=BMDShaderMatrix)
    tex18: PointerProperty(type=BMDShaderMatrix)
    tex19: PointerProperty(type=BMDShaderMatrix)
    tex20: PointerProperty(type=BMDShaderMatrix)
    tex21: PointerProperty(type=BMDShaderMatrix)
    tex22: PointerProperty(type=BMDShaderMatrix)
    tex23: PointerProperty(type=BMDShaderMatrix)
    tex24: PointerProperty(type=BMDShaderMatrix)
    tex25: PointerProperty(type=BMDShaderMatrix)
    tex26: PointerProperty(type=BMDShaderMatrix)
    tex27: PointerProperty(type=BMDShaderMatrix)
    tex28: PointerProperty(type=BMDShaderMatrix)
    tex29: PointerProperty(type=BMDShaderMatrix)
    swap0: PointerProperty(type=BMDTevSwapTable)
    swap1: PointerProperty(type=BMDTevSwapTable)
    swap2: PointerProperty(type=BMDTevSwapTable)
    swap3: PointerProperty(type=BMDTevSwapTable)


class BMDIndirectStage(PropertyGroup):
    tex_coord: StringProperty(
        name="Tex Coord", default="0",
        description="Texcoord generator used to sample the indirect texture "
                    "(UV0, Normal, ...)",
        update=_material_indirect_changed, options=set())
    tex_map: EnumProperty(
        name="Texture", items=INDIRECT_TEXMAP_ITEMS, default="0",
        description="Material texture slot sampled as the indirect map",
        update=_material_indirect_changed, options=set())
    scale_s: EnumProperty(
        name="Scale Horizontal", items=INDIRECT_SCALE_ITEMS, default="0",
        description="Multiply the horizontal sample before applying the matrix",
        update=_material_indirect_changed, options=set())
    scale_t: EnumProperty(
        name="Scale Vertical", items=INDIRECT_SCALE_ITEMS, default="0",
        description="Multiply the vertical sample before applying the matrix",
        update=_material_indirect_changed, options=set())


class BMDIndirectMatrix(PropertyGroup):
    matrix: FloatVectorProperty(
        name="Matrix", size=6, default=(0.5, 0.0, 0.0, 0.0, 0.5, 0.0),
        description="Output X / Output Y coefficients for Input X, Input Y "
                    "and the constant Offset, applied below",
        update=_indirect_matrix_values_changed, options=set())
    matrix_preset: EnumProperty(
        name="Preset", items=INDIRECT_MATRIX_PRESET_ITEMS,
        default="CUSTOM",
        description="Fill the matrix with a common shape; editing a "
                    "coefficient selects the matching preset or Custom",
        update=_indirect_matrix_preset_changed, options=set())
    exponent: IntProperty(
        name="Exponent", default=0, min=-16, max=15,
        description="Raw GX exponent; the Scale list sets 2^Exponent",
        update=_material_indirect_changed, options=set())
    matrix_scale: EnumProperty(
        name="Scale", items=INDIRECT_MATRIX_SCALE_ITEMS, default="0",
        description="Multiply the whole indirect matrix by this factor",
        update=_indirect_matrix_scale_changed, options=set())


class BMDIndirectTevStage(PropertyGroup):
    enabled: BoolProperty(
        name="Enabled", default=False,
        description="Use indirect texturing on this TEV stage",
        update=_indirect_enabled_changed, options=set())
    indirect_stage: EnumProperty(
        name="Indirect Stage", items=INDIRECT_STAGE_ITEMS, default="0",
        description="Indirect stage slot that supplies this TEV stage's offset",
        update=_material_indirect_changed, options=set())
    format: EnumProperty(
        name="Precision", items=INDIRECT_FORMAT_ITEMS, default="0",
        description="Precision of the indirect lookup. Higher values give "
                    "smoother offsets and bump alpha",
        update=_material_indirect_changed, options=set())
    bias: EnumProperty(
        name="Bias", items=INDIRECT_BIAS_ITEMS, default="0",
        description="Shift the sampled offset before applying the matrix",
        update=_material_indirect_changed, options=set())
    matrix_id: EnumProperty(
        name="Matrix", items=INDIRECT_MATRIX_ITEMS, default="1",
        description="Raw indirect matrix id stored in MAT3",
        update=_material_indirect_changed, options=set())
    matrix_choice: EnumProperty(
        name="Matrix", items=INDIRECT_MATRIX_CHOICES, default="1",
        description="2x3 matrix that converts the sampled offsets into the "
                    "UV offset",
        update=_indirect_matrix_choice_changed, options=set())
    matrix_mode: EnumProperty(
        name="Matrix Mode", items=INDIRECT_MATRIX_MODE_ITEMS,
        default="OFFSET",
        description="Apply the matrix as a UV offset, or scale the texture "
                    "coordinates by the sampled S or T value",
        update=_indirect_matrix_mode_changed, options=set())
    wrap_s: EnumProperty(
        name="Wrap Horizontal", items=INDIRECT_WRAP_ITEMS, default="0",
        description="Wrap mode for the horizontal sample coordinate",
        update=_material_indirect_changed, options=set())
    wrap_t: EnumProperty(
        name="Wrap Vertical", items=INDIRECT_WRAP_ITEMS, default="0",
        description="Wrap mode for the vertical sample coordinate",
        update=_material_indirect_changed, options=set())
    add_prev: BoolProperty(
        name="Add Previous", default=False,
        description="Add this offset to the previous indirect stage instead "
                    "of replacing it",
        update=_material_indirect_changed, options=set())
    utc_lod: BoolProperty(
        name="UTC LOD", default=False,
        description="Use the unmodified texture coordinate LOD; stored and "
                    "exported but not shown in the preview",
        update=_material_indirect_changed, options=set())
    alpha_sel: EnumProperty(
        name="Bump Alpha", items=indirect_alpha_items, default=0,
        description="Texture channel used as bump alpha for this TEV stage",
        update=_material_indirect_changed, options=set())


def _color_source_bool_get(prop):
    def get(self):
        return str(getattr(self, prop, "0")) == "1"
    return get


def _color_source_bool_set(prop):
    def set(self, value):
        setattr(self, prop, "1" if value else "0")
    return set


class BMDMaterialProps(PropertyGroup):
    alpha_ref: IntProperty(name="Alpha Ref 1", default=128, min=0, max=255,
                           description="First GX alpha compare reference",
                           update=_material_alpha_ref0_changed,
                           options=set())
    alpha_ref2: IntProperty(name="Alpha Ref 2", default=0, min=0, max=255,
                            description="Second GX alpha compare reference",
                            update=_material_alpha_ref1_changed,
                            options=set())
    alpha_compare_0: EnumProperty(
        name="Compare 1", items=ALPHA_COMPARE_ITEMS, default="7",
        description="First GX alpha comparison",
        update=_material_alpha_compare_changed, options=set())
    alpha_compare_1: EnumProperty(
        name="Compare 2", items=ALPHA_COMPARE_ITEMS, default="7",
        description="Second GX alpha comparison",
        update=_material_alpha_compare_changed, options=set())
    alpha_op: EnumProperty(
        name="Operation", items=ALPHA_OP_ITEMS, default="0",
        description="How the two GX alpha comparisons are combined",
        update=_material_alpha_compare_changed, options=set())
    blend_mode: EnumProperty(
        name="Blend Mode", items=BLEND_MODE_ITEMS, default="0",
        description="GX blend equation",
        update=_material_blend_changed, options=set())
    blend_src_factor: EnumProperty(
        name="Source Factor", items=BLEND_SOURCE_FACTOR_ITEMS, default="1",
        description="Source blend factor",
        update=_material_blend_changed, options=set())
    blend_dst_factor: EnumProperty(
        name="Destination Factor", items=BLEND_DESTINATION_FACTOR_ITEMS,
        default="0", description="Destination blend factor",
        update=_material_blend_changed, options=set())
    blend_logic_op: EnumProperty(
        name="Logic Operation", items=BLEND_LOGIC_ITEMS, default="3",
        description="Logic operation used by the Logic blend mode",
        update=_material_blend_changed, options=set())
    depth_test: BoolProperty(
        name="Depth Test", default=True,
        description="Enable the GX depth test",
        update=_material_depth_changed, options=set())
    depth_func: EnumProperty(
        name="Depth Function", items=DEPTH_FUNC_ITEMS, default="3",
        description="GX depth comparison function",
        update=_material_depth_changed, options=set())
    depth_write: BoolProperty(
        name="Depth Write", default=True,
        description="Write the fragment depth to the depth buffer",
        update=_material_depth_changed, options=set())
    z_comp_loc: BoolProperty(
        name="Depth Compare", default=True,
        description="Perform the depth comparison before texture mapping",
        update=_material_depth_changed, options=set())
    dither: BoolProperty(
        name="Dither", default=True,
        description="GX color dithering",
        update=_material_dither_changed, options=set())
    fog_enable: BoolProperty(
        name="Fog", default=False,
        description="Enable GX material fog",
        update=_material_fog_changed, options=set())
    fog_type: EnumProperty(
        name="Fog Type", items=FOG_TYPE_ITEMS, default="2",
        description="GX fog equation",
        update=_material_fog_changed, options=set())
    fog_center: IntProperty(
        name="Center", default=320, min=0, max=65535,
        description="Projection center used by the GX fog calculation",
        update=_material_fog_changed, options=set())
    fog_start_z: FloatProperty(
        name="Start Z", default=5000.0,
        description="Fog start distance",
        update=_material_fog_changed, options=set())
    fog_end_z: FloatProperty(
        name="End Z", default=25000.0,
        description="Fog end distance",
        update=_material_fog_changed, options=set())
    fog_near_z: FloatProperty(
        name="Near Z", default=1.0,
        description="Projection near plane used by fog",
        update=_material_fog_changed, options=set())
    fog_far_z: FloatProperty(
        name="Far Z", default=500000.0,
        description="Projection far plane used by fog",
        update=_material_fog_changed, options=set())
    fog_color: FloatVectorProperty(
        name="Fog Color", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=FOG_DEFAULT_COLOR,
        description="GX fog color",
        update=_material_fog_changed, options=set())
    fog_adjust: FloatVectorProperty(
        name="Range Adjustment", size=10,
        min=0.0, max=256.0, default=FOG_DEFAULT_ADJUST,
        description="GX fog range adjustment table",
        update=_material_fog_changed, options=set())
    nbt_enable: BoolProperty(
        name="Enable", default=False,
        description="Use the material's NBT scale for GX lighting",
        update=_material_nbt_changed, options=set())
    nbt_scale: FloatVectorProperty(
        name="Scale", size=3, default=(1.0, 1.0, 1.0),
        soft_min=0.0, soft_max=4.0,
        description="Normal/binormal/tangent scale used by GX lighting",
        update=_material_nbt_changed, options=set())
    color_chan_count: IntProperty(
        name="Color Channels", default=1, min=0, max=2,
        description="Number of GX color channels",
        update=_material_color_channels_changed, options=set())
    color_chan_0_enable: BoolProperty(
        name="Enable", default=False,
        description="Enable GX color channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_0_material_src: EnumProperty(
        name="Material Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the material color of channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_0_use_vertex: BoolProperty(
name="Use Vertex Color",
description="Use vertex color as the material source for channel 0",
        get=_color_source_bool_get("color_chan_0_material_src"),
        set=_color_source_bool_set("color_chan_0_material_src"),
        options=set())
    color_chan_0_use_vertex_ambient: BoolProperty(
name="Use Vertex Ambient",
description="Use vertex color as the ambient source for channel 0",
        get=_color_source_bool_get("color_chan_0_ambient_src"),
        set=_color_source_bool_set("color_chan_0_ambient_src"),
        options=set())
    color_chan_0_lights: BoolVectorProperty(
        name="Lights", size=8, subtype="LAYER", default=(False,) * 8,
        description="GX lights that affect channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_0_diffuse: EnumProperty(
        name="Diffuse Function", items=DIFFUSE_FUNCTION_ITEMS, default="2",
        description="Diffuse lighting function of channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_0_attenuation: EnumProperty(
        name="Attenuation", items=ATTENUATION_FUNCTION_ITEMS, default="1",
        description="Light attenuation function of channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_0_ambient_src: EnumProperty(
        name="Ambient Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the ambient color of channel 0",
        update=_material_color_channels_changed, options=set())
    color_chan_1_enable: BoolProperty(
        name="Enable", default=False,
        description="Enable GX color channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_1_material_src: EnumProperty(
        name="Material Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the material color of channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_1_use_vertex: BoolProperty(
name="Use Vertex Alpha",
description="Use vertex alpha as the material source for channel 1",
        get=_color_source_bool_get("color_chan_1_material_src"),
        set=_color_source_bool_set("color_chan_1_material_src"),
        options=set())
    color_chan_1_use_vertex_ambient: BoolProperty(
name="Use Vertex Ambient",
description="Use vertex alpha as the ambient source for channel 1",
        get=_color_source_bool_get("color_chan_1_ambient_src"),
        set=_color_source_bool_set("color_chan_1_ambient_src"),
        options=set())
    color_chan_1_lights: BoolVectorProperty(
        name="Lights", size=8, subtype="LAYER", default=(False,) * 8,
        description="GX lights that affect channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_1_diffuse: EnumProperty(
        name="Diffuse Function", items=DIFFUSE_FUNCTION_ITEMS, default="2",
        description="Diffuse lighting function of channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_1_attenuation: EnumProperty(
        name="Attenuation", items=ATTENUATION_FUNCTION_ITEMS, default="1",
        description="Light attenuation function of channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_1_ambient_src: EnumProperty(
        name="Ambient Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the ambient color of channel 1",
        update=_material_color_channels_changed, options=set())
    color_chan_2_enable: BoolProperty(
        name="Enable", default=False,
        description="Enable GX color channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_2_material_src: EnumProperty(
        name="Material Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the material color of channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_2_use_vertex: BoolProperty(
name="Use Vertex Color",
description="Use vertex color as the material source for channel 2",
        get=_color_source_bool_get("color_chan_2_material_src"),
        set=_color_source_bool_set("color_chan_2_material_src"),
        options=set())
    color_chan_2_use_vertex_ambient: BoolProperty(
name="Use Vertex Ambient",
description="Use vertex color as the ambient source for channel 2",
        get=_color_source_bool_get("color_chan_2_ambient_src"),
        set=_color_source_bool_set("color_chan_2_ambient_src"),
        options=set())
    color_chan_2_lights: BoolVectorProperty(
        name="Lights", size=8, subtype="LAYER", default=(False,) * 8,
        description="GX lights that affect channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_2_diffuse: EnumProperty(
        name="Diffuse Function", items=DIFFUSE_FUNCTION_ITEMS, default="2",
        description="Diffuse lighting function of channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_2_attenuation: EnumProperty(
        name="Attenuation", items=ATTENUATION_FUNCTION_ITEMS, default="1",
        description="Light attenuation function of channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_2_ambient_src: EnumProperty(
        name="Ambient Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the ambient color of channel 2",
        update=_material_color_channels_changed, options=set())
    color_chan_3_enable: BoolProperty(
        name="Enable", default=False,
        description="Enable GX color channel 3",
        update=_material_color_channels_changed, options=set())
    color_chan_3_material_src: EnumProperty(
        name="Material Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the material color of channel 3",
        update=_material_color_channels_changed, options=set())
    color_chan_3_use_vertex: BoolProperty(
name="Use Vertex Alpha",
description="Use vertex alpha as the material source for channel 3",
        get=_color_source_bool_get("color_chan_3_material_src"),
        set=_color_source_bool_set("color_chan_3_material_src"),
        options=set())
    color_chan_3_use_vertex_ambient: BoolProperty(
name="Use Vertex Ambient",
description="Use vertex alpha as the ambient source for channel 3",
        get=_color_source_bool_get("color_chan_3_ambient_src"),
        set=_color_source_bool_set("color_chan_3_ambient_src"),
        options=set())
    color_chan_3_lights: BoolVectorProperty(
        name="Lights", size=8, subtype="LAYER", default=(False,) * 8,
        description="GX lights that affect channel 3",
        update=_material_color_channels_changed, options=set())
    color_chan_3_diffuse: EnumProperty(
        name="Diffuse Function", items=DIFFUSE_FUNCTION_ITEMS, default="2",
        description="Diffuse lighting function of channel 3",
        update=_material_color_channels_changed, options=set())
    color_chan_3_attenuation: EnumProperty(
        name="Attenuation", items=ATTENUATION_FUNCTION_ITEMS, default="1",
        description="Light attenuation function of channel 3",
        update=_material_color_channels_changed, options=set())
    color_chan_3_ambient_src: EnumProperty(
        name="Ambient Source", items=COLOR_SOURCE_ITEMS, default="0",
        description="Color source for the ambient color of channel 3",
        update=_material_color_channels_changed, options=set())
    ambient_0: FloatVectorProperty(
        name="Ambient 0", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="First GX ambient color",
        update=_material_ambient_changed, options=set())
    ambient_1: FloatVectorProperty(
        name="Ambient 1", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(0.0, 0.0, 0.0, 1.0),
        description="Second GX ambient color",
        update=_material_ambient_changed, options=set())
    light_enabled: BoolVectorProperty(
        name="Lights", size=8, subtype="LAYER", default=(False,) * 8,
        description="Enable the MAT3 light objects",
        update=_material_lights_changed, options=set())
    light_0_color: FloatVectorProperty(
        name="Light 0", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 0",
        update=_material_lights_changed, options=set())
    light_1_color: FloatVectorProperty(
        name="Light 1", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 1",
        update=_material_lights_changed, options=set())
    light_2_color: FloatVectorProperty(
        name="Light 2", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 2",
        update=_material_lights_changed, options=set())
    light_3_color: FloatVectorProperty(
        name="Light 3", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 3",
        update=_material_lights_changed, options=set())
    light_4_color: FloatVectorProperty(
        name="Light 4", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 4",
        update=_material_lights_changed, options=set())
    light_5_color: FloatVectorProperty(
        name="Light 5", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 5",
        update=_material_lights_changed, options=set())
    light_6_color: FloatVectorProperty(
        name="Light 6", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 6",
        update=_material_lights_changed, options=set())
    light_7_color: FloatVectorProperty(
        name="Light 7", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        description="Color of MAT3 light 7",
        update=_material_lights_changed, options=set())
    indirect_use: BoolProperty(
        name="Use Indirect", default=False,
        description="Enable the MAT3 indirect texture block",
        update=_material_indirect_changed, options=set())
    indirect_stage_count: IntProperty(
        name="Stage Count", default=0, min=0, max=4,
        description="Number of active indirect stages",
        update=_material_indirect_changed, options=set())
    indirect_stages: CollectionProperty(type=BMDIndirectStage)
    indirect_matrices: CollectionProperty(type=BMDIndirectMatrix)
    indirect_tevs: CollectionProperty(type=BMDIndirectTevStage)
    frontface_culling: BoolProperty(
        name="Frontface Culling", default=False,
        description="Hide front-facing polygons",
        update=_material_frontface_culling_changed, options=set())
    btp_texture_index: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_material_btp_index_changed)
    btp_texture_index_1: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(1))
    btp_texture_index_2: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(2))
    btp_texture_index_3: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(3))
    btp_texture_index_4: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(4))
    btp_texture_index_5: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(5))
    btp_texture_index_6: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(6))
    btp_texture_index_7: IntProperty(
        name="Texture Index", default=0, min=0, max=65535,
        update=_make_btp_index_update(7))
    tracks: CollectionProperty(type=BMDMaterialTrack)
    shader_params: PointerProperty(type=BMDShaderParams)


def ensure_material_track(material, track_type="BTP", tex_no=0, brk_no=0,
                          btk_no=0):
    """Add the material animation track unless that field is already there.

    BTP tracks are keyed by texture slot.  BRK tracks are keyed by the 0..7
    TEV color number (C0-C3, K0-K3).
    """
    if material is None:
        return False
    try:
        tracks = material.bmd.tracks
    except Exception:
        return False
    tex_no = max(0, min(BTP_SLOT_COUNT - 1, int(tex_no)))
    number = max(0, min(BRK_TRACK_COUNT - 1, int(brk_no)))
    matrix = max(0, min(BTK_MATRIX_COUNT - 1, int(btk_no)))
    if track_type == "BRK":
        if any(track.type == "BRK" and int(track.brk_no) == number
               for track in tracks):
            return False
    elif track_type == "BTP":
        if any(track.type == "BTP" and int(track.tex_no) == tex_no
               for track in tracks):
            return False
    elif track_type == "BTK":
        if any(track.type == "BTK" and int(track.btk_no) == matrix
               for track in tracks):
            return False
    elif any(track.type == track_type for track in tracks):
        return False
    track = tracks.add()
    track.type = track_type
    track.tex_no = tex_no
    track.brk_no = number if track_type == "BRK" else 0
    track.btk_no = matrix if track_type == "BTK" else 0
    track["bmd_prev_tex_no"] = tex_no
    return True


def _set_image_colorspace(image, name):
    """Change an image's color space without losing its pixels.

    Blender regenerates a ``GENERATED`` image (which every imported texture is)
    when its color space changes, which throws the buffer away - so the pixels
    are kept in memory and written back.
    """
    try:
        if image.colorspace_settings.name == name:
            return
    except Exception:
        return
    buffer = None
    try:
        if image.source == "GENERATED" and image.has_data:
            size = int(image.size[0]) * int(image.size[1]) * 4
            if size > 0:
                from array import array
                buffer = array("f", [0.0]) * size
                image.pixels.foreach_get(buffer)
    except Exception:
        buffer = None
    try:
        image.colorspace_settings.name = name
    except Exception:
        return
    if buffer is not None:
        try:
            image.pixels.foreach_set(buffer)
            image.update()
        except Exception:
            pass


def _sync_image_colorspace(image, fmt):
    """Data formats (I4/I8/IA4/IA8) are sampled raw, color formats as sRGB."""
    from .j3d import gx_texture as gx
    try:
        value = fmt if isinstance(fmt, int) else gx.NAME_TO_FORMAT.get(str(fmt))
        if value is None:
            return
        wanted = ("Non-Color" if int(value) in gx.DATA_FORMATS else "sRGB")
    except (TypeError, ValueError):
        return
    _set_image_colorspace(image, wanted)


def _refresh_recovery_for_image(image):
    """Re-sync "Texture to TEV" in materials whose own slot uses *image*.

    An image that only sits in a ``bmd_tex<N>`` node (a BTP preview frame or a
    manual swap) is not part of the material, so its format must not touch the
    material's conversion nodes.
    """
    try:
        from . import blender_mat
    except Exception:
        return
    keys = {texture_key(image)}
    raw = image.get("bmd_keys")
    if raw:
        try:
            keys.update(str(key) for key in json.loads(raw))
        except Exception:
            pass
    keys.discard("")
    if not keys:
        return
    for material in bpy.data.materials:
        tree = getattr(material, "node_tree", None)
        if tree is None:
            continue
        try:
            names = {name for name in material_texture_keys(material) if name}
        except Exception:
            continue
        if not (names & keys):
            continue
        try:
            blender_mat.refresh_texture_recovery(material)
        except Exception:
            pass


def _image_format_changed(self, context):
    image = self.id_data
    if image is None:
        return

    if not image_format_allowed(image, self.format):
        orig = str(image.get("bmd_orig_format", ""))
        self.format = orig if orig in {i[0] for i in IMAGE_FORMAT_ITEMS} else "CMPR"
        return

    image.pop("bmd_format_auto", None)
    # The format decides how the image must be sampled (raw intensity vs sRGB),
    # and with it whether the material needs its "Texture to TEV" node.
    _sync_image_colorspace(image, self.format)
    _refresh_recovery_for_image(image)


def _image_gx2_format_changed(self, context):
    image = self.id_data
    if image is None:
        return
    low = GX2_FORMAT_ID_BY_KEY.get(str(self.gx2_format))
    if low is None:
        return
    old = int(image.get("bmd_gx2_format_raw", 0) or 0)
    image["bmd_gx2_format_raw"] = (old & ~0xFF) | int(low)
    key, raw = default_gx2_channel_map(str(self.gx2_format))
    image["bmd_gx2_comp_map_raw"] = int(raw)
    if str(self.gx2_comp_map) != key:
        self.gx2_comp_map = key
    # CUSTOM presets do not write the raw field themselves.
    image["bmd_gx2_comp_map_raw"] = int(raw)


def _image_gx2_comp_map_changed(self, context):
    image = self.id_data
    if image is None:
        return
    raw = GX2_COMP_MAP_RAW.get(str(self.gx2_comp_map))
    if raw is not None:
        image["bmd_gx2_comp_map_raw"] = int(raw)


def _image_key_changed(self, context):
    self.key_custom = True


def _image_wrap_changed(self, context):
    image = self.id_data
    for material in bpy.data.materials:
        tree = material.node_tree
        if tree is None:
            continue
        for node in tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is image:
                try:
                    from . import blender_mat
                    blender_mat.apply_wrap_to_node(
                        node, int(self.wrap_s), int(self.wrap_t), material)
                except Exception:
                    pass


def _image_max_lod_changed(self, context):
    self.max_lod_custom = True


def _update_slot_mip_levels(image, mips):
    """Keep the slots that use *image* on the automatic max LOD."""
    if image is None:
        return
    key = texture_key(image)
    for obj in bpy.data.objects:
        try:
            slots = obj.bmd_texture_list
        except Exception:
            continue
        was_loading = bool(obj.get("bmd_texture_loading", False))
        obj["bmd_texture_loading"] = True
        try:
            for slot in slots:
                if slot.image is image or (key and texture_slot_key(slot) == key):
                    if not slot.max_lod_custom:
                        slot.max_lod = (mips - 1) * 8
        finally:
            if not was_loading and "bmd_texture_loading" in obj:
                del obj["bmd_texture_loading"]


def _image_mip_count_changed(self, context):
    if self.max_lod_custom:
        return
    mips = max(1, int(self.mip_count))
    self.max_lod = (mips - 1) * 8
    self.max_lod_custom = False
    _update_slot_mip_levels(self.id_data, mips)


def image_interpolation(mag_filter):
    """Blender has one interpolation mode; the GX magnification filter selects it."""
    return "Closest" if int(mag_filter) == 0 else "Linear"


def _image_filter_changed(self, context):
    image = self.id_data
    interpolation = image_interpolation(self.mag_filter)
    for material in bpy.data.materials:
        tree = material.node_tree
        if tree is None:
            continue
        for node in tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is image:
                try:
                    node.interpolation = interpolation
                except Exception:
                    pass


def slot_sampler(slot, image=None):
    """Sampler state of one TEX1 entry as a plain dict.

    Prefers the slot; falls back to the legacy image fields so slots saved
    before the sampler moved can still be read before migration runs.
    """
    if slot is not None and bool(getattr(slot, "sampler_ready", False)):
        data = {
            "wrap_s": int(slot.wrap_s), "wrap_t": int(slot.wrap_t),
            "min_filter": int(slot.min_filter),
            "mag_filter": int(slot.mag_filter),
            "min_lod": int(slot.min_lod), "max_lod": int(slot.max_lod),
            "max_lod_custom": bool(slot.max_lod_custom),
            "lod_bias": int(slot.lod_bias),
        }
        if slot.get("bmd_transparency") is not None:
            data["transparency"] = int(slot["bmd_transparency"])
        if slot.get("bmd_flags10"):
            data["flags10"] = str(slot["bmd_flags10"])
        return data
    if image is None and slot is not None:
        image = slot.image
    legacy = getattr(image, "bmd", None) if image is not None else None
    if legacy is None:
        return {}
    data = {
        "wrap_s": int(getattr(legacy, "wrap_s", 1)),
        "wrap_t": int(getattr(legacy, "wrap_t", 1)),
        "min_filter": int(getattr(legacy, "min_filter", 1)),
        "mag_filter": int(getattr(legacy, "mag_filter", 1)),
        "min_lod": int(getattr(legacy, "min_lod", 0)),
        "max_lod": int(getattr(legacy, "max_lod", 0)),
        "max_lod_custom": bool(getattr(legacy, "max_lod_custom", False)),
        "lod_bias": int(getattr(legacy, "lod_bias", 0)),
    }
    if image.get("bmd_transparency") is not None:
        data["transparency"] = int(image["bmd_transparency"])
    if image.get("bmd_flags10"):
        data["flags10"] = str(image["bmd_flags10"])
    return data


def sampler_for_image(image):
    """Sampler of the first texture slot that uses *image* (BTI/defaults)."""
    if image is None:
        return {}
    key = texture_key(image)
    for obj in bpy.data.objects:
        try:
            slots = obj.bmd_texture_list
        except Exception:
            continue
        for slot in slots:
            if slot.image is image or (key and texture_slot_key(slot) == key):
                return slot_sampler(slot, image)
    return slot_sampler(None, image)


def refresh_slot_sampler(owner, index):
    """Push one slot's sampler state into the materials that use it."""
    if owner is None:
        return
    try:
        slots = owner.bmd_texture_list
        if not 0 <= int(index) < len(slots):
            return
        slot = slots[int(index)]
    except Exception:
        return
    sampler = slot_sampler(slot)
    if not sampler:
        return
    mag_filter = int(sampler.get("mag_filter", 1))
    interpolation = image_interpolation(mag_filter)
    try:
        from . import blender_mat
    except Exception:
        return
    for material in _sync_materials(owner):
        raw = material.get("bmd_texture_slots")
        if not raw:
            continue
        try:
            mapping = json.loads(raw)
        except Exception:
            continue
        tree = getattr(material, "node_tree", None)
        if tree is None:
            continue
        for material_slot, texture_index in enumerate(mapping):
            if texture_index != int(index):
                continue
            slot_index = int(material_slot)
            wrap_s = int(sampler.get("wrap_s", 1))
            wrap_t = int(sampler.get("wrap_t", 1))

            def owns_texture(node):
                if node.name == f"bmd_tex{slot_index}":
                    return True
                for prop in ("bmd_tev_image_slot", "bmd_indirect_map_slot"):
                    raw = node.get(prop)
                    if raw is None:
                        continue
                    try:
                        if int(raw) == slot_index:
                            return True
                    except (TypeError, ValueError):
                        pass
                return False

            # Update every sampling context of this material slot.  Each one
            # owns a separate UV/texMtx/texGen/Wrap chain, so they must all
            # receive the new sampler and refresh their own wrap node.
            for node_name in [item.name for item in tree.nodes]:
                node = tree.nodes.get(node_name)
                if (node is None or node.type != "TEX_IMAGE"
                        or not owns_texture(node)):
                    continue
                try:
                    blender_mat.set_node_sampler(
                        node, wrap_s, wrap_t, interpolation,
                        mag_filter=mag_filter)
                    blender_mat.apply_wrap_to_node(
                        node, wrap_s, wrap_t, material)
                except Exception:
                    pass


def migrate_texture_samplers(owner):
    """Move merged image-level sampler state onto the texture slots.

    Old scenes stored wrap/filter/LOD/bias on the image, so every slot that
    shared the pixels also shared (and overwrote) those values.  Fill each
    slot once from its image and mark it; ``sampler_ready`` makes this
    idempotent.  Returns True when anything was migrated.
    """
    if owner is None:
        return False
    try:
        slots = owner.bmd_texture_list
    except Exception:
        return False
    if not len(slots):
        return False
    pending = [slot for slot in slots
               if not bool(getattr(slot, "sampler_ready", False))]
    if not pending:
        return False
    was_loading = bool(owner.get("bmd_texture_loading", False))
    owner["bmd_texture_loading"] = True
    try:
        for slot in pending:
            sampler = slot_sampler(None, slot.image or image_by_key(slot.key))
            slot.wrap_s = str(int(sampler.get("wrap_s", 1)))
            slot.wrap_t = str(int(sampler.get("wrap_t", 1)))
            slot.min_filter = str(int(sampler.get("min_filter", 1)))
            slot.mag_filter = str(int(sampler.get("mag_filter", 1)))
            slot.min_lod = int(sampler.get("min_lod", 0))
            slot.max_lod = int(sampler.get("max_lod", 0))
            slot.max_lod_custom = bool(sampler.get("max_lod_custom", False))
            slot.lod_bias = int(sampler.get("lod_bias", 0))
            if "transparency" in sampler:
                slot["bmd_transparency"] = int(sampler["transparency"])
            if sampler.get("flags10"):
                slot["bmd_flags10"] = str(sampler["flags10"])
            slot.sampler_ready = True
    finally:
        if not was_loading and "bmd_texture_loading" in owner:
            del owner["bmd_texture_loading"]
    return True


def texture_slot_key(slot):
    """Stable key of a texture slot (the image key is authoritative)."""
    if slot.image is not None:
        return texture_key(slot.image)
    if slot.key:
        return str(slot.key)
    return ""


def image_by_key(key):
    if not key:
        return None
    for image in bpy.data.images:
        if texture_key(image) == key:
            return image
        raw = image.get("bmd_keys")
        if raw:
            try:
                if key in json.loads(raw):
                    return image
            except Exception:
                pass
    return None


def sync_texture_legacy(arm_obj):
    """Keep the old bmd_textures / bmd_texture_keys arrays in sync."""
    names, keys = [], []
    for slot in arm_obj.bmd_texture_list:
        key = str(slot.key or "") or texture_slot_key(slot)
        name = slot.name
        if slot.image is not None:
            # Legacy arrays stored image datablock names, not BMD names.
            name = slot.image.name
        names.append(name)
        keys.append(key)
    arm_obj["bmd_textures"] = names
    arm_obj["bmd_texture_keys"] = keys


def refresh_btp_mapping(owner):
    """Refresh BTP preview mappings after an actual texture-list edit."""
    try:
        from . import btp_preview
        btp_preview.refresh_owner_mapping(owner)
    except Exception:
        pass


def texture_list(arm_obj):
    """Read-only texture list: never migrates legacy data (safe in draw)."""
    if arm_obj is None:
        return ()
    return arm_obj.bmd_texture_list


def ensure_texture_list(arm_obj):
    """Return the texture list, rebuilding it from the legacy arrays if needed."""
    coll = arm_obj.bmd_texture_list
    if len(coll):
        migrate_texture_samplers(arm_obj)
        return coll
    names = list(arm_obj.get("bmd_textures", []))
    keys = list(arm_obj.get("bmd_texture_keys", []))
    if not keys and names:
        keys = [""] * len(names)
    if not keys:
        return coll
    was_loading = bool(arm_obj.get("bmd_texture_loading", False))
    arm_obj["bmd_texture_loading"] = True
    try:
        for i, key in enumerate(keys):
            slot = coll.add()
            slot.key = str(key)
            image = image_by_key(key)
            slot.image = image
            if image is not None:
                slot.name = str(image.get("bmd_name") or
                                 (names[i] if i < len(names) else clean_texture_name(image)))
            else:
                slot.name = str(names[i]) if i < len(names) else ""
    finally:
        if not was_loading and "bmd_texture_loading" in arm_obj:
            del arm_obj["bmd_texture_loading"]
    sync_texture_legacy(arm_obj)
    return coll


def texture_slot(arm_obj, image):
    """(index, slot) of *image* in the BMD texture list, or (-1, None)."""
    if arm_obj is None or image is None:
        return -1, None
    key = texture_key(image)
    for i, slot in enumerate(texture_list(arm_obj)):
        if slot.image == image or texture_slot_key(slot) == key:
            return i, slot
    return -1, None


def active_material_json(material):
    """JSON of the MAT3 data the material currently uses.

    An imported shader preset (``bmd_shader_material``) shadows the original
    ``bmd_material`` until it is reset, so the original stays available for the
    reset without a rebuild of the scene.
    """
    if material is None:
        return None
    # Legacy simple-preview materials are plain custom materials now.
    if material.get("bmd_simple"):
        return None
    if material.get("bmd_shader_active") and material.get("bmd_shader_material"):
        return str(material["bmd_shader_material"])
    return material.get("bmd_material")


def material_texture_slots(mat, owner=None, store=True):
    """BMD texture index per material texture slot (8 entries).

    ``owner``/``store`` are kept for the callers that still pass them; the
    mapping is stored on the material by the importer and by the texture UI.
    """
    raw = mat.get("bmd_texture_slots")
    slots = None
    if raw:
        try:
            slots = json.loads(raw)
        except Exception:
            slots = None
    if slots is None:
        return [None] * 8
    return list(slots)[:8]


def set_material_texture_slots(mat, slots):
    values = list(slots)[:8]
    while len(values) < 8:
        values.append(None)
    mat["bmd_texture_slots"] = json.dumps(values, separators=(",", ":"))


def _texture_slot_match_names(slot):
    """Normalised names a texture slot can be matched by."""
    names = set()
    if slot.name:
        names.add(str(slot.name))
    image = slot.image
    if image is not None:
        names.add(clean_texture_name(image))
        stored = image.get("bmd_name")
        if stored:
            names.add(str(stored))
    key = texture_slot_key(slot)
    if key:
        names.add(str(key))
    return {strip_blender_suffix(name) for name in names if name}


def ensure_material_texture_slots(owner, material):
    """Add empty named slots for material textures missing from *owner*.

    Mirrors shader-preset import: the material keeps its MAT3 references, but
    a texture the target model does not have is represented by an empty slot
    the user can fill instead of copying pixels from the source model.  The
    material's slot indices are not rewritten, so a shared material can still
    be exported by its original model.
    """
    if owner is None or material is None:
        return False
    native = material_texture_keys(material)
    if not any(native):
        return False
    try:
        textures = ensure_texture_list(owner)
    except Exception:
        return False

    by_name = set()
    for slot in textures:
        by_name.update(_texture_slot_match_names(slot))

    created = False
    for key in native:
        if not key:
            continue
        name = strip_blender_suffix(str(key))
        if name in by_name:
            continue
        slot = textures.add()
        slot.name = name
        try:
            slot.auto_created = True
            slot.sampler_ready = True
        except Exception:
            pass
        by_name.add(name)
        created = True
    if created:
        try:
            sync_texture_legacy(owner)
        except Exception:
            pass
    return created


def retarget_material_texture_slots(owner, material):
    """Point a material at *owner*'s slots, creating empty ones if needed."""
    if owner is None or material is None:
        return False
    native = material_texture_keys(material)
    if not any(native):
        return False
    ensure_material_texture_slots(owner, material)
    try:
        textures = ensure_texture_list(owner)
    except Exception:
        return False

    by_name = {}
    for index, slot in enumerate(textures):
        for name in _texture_slot_match_names(slot):
            previous = by_name.get(name)
            if (previous is None
                    or (textures[previous].image is None
                        and slot.image is not None)):
                by_name[name] = index

    slots = material_texture_slots(material, owner)
    changed = False
    for slot_index, key in enumerate(list(native)[:8]):
        if not key:
            continue
        name = strip_blender_suffix(str(key))
        target = by_name.get(name)
        if target is None:
            continue
        while len(slots) <= slot_index:
            slots.append(None)
        if slots[slot_index] != target:
            slots[slot_index] = target
            changed = True
    if changed:
        set_material_texture_slots(material, slots)
    tree = getattr(material, "node_tree", None)
    if tree is not None:
        for slot_index, target in enumerate(slots):
            node = tree.nodes.get(f"bmd_tex{slot_index}")
            if node is None or node.type != "TEX_IMAGE":
                continue
            image = (textures[target].image
                     if target is not None and 0 <= target < len(textures)
                     else None)
            if node.image != image:
                node.image = image
                _refresh_texture_wrap(node, material)
    return changed


def material_slots_match_owner(owner, material):
    """True when the material's stored slots already name the owner's slots."""
    if owner is None or material is None:
        return True
    native = material_texture_keys(material)
    if not any(native):
        return True
    try:
        textures = ensure_texture_list(owner)
    except Exception:
        return True
    current = material_texture_slots(material, owner)
    for slot_index, key in enumerate(list(native)[:8]):
        if not key:
            continue
        name = strip_blender_suffix(str(key))
        if slot_index >= len(current):
            return False
        target = current[slot_index]
        if target is None or not (0 <= target < len(textures)):
            return False
        if name not in _texture_slot_match_names(textures[target]):
            return False
    return True


def material_texture_keys(mat):
    """Native texture key per material slot (8 entries), from the MAT3 data.

    The node tree may show a different image (BTP preview or a manual swap), so
    the material's own ``texNames`` is the authority for its texture slots.
    """
    stored = active_material_json(mat)
    if stored:
        try:
            data = json.loads(stored)
        except Exception:
            data = {}
    else:
        data = {}
    return [str(name) if name else None
            for name in (data.get("texNames") or [])][:8]


def owner_meshes(owner):
    """Mesh objects whose texture list / materials belong to *owner*."""
    if owner is None:
        return []
    if owner.type == "MESH":
        return [owner]
    if owner.type == "ARMATURE":
        return [obj for obj in bpy.data.objects
                if obj.type == "MESH" and target_armature(obj) is owner]
    return []


def owner_materials(owner):
    """Materials used by *owner* (only these may follow its texture list)."""
    result, seen = [], set()
    for mesh in owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None or material.name in seen:
                continue
            seen.add(material.name)
            result.append(material)
    return result


def _sync_materials(owner):
    """Materials the texture list of *owner* is allowed to update."""
    if owner is None:
        return list(bpy.data.materials)
    return owner_materials(owner)


def set_active_mat3_json(material, text):
    """Store MAT3 JSON where the material currently reads it from."""
    if material.get("bmd_shader_active") and "bmd_shader_material" in material:
        material["bmd_shader_material"] = text
    else:
        material["bmd_material"] = text


def remap_material_texture_slots(owner, mapping):
    for material in _sync_materials(owner):
        if not is_bmd_material(material):
            continue
        slots = material_texture_slots(material, owner)
        new = [mapping.get(s, s) if s is not None else None for s in slots]
        if new != slots:
            set_material_texture_slots(material, new)


def remove_material_texture_slot(owner, index):
    for material in _sync_materials(owner):
        if not is_bmd_material(material):
            continue
        slots = material_texture_slots(material, owner)
        changed = False
        for n, s in enumerate(slots):
            if s is None:
                continue
            if s == index:
                slots[n] = None
                changed = True
            elif s > index:
                slots[n] = s - 1
                changed = True
        if changed:
            set_material_texture_slots(material, slots)


def material_slot_users(owner, index):
    return sum(1 for material in _sync_materials(owner)
               if index in material_texture_slots(material, owner, store=False))


def _auto_slot_needed_by_name(owner, slot):
    """True when a material on *owner* still names this auto-created slot."""
    name = strip_blender_suffix(str(slot.name or ""))
    if not name:
        return False
    for material in _sync_materials(owner):
        if not is_bmd_material(material):
            continue
        for key in material_texture_keys(material):
            if key and strip_blender_suffix(str(key)) == name:
                return True
    return False


def prune_auto_texture_slots(owner):
    """Remove empty slots the add-on created for a material that is gone.

    Empty assignment slots stay while a material uses them.  Undoing the
    material assignment leaves them unused, so undo/redo can drop them again
    without touching slots the user created or filled.
    """
    try:
        slots = owner.bmd_texture_list
    except Exception:
        return 0
    removed = 0
    for index in range(len(slots) - 1, -1, -1):
        slot = slots[index]
        if not getattr(slot, "auto_created", False):
            continue
        if slot.image is not None or slot.key:
            continue
        if _auto_slot_needed_by_name(owner, slot):
            continue
        if material_slot_users(owner, index) > 0:
            continue
        remove_material_texture_slot(owner, index)
        slots.remove(index)
        removed += 1
    if removed:
        try:
            sync_texture_legacy(owner)
        except Exception:
            pass
    return removed


def clear_material_textures(old_key, slot_index=None, owner=None):
    """Clear the material image but keep the texture link for a later assignment."""
    if not old_key:
        return
    for material in _sync_materials(owner):
        if not is_bmd_material(material):
            continue
        tree = material.node_tree
        slots = (material_texture_slots(material, owner)
                 if slot_index is not None and owner is not None else None)
        if slots is not None and any(s is not None for s in slots):
            if tree is None:
                continue
            for n, s in enumerate(slots):
                if s != slot_index:
                    continue
                node = tree.nodes.get(f"bmd_tex{n}")
                if node is not None and node.type == "TEX_IMAGE":
                    node.image = None
                    node["bmd_cleared_texture"] = old_key
                    _refresh_texture_wrap(node, material)
            continue
        if tree is None:
            continue
        stored = active_material_json(material)
        if stored:
            try:
                data = json.loads(stored)
            except Exception:
                data = None
            if data is not None:
                for slot, name in enumerate(data.get("texNames") or []):
                    if name != old_key:
                        continue
                    node = tree.nodes.get(f"bmd_tex{slot}")
                    if node is not None and node.type == "TEX_IMAGE":
                        node.image = None
                        node["bmd_cleared_texture"] = old_key
                        _refresh_texture_wrap(node, material)
        for node in tree.nodes:
            if (node.type == "TEX_IMAGE" and node.image is not None
                    and texture_key(node.image) == old_key):
                node["bmd_cleared_texture"] = old_key
                node.image = None
                _refresh_texture_wrap(node, material)


def _refresh_texture_wrap(node, material):
    """Refresh the wrap group after a texture node's image changes."""
    try:
        from . import blender_mat
        blender_mat.refresh_texture_wrap(node, material)
    except Exception:
        pass


def _refresh_recovery(material):
    """Re-sync the "Texture to TEV" nodes of a material after an image change."""
    try:
        from . import blender_mat
        blender_mat.refresh_texture_recovery(material)
    except Exception:
        pass


def retarget_material_textures(old_key, new_key, new_image, slot_index=None,
                               owner=None, drop_slot=False):
    """Point the materials linked to the changed BMD texture at its replacement."""
    # A slot that had no image yet has no old key; the slot index is enough to
    # find the materials that reference it (shader presets create such slots).
    if not old_key and slot_index is None:
        return
    for material in _sync_materials(owner):
        if not is_bmd_material(material):
            continue
        tree = material.node_tree
        slots = (material_texture_slots(material, owner)
                 if slot_index is not None and owner is not None else None)
        if slots is not None and any(s is not None for s in slots):
            stored = active_material_json(material)
            data = None
            if stored:
                try:
                    data = json.loads(stored)
                except Exception:
                    data = None
            names_changed = False
            slots_changed = False
            for n, s in enumerate(slots):
                if s != slot_index:
                    continue
                if data is not None:
                    names = list(data.get("texNames") or [])
                    while len(names) < 8:
                        names.append(None)
                    names[n] = new_key or None
                    data["texNames"] = names
                    names_changed = True
                if tree is not None:
                    node = tree.nodes.get(f"bmd_tex{n}")
                    if node is not None and node.type == "TEX_IMAGE":
                        node.image = new_image
                        _refresh_texture_wrap(node, material)
                        if "bmd_cleared_texture" in node:
                            del node["bmd_cleared_texture"]
                if drop_slot and not new_key:
                    slots[n] = None
                    slots_changed = True
            if names_changed:
                set_active_mat3_json(material,
                                     json.dumps(data, separators=(",", ":")))
            if slots_changed:
                set_material_texture_slots(material, slots)
            _refresh_recovery(material)
            continue
        stored = active_material_json(material)
        data = None
        if stored:
            try:
                data = json.loads(stored)
            except Exception:
                data = None
        if data is not None:
            names = data.get("texNames")
            if names:
                changed = False
                for slot, name in enumerate(names):
                    if name != old_key:
                        continue
                    names[slot] = new_key or None
                    changed = True
                    if tree is not None:
                        node = tree.nodes.get(f"bmd_tex{slot}")
                        if node is not None and node.type == "TEX_IMAGE":
                            node.image = new_image
                            _refresh_texture_wrap(node, material)
                            if "bmd_cleared_texture" in node:
                                del node["bmd_cleared_texture"]
                if changed:
                    set_active_mat3_json(material,
                                         json.dumps(data, separators=(",", ":")))
        if tree is None:
            continue
        for node in tree.nodes:
            if node.type != "TEX_IMAGE":
                continue
            if node.get("bmd_cleared_texture") == old_key:
                node.image = new_image
                _refresh_texture_wrap(node, material)
                del node["bmd_cleared_texture"]
            elif (node.image is not None
                  and texture_key(node.image) == old_key):
                node.image = new_image
                _refresh_texture_wrap(node, material)
        _refresh_recovery(material)


def _texture_slot_image_changed(self, context):
    arm_obj = self.id_data
    if arm_obj is None or arm_obj.get("bmd_texture_loading"):
        return
    if self.image is not None and getattr(self, "auto_created", False):
        self.auto_created = False
    old_key = str(self.key or "")
    image = self.image
    new_key = texture_key(image) if image is not None else ""
    slot_index = None
    for i, slot in enumerate(arm_obj.bmd_texture_list):
        if slot == self:
            slot_index = i
            break
    if image is None:
        if old_key:
            clear_material_textures(old_key, slot_index, arm_obj)
            # The BMD name belonged to the removed texture; a slot that never
            # had an image keeps the name it was created with (shader presets
            # create named, empty slots that the user fills in later).
            self.name = ""
        # Keep self.key so a new image can restore the material link.
        sync_texture_legacy(arm_obj)
        refresh_btp_mapping(arm_obj)
        return
    retarget_material_textures(old_key, new_key, image, slot_index, arm_obj)
    self.key = new_key
    # Replacing an assigned texture renames the slot after the new image.  A slot
    # that had no image yet keeps the name it was created with (a shader preset
    # creates named, empty slots that the user fills in later).
    if old_key or not self.name:
        stored = image.get("bmd_name")
        self.name = str(stored) if stored else clean_texture_name(image)
    sync_texture_legacy(arm_obj)
    refresh_btp_mapping(arm_obj)


def _texture_slot_name_changed(self, context):
    arm_obj = self.id_data
    if arm_obj is None or arm_obj.get("bmd_texture_loading"):
        return
    if getattr(self, "auto_created", False):
        self.auto_created = False
    if self.image is not None:
        if self.name:
            self.image["bmd_name"] = self.name
        elif "bmd_name" in self.image:
            del self.image["bmd_name"]
    sync_texture_legacy(arm_obj)


def _slot_sampler_changed(self, context):
    owner = self.id_data
    if owner is None or owner.get("bmd_texture_loading"):
        return
    try:
        index = next((i for i, slot in enumerate(owner.bmd_texture_list)
                      if slot == self), None)
    except Exception:
        index = None
    if index is not None:
        refresh_slot_sampler(owner, index)


def _slot_max_lod_changed(self, context):
    owner = self.id_data
    if owner is not None and owner.get("bmd_texture_loading"):
        return
    self.max_lod_custom = True
    _slot_sampler_changed(self, context)


class BMDTextureSlot(PropertyGroup):
    image: PointerProperty(type=bpy.types.Image, name="Image",
                           update=_texture_slot_image_changed, options=set())
    name: StringProperty(name="BMD Name", update=_texture_slot_name_changed,
                         options=set())
    key: StringProperty(options={"HIDDEN"})
    # GX sampler state belongs to the TEX1 entry, not to the pixel block: two
    # entries may share one image and still clamp/repeat it differently.
    wrap_s: EnumProperty(name="Wrap S", items=WRAP_ITEMS, default="1",
                         update=_slot_sampler_changed, options=set())
    wrap_t: EnumProperty(name="Wrap T", items=WRAP_ITEMS, default="1",
                         update=_slot_sampler_changed, options=set())
    min_filter: EnumProperty(name="Min Filter", items=MIN_FILTER_ITEMS,
                             default="1", update=_slot_sampler_changed,
                             options=set())
    mag_filter: EnumProperty(name="Mag Filter", items=MAG_FILTER_ITEMS,
                             default="1", update=_slot_sampler_changed,
                             options=set())
    min_lod: IntProperty(name="Min LOD", default=0, min=-128, max=127,
                         description="Raw GX LOD value (1/8 units)",
                         update=_slot_sampler_changed, options=set())
    max_lod: IntProperty(name="Max LOD", default=0, min=-128, max=127,
                         description="Raw GX LOD value (1/8 units)",
                         update=_slot_max_lod_changed, options=set())
    max_lod_custom: BoolProperty(default=False, options={"HIDDEN"})
    # Set on empty slots the add-on creates when a material is moved to a model
    # that lacks its textures.  Undo can then remove them again.
    auto_created: BoolProperty(default=False, options={"HIDDEN"})
    lod_bias: IntProperty(name="LOD Bias", default=0, min=-32768, max=32767,
                          description="Raw GX LOD bias (1/100 units)",
                          update=_slot_sampler_changed, options=set())
    # False on slots saved before the sampler state moved here; the image still
    # carries the merged values and ``migrate_texture_samplers`` copies them.
    sampler_ready: BoolProperty(default=False, options={"HIDDEN"})


class BMDImageProps(PropertyGroup):
    format: EnumProperty(
        name="GX Format", items=IMAGE_FORMAT_ITEMS, default="CMPR",
        description="Texture format used when exporting this image",
        update=_image_format_changed, options=set())
    gx2_format: EnumProperty(
        name="GX2 Format", items=GX2_FORMAT_ITEMS, default="R8_G8_B8_A8",
        description="GX2 surface format displayed for the WiiU profile",
        update=_image_gx2_format_changed, options=set())
    gx2_comp_map: EnumProperty(
        name="Channel Map", items=GX2_COMP_MAP_ITEMS, default="RGBA",
        description="GX2 channel map preset displayed for the WiiU profile",
        update=_image_gx2_comp_map_changed, options=set())
    key: StringProperty(
        name="BMD Key",
        description="Unique key used by materials to reference this texture. "
                    "Empty = use the image datablock name",
        update=_image_key_changed,
        options=set(),
    )
    key_custom: BoolProperty(default=False, options={"HIDDEN"})
    # Legacy sampler fields.  The sampler state now lives on BMDTextureSlot;
    # these stay defined so old .blend files load their merged values and
    # ``migrate_texture_samplers`` can copy them onto the slots.
    wrap_s: EnumProperty(name="Wrap S", items=WRAP_ITEMS, default="1",
                         update=_image_wrap_changed, options=set())
    wrap_t: EnumProperty(name="Wrap T", items=WRAP_ITEMS, default="1",
                         update=_image_wrap_changed, options=set())
    min_filter: EnumProperty(name="Min Filter", items=MIN_FILTER_ITEMS,
                             default="1", options=set())
    mag_filter: EnumProperty(name="Mag Filter", items=MAG_FILTER_ITEMS, default="1",
                             update=_image_filter_changed, options=set())
    min_lod: IntProperty(name="Min LOD", default=0, min=-128, max=127,
                         description="Raw GX LOD value (1/8 units)",
                         options=set())
    max_lod: IntProperty(name="Max LOD", default=0, min=-128, max=127,
                         description="Raw GX LOD value (1/8 units)",
                         update=_image_max_lod_changed, options=set())
    max_lod_custom: BoolProperty(default=False, options={"HIDDEN"})
    lod_bias: IntProperty(name="LOD Bias", default=0, min=-32768, max=32767,
                          description="Raw GX LOD bias (1/100 units)",
                          options=set())
    mip_count: IntProperty(name="Mip Levels", default=1, min=1, max=13,
                           description="Number of mip levels",
                           update=_image_mip_count_changed, options=set())
    external: BoolProperty(name="External .bti", default=False,
                           description="Store this texture outside the BMD file (external texc/*.bti)."
                                       "Use File > Export > J3D Textures (.bti) to write "
                                       "external textures to a folder.",
                           options=set())


def axis_fix(arm_obj):
    """Bone frame correction that was used when the armature was imported."""
    return R_FIX if arm_obj.get("bmd_bone_axis", "X") == "X" else np.eye(4)


def mesh_object_poll(_self, obj):
    """PointerProperty poll for mesh objects."""
    return obj is not None and obj.type == "MESH"


def bmd_mesh_poll(_self, obj):
    """PointerProperty poll for meshes initialized/imported as BMD."""
    return obj is not None and obj.type == "MESH" and is_bmd_object(obj)


def target_armature(obj):
    """Return the armature that deforms *obj*, if any."""
    if obj is None:
        return None

    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent

    for modifier in obj.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is not None:
            return modifier.object

    return None


# ---------------------------------------------------------------------------
# Material node helpers shared by the importer and the material preview
# ---------------------------------------------------------------------------

def material_meshes(material, owner=None):
    """Mesh datablocks that use *material*, optionally limited to *owner*."""
    if material is None:
        return []

    scopes = []
    if owner is not None:
        if owner.type == "MESH":
            scopes.append([owner])
        elif owner.type == "ARMATURE":
            scopes.append([obj for obj in bpy.data.objects
                           if obj.type == "MESH"
                           and target_armature(obj) is owner])
    scopes.append([obj for obj in bpy.data.objects if obj.type == "MESH"])

    for scope in scopes:
        meshes = []
        for obj in scope:
            if obj.data is None:
                continue
            if not any(slot.material is material for slot in obj.material_slots):
                continue
            if obj.data not in meshes:
                meshes.append(obj.data)
        if meshes:
            return meshes

    return []


def uv_layer_names(material, owner=None):
    """UV layer names of the meshes that use *material*, in mesh order."""
    names = []
    for mesh in material_meshes(material, owner):
        for layer in mesh.uv_layers:
            if layer.name not in names:
                names.append(layer.name)

    return names


def uv_channel_exists(material, index, owner=None):
    """True when any mesh using *material* has UV channel *index*."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        return False
    if not 0 <= index < 8:
        return False
    meshes = material_meshes(material, owner)
    if not meshes:
        # No mesh uses the material yet; nothing contradicts the channel.
        return True
    names = uv_layer_names(material, owner)
    if f"UV{index}" in names:
        return True
    return any(len(mesh.uv_layers) > index for mesh in meshes)


def uv_layer_name(material, index=0, owner=None):
    """Real UV layer name for UV channel *index* of *material*'s meshes.

    BMD import creates ``UV<n>`` layers after the materials, so until a mesh
    uses the material the importer's naming is returned unchanged.  Custom
    meshes keep their own layer names (``UVMap``, ``UVMap.001``, ...), which
    are used instead of a non-existent ``UV<n>``.
    """
    try:
        index = max(0, int(index))
    except (TypeError, ValueError):
        index = 0

    preferred = f"UV{index}"
    names = uv_layer_names(material, owner)
    if not names:
        # No mesh uses the material yet (BMD import creates the UV<n> layers
        # afterwards) -> keep the importer's naming.  Meshes without any UV
        # layer fall back to the active UV map instead of a missing name.
        return "" if material_meshes(material, owner) else preferred

    if preferred in names:
        return preferred

    for mesh in material_meshes(material, owner):
        if len(mesh.uv_layers) > index:
            return mesh.uv_layers[index].name

    return names[0]


# ---------------------------------------------------------------------------
# Explicitly initialize a custom mesh as a BMD model
# ---------------------------------------------------------------------------

def default_vertex_formats():
    """F32 position/normal/UV formats used for a newly initialized model."""
    return ([(9, 0, 4, 0), (10, 0, 4, 0)]
            + [(13 + index, 1, 4, 0) for index in range(8)])


def _format_table_json(formats):
    return json.dumps({str(int(attr)): [int(components), int(typ), int(frac)]
                       for attr, components, typ, frac in formats},
                      separators=(",", ":"))


def _read_vertex_formats(obj):
    raw = obj.get("bmd_vtx_formats")

    if raw:
        try:
            table = json.loads(raw) if isinstance(raw, str) else raw
            return [(int(attr), *value) for attr, value in table.items()]
        except (TypeError, ValueError, AttributeError):
            pass

    return None


def _store_vertex_formats(obj, formats):
    obj["bmd_vtx_formats"] = _format_table_json(formats)
    apply_vertex_formats(obj, formats)


def model_mesh_name(arm):
    """Raw mesh object name associated with a BMD model owner."""
    if arm is None:
        return ""
    if getattr(arm, "type", None) == "MESH":
        return arm.name
    for obj in bpy.data.objects:
        if obj.type == "MESH" and target_armature(obj) is arm:
            return obj.name
    return arm.name


def model_label(arm):
    """Display a BMD model as ``<mesh_name>.bmd`` (without Blender suffix)."""
    if arm is None:
        return ""
    return f"{strip_blender_suffix(model_mesh_name(arm))}.bmd"


def euler_to_matrices(euler):
    """Vectorised version of :func:`j3d.model.euler_to_matrix`."""
    euler = np.asarray(euler, dtype=np.float64)
    rx, ry, rz = euler[:, 0], euler[:, 1], euler[:, 2]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    out = np.empty((len(euler), 3, 3), dtype=np.float64)
    out[:, 0, 0] = cz * cy
    out[:, 0, 1] = cz * sy * sx - sz * cx
    out[:, 0, 2] = cz * sy * cx + sz * sx
    out[:, 1, 0] = sz * cy
    out[:, 1, 1] = sz * sy * sx + cz * cx
    out[:, 1, 2] = sz * sy * cx - cz * sx
    out[:, 2, 0] = -sy
    out[:, 2, 1] = cy * sx
    out[:, 2, 2] = cy * cx
    return out


def trs_matrices(scale, euler, trans):
    """Vectorised version of :func:`trs_matrix` for a stack of samples."""
    scale = np.asarray(scale, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64)
    n = len(scale)
    out = np.zeros((n, 4, 4), dtype=np.float64)
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = euler_to_matrices(euler) * scale[:, None, :]
    out[:, :3, 3] = trans
    return out


def j3d_local_to_blender(L, s, fix, is_root=False):
    """J3D joint-local matrix -> Blender bone-local (rest-relative) matrix.

    ``s`` = Blender units per J3D unit, ``fix`` = bone frame correction (R_FIX or identity).
    For child bones the parent's bone frame cancels the left ``fix``; roots are relative to
    the armature, which has no such frame, so they keep it out.
    """
    M = C @ L @ C_INV @ fix
    if not is_root:
        M = fix.T @ M
    M[:3, 3] *= s
    return M


def j3d_local_to_blender_batch(L, s, fix, is_root=False):
    """Vectorised :func:`j3d_local_to_blender` for ``(n, 4, 4)`` matrices."""
    M = C @ L @ C_INV @ fix
    if np.ndim(is_root):
        child = ~np.asarray(is_root, dtype=bool)
        if child.any():
            M[child] = fix.T @ M[child]
    elif not is_root:
        M = fix.T @ M
    M[:, :3, 3] *= s
    return M


def blender_local_to_j3d(M, s, fix, is_root=False):
    """Inverse of :func:`j3d_local_to_blender`."""
    M = M.copy()
    M[:3, 3] /= s
    if not is_root:
        M = fix @ M
    return C_INV @ M @ fix.T @ C


def blender_local_to_j3d_batch(M, s, fix, is_root=False):
    """Vectorised :func:`blender_local_to_j3d` for ``(n, 4, 4)`` matrices."""
    M = M.copy()
    M[:, :3, 3] /= s
    if np.ndim(is_root):
        child = ~np.asarray(is_root, dtype=bool)
        if child.any():
            M[child] = fix @ M[child]
    elif not is_root:
        M = fix @ M
    return C_INV @ M @ fix.T @ C


def trs_matrix(scale, euler, trans):
    """4x4 matrix T * Rz*Ry*Rx * S (J3D joint convention)."""
    from .j3d.model import euler_to_matrix
    M = np.eye(4)
    M[:3, :3] = euler_to_matrix(*euler) * np.asarray(scale, dtype=np.float64)[None, :]
    M[:3, 3] = trans
    return M


def matrix_to_quat(R):
    """Rotation matrix -> quaternion (w, x, y, z)."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        q = (0.25 * k, (R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        k = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / k, 0.25 * k, (R[0, 1] + R[1, 0]) / k, (R[0, 2] + R[2, 0]) / k)
    elif R[1, 1] > R[2, 2]:
        k = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / k, (R[0, 1] + R[1, 0]) / k, 0.25 * k, (R[1, 2] + R[2, 1]) / k)
    else:
        k = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / k, (R[0, 2] + R[2, 0]) / k, (R[1, 2] + R[2, 1]) / k, 0.25 * k)
    q = np.array(q)
    return q / np.linalg.norm(q)


def split_trs(A):
    """Split a 3x3 matrix into the closest proper rotation and signed scales.

    ``A = R @ diag(scale)`` for a normal T*R*S matrix.  A non-uniformly
    scaled joint that rotates produces a shear; Blender pose bones cannot
    store shear, so the closest rotation is returned and ``shear`` reports
    the maximum deviation from it (0 for an exact T*R*S matrix).
    """
    A = np.asarray(A, dtype=np.float64)
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    R = A / scale[None, :]

    # Move a reflection onto one scale axis instead of the rotation.  Prefer
    # the smallest axis so the sign flip is as harmless as possible.
    if np.linalg.det(R) < 0.0:
        axis = int(np.argmin(np.abs(scale)))
        scale[axis] = -scale[axis]
        R[:, axis] = -R[:, axis]

    U, _S, Vt = np.linalg.svd(R)
    Rp = U @ Vt
    if np.linalg.det(Rp) < 0.0:
        U[:, -1] *= -1.0
        Rp = U @ Vt

    shear = float(np.abs(R - Rp).max()) if R.size else 0.0
    return Rp, scale, shear


def split_trs_batch(A):
    """Vectorised :func:`split_trs` for a stack of 3x3 matrices."""
    A = np.asarray(A, dtype=np.float64)
    n = len(A)
    if n == 0:
        return A.copy(), np.empty((0, 3)), np.empty(0)

    scale = np.linalg.norm(A, axis=1)
    scale[scale == 0] = 1.0
    R = A / scale[:, None, :]

    neg = np.linalg.det(R) < 0.0
    if neg.any():
        indices = np.nonzero(neg)[0]
        axes = np.argmin(np.abs(scale[indices]), axis=1)
        for i, axis in zip(indices, axes):
            scale[i, axis] = -scale[i, axis]
            R[i, :, axis] = -R[i, :, axis]

    U, _S, Vt = np.linalg.svd(R)
    Rp = U @ Vt
    neg = np.linalg.det(Rp) < 0.0
    if neg.any():
        U[neg, :, -1] *= -1.0
        Rp = U @ Vt

    shear = np.abs(R - Rp).reshape(n, -1).max(axis=1)
    return Rp, scale, shear


def matrix_to_quat_batch(R):
    """Vectorised :func:`matrix_to_quat` for a stack of 3x3 rotations."""
    R = np.asarray(R, dtype=np.float64)
    n = len(R)
    if n == 0:
        return np.empty((0, 4))

    r00, r01, r02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    r10, r11, r12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    r20, r21, r22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    trace = r00 + r11 + r22

    b0 = trace > 0.0
    b1 = (~b0) & (r00 > r11) & (r00 > r22)
    b2 = (~b0) & (~b1) & (r11 > r22)
    b3 = ~(b0 | b1 | b2)

    k0 = np.maximum(np.sqrt(np.maximum(trace + 1.0, 0.0)) * 2.0, 1e-12)
    k1 = np.maximum(np.sqrt(np.maximum(1.0 + r00 - r11 - r22, 0.0)) * 2.0,
                    1e-12)
    k2 = np.maximum(np.sqrt(np.maximum(1.0 + r11 - r00 - r22, 0.0)) * 2.0,
                    1e-12)
    k3 = np.maximum(np.sqrt(np.maximum(1.0 + r22 - r00 - r11, 0.0)) * 2.0,
                    1e-12)

    q0 = np.stack([0.25 * k0, (r21 - r12) / k0, (r02 - r20) / k0,
                   (r10 - r01) / k0], axis=1)
    q1 = np.stack([(r21 - r12) / k1, 0.25 * k1, (r01 + r10) / k1,
                   (r02 + r20) / k1], axis=1)
    q2 = np.stack([(r02 - r20) / k2, (r01 + r10) / k2, 0.25 * k2,
                   (r12 + r21) / k2], axis=1)
    q3 = np.stack([(r10 - r01) / k3, (r02 + r20) / k3, (r12 + r21) / k3,
                   0.25 * k3], axis=1)

    q = np.where(b0[:, None], q0,
                 np.where(b1[:, None], q1,
                          np.where(b2[:, None], q2, q3)))
    norm = np.linalg.norm(q, axis=1)
    norm[norm == 0.0] = 1.0
    return q / norm[:, None]


def matrix_to_euler_batch(R):
    """Vectorised :func:`j3d.model.matrix_to_euler`."""
    R = np.asarray(R, dtype=np.float64)
    sy = np.clip(-R[:, 2, 0], -1.0, 1.0)
    y = np.arcsin(sy)
    normal = np.abs(sy) < 0.999999
    x = np.where(normal, np.arctan2(R[:, 2, 1], R[:, 2, 2]),
                 np.arctan2(-R[:, 1, 2], R[:, 1, 1]))
    z = np.where(normal, np.arctan2(R[:, 1, 0], R[:, 0, 0]), 0.0)
    return np.stack([x, y, z], axis=1)


def decompose(M):
    """4x4 matrix -> (location, quaternion wxyz, signed scale)."""
    loc = M[:3, 3].copy()
    R, scale, _shear = split_trs(M[:3, :3])
    return loc, matrix_to_quat(R), scale


def to_np(m):
    return np.array([list(r) for r in m], dtype=np.float64)


def orthonormalize(M):
    """Remove scale from the 3x3 part of a 4x4 matrix (column normalisation)."""
    R = M.copy()
    for i in range(3):
        n = np.linalg.norm(R[:3, i])
        if n > 1e-12:
            R[:3, i] /= n
    return R


def point_to_blender(p, scale):
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) * scale


def point_from_blender(p, scale):
    p = np.asarray(p, dtype=np.float64) * scale  # export scale = J3D units per Blender unit
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def vec_from_blender(v):
    v = np.asarray(v, dtype=np.float64)
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


def texture_key(image):
    """Unique key of an image inside the exported file."""
    bmd = image.bmd if "bmd" in image else None
    if bmd is not None and bool(getattr(bmd, "key_custom", False)):
        key = str(bmd.key or "")
        return key or f"__image__{image.name}"
    legacy = image.get("bmd_key")
    if legacy:
        return str(legacy)
    if bmd is not None and bmd.key:
        return str(bmd.key)
    # Never fall back to the BMD texture name here: clearing BMD Key must
    # release the old key, and two new images with the same base name must not
    # collapse into one texture.  The datablock name is unique in Blender.
    return f"__image__{image.name}"


def strip_blender_suffix(name):
    """Remove Blender's automatic ``.001`` duplicate suffix from an exported name."""
    text = str(name)
    base, sep, suffix = text.rpartition(".")
    if sep and len(suffix) == 3 and suffix.isdigit():
        return base
    return text


def strip_blender_suffix_path(path):
    """Strip a Blender ``.001`` suffix from the file stem, keeping folder/ext."""
    if not path:
        return path
    text = os.fspath(path)
    folder, name = os.path.split(text)
    if not name:
        return text
    stem, ext = os.path.splitext(name)
    if ext and len(ext) == 4 and ext[1:].isdigit():
        # A suffix without a real extension (e.g. "model.001").
        new_name = strip_blender_suffix(name)
    else:
        new_name = strip_blender_suffix(stem) + ext
    return os.path.join(folder, new_name) if folder else new_name


def material_export_name(material):
    """Material name written to a J3D file (BMD ``MAT3``, BTP entries).

    The name stored on import is authoritative; a material without one (created
    in Blender) exports under its datablock name without Blender's automatic
    ``.001`` suffix.  The animation exporters use the same helper so a BTP entry
    always matches the name inside the BMD.
    """
    if material is None:
        return "default"
    stored = material.get("bmd_name")
    if stored:
        return str(stored)
    return strip_blender_suffix(material.name)


def material_shader_name(material):
    """Current material name used by shader presets (file name and ``Name``).

    Unlike :func:`material_export_name` this follows a rename in Blender and
    never uses the name stored in the BMD.
    """
    return str(material.name) if material is not None else "material"


def texture_instance_names(owner):
    """SuperBMD texture instance names (``name:occurrence``) of *owner*."""
    if owner is None:
        return []
    try:
        textures = owner.bmd_texture_list
    except AttributeError:
        return []
    names = []
    counts = {}
    for slot in textures:
        name = str(getattr(slot, "name", "") or "")
        if not name:
            image = getattr(slot, "image", None)
            if image is not None:
                name = clean_texture_name(image)
        if not name:
            names.append("")
            continue
        number = counts.get(name, 0)
        counts[name] = number + 1
        names.append(f"{name}:{number}")
    return names


def material_preset_payload(material, owner=None):
    """Shader preset for *material* (active shader data)."""
    from . import blender_mat
    from .j3d import mat3_json

    data = blender_mat.material_data(material) or {}
    data = blender_mat.prepare_shader_export(material, data) or {}
    names = [None] * 8
    try:
        slots = material_texture_slots(material, owner) if owner is not None else []
        instance_names = texture_instance_names(owner)
    except Exception:
        slots, instance_names = [], []
    for slot, index in enumerate(list(slots or [])[:8]):
        if index is None:
            continue
        if 0 <= index < len(instance_names):
            names[slot] = instance_names[index] or None
    return mat3_json.to_superbmd(data, material_shader_name(material), names)



def clean_texture_name(image):
    # The name stored in the BMD is authoritative: duplicate internal textures
    # may legitimately share it (indices, not names, identify them).
    stored = image.get("bmd_name")
    if stored:
        return str(stored)
    name = image.name
    # Blender appends .001, .002 ... to duplicate image datablock names; that
    # suffix is not part of the texture name for images without a stored name.
    name = strip_blender_suffix(name)
    low = name.lower()
    for ext in (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".dds", ".webp"):
        if low.endswith(ext):
            return name[: -len(ext)]
    return name


def _register_type_property(owner, name, prop):
    try:
        setattr(owner, name, prop)
    except Exception:
        import traceback
        traceback.print_exc()


def register_classes():
    for cls in (BMDIndirectStage, BMDIndirectMatrix, BMDIndirectTevStage,
                BMDMaterialTrack, BMDShaderMatrix, BMDTevSwapTable,
                BMDShaderParams, BMDMaterialProps, BMDImageProps,
                BMDTextureSlot, BMD_VertexFormatSettings):
        try:
            bpy.utils.register_class(cls)
        except Exception:
            import traceback
            traceback.print_exc()

    _register_type_property(
        bpy.types.Object, "bmd_scale",
        FloatProperty(name="BMD Scale", get=_bmd_scale_get))
    _register_type_property(
        bpy.types.Object, "bmd_convert_units",
        BoolProperty(name="Convert Units", get=_bmd_convert_units_get,
                     set=_bmd_convert_units_set, options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_thickness",
        FloatProperty(name="Thickness", default=1.0, min=0.0,
                      get=_kcl_thickness_get, set=_kcl_thickness_set,
                      options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_area_min",
        FloatVectorProperty(name="Area Min", size=3, subtype="XYZ",
                            default=(0.0, 0.0, 0.0),
                            get=_kcl_area_min_get, set=_kcl_area_min_set,
                            options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_area_size",
        IntVectorProperty(name="Area Size", size=3, subtype="XYZ",
                          default=(4, 4, 4), min=4,
                          max=KCL_AREA_SIZE_VALUES[-1],
                          get=_kcl_area_size_get, set=_kcl_area_size_set,
                          options=set()))
    for _axis, _index in (("x", 0), ("y", 1), ("z", 2)):
        _register_type_property(
            bpy.types.Object, f"kcl_area_size_{_axis}",
            EnumProperty(name=f"Area Size {_axis.upper()}",
                         items=KCL_AREA_SIZE_ITEMS,
                         get=_make_kcl_area_axis_get(_index),
                         set=_make_kcl_area_axis_set(_index),
                         options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_block_shift",
        IntProperty(name="Block Shift", default=13,
                    min=KCL_MIN_AREA_EXP, max=KCL_MAX_AREA_EXP,
                    get=_kcl_block_shift_get, set=_kcl_block_shift_set,
                    options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_block_size",
        EnumProperty(name="Block Size", items=_kcl_block_size_items,
                     get=_kcl_block_size_get, set=_kcl_block_size_set,
                     options=set()))
    _register_type_property(
        bpy.types.Object, "kcl_visualize_area",
        BoolProperty(name="Visualize Area", default=False,
                     get=_kcl_visualize_area_get,
                     set=_kcl_visualize_area_set, options=set()))
    for name in ("bmd_bone_axis", "bmd_vtx_formats", "bmd_sub_version",
                 "bmd_shape_nodes"):
        _register_type_property(
            bpy.types.Object, name,
            StringProperty(name=name, get=_bmd_string_get(name)))
    _register_type_property(
        bpy.types.Object, "bmd_inf_flags",
        IntProperty(name="BMD INF Flags", get=_bmd_int_get("bmd_inf_flags")))
    _register_type_property(
        bpy.types.Material, "bmd", PointerProperty(type=BMDMaterialProps))
    _register_type_property(
        bpy.types.Material, "bmd_bpk_color",
        FloatVectorProperty(
            name="Material Color", size=4, subtype="COLOR", min=0.0, max=1.0,
            default=(1.0, 1.0, 1.0, 1.0), description=BPK_TRACK_DESCRIPTION,
            update=_material_bpk_color_changed))
    _register_type_property(
        bpy.types.Image, "bmd", PointerProperty(type=BMDImageProps))
    _register_type_property(
        bpy.types.Object, "bmd_texture_list",
        CollectionProperty(type=BMDTextureSlot))
    _register_type_property(
        bpy.types.Object, "bmd_texture_index",
        IntProperty(default=0, min=0, options=set()))
    _register_type_property(
        bpy.types.Object, "bmd_folder",
        StringProperty(name="BMD Subfolder", get=_bmd_folder_get,
                       set=_bmd_folder_set))
    for _name, _get, _set in (
        ("archive_dir", _archive_dir_get, _archive_dir_set),
        ("gmx_dir", _gmx_dir_get, _gmx_dir_set),
        ("gtx_dir", _gtx_dir_get, _gtx_dir_set),
        ("bti_dir", _bti_dir_get, _bti_dir_set),
        ("bti_gtx_dir", _bti_gtx_dir_get, _bti_gtx_dir_set),
        ("kcl_dir", _kcl_dir_get, _kcl_dir_set),
        ("plc_dir", _plc_dir_get, _plc_dir_set),
        ("anim_dir", _anim_dir_get, _anim_dir_set),
        ("bls_name", _bls_name_get, _bls_name_set),
    ):
        _register_type_property(
            bpy.types.Object, _name,
            StringProperty(name=_name, get=_get, set=_set))
    _register_type_property(
        bpy.types.Object, "bmd_profile",
        EnumProperty(name="Export Target", items=PROFILE_ITEMS,
                     get=_bmd_profile_get, set=_bmd_profile_set,
                     options=set()))
    _register_type_property(
        bpy.types.Object, "bmd_material_version",
        EnumProperty(name="MAT Version", items=MATERIAL_VERSION_ITEMS,
                     get=_bmd_material_version_get,
                     set=_bmd_material_version_set, options=set()))
    _register_type_property(
        bpy.types.Object, "bmd_vtx",
        PointerProperty(type=BMD_VertexFormatSettings))


def _remove_type_property(owner, name):
    if not hasattr(owner, name):
        return

    try:
        delattr(owner, name)
    except Exception:
        pass


def unregister_classes():
    for name in ("bmd_vtx", "bmd_folder", "archive_dir", "gmx_dir",
                 "gtx_dir", "bti_dir", "bti_gtx_dir", "kcl_dir", "plc_dir",
                 "anim_dir", "bls_name", "bmd_material_version",
                 "bmd_profile", "bmd_texture_index",
                 "bmd_texture_list", "bmd_convert_units", "kcl_thickness",
                 "kcl_area_min", "kcl_area_size", "kcl_area_size_x",
                 "kcl_area_size_y", "kcl_area_size_z", "kcl_block_shift",
                 "kcl_block_size", "kcl_visualize_area", "bmd_scale",
                 "bmd_bone_axis", "bmd_vtx_formats", "bmd_inf_flags",
                 "bmd_shape_nodes", "bmd_sub_version"):
        _remove_type_property(bpy.types.Object, name)
    _remove_type_property(bpy.types.Image, "bmd")
    _remove_type_property(bpy.types.Material, "bmd_bpk_color")
    _remove_type_property(bpy.types.Material, "bmd")

    for cls in (BMD_VertexFormatSettings, BMDTextureSlot,
                BMDImageProps, BMDMaterialProps, BMDShaderParams,
                BMDTevSwapTable, BMDShaderMatrix, BMDMaterialTrack,
                BMDIndirectTevStage, BMDIndirectMatrix, BMDIndirectStage):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
