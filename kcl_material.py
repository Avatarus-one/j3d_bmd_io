"""KCL collision attributes: bit layout, properties and material UI.

A KCL material carries a raw PLC entry in its ``plc_codes`` property; the
fields in this module define the editable bit fields.  Attribute indices are
computed at export time from the order of the occupied KCL material slots.
This module also owns the user-facing labels, tooltips, enum item names,
panel grouping, the KCL Material properties panel and the button that creates
default attributes.
"""

from __future__ import annotations

import re

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator, Panel

from . import blender_common as bc

KCL_MATERIAL_PREFIX = "kcl_"


def _field(key, word, shift, width, label, description, *, kind="int",
           default=0, choices=None, invert=False):
    values = None
    enum_items = None
    if choices is not None:
        values = {}
        enum_items = {}
        for choice in choices:
            identifier, value, choice_label = choice[:3]
            choice_description = (
                choice[3] if len(choice) > 3
                else f"Value {value}: {choice_label}")
            values[identifier] = value
            enum_items[value] = (identifier, choice_label, choice_description)
    return {
        "key": key,
        "word": word,
        "shift": shift,
        "width": width,
        "kind": kind,
        "default": default,
        "label": label,
        "description": description,
        "values": values,
        "enum_items": enum_items,
        "invert": bool(invert),
    }


_MAGNETIC_CHOICES = (
    ("NONE", 0, "None", "No magnetic surface"),
    ("TYPE_A", 1, "Type A", "Magnetic surface type A"),
    ("TYPE_B", 2, "Type B", "Magnetic surface type B"),
    ("TYPE_C", 3, "Type C", "Magnetic surface type C"),
)

_SPECIAL_CHOICES = (
    ("NONE", 0, "None"),
    ("FORCE_SLIDE", 1, "Force Slide"),
    ("STEEP_SLOPE", 2, "Steep Slope"),
    ("SKULLTULA_SURFACE", 3, "Skulltula Surface"),
    ("LIGHT_SNOW", 5, "Light Snow"),
    ("HEAVY_SNOW", 6, "Heavy Snow"),
    ("STATUE_PASS_THROUGH", 7, "Statue Pass Through"),
    ("ICE", 8, "Ice"),
)

_WALL_CHOICES = (
    ("NONE", 0, "None"),
    ("CLIMBABLE_GENERIC", 1, "Climbable Wall"),
    ("WALL", 2, "Wall"),
    ("GRABBABLE", 3, "Grabbable"),
    ("CLIMBABLE_LADDER", 4, "Ladder"),
    ("LADDER_TOP", 5, "Ladder Top"),
    ("BURROW_ENTRANCE", 6, "Burrow Entrance"),
    ("ROLL_PASS_THROUGH", 7, "Roll Pass-Through"),
    ("INVISIBLE_WALL", 8, "Invisible Wall"),
    ("HORSE_JUMP_BARRIER", 9, "Horse Jump Barrier"),
    ("WIND_PASSES_THROUGH", 10, "Wind Passes Through"),
)

_GROUND_CHOICES = (
    ("NONE", 0, "None"),
    ("FORCE_LEDGE_HANG", 3, "Force Ledge Hang"),
    ("FALL_DEATH", 4, "Fall Death"),
    ("CLIMBABLE_LEDGE", 6, "Climbable Ledge"),
    ("DIVE_JUMP", 7, "Dive Jump"),
    ("SLOPE", 8, "Ignore Slope"),
    ("DEATH_FOG", 9, "Death Fog"),
    ("DEATH_ZONE", 10, "Death Zone (30m above)"),
    ("HORSE_SPEED_LIMIT", 11, "Horse Slowdown"),
)

FIELDS = (
    _field("floor_color", 0, 6, 8,
           "Light Influence",
           "Light influence multiplier for actors, items and "
           "particles on this surface (value / 100). "
           "255 uses the room default (1.0).",
           default=255),
    _field("special_surface", 0, 24, 4,
           "Special Surface",
           "Special surface behavior",
           kind="enum", default="NONE", choices=_SPECIAL_CHOICES),
    _field("magnetic_surface", 0, 28, 2,
           "Magnetic Surface",
           "Magnetic surface type",
           kind="enum", default="NONE", choices=_MAGNETIC_CHOICES),
    _field("surface_effect", 1, 12, 4,
           "Effect Group",
           "Primary surface effect group (0-15) used by stage "
           "effect and sound tables.",
           default=0),
    _field("surface_variant", 1, 16, 3,
           "Effect Variant",
           "Surface effect variant (0-7) used together with "
           "Surface Effect.",
           default=0),
    _field("ground_behavior", 1, 19, 5,
           "Ground Behavior",
           "Ground behavior code used by movement and surface logic",
           kind="enum", default="NONE", choices=_GROUND_CHOICES),
    _field("wall_behavior", 1, 8, 4,
           "Wall Behavior",
           "Wall interaction behavior code",
           kind="enum", default="NONE", choices=_WALL_CHOICES),
    _field("water_surface", 4, 8, 1,
           "Water Surface",
           "When enabled, the surface belongs to the water "
           "collision group.",
           kind="bool"),
    _field("underwater_roof", 0, 30, 1,
           "Underwater Roof",
           "Marks the surface as an underwater roof for roof checks.",
           kind="bool"),
    _field("monkey_bars", 0, 31, 1,
           "Climbable Ceiling",
           "Marks the surface as a climbable ceiling.",
           kind="bool"),

    _field("scene_exit", 0, 0, 6,
           "Scene Exit",
           "Scene exit reached while standing on this surface. "
           "63 means no exit.",
           default=63),
    _field("room_number", 4, 20, 8,
           "Room Number",
           "Room number for this surface (0-255). 255 means no room.",
           default=0),
    _field("room_camera", 2, 8, 8,
           "Room Camera",
           "Room camera index (0-255). 255 means no room camera.",
           default=255),
    _field("camera_movement", 2, 0, 8,
           "Camera Movement Group",
           "Camera background movement group (0-255).",
           default=0),
    _field("room_group_information", 4, 0, 8,
           "Room Group Information",
           "Room group information index (0-255). 255 means not set.",
           default=255),
    _field("sound_group", 4, 11, 8,
           "Sound Group",
           "Sound group index used for player and camera audio "
           "(0-255).",
           default=0),
    _field("room_path", 2, 16, 8,
           "Room Path",
           "Room path index for wind or current direction "
           "(0-255). 255 means no path.",
           default=255),
    _field("path_point", 2, 24, 8,
           "Path Point",
           "Point index on the room path (0-255). 255 means no point.",
           default=255),

    _field("objects_collision", 0, 14, 1,
           "Objects",
           "When enabled, objects and actors collide with this surface.",
           kind="bool", default=True, invert=True),
    _field("player_horse_collision", 0, 16, 1,
           "Player/Horse",
           "When enabled, the player and horse collide with this "
           "surface unless a Invisible Wall behavior passes it through.",
           kind="bool", default=True, invert=True),
    _field("forward_roll_collision", 1, 25, 1,
           "Forward Roll",
           "When enabled, the forward roll attack collides with this surface.",
           kind="bool", default=True, invert=True),
    _field("horse_collision", 0, 21, 1,
           "Horse",
           "When enabled, the horse cannot cross this "
           "surface while riding.",
           kind="bool", default=False),
    _field("camera_collision", 0, 15, 1,
           "Camera",
           "When enabled, the camera collides with this surface.",
           kind="bool", default=True, invert=True),
    _field("shadows_collision", 0, 22, 1,
           "Shadows",
           "When enabled, this surface blocks shadows.",
           kind="bool", default=True, invert=True),
    _field("arrows_collision", 0, 17, 1,
           "Arrows",
           "When enabled, arrows collide with this surface.",
           kind="bool", default=True, invert=True),
    _field("boomerang_collision", 0, 19, 1,
           "Boomerang",
           "When enabled, the boomerang collides with this surface.",
           kind="bool", default=True, invert=True),
    _field("clawshot_collision", 0, 18, 1,
           "Clawshot",
           "When enabled, the clawshot collides with this surface.",
           kind="bool", default=True, invert=True),
    _field("bombs_collision", 0, 23, 1,
           "Bombs",
           "When enabled, bombs collide with this surface.",
           kind="bool", default=True, invert=True),
    _field("fishing_rod_collision", 0, 20, 1,
           "Fishing Rod",
           "When enabled, the fishing rod line collides with this surface.",
           kind="bool", default=True, invert=True),
    _field("iron_ball_collision", 1, 24, 1,
           "Iron Ball",
           "When enabled, the iron ball collides with this surface.",
           kind="bool", default=True, invert=True),
)

FIELD_BY_KEY = {field["key"]: field for field in FIELDS}


def property_name(field_or_key):
    key = field_or_key["key"] if isinstance(field_or_key, dict) else str(field_or_key)
    return KCL_MATERIAL_PREFIX + key


def _mask(field):
    return (1 << int(field["width"])) - 1


def parse_code_text(text):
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


def format_code(code):
    return " ".join(f"{int(value) & 0xFFFFFFFF:08X}" for value in code)


def get_material_code(material):
    if material is None:
        return None
    try:
        raw = material.get("plc_codes")
    except Exception:
        return None
    return parse_code_text(raw)


def has_attributes(material):
    return get_material_code(material) is not None


def is_kcl_material(material):
    if material is None:
        return False
    try:
        if "plc_codes" in material:
            return True
        return any(str(key).startswith("plc_") for key in material.keys())
    except Exception:
        return False


def _read_raw(code, field):
    if code is None:
        return None
    return (int(code[int(field["word"])]) >> int(field["shift"])) & _mask(field)


def _default_raw(field):
    if field["kind"] == "enum":
        return int(field["values"].get(str(field["default"]), 0))
    if field["kind"] == "bool":
        if field.get("invert"):
            return 0 if field["default"] else 1
        return 1 if field["default"] else 0
    return int(field["default"])


def _read_field(code, field):
    raw = _read_raw(code, field)
    if raw is None:
        raw = _default_raw(field)
    kind = field["kind"]
    if kind == "bool":
        value = bool(raw)
        return not value if field.get("invert") else value
    if kind == "enum":
        return int(raw)
    return int(raw)


def _write_field(code, field, value):
    values = list(code)
    mask = _mask(field)
    if field["kind"] == "bool":
        enabled = bool(value)
        if field.get("invert"):
            raw = 0 if enabled else 1
        else:
            raw = 1 if enabled else 0
    elif field["kind"] == "enum":
        if isinstance(value, str):
            raw = field["values"].get(value)
            if raw is None:
                try:
                    raw = int(value)
                except (TypeError, ValueError):
                    return tuple(values)
        else:
            try:
                raw = int(value)
            except (TypeError, ValueError):
                return tuple(values)
    else:
        try:
            raw = int(value)
        except (TypeError, ValueError):
            return tuple(values)
    raw = max(0, min(mask, raw))
    word = int(field["word"])
    shift = int(field["shift"])
    shifted = mask << shift
    values[word] = ((int(values[word]) & ~shifted) |
                    ((raw & mask) << shift)) & 0xFFFFFFFF
    return tuple(values)


def default_code(room_number=0):
    code = [0, 0, 0, 0, 0]
    # Legacy unused link number is 255 in real files.
    code[1] = 255
    for field in FIELDS:
        raw = _default_raw(field)
        if field["key"] == "room_number":
            raw = max(0, min(255, int(room_number)))
        word = int(field["word"])
        shift = int(field["shift"])
        mask = _mask(field)
        code[word] = ((code[word] & ~(mask << shift)) |
                      ((raw & mask) << shift)) & 0xFFFFFFFF
    return tuple(code)


_THROUGH_BITS = (
    (14, "object"), (15, "camera"), (16, "link"), (17, "arrow"),
    (18, "hookshot-stick"), (19, "boomerang"), (20, "rope"),
    (21, "horse-no-entry"), (22, "shadow"), (23, "bomb"),
)


def describe_code(code):
    """Keep the legacy material custom properties in sync with the code."""
    c0, c1, c2, _c3, c4 = (int(value) & 0xFFFFFFFF for value in code)
    ignored = [name for bit, name in _THROUGH_BITS if c0 >> bit & 1]
    ignored += [name for bit, name in ((24, "iron-ball"), (25, "attack"))
                if c1 >> bit & 1]
    return {
        "ignored_by": ", ".join(ignored) or "-",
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


def write_material_code(material, code):
    if material is None or code is None or len(code) != 5:
        return False
    values = tuple(int(value) & 0xFFFFFFFF for value in code)
    material["plc_codes"] = format_code(values)
    try:
        for key, value in describe_code(values).items():
            material[f"plc_{key}"] = value
    except Exception:
        pass
    try:
        material.update_tag()
    except Exception:
        pass
    return True


def set_material_code(material, code):
    return write_material_code(material, code)


def _owner_room_number(owner):
    if owner is None:
        return 0
    for slot in getattr(owner, "material_slots", ()) or ():
        code = get_material_code(getattr(slot, "material", None))
        if code is not None:
            return _read_field(code, FIELD_BY_KEY["room_number"])
    try:
        source = str(owner.get("kcl_source") or "")
    except Exception:
        source = ""
    if not source:
        source = str(getattr(owner, "name", "") or "")
    match = re.search(r"[\\/][Rr](\d+)_", source)
    return int(match.group(1)) & 0xFF if match else 0


def create_material_attributes(material, owner=None):
    """Create default KCL attributes on *material* if it has none yet."""
    if material is None:
        return False
    if not has_attributes(material):
        write_material_code(
            material, default_code(_owner_room_number(owner)))
    return True


# --- User interface, material properties and registration -----------------

FIELD_GROUPS = (
    ("Surface Type", "kcl_material_surface_behavior",
     ("ground_behavior", "wall_behavior", "special_surface",
      "magnetic_surface", "water_surface", "underwater_roof",
      "monkey_bars")),
    ("Surface Effects", "kcl_material_surface_effects",
     ("surface_effect", "surface_variant", "floor_color")),
    ("Collision Types", "kcl_material_collision_types", (
        ("General", "kcl_material_collision_types_general",
         ("objects_collision", "player_horse_collision",
          "forward_roll_collision", "horse_collision",
          "camera_collision", "shadows_collision")),
        ("Items", "kcl_material_collision_types_items",
         ("arrows_collision", "boomerang_collision", "clawshot_collision",
          "bombs_collision", "fishing_rod_collision",
          "iron_ball_collision")),
    )),
    ("Room", "kcl_material_exit_and_room",
     ("scene_exit", "room_number", "room_camera", "camera_movement",
      "room_group_information", "sound_group", "room_path", "path_point")),
)


def _enum_items(field):
    choices = field["enum_items"] or {}
    items = []
    for value in range(1 << int(field["width"])):
        identifier, label, description = choices.get(
            value, (f"UNKNOWN_{value}", f"Unknown ({value})",
                    f"Value {value}: Unknown ({value})"))
        items.append((identifier, label, description))
    return tuple(items)


def _make_getter(field):
    def getter(self):
        return _read_field(
            get_material_code(self), field)
    return getter


def _make_setter(field):
    def setter(self, value):
        code = get_material_code(self)
        had_code = code is not None
        if code is None:
            code = default_code()
        updated = _write_field(code, field, value)
        if not had_code or updated != code:
            write_material_code(self, updated)
    return setter


def register_properties():
    for field in FIELDS:
        prop_name = property_name(field)
        label = field["label"]
        description = field["description"]
        if field["kind"] == "bool":
            prop = BoolProperty(
                name=label, description=description,
                default=bool(field["default"]),
                get=_make_getter(field), set=_make_setter(field),
                options=set())
        elif field["kind"] == "enum":
            prop = EnumProperty(
                name=label, description=description,
                items=_enum_items(field), default=str(field["default"]),
                get=_make_getter(field), set=_make_setter(field),
                options=set())
        else:
            prop = IntProperty(
                name=label, description=description,
                default=int(field["default"]), min=0,
                max=_mask(field),
                get=_make_getter(field), set=_make_setter(field),
                options=set())
        try:
            setattr(bpy.types.Material, prop_name, prop)
        except Exception:
            import traceback
            traceback.print_exc()


def unregister_properties():
    for field in reversed(FIELDS):
        prop_name = property_name(field)
        if not hasattr(bpy.types.Material, prop_name):
            continue
        try:
            delattr(bpy.types.Material, prop_name)
        except Exception:
            pass


def _object_uses_material(obj, material):
    if obj is None or material is None:
        return False
    try:
        return any(getattr(slot, "material", None) == material
                   for slot in obj.material_slots)
    except Exception:
        return False


def _kcl_material_owner(context, material=None):
    """KCL mesh that owns the active material (or selected KCL model)."""
    material = material if material is not None else getattr(context, "material", None)
    active = getattr(context, "active_object", None)
    if (active is not None and active.type == "MESH"
            and bc.is_kcl_object(active)
            and (material is None or _object_uses_material(active, material))):
        return active
    for obj in getattr(context, "selected_objects", ()) or ():
        if (obj.type == "MESH" and bc.is_kcl_object(obj)
                and _object_uses_material(obj, material)):
            return obj
    scene = getattr(context, "scene", None)
    if scene is not None and material is not None:
        for obj in getattr(scene, "objects", ()):
            if (obj.type == "MESH" and bc.is_kcl_object(obj)
                    and _object_uses_material(obj, material)):
                return obj
    return None


def _material_model_kind(context):
    """Which material panel family applies to the current material context."""
    material = getattr(context, "material", None)
    active = getattr(context, "active_object", None)
    if active is not None:
        if active.type == "MESH":
            if bc.is_kcl_object(active):
                return "KCL"
            if bc.is_bmd_object(active):
                return "BMD"
        elif active.type == "ARMATURE" and bc.is_bmd_object(active):
            return "BMD"
    if material is not None:
        if is_kcl_material(material):
            return "KCL"
        if bc.is_bmd_material(material):
            return "BMD"
        for obj in getattr(context, "selected_objects", ()) or ():
            if _object_uses_material(obj, material):
                if obj.type == "MESH" and bc.is_kcl_object(obj):
                    return "KCL"
                if obj.type == "MESH" and bc.is_bmd_object(obj):
                    return "BMD"
    return "OTHER"


class BMD_OT_kcl_material_create(Operator):
    bl_idname = "bmd.kcl_material_create"
    bl_label = "Create attribute entry"
    bl_description = "Create collision attributes for this material"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else None)
        if owner is None:
            owner = _kcl_material_owner(context, material)
        if material is None or owner is None or not bc.is_kcl_object(owner):
            self.report({"ERROR"}, "Select a KCL model first")
            return {"CANCELLED"}
        if not create_material_attributes(material, owner):
            self.report({"ERROR"}, "Could not create the collision attribute entry")
            return {"CANCELLED"}
        return {"FINISHED"}


def _kcl_param_label(layout, text):
    name = layout.row(align=True)
    name.alignment = "RIGHT"
    name.label(text=text)
    return name


def _draw_kcl_settings_field(layout, data, prop, label):
    row = layout.row(align=True)
    split = row.split(factor=0.42)
    _kcl_param_label(split, label)
    split.prop(data, prop, text="")


def _draw_kcl_settings_toggle(layout, data, prop, label):
    row = layout.row(align=True)
    split = row.split(factor=0.42)
    split.label(text="")
    split.prop(data, prop, text=label, toggle=True)


def _kcl_settings_panel(layout, idname, label, default_closed=False):
    """Collapsible group styled like the BMD Material Render Settings tabs."""
    row = layout.row()
    spacer = row.column()
    spacer.ui_units_x = 0.7
    inner = row.column()
    header, body = inner.panel(idname, default_closed=default_closed)
    header.label(text=label)
    return body


def _draw_kcl_field_group(layout, mat, keys):
    for key in keys:
        field = FIELD_BY_KEY[key]
        prop = property_name(key)
        label = field["label"]
        if field["kind"] == "bool":
            _draw_kcl_settings_toggle(layout, mat, prop, label)
        else:
            _draw_kcl_settings_field(layout, mat, prop, label)


def _draw_kcl_material_settings(layout, mat):
    for title, idname, entries in FIELD_GROUPS:
        body = _kcl_settings_panel(layout, idname, title)
        if not body:
            continue
        if entries and isinstance(entries[0], (tuple, list)):
            for sub_title, sub_id, keys in entries:
                sub_body = _kcl_settings_panel(
                    body, sub_id, sub_title, default_closed=False)
                if sub_body:
                    _draw_kcl_field_group(sub_body, mat, keys)
        else:
            _draw_kcl_field_group(body, mat, entries)


class MATERIAL_PT_kcl(Panel):
    bl_label = "KCL Collision Attributes"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return (context.material is not None
                and _material_model_kind(context) == "KCL")

    def draw(self, context):
        layout = self.layout
        mat = context.material
        if not has_attributes(mat):
            layout.label(text="No collision attributes", icon="INFO")
            owner = _kcl_material_owner(context, mat)
            row = layout.row(align=True)
            column = layout.column()
            column.enabled = owner is not None
            op = column.operator(BMD_OT_kcl_material_create.bl_idname,
                                 text="Create attribute entry", icon="MATERIAL")
            op.material_name = mat.name
            op.owner_name = owner.name if owner is not None else ""
            return
        _draw_kcl_material_settings(layout, mat)


CLASSES = (
    MATERIAL_PT_kcl,
    BMD_OT_kcl_material_create,
)
