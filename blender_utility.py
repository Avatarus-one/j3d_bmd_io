"""Non-UI logic for the Utility sidebar tab.

The operators, menus and panel drawing stay in :mod:`j3d_bmd_io.ui`; this
module owns the model selection helpers, BMD attachment (``Child Of``),
offset presets, the bone-picking math and the weight tools.
"""

from __future__ import annotations

import math
from collections import defaultdict

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from . import blender_common as bc


def _custom_meshes(context):
    """Selected meshes that do not belong to a BMD model yet."""
    return [obj for obj in (getattr(context, "selected_objects", ()) or ())
            if obj.type == "MESH"
            and not bc.is_bmd_object(obj)
            and not any(str(key).startswith("kcl_") for key in obj.keys())]


def _custom_kcl_meshes(context):
    """Selected custom meshes that can be initialized as KCL."""
    return [obj for obj in (getattr(context, "selected_objects", ()) or ())
            if obj.type == "MESH"
            and not bc.is_bmd_object(obj)
            and not bc.is_kcl_object(obj)]


def _model_target(obj):
    """BMD owner shown by the panels for *obj* (armature for a skinned mesh)."""
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj if bc.is_bmd_object(obj) else None
    if obj.type == "MESH":
        arm = bc.target_armature(obj)
        if arm is not None and bc.is_bmd_object(arm):
            return arm
        return obj if bc.is_bmd_object(obj) else None
    return None


def _scene_bmd_armatures(context):
    scene = getattr(context, "scene", None)
    if scene is None:
        return []
    return [obj for obj in scene.objects
            if obj.type == "ARMATURE" and bc.is_bmd_object(obj)]


def _selected_bmd_armatures(context):
    """Unique BMD armatures targeted by the current selection."""
    result = []
    candidates = []
    active = getattr(context, "active_object", None)
    if active is not None:
        candidates.append(active)
    candidates.extend(list(getattr(context, "selected_objects", ()) or ()))
    for obj in candidates:
        model = _model_target(obj)
        if model is None or model.type != "ARMATURE":
            continue
        if model not in result:
            result.append(model)
    return result


def _selected_bmd_armature(context):
    arms = _selected_bmd_armatures(context)
    return arms[0] if len(arms) == 1 else None


def _collection_visible(obj, context):
    """True when any collection path shows *obj*, ignoring its own hide flags.

    Objects hidden with the eye/monitor icons can be revealed while picking a
    bone, but a hidden or excluded collection cannot, so such armatures are
    not offered as Attach targets.
    """
    view_layer = getattr(context, "view_layer", None)
    if view_layer is None or obj is None:
        return True
    collections = set(obj.users_collection)
    if not collections:
        return False
    found = []

    def walk(layer, hidden):
        collection = layer.collection
        hidden = (hidden or bool(layer.exclude)
                  or bool(layer.hide_viewport)
                  or bool(collection.hide_viewport))
        if collection in collections:
            found.append(not hidden)
        for child in layer.children:
            walk(child, hidden)

    walk(view_layer.layer_collection, False)
    return any(found) if found else False


def _bmd_attach_targets(context, sources):
    """BMD armatures that can be chosen as an Attach target."""
    return [arm for arm in _scene_bmd_armatures(context)
            if arm not in sources
            and _collection_visible(arm, context)
            and not _attach_chain_contains(arm, sources)]


def _is_bmd_attach_constraint(armature, constraint):
    if constraint.type not in {"CHILD_OF", "COPY_LOCATION", "COPY_ROTATION"}:
        return False
    name = str(armature.get("bmd_attach_constraint") or "")
    if name and constraint.name == name:
        return True
    return constraint.name == "BMD Attach" or constraint.name.startswith(
        "BMD Attach")


def _attach_constraint(armature):
    if armature is None:
        return None
    for constraint in armature.constraints:
        if _is_bmd_attach_constraint(armature, constraint):
            return constraint
    return None


def _armature_is_attached(armature):
    return _attach_constraint(armature) is not None


def _sync_models_active(context, armatures):
    """Select the given BMD armatures, making the first one active."""
    armatures = [arm for arm in (armatures or ()) if arm is not None]
    if not armatures:
        return
    view_layer = getattr(context, "view_layer", None)
    if view_layer is None:
        return
    for obj in view_layer.objects:
        try:
            obj.select_set(False)
        except Exception:
            pass
    for armature in armatures:
        try:
            armature.select_set(True)
        except Exception:
            pass
    try:
        view_layer.objects.active = armatures[0]
    except Exception:
        pass


def _sync_model_active(context, armature):
    """Keep the operated BMD armature selected for the neighbouring tabs."""
    _sync_models_active(context, [armature] if armature is not None else [])


def _bone_joint_matrix(target, bone_name):
    """World matrix of a bone converted back to the J3D joint frame.

    Blender bones may carry the import Bone Orientation correction (R_FIX);
    BMD geometry is authored in joint space, so the correction has to be
    removed before a part is placed on the bone.
    """
    matrix = target.matrix_world @ target.pose.bones[bone_name].matrix
    fix = Matrix(bc.axis_fix(target).tolist())
    return matrix @ fix.inverted()


def _clear_attach_links(source, world=None):
    """Remove old BMD attachments/parenting, keeping the current world."""
    if source is None:
        return
    old_target = str(source.get("bmd_attach_target") or "")
    for constraint in list(source.constraints):
        if _is_bmd_attach_constraint(source, constraint):
            source.constraints.remove(constraint)
    # Clean up parenting left by older attachments; leave user-made
    # parenting alone.
    if source.parent is not None and source.parent.name == old_target:
        source.parent = None
        source.matrix_parent_inverse = Matrix.Identity(4)
    if world is not None:
        try:
            source.matrix_world = world
        except Exception:
            pass
    _update_view_layer()


def _attach_armature_to_bone(source, target, bone_name, snap=False,
                             preset=None):
    """Attach one BMD armature to a bone of another with a Child Of."""
    if source is None or target is None or not bone_name:
        return False
    if bone_name not in target.pose.bones:
        return False
    was_attached = _armature_is_attached(source)
    if was_attached:
        chosen_preset = str(source.get("bmd_attach_preset") or "")
    else:
        chosen_preset = preset if preset is not None else _PENDING_PRESET
    previous_world = source.matrix_world.copy()
    _clear_attach_links(source, previous_world)

    bone_matrix = target.matrix_world @ target.pose.bones[bone_name].matrix
    joint_matrix = _bone_joint_matrix(target, bone_name)
    if snap:
        _location, _rotation, scale = previous_world.decompose()
        desired = Matrix.LocRotScale(joint_matrix.translation.copy(),
                                     joint_matrix.to_quaternion(), scale)
    else:
        desired = previous_world

    if source.rotation_mode != "XYZ":
        # The Offset fields edit rotation_euler, so keep that mode authoritative.
        source.rotation_mode = "XYZ"

    constraint = source.constraints.new("CHILD_OF")
    constraint.name = "BMD Attach"
    constraint.target = target
    constraint.subtarget = bone_name
    constraint.use_location_x = True
    constraint.use_location_y = True
    constraint.use_location_z = True
    constraint.use_rotation_x = True
    constraint.use_rotation_y = True
    constraint.use_rotation_z = True
    constraint.use_scale_x = True
    constraint.use_scale_y = True
    constraint.use_scale_z = True
    # Final world = bone @ inverse @ basis.  Storing (bone^-1 @ joint) as the
    # inverse makes the object's basis a clean local offset in the joint frame:
    # zero location/rotation means "on the bone", and the Offset fields edit it.
    constraint.inverse_matrix = bone_matrix.inverted() @ joint_matrix
    pre = Matrix.Identity(4)
    if source.parent is not None:
        pre = source.parent.matrix_world @ source.matrix_parent_inverse
    basis = pre.inverted() @ joint_matrix.inverted() @ desired
    location = Vector(tuple(0.0 if abs(value) < 1e-5 else value
                            for value in basis.to_translation()))
    rotation = Euler(tuple(0.0 if abs(value) < 1e-6 else value
                           for value in basis.to_euler()))
    source.matrix_basis = Matrix.LocRotScale(location, rotation,
                                             basis.to_scale())
    source["bmd_attach_constraint"] = constraint.name
    source["bmd_attach_target"] = target.name
    source["bmd_attach_bone"] = bone_name
    source["bmd_attach_preset"] = "CUSTOM"
    if chosen_preset in _ATTACH_PRESET_IDS and chosen_preset != "CUSTOM":
        _set_attach_preset(source, chosen_preset)
    _clear_pending_preset()
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return True


def _detach_armature_object(source):
    """Remove the BMD attachment and move the armature back to the origin."""
    if source is None:
        return False
    changed = False
    for constraint in list(source.constraints):
        if _is_bmd_attach_constraint(source, constraint):
            source.constraints.remove(constraint)
            changed = True
    if source.parent is not None:
        source.parent = None
        changed = True
    source.matrix_parent_inverse = Matrix.Identity(4)
    source.matrix_basis = Matrix.Identity(4)
    source.delta_location = (0.0, 0.0, 0.0)
    source.delta_rotation_euler = (0.0, 0.0, 0.0)
    try:
        source.delta_rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    except Exception:
        pass
    source.delta_scale = (1.0, 1.0, 1.0)
    source.pop("bmd_attach_target", None)
    source.pop("bmd_attach_bone", None)
    source.pop("bmd_attach_constraint", None)
    source.pop("bmd_attach_mode", None)
    source.pop("bmd_attach_preset", None)
    _clear_pending_preset()
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return changed


def _attach_sources(sources, target, bone_name, snap=True):
    """Attach every source armature to the same bone; returns the count."""
    pending = _PENDING_PRESET
    attached = 0
    for source in sources or ():
        if source is None or source is target:
            continue
        if _attach_armature_to_bone(source, target, bone_name, snap=snap,
                                    preset=pending):
            attached += 1
    _clear_pending_preset()
    return attached


def _detach_attached_armatures(armatures):
    """Detach only the armatures that carry a BMD attachment."""
    detached = []
    for armature in armatures or ():
        if armature is not None and _armature_is_attached(armature):
            _detach_armature_object(armature)
            detached.append(armature)
    return detached


# J3D joint-space transforms for the attachment presets.  Translations are in
# J3D units, rotations are XYZ angles in degrees (applied Z, then Y, then X).
_ATTACH_OFFSET_PRESETS = (
    ("CUSTOM", "Custom"),
    ("LINK_SWORD", "Link · Back Sword"),
    ("LINK_SHIELD", "Link · Back Shield"),
    ("LINK_CLAWSHOT_L", "Link · Clawshot Left"),
    ("LINK_CLAWSHOT_R", "Link · Clawshot Right"),
    ("LINK_BOTTLE", "Link · Bottle"),
    ("LINK_LANTERN", "Link · Lantern"),
    ("WOLF_MIDNA", "Wolf Link · Midna"),
    ("WOLF_SWORD", "Wolf Link · Back Sword"),
    ("WOLF_SCABBARD", "Wolf Link · Back Scabbard"),
    ("WOLF_SHIELD", "Wolf Link · Back Shield"),
    ("EPONA_LINK_RIDE", "Epona · Link (Ride)"),
    ("EPONA_LINK_TURN", "Epona · Link (Turn)"),
    ("BULLBO_LINK_RIDE", "Bullbo · Link (Ride)"),
    ("BULLBO_LINK_DASH", "Bullbo · Link (Dash)"),
)
_ATTACH_PRESET_BONES = {
    "LINK_SWORD": "pod",
    "LINK_SHIELD": "pod",
    "LINK_CLAWSHOT_L": "weaponL",
    "LINK_CLAWSHOT_R": "weaponR",
    "LINK_BOTTLE": "weaponL",
    "LINK_LANTERN": "weaponL",
    "WOLF_MIDNA": "md",
    "WOLF_SWORD": "backbone2",
    "WOLF_SCABBARD": "backbone2",
    "WOLF_SHIELD": "backbone2",
    "EPONA_LINK_RIDE": "center",
    "EPONA_LINK_TURN": "kura1",
    "BULLBO_LINK_RIDE": "seatF",
    "BULLBO_LINK_DASH": "seatF",
}
_ATTACH_OFFSET_VALUES = {
    "LINK_SWORD": ((-18.5, 0.14, 12.2), (0.0, 33.1, 0.0)),
    "LINK_SHIELD": ((4.2, -4.4, -20.0), (91.0, 57.0, 180.0)),
    "LINK_CLAWSHOT_L": ((-2.0, 1.0, 1.0), (5.7, 162.0, 0.0)),
    "LINK_CLAWSHOT_R": ((-2.0, 0.0, 1.0), (-78.0, 182.0, -99.0)),
    "LINK_BOTTLE": ((-10.0, -0.5, -5.5), (174.0, -47.0, 94.0)),
    "LINK_LANTERN": ((-2.0, -0.1, -0.7), (100.0, 9.3, 183.0)),
    "WOLF_MIDNA": ((-88.56, 18.4, -1.6), (-90.0, -90.0, 0.0)),
    "WOLF_SWORD": ((31.0, -29.0, 19.0), (0.0, 32.0, 157.0)),
    "WOLF_SCABBARD": ((13.0, -21.0, 7.0), (0.0, -0.8, 157.0)),
    "WOLF_SHIELD": ((11.0, -18.0, -13.0), (90.0, 58.0, -24.0)),
    "EPONA_LINK_RIDE": ((-71.399155, -184.090073, 2.113503), (0.0, -90.0, 0.0)),
    "EPONA_LINK_TURN": ((-195.7, -1.24279, -6.81), (0.0, 0.0, -90.0)),
    "BULLBO_LINK_RIDE": ((25.29, -171.17, -1.24279), (0.0, 90.0, 0.0)),
    "BULLBO_LINK_DASH": ((-4.71, -204.17, -1.24279), (0.0, 90.0, 0.0)),
}
_ATTACH_PRESET_IDS = frozenset(item[0] for item in _ATTACH_OFFSET_PRESETS)

# Last preset chosen in the panel before Attach.  It is transient (never
# stored in the object or the .blend) and shared by all unattached objects.
_PENDING_PRESET = None


def _clear_pending_preset():
    global _PENDING_PRESET
    _PENDING_PRESET = None


def _preset_bone(preset):
    return str(_ATTACH_PRESET_BONES.get(str(preset or "")) or "")


def _pending_attach_preset():
    return _PENDING_PRESET if _PENDING_PRESET in _ATTACH_PRESET_IDS else ""


def _set_pending_attach_preset(preset):
    global _PENDING_PRESET
    _PENDING_PRESET = preset if preset in _ATTACH_PRESET_IDS else None


def _auto_attach_bone(target):
    """Bone for the pending preset, or switch to Custom when it is missing."""
    preset = _pending_attach_preset()
    bone = _preset_bone(preset)
    if not bone:
        return ""
    if target is not None and bone in target.pose.bones:
        return bone
    target_name = getattr(target, "name", "?")
    print(f"BMD attach: preset '{preset}' requires bone '{bone}', "
          f"which is missing in '{target_name}'; using Custom.")
    _set_pending_attach_preset("CUSTOM")
    return ""


def _update_view_layer():
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass


def _attach_offset_owner(context):
    """BMD armature shown by the Offset controls (active object or its mesh)."""
    active = getattr(context, "active_object", None)
    owner = _model_target(active)
    if owner is None or owner.type != "ARMATURE":
        return None
    return owner


def _attach_preset(source):
    if source is None:
        return "CUSTOM"
    if _armature_is_attached(source):
        # An attached object owns its preset; drop any pre-attach choice.
        _clear_pending_preset()
        value = str(source.get("bmd_attach_preset") or "CUSTOM")
    else:
        value = str(_PENDING_PRESET or "CUSTOM")
    return value if value in _ATTACH_PRESET_IDS else "CUSTOM"


def _attach_preset_label(source):
    current = _attach_preset(source)
    for identifier, label in _ATTACH_OFFSET_PRESETS:
        if identifier == current:
            return label
    return "Custom"


def _attach_target_info(source):
    constraint = _attach_constraint(source)
    if constraint is not None:
        target = constraint.target
        bone_name = constraint.subtarget
    else:
        target = bpy.data.objects.get(
            str(source.get("bmd_attach_target") or ""))
        bone_name = str(source.get("bmd_attach_bone") or "")
    if target is None or target.type != "ARMATURE":
        return None, None
    if bone_name not in target.pose.bones:
        return None, None
    return target, bone_name


def _attach_chain_contains(armature, sources):
    """True when *armature* is attached to one of *sources* up its chain.

    Attaching a source to such a target would create a cycle (target already
    follows the source directly or through other attachments).
    """
    sources = set(sources)
    visited = set()
    current = armature
    while current is not None and current not in visited:
        visited.add(current)
        target, _bone_name = _attach_target_info(current)
        if target is None:
            return False
        if target in sources:
            return True
        current = target
    return False


def _attach_pre_matrix(source):
    if source is not None and source.parent is not None:
        return source.parent.matrix_world @ source.matrix_parent_inverse
    return Matrix.Identity(4)


def _normalize_attach_offset(source):
    """Make the object's basis a clean local offset, preserving its world."""
    target, bone_name = _attach_target_info(source)
    constraint = _attach_constraint(source)
    if target is None or constraint is None:
        return False
    world = source.matrix_world.copy()
    bone_matrix = target.matrix_world @ target.pose.bones[bone_name].matrix
    joint_matrix = _bone_joint_matrix(target, bone_name)
    constraint.inverse_matrix = bone_matrix.inverted() @ joint_matrix
    if source.rotation_mode != "XYZ":
        source.rotation_mode = "XYZ"
    pre = _attach_pre_matrix(source)
    source.matrix_basis = pre.inverted() @ joint_matrix.inverted() @ world
    _update_view_layer()
    return True


def _local_attach_offset(source, offset):
    target, bone_name = _attach_target_info(source)
    constraint = _attach_constraint(source)
    if target is None or constraint is None:
        return False
    bone_matrix = target.matrix_world @ target.pose.bones[bone_name].matrix
    joint_matrix = _bone_joint_matrix(target, bone_name)
    constraint.inverse_matrix = bone_matrix.inverted() @ joint_matrix
    if source.rotation_mode != "XYZ":
        source.rotation_mode = "XYZ"
    offset = Matrix.LocRotScale(offset.to_translation(),
                                offset.to_euler("XYZ"),
                                tuple(source.scale))
    pre = _attach_pre_matrix(source)
    source.matrix_basis = pre.inverted() @ offset
    _update_view_layer()
    return True


def _preset_offset_matrix(target, source, preset):
    """Blender local offset for an attachment preset, defined in the J3D joint frame.

    The preset values are joint-space transforms.  ``_bone_joint_matrix``
    removes the armature's import Bone Orientation correction before they are
    applied, so a preset lands the same way for X-forward and Joint axes.
    """
    values = _ATTACH_OFFSET_VALUES.get(preset)
    if values is None:
        return None
    translation, rotation = values
    scale = bc.bmd_scale_value(target)
    if scale is None:
        scale = bc.bmd_scale_value(source)
    if not scale:
        scale = 0.01
    conversion = Matrix(bc.C.tolist())
    location = conversion @ Vector(translation) * scale
    preset_rotation = Euler(
        tuple(math.radians(value) for value in rotation),
        "XYZ").to_matrix().to_4x4()
    blender_rotation = (conversion @ preset_rotation
                        @ conversion.inverted()).to_euler("XYZ")
    return Matrix.LocRotScale(location, blender_rotation, (1.0, 1.0, 1.0))


def _set_attach_preset(source, preset):
    if source is None:
        return False
    if preset not in _ATTACH_PRESET_IDS:
        preset = "CUSTOM"
    if not _armature_is_attached(source):
        # The choice is consumed by the next Attach and is not stored.
        _set_pending_attach_preset(preset)
        return True
    target, bone_name = _attach_target_info(source)
    if target is None:
        return False
    if preset != "CUSTOM":
        required = _preset_bone(preset)
        if required:
            if required not in target.pose.bones:
                return False
            if required != bone_name:
                constraint = _attach_constraint(source)
                if constraint is None:
                    return False
                constraint.subtarget = required
                source["bmd_attach_bone"] = required
                bone_name = required
    if preset == "CUSTOM":
        if not _normalize_attach_offset(source):
            return False
    else:
        offset = _preset_offset_matrix(target, source, preset)
        if offset is None or not _local_attach_offset(source, offset):
            return False
    source["bmd_attach_preset"] = preset
    _clear_pending_preset()
    return True


def _screen_segment_distance(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    length2 = dx * dx + dy * dy
    if length2 < 1e-9:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = ((px - ax) * dx + (py - ay) * dy) / length2
    t = max(0.0, min(1.0, t))
    cx = ax + dx * t
    cy = ay + dy * t
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def _initialize_armature_data(arm):
    """Give an arbitrary armature the BMD fields needed by the panels.

    Deliberately does not write bone indices or ``bmd_bone_names`` on
    initialization, so a custom armature starts with its current hierarchy.
    """
    if arm is None or arm.type != "ARMATURE":
        return

    formats = bc._read_vertex_formats(arm) or bc.default_vertex_formats()
    bc._store_vertex_formats(arm, formats)

    if "bmd_bone_axis" not in arm:
        arm["bmd_bone_axis"] = "X"
    if "bmd_inf_flags" not in arm:
        arm["bmd_inf_flags"] = 0
    if "bmd_textures" not in arm:
        arm["bmd_textures"] = []
    if "bmd_texture_keys" not in arm:
        arm["bmd_texture_keys"] = []
    if bc.BMD_MODEL_PROP not in arm:
        bc.store_bmd_model_metadata(arm, folder=bc.BMD_FOLDER_DEFAULT)
    if "bmd_convert_units" not in arm and bc.bmd_scale_value(arm) is None:
        arm["bmd_convert_units"] = True


def _new_bmd_armature(context, mesh):
    """Create a single-root BMD armature for a mesh without one."""
    base = mesh.name
    data = bpy.data.armatures.new(f"{base}_armature")
    arm = bpy.data.objects.new(f"{base}_armature", data)
    collections = list(getattr(mesh, "users_collection", ()) or ())

    if collections:
        collections[0].objects.link(arm)
    else:
        context.collection.objects.link(arm)

    arm.show_in_front = True
    arm.matrix_world = mesh.matrix_world.copy()

    view_layer = context.view_layer
    previous_active = view_layer.objects.active
    previous_selected = [obj for obj in view_layer.objects
                         if obj.select_get()]

    if previous_active is not None and previous_active.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass

    for obj in view_layer.objects:
        obj.select_set(False)

    view_layer.objects.active = arm
    arm.select_set(True)

    try:
        bpy.ops.object.mode_set(mode="EDIT")
        bone = data.edit_bones.new("root")
        bone.head = (0.0, 0.0, 0.0)
        size = max(mesh.dimensions) * 0.1
        bone.tail = (0.0, max(0.1, size), 0.0)
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        if arm.mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass

    _initialize_armature_data(arm)

    # Keep the mesh world transform and bind it to the new armature.
    world = mesh.matrix_world.copy()

    if mesh.parent is None:
        mesh.parent = arm
        mesh.parent_type = "OBJECT"
        mesh.matrix_parent_inverse = arm.matrix_world.inverted()
        mesh.matrix_world = world

    if not any(mod.type == "ARMATURE" and mod.object == arm
               for mod in mesh.modifiers):
        modifier = mesh.modifiers.new("Armature", "ARMATURE")
        modifier.object = arm

    if not any(group.name == "root" for group in mesh.vertex_groups):
        group = mesh.vertex_groups.new(name="root")
        group.add(list(range(len(mesh.data.vertices))), 1.0, "REPLACE")

    for obj in view_layer.objects:
        obj.select_set(obj is mesh or obj is arm or obj in previous_selected)

    view_layer.objects.active = mesh
    return arm


def _selected_armature(context):
    """The armature selected for binding a custom mesh, if any."""
    active = getattr(context, "active_object", None)

    if active is not None and active.type == "ARMATURE":
        return active

    selected = [obj for obj in (getattr(context, "selected_objects", ()) or ())
                if obj.type == "ARMATURE"]

    if not selected:
        return None

    for arm in selected:
        if bc.is_bmd_object(arm):
            return arm

    return selected[0]


def _bind_mesh_to_armature(mesh, arm):
    """Bind *mesh* to *arm* without changing its world transform."""
    world = mesh.matrix_world.copy()

    if mesh.parent is None:
        mesh.parent = arm
        mesh.parent_type = "OBJECT"
        mesh.matrix_parent_inverse = arm.matrix_world.inverted()
        mesh.matrix_world = world

    if not any(mod.type == "ARMATURE" and mod.object == arm
               for mod in mesh.modifiers):
        modifier = mesh.modifiers.new("Armature", "ARMATURE")
        modifier.object = arm


def _iter_material_image_nodes(material):
    """Every image node used by a material, including inside node groups."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    seen_trees = set()

    def walk(node_tree):
        marker = node_tree.as_pointer()
        if marker in seen_trees:
            return
        seen_trees.add(marker)
        for node in node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                yield node
            elif node.type == "GROUP":
                group_tree = getattr(node, "node_tree", None)
                if group_tree is not None:
                    yield from walk(group_tree)

    yield from walk(tree)


def _image_node_sampler(node):
    """GX wrap/filter values derived from a Blender image texture node."""
    wrap = {"REPEAT": 1, "MIRROR": 2, "EXTEND": 0, "CLIP": 0}.get(
        getattr(node, "extension", "REPEAT"), 1)
    mag = 0 if getattr(node, "interpolation", "Linear") == "Closest" else 1
    return wrap, wrap, mag


def _initialize_material_textures(arm, mesh):
    """Collect textures from every mesh of the model into armature metadata."""
    textures = bc.ensure_texture_list(arm)
    meshes = bc.owner_meshes(arm)
    if mesh not in meshes:
        meshes.append(mesh)
    existing = {}
    for index, texture in enumerate(textures):
        image = texture.image
        key = bc.texture_key(image) if image is not None else str(texture.key or "")
        if not key:
            continue
        try:
            sampler = (int(texture.wrap_s), int(texture.wrap_t),
                       int(texture.mag_filter))
        except (TypeError, ValueError):
            sampler = (1, 1, 1)
        existing.setdefault((key, *sampler), index)

    material_slots = [slot for mesh_obj in meshes
                      for slot in getattr(mesh_obj, "material_slots", ())]
    was_loading = bool(arm.get("bmd_texture_loading", False))
    arm["bmd_texture_loading"] = True
    added = False
    seen_materials = set()
    try:
        for material_slot in material_slots:
            material = getattr(material_slot, "material", None)
            if material is None:
                continue
            marker = material.as_pointer()
            if marker in seen_materials:
                continue
            seen_materials.add(marker)

            material_textures = [None] * 8
            used = set()
            out_index = 0
            try:
                for node in _iter_material_image_nodes(material):
                    image = node.image
                    key = bc.texture_key(image)
                    if not key:
                        continue
                    wrap_s, wrap_t, mag_filter = _image_node_sampler(node)
                    signature = (key, wrap_s, wrap_t, mag_filter)
                    if signature in used:
                        continue
                    used.add(signature)
                    index = existing.get(signature)
                    if index is None:
                        texture = textures.add()
                        texture.key = key
                        texture.name = bc.clean_texture_name(image)
                        texture.image = image
                        texture.wrap_s = str(wrap_s)
                        texture.wrap_t = str(wrap_t)
                        texture.mag_filter = str(mag_filter)
                        texture.sampler_ready = True
                        index = len(textures) - 1
                        existing[signature] = index
                        added = True
                    if out_index < 8:
                        material_textures[out_index] = index
                        out_index += 1
            except Exception:
                pass
            bc.set_material_texture_slots(material, material_textures)
    finally:
        if not was_loading and "bmd_texture_loading" in arm:
            del arm["bmd_texture_loading"]
    if added:
        bc.sync_texture_legacy(arm)


def initialize_as_bmd(context, mesh):
    """Add the BMD metadata and (if needed) armature to a custom mesh."""
    if mesh is None or mesh.type != "MESH":
        return None

    arm = bc.target_armature(mesh)

    if arm is None:
        arm = _selected_armature(context)

    if arm is None:
        arm = _new_bmd_armature(context, mesh)
    else:
        _initialize_armature_data(arm)
        _bind_mesh_to_armature(mesh, arm)

    try:
        _initialize_material_textures(arm, mesh)
    except Exception:
        pass

    try:
        context.view_layer.update()
    except Exception:
        pass

    return arm


def initialize_bmd_meshes(context, report=None):
    """Initialize every selected custom mesh as BMD; returns success."""
    meshes = _custom_meshes(context)
    if not meshes:
        if report is not None:
            report({"ERROR"}, "Select a custom mesh first")
        return False

    for mesh in meshes:
        try:
            initialize_as_bmd(context, mesh)
        except Exception as exc:
            if report is not None:
                report({"ERROR"}, f"{mesh.name}: {exc}")
    return True


def scene_fps_needs_update(context):
    """True when the scene is not already at 30 FPS."""
    scene = getattr(context, "scene", None)
    if scene is None:
        return False
    render = scene.render
    return not (int(render.fps) == 30
                and abs(float(render.fps_base) - 1.0) < 1e-6)


def set_scene_30_fps(context):
    """Set the active scene to 30 FPS; returns True when a scene exists."""
    scene = getattr(context, "scene", None)
    if scene is None:
        return False
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    return True


# ---------------------------------------------------------------------------
# Weight tools
#
# ``Prune Weights`` drops weights at or below a threshold, limits the number of
# influences per vertex and normalizes the survivors.  ``Quantize Weights``
# snaps weights to a ``1 / steps`` lattice and normalizes them.
#
# In mesh Edit Mode both tools only touch selected vertices (which includes
# the vertices of selected edges and faces).  In every other mode they process
# all vertices of the selected mesh objects.
# ---------------------------------------------------------------------------

def prune_weights(weights, threshold, max_weights):
    """Prune ``{group_index: weight}`` and normalize the remaining weights.

    Weights at or below *threshold* are dropped, then only the *max_weights*
    heaviest influences are kept, and finally the survivors are scaled so they
    sum to 1.  Ties keep the lower vertex group index.  Returns a new dict
    (empty when nothing survives).
    """
    kept = {group: float(weight) for group, weight in weights.items()
            if weight > threshold}
    if max_weights is not None and len(kept) > max_weights:
        ranked = sorted(kept.items(), key=lambda item: (-item[1], item[0]))
        kept = dict(ranked[:max_weights])
    total = sum(kept.values())
    if total <= 0.0:
        return {}
    return {group: weight / total for group, weight in kept.items()}


def quantize_weights(weights, steps):
    """Quantize ``{group_index: weight}`` to multiples of ``1 / steps``.

    The leftover units are distributed with the largest remainder method, so
    the returned weights sum to 1 (``steps / steps``) and stay exactly on the
    ``1 / steps`` lattice instead of losing the grid during normalization.
    Influences that round down to zero units are removed.
    """
    steps = int(steps)
    if steps < 1:
        return {}
    positive = {group: float(weight) for group, weight in weights.items()
                if weight > 0.0}
    total = sum(positive.values())
    if total <= 0.0:
        return {}
    scaled = {group: weight / total * steps
              for group, weight in positive.items()}
    units = {group: int(math.floor(value)) for group, value in scaled.items()}
    leftover = steps - sum(units.values())
    if leftover > 0:
        order = sorted(positive, key=lambda group: (
            -(scaled[group] - units[group]), -positive[group], group))
        for group in order[:leftover]:
            units[group] += 1
    return {group: unit / steps for group, unit in units.items() if unit > 0}


def weight_tool_targets(context):
    """``[(object, edit_mode)]`` that the weight tools should process.

    In mesh Edit Mode this is every mesh being edited (only their selected
    vertices are touched).  Everywhere else it is every selected mesh object
    (all vertices are processed).
    """
    if getattr(context, "mode", "") == "EDIT_MESH":
        edited = [obj for obj in (getattr(context, "objects_in_mode", None) or ())
                  if obj.type == "MESH"]
        if edited:
            return [(obj, True) for obj in edited]
    selected = [obj for obj in (getattr(context, "selected_objects", None) or ())
                if obj.type == "MESH"]
    return [(obj, False) for obj in selected]


def _apply_weight_object_mode(obj, transform):
    """Apply *transform* to every weighted vertex of *obj*; returns the count."""
    mesh = obj.data
    groups = {group.index: group for group in obj.vertex_groups}
    if not groups:
        return 0
    writes = defaultdict(lambda: defaultdict(list))
    removals = defaultdict(list)
    processed = 0
    for vertex in mesh.vertices:
        if not vertex.groups:
            continue
        current = {item.group: item.weight for item in vertex.groups}
        updated = transform(current)
        processed += 1
        index = vertex.index
        for group in current:
            if group not in updated:
                removals[group].append(index)
        for group, weight in updated.items():
            old = current.get(group)
            if old is None or abs(old - weight) > 1e-9:
                writes[group][weight].append(index)
    for group, indices in removals.items():
        groups[group].remove(indices)
    for group, per_weight in writes.items():
        vertex_group = groups[group]
        for weight, indices in per_weight.items():
            vertex_group.add(indices, weight, "REPLACE")
    return processed


def _apply_weight_edit_mode(obj, transform):
    """Apply *transform* to the selected vertices of an edited mesh."""
    mesh = obj.data
    bm = bmesh.from_edit_mesh(mesh)
    layer = bm.verts.layers.deform.active
    if layer is None:
        return 0
    processed = 0
    changed = False
    for vertex in bm.verts:
        if not vertex.select:
            continue
        deform = vertex[layer]
        if not deform:
            continue
        current = dict(deform.items())
        updated = transform(current)
        processed += 1
        for group in current:
            if group not in updated:
                del deform[group]
                changed = True
        for group, weight in updated.items():
            old = current.get(group)
            if old is None or abs(old - weight) > 1e-9:
                deform[group] = weight
                changed = True
    if changed:
        bmesh.update_edit_mesh(mesh)
    return processed


def apply_weight_tool(context, transform):
    """Run *transform* on every target vertex; returns ``(meshes, vertices)``."""
    targets = weight_tool_targets(context)
    meshes = 0
    processed = 0
    for obj, edit_mode in targets:
        if edit_mode:
            count = _apply_weight_edit_mode(obj, transform)
        else:
            count = _apply_weight_object_mode(obj, transform)
        meshes += 1
        processed += count
    return meshes, processed
