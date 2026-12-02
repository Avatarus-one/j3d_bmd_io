"""BTP preview: swaps the material's ``bmd_tex<N>`` image.

Blender does not allow keyframing or driving the ``image`` pointer of a
``ShaderNodeTexImage``.  The BTP frames therefore live on a material action as
an integer property; this handler mirrors the active frame to the material's
own ``bmd_tex<N>`` node.  No extra preview node is created.  If that node is
missing, it is recreated when BTP preview is prepared/imported.

The BMD exporter reads the J3D Textures sidebar, so swapping this node's image
does not change the exported TEX1 data.
"""

from __future__ import annotations

import json

import bpy

from . import blender_common as bc

IMAGES_PROP = "bmd_btp_images"
BASE_PROP = "bmd_btp_base"
SLOT_PROP = "bmd_btp_slot"
OWNER_PROP = "bmd_btp_owner"
_HANDLER = None
_DEPSGRAPH_HANDLER = None
_SUPPRESS = 0
_UPDATING = False
# Parsed ``bmd_btp_images`` per material: pointer -> (raw value, mapping).
_MAPPING_CACHE = {}
# Manually edited BTP values stay visible until the frame/clip changes.
_HOLD = {}


def begin_update():
    global _SUPPRESS
    _SUPPRESS += 1


def end_update():
    global _SUPPRESS
    if _SUPPRESS:
        _SUPPRESS -= 1


def updates_suppressed():
    return _SUPPRESS > 0


def set_field(material, value, tex_no=0):
    """Set the Texture Index without triggering automatic key insertion."""
    if material is None:
        return
    begin_update()
    try:
        setattr(material.bmd, bc.btp_index_prop(tex_no), int(value))
    except Exception:
        pass
    finally:
        end_update()


def set_track_value(material, value, tex_no=0):
    """Apply a Texture Index edit without keys; keep it until frame/clip change."""
    if material is None:
        return
    value = int(value)
    hold_frame(material, bpy.context.scene.frame_current, tex_no, value)
    set_field(material, value, tex_no)
    show_index(material, value, tex_no)


def default_index(material, tex_no=0):
    return slot_base(material, tex_no)


def slot_base(material, tex_no=0):
    """Texture index the slot shows outside the BTP animation."""
    if material is None:
        return 0
    tex_no = int(tex_no)
    # The material's own texture slot is authoritative: it may have been
    # changed since the BTP track was created.
    slots = bc.material_texture_slots(material)
    if 0 <= tex_no < len(slots) and slots[tex_no] is not None:
        return int(slots[tex_no])
    key = f"{BASE_PROP}_{tex_no}"
    if key in material:
        try:
            return int(material[key])
        except (TypeError, ValueError):
            pass
    if tex_no == 0:
        try:
            return int(material.get(BASE_PROP, 0))
        except (TypeError, ValueError):
            pass
    return 0


def _owner_meshes(owner):
    if owner is None:
        return []
    if owner.type == "MESH":
        return [owner]
    if owner.type == "ARMATURE":
        return [obj for obj in bpy.data.objects
                if obj.type == "MESH" and bc.target_armature(obj) is owner]
    return []


def _material_slot(material, owner):
    slots = bc.material_texture_slots(material, owner) if owner else [None] * 8
    for slot, index in enumerate(slots[:8]):
        if index is not None:
            return slot, int(index)
    tree = material.node_tree
    if tree is not None:
        for node in tree.nodes:
            if (node.type == "TEX_IMAGE" and node.name.startswith("bmd_tex")
                    and node.name[7:].isdigit()):
                return int(node.name[7:]), None
        node = _main_node(tree, None)
        if node is not None and node.image is not None and owner is not None:
            for index, slot in enumerate(owner.bmd_texture_list):
                if slot.image is node.image:
                    return None, index
    return None, None


def _main_node(tree, slot):
    if tree is None:
        return None
    if slot is not None:
        node = tree.nodes.get(f"bmd_tex{slot}")
        if node is not None and node.type == "TEX_IMAGE":
            return node
    for node in tree.nodes:
        if node.type == "TEX_IMAGE":
            return node
    return None


def texture_node(material, slot=None, fallback=True):
    """The material's own ``bmd_tex<N>`` node, never a preview copy."""
    if material is None or material.node_tree is None:
        return None
    tree = material.node_tree
    if slot is None:
        try:
            slot = int(material.get(SLOT_PROP, -1))
        except (TypeError, ValueError):
            slot = -1
    if slot is not None and slot >= 0:
        node = tree.nodes.get(f"bmd_tex{slot}")
        if node is not None and node.type == "TEX_IMAGE":
            return node
        if not fallback:
            return None
    for node in tree.nodes:
        if (node.type == "TEX_IMAGE" and node.name.startswith("bmd_tex")
                and node.name[7:].isdigit()):
            return node
    return None


def _take_over_links(tree, node):
    """Route an existing image node's Color/Alpha links through *node*."""
    if any(link.from_node == node for link in tree.links):
        return True
    moved = False
    for link in list(tree.links):
        if (link.from_node != node
                and link.from_node.type == "TEX_IMAGE"
                and link.from_socket.name in {"Color", "Alpha"}):
            to_socket = link.to_socket
            tree.links.remove(link)
            tree.links.new(node.outputs[link.from_socket.name], to_socket)
            moved = True
    return moved


def has_texture_node(material):
    return texture_node(material) is not None


def _image_mapping(owner):
    mapping = {}
    if owner is None:
        return mapping
    try:
        slots = bc.ensure_texture_list(owner)
    except Exception:
        return mapping
    for index, slot in enumerate(slots):
        if slot.image is not None:
            mapping[str(index)] = slot.image.name
    return mapping


def _base_image(mapping, base):
    name = mapping.get(str(base)) if base is not None else None
    return bpy.data.images.get(name) if name else None


def _main_image(material, slot):
    tree = material.node_tree
    if tree is None:
        return None
    node = _main_node(tree, slot)
    return node.image if node is not None else None


def prepare_preview(material, owner, frames=None, tex_no=0):
    """Use/recreate the material's own ``bmd_tex<N>`` node for BTP.

    ``tex_no`` is the material texture slot the BTP entry drives.  Runs without
    any texture in the model: an empty node is created and a texture assigned
    later (Textures list or material slot) fills it in.
    """
    if material is None or owner is None:
        return None
    try:
        _HOLD.pop(material.as_pointer(), None)
    except Exception:
        pass
    if material.node_tree is None:
        try:
            material.use_nodes = True
        except Exception:
            return None
    if material.node_tree is None:
        return None

    tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(tex_no)))
    slots = bc.material_texture_slots(material, owner)
    initial = slots[tex_no] if tex_no < len(slots) else None
    base = initial if initial is not None else (
        frames[0] if frames else slot_base(material, tex_no))
    had_mapping = bool(material.get(IMAGES_PROP))
    mapping = _image_mapping(owner)
    if not mapping:
        raw = material.get(IMAGES_PROP)
        if raw:
            try:
                mapping = json.loads(raw)
            except Exception:
                mapping = {}

    base_image = _base_image(mapping, base)
    if base_image is None:
        base_image = _main_image(material, tex_no)

    node = texture_node(material, tex_no, fallback=False)
    created = node is None
    if created:
        from . import blender_mat
        node = blender_mat.ensure_texture_node(material, tex_no, base_image,
                                               attach_uv=True)
    if node is None:
        return None
    if base_image is not None and node.image is not base_image:
        node.image = base_image

    if created:
        from . import blender_mat
        try:
            blender_mat.layout_material_tree(material)
            blender_mat.clear_simple_uv_maps(material)
            blender_mat._mark_simple_textures(material)
        except Exception:
            pass

    if not any(link.from_node == node for link in material.node_tree.links):
        if not any(link.from_node.type == "TEX_IMAGE"
                   and link.from_node.name.startswith("bmd_tex")
                   for link in material.node_tree.links):
            if not _take_over_links(material.node_tree, node):
                _connect_fallback(material.node_tree, node)

    # Remove the extra preview nodes created by older versions.
    for legacy in list(material.node_tree.nodes):
        if legacy == node:
            continue
        if legacy.name == "bmd_btp_preview" or legacy.label == "BTP preview":
            material.node_tree.nodes.remove(legacy)

    material[SLOT_PROP] = int(tex_no)
    if mapping:
        material[IMAGES_PROP] = json.dumps(mapping, separators=(",", ":"))
    else:
        material.pop(IMAGES_PROP, None)
    material[f"{BASE_PROP}_{tex_no}"] = int(base)
    if tex_no == 0:
        material[BASE_PROP] = int(base)
    material[OWNER_PROP] = owner.name
    if frames is None and (not had_mapping or created):
        set_field(material, base, tex_no)

    return node


def ensure_preview(material, owner, tex_no=0):
    """Ensure the material's ``bmd_tex<N>`` node exists for BTP."""
    return prepare_preview(material, owner, None, tex_no)


def show_index(material, index, tex_no=0):
    """Show a texture index immediately (used by the material property)."""
    if material is None or material.node_tree is None:
        return
    raw = material.get(IMAGES_PROP)
    if not raw:
        return
    try:
        mapping = json.loads(raw)
    except Exception:
        return
    name = mapping.get(str(index))
    image = bpy.data.images.get(name) if name else None
    if image is None:
        image = _main_image(material, int(tex_no))
    node = texture_node(material, int(tex_no), fallback=(int(tex_no) == 0))
    if image is not None and node is not None and node.image != image:
        node.image = image


def migrate_action(action):
    """Move the old raw custom-property curve to the material property."""
    if action is None:
        return
    try:
        curves = list(action.fcurves)
    except Exception:
        return
    for fcurve in curves:
        if fcurve.data_path == '["bmd_btp_index"]':
            fcurve.data_path = "bmd.btp_texture_index"


def _connect_fallback(tree, preview):
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    for socket_name in ("Base Color", "Alpha"):
        socket = bsdf.inputs.get(socket_name)
        if socket is not None and not socket.is_linked:
            tree.links.new(preview.outputs[
                "Alpha" if socket_name == "Alpha" else "Color"], socket)


def _find_btp_curve(action, tex_no=0):
    if action is None:
        return None
    for path in bc.btp_index_paths(tex_no):
        for fcurve in action.fcurves:
            if fcurve.data_path == path:
                return fcurve
    return None


def _curve_value(fcurve, frame):
    points = sorted(fcurve.keyframe_points, key=lambda point: point.co[0])
    if not points:
        return None
    value = points[0].co[1]
    for point in points:
        if point.co[0] > frame:
            break
        value = point.co[1]
    return value


def _curve_index(fcurve, frame):
    value = _curve_value(fcurve, frame)
    return None if value is None else int(round(value))


def _frame_index(action, frame, default=None, tex_no=0):
    """Frame index from the action's keys only."""
    fcurve = _find_btp_curve(action, tex_no)
    if fcurve is None:
        return default
    index = _curve_index(fcurve, frame)
    return default if index is None else index


def set_step_interpolation(action):
    """BTP indices are step values, never interpolated."""
    if action is None:
        return
    try:
        curves = list(action.fcurves)
    except Exception:
        return
    for fcurve in curves:
        if bc.btp_curve_slot_from_path(fcurve.data_path) is None:
            continue
        try:
            for point in fcurve.keyframe_points:
                if point.interpolation != "CONSTANT":
                    point.interpolation = "CONSTANT"
        except Exception:
            pass


def _owner_for_material(material, context):
    try:
        from . import animation_registry
    except Exception:
        return None
    obj = getattr(context, "active_object", None)
    if obj is not None:
        owner = animation_registry.owner_for(obj)
        if owner is not None:
            return owner
    for obj in bpy.data.objects:
        if obj.type not in {"MESH", "ARMATURE"}:
            continue
        if any(slot.material is material for slot in obj.material_slots):
            owner = animation_registry.owner_for(obj)
            if owner is not None:
                return owner
    return None


def keyed_at(material, tex_no, frame):
    """True when this Texture Index has a key on *frame*."""
    if material is None:
        return False
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    curve = _find_btp_curve(action, tex_no)
    if curve is None:
        return False
    try:
        return any(abs(float(point.co[0]) - float(frame)) < 0.5
                   for point in curve.keyframe_points)
    except (ReferenceError, RuntimeError):
        return False


def remove_key_at(material, tex_no, frame):
    """Delete the Texture Index key on *frame*; return the removed count."""
    if material is None:
        return 0
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    curve = _find_btp_curve(action, tex_no)
    if curve is None:
        return 0
    removed = 0
    for point in reversed(list(curve.keyframe_points)):
        try:
            if abs(float(point.co[0]) - float(frame)) < 0.5:
                curve.keyframe_points.remove(point)
                removed += 1
        except (ReferenceError, RuntimeError):
            continue
    curve.update()
    if removed and not len(curve.keyframe_points):
        try:
            action.fcurves.remove(curve)
        except Exception:
            pass
    return removed


def has_keys(material, tex_no):
    """True when this Texture Index is animated in the current action."""
    if material is None:
        return False
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    curve = _find_btp_curve(action, tex_no)
    return bool(curve is not None and len(curve.keyframe_points))


def hold_frame(material, frame, tex_no=None, value=None):
    """Keep manually edited Texture Indices until the frame or clip changes."""
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        frame = int(frame)
        state = _HOLD.get(pointer)
        if state is None or state[0] != frame:
            state = (frame, {})
            _HOLD[pointer] = state
        if tex_no is not None and value is not None:
            state[1][int(tex_no)] = int(value)
    except Exception:
        pass


def held_index(material, tex_no, frame=None):
    """The manually edited Texture Index held on *frame*, or ``None``."""
    if material is None:
        return None
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _HOLD.get(material.as_pointer())
        if state is None or int(state[0]) != int(frame):
            return None
        return state[1].get(int(tex_no))
    except Exception:
        return None


def release_held_index(material, tex_no):
    """Forget a held Texture Index once a real key takes over."""
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        state = _HOLD.get(pointer)
        if state is not None:
            state[1].pop(int(tex_no), None)
            if not state[1]:
                _HOLD.pop(pointer, None)
    except Exception:
        pass


def has_hold(material, frame=None):
    """True when an edited Texture Index is being kept on *frame*."""
    if material is None:
        return False
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _HOLD.get(material.as_pointer())
        return bool(state and int(state[0]) == int(frame) and state[1])
    except Exception:
        return False


def auto_key(material, value, tex_no=0, context=None, force=False):
    """Insert/update a BTP key at the current frame after a UI change."""
    if material is None or updates_suppressed():
        return
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    frame = int(scene.frame_current)
    tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(tex_no)))
    try:
        bc.ensure_material_track(material, "BTP", tex_no)
    except Exception:
        pass
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None

    if action is not None:
        migrate_action(action)
        fcurve = _find_btp_curve(action, tex_no)
        if fcurve is not None:
            current = _curve_index(fcurve, frame)
            if (not force and current is not None
                    and current == int(value)):
                release_held_index(material, tex_no)
                return

    material.keyframe_insert(
        data_path=f"bmd.{bc.btp_index_prop(tex_no)}", frame=frame)
    release_held_index(material, tex_no)
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    set_step_interpolation(action)

    owner = _owner_for_material(material, context)
    if owner is None:
        return
    try:
        from . import animation_registry
        registry = animation_registry.registry_for(owner)
        if registry is None:
            return
        entry = animation_registry._active_entry(registry)
        if entry is None:
            entry = animation_registry.ensure_default_animation(
                context, owner, select=False)
        if entry is not None:
            animation_registry._attach_active_actions(entry, owner, registry)
        animation_registry.sort_animations(registry)
    except Exception:
        pass


def _material_btp_slots(material):
    """Texture slots followed by the material's BTP fields."""
    bmd = getattr(material, "bmd", None)
    tracks = getattr(bmd, "tracks", None)
    if tracks is not None:
        slots = sorted({int(track.tex_no) for track in tracks
                        if track.type == "BTP"})
        if slots:
            return slots
    value = material.get(SLOT_PROP, None)
    if value is None:
        return []
    try:
        slot = int(value)
    except (TypeError, ValueError):
        return []
    return [slot] if slot >= 0 else []


def _owner_materials(owner):
    """Unique materials assigned to the meshes of *owner*."""
    result = []
    seen = set()
    for mesh in _owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None or material.name in seen:
                continue
            seen.add(material.name)
            result.append(material)
    return result


def refresh_owner_mapping(owner, frame=None):
    """Refresh BTP texture-index mappings after a Textures list edit.

    Only the index -> image-name map and the per-slot base indices change; the
    current BTP frame/keyframes are kept.  The assigned image is re-evaluated
    from the current texture index so the viewport follows the edited list.
    """
    if owner is None:
        return 0
    mapping = _image_mapping(owner)
    if frame is None:
        frame = int(bpy.context.scene.frame_current)
    changed = 0
    for material in _owner_materials(owner):
        bmd = getattr(material, "bmd", None)
        tracks = getattr(bmd, "tracks", None)
        slots = sorted({int(track.tex_no) for track in tracks
                        if track.type == "BTP"}) if tracks is not None else []
        if not slots:
            continue
        material[IMAGES_PROP] = json.dumps(mapping, separators=(",", ":"))
        material[OWNER_PROP] = owner.name
        for tex_no in slots:
            base = slot_base(material, tex_no)
            material[f"{BASE_PROP}_{tex_no}"] = int(base)
            if tex_no == 0:
                material[BASE_PROP] = int(base)
        update_material(material, frame)
        changed += 1
    return changed


def _images_mapping(material):
    """Parsed ``bmd_btp_images`` mapping, cached until the stored value changes."""
    raw = material.get(IMAGES_PROP)
    if not raw:
        return None
    key = material.as_pointer()
    cached = _MAPPING_CACHE.get(key)
    if cached is not None and cached[0] == raw:
        return cached[1]
    try:
        mapping = json.loads(raw)
    except Exception:
        return None
    _MAPPING_CACHE[key] = (raw, mapping)
    return mapping


def _restore_held_index(material, values):
    """Write held Texture Indices back after Blender re-evaluates the action."""
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    for tex_no, value in values.items():
        try:
            current = int(getattr(bmd, bc.btp_index_prop(tex_no)))
        except Exception:
            continue
        if current != int(value):
            set_field(material, value, tex_no)
        show_index(material, value, tex_no)


def update_material(material, frame):
    global _UPDATING
    if material is None or material.node_tree is None or _UPDATING:
        return
    pointer = material.as_pointer()
    held = _HOLD.get(pointer)
    if held is not None:
        if int(held[0]) == int(frame):
            # Blender's animation evaluation overwrote the animated property;
            # put the edited indices back until the frame or clip changes.
            _restore_held_index(material, held[1])
            return
        _HOLD.pop(pointer, None)
    slots = _material_btp_slots(material)
    if not slots:
        return
    mapping = _images_mapping(material)
    if not mapping:
        return

    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    bmd = getattr(material, "bmd", None)

    _UPDATING = True
    try:
        for tex_no in slots:
            node = texture_node(material, tex_no, fallback=(tex_no == 0))
            if node is None:
                continue
            base = slot_base(material, tex_no)
            index = None
            if action is not None:
                index = _frame_index(action, frame, base, tex_no)
            if index is None and bmd is not None:
                try:
                    index = int(getattr(bmd, bc.btp_index_prop(tex_no)))
                except (AttributeError, TypeError, ValueError):
                    index = None
            if index is None:
                index = base
            if bmd is not None:
                try:
                    if int(getattr(bmd, bc.btp_index_prop(tex_no))) != int(index):
                        set_field(material, index, tex_no)
                except Exception:
                    pass
            name = mapping.get(str(index))
            image = bpy.data.images.get(name) if name else None
            if image is None:
                image = _base_image(mapping, base)
            if image is not None and node.image != image:
                node.image = image
    finally:
        _UPDATING = False


@bpy.app.handlers.persistent
def _frame_change(scene, _depsgraph=None):
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    for material in bpy.data.materials:
        if IMAGES_PROP in material or material.as_pointer() in _HOLD:
            update_material(material, frame)


@bpy.app.handlers.persistent
def _depsgraph_update(scene, _depsgraph=None):
    if updates_suppressed():
        return
    if bc.animation_playing():
        # The frame handler updates the preview once per played frame.
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    for material in bpy.data.materials:
        held = material.as_pointer() in _HOLD
        if IMAGES_PROP not in material and not held:
            continue
        animation_data = material.animation_data
        action = animation_data.action if animation_data is not None else None
        if action is None:
            continue
        if bc.btp_curve_slots(action):
            update_material(material, frame)


def install():
    global _HANDLER, _DEPSGRAPH_HANDLER
    _MAPPING_CACHE.clear()
    _HOLD.clear()
    if _HANDLER is None:
        _HANDLER = _frame_change
    if _DEPSGRAPH_HANDLER is None:
        _DEPSGRAPH_HANDLER = _depsgraph_update
    handlers = bpy.app.handlers.frame_change_post
    if _HANDLER not in handlers:
        handlers.append(_HANDLER)
    depsgraph_handlers = bpy.app.handlers.depsgraph_update_post
    if _DEPSGRAPH_HANDLER not in depsgraph_handlers:
        depsgraph_handlers.append(_DEPSGRAPH_HANDLER)


def uninstall():
    _MAPPING_CACHE.clear()
    _HOLD.clear()
    handlers = bpy.app.handlers.frame_change_post
    if _HANDLER in handlers:
        handlers.remove(_HANDLER)
    depsgraph_handlers = bpy.app.handlers.depsgraph_update_post
    if _DEPSGRAPH_HANDLER in depsgraph_handlers:
        depsgraph_handlers.remove(_DEPSGRAPH_HANDLER)


def reset_material(material):
    if material is None or material.node_tree is None:
        return
    try:
        _HOLD.pop(material.as_pointer(), None)
    except Exception:
        pass
    raw = material.get(IMAGES_PROP)
    if not raw:
        return
    try:
        mapping = json.loads(raw)
    except Exception:
        return
    for tex_no in _material_btp_slots(material):
        node = texture_node(material, tex_no, fallback=(tex_no == 0))
        if node is None:
            continue
        base = slot_base(material, tex_no)
        set_field(material, base, tex_no)
        image = _base_image(mapping, base)
        if image is None:
            image = _main_image(material, tex_no)
        if image is not None:
            node.image = image


def _btp_actions_for_material(material):
    """Every action that may hold this material's BTP curves."""
    actions = []
    seen = set()

    def _add(action):
        if action is None:
            return
        try:
            pointer = action.as_pointer()
        except Exception:
            return
        if pointer in seen:
            return
        seen.add(pointer)
        actions.append(action)

    animation_data = material.animation_data
    if animation_data is not None:
        _add(animation_data.action)

    # Actions imported / keyed by the add-on carry the material name.
    for action in bpy.data.actions:
        try:
            if action.get("j3d_material") == material.name:
                _add(action)
        except Exception:
            pass

    # Legacy registries without the material tag.
    try:
        from . import animation_registry
        owners = []
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                if not any(slot.material is material
                           for slot in obj.material_slots):
                    continue
            elif obj.type != "ARMATURE":
                continue
            owner = animation_registry.owner_for(obj)
            if owner is not None and owner not in owners:
                owners.append(owner)
            elif obj.type == "ARMATURE" and obj not in owners:
                owners.append(obj)
        for owner in owners:
            registry = animation_registry.registry_for(owner)
            if registry is None:
                continue
            for entry in registry.animations:
                for track in entry.tracks:
                    if track.format != animation_registry.FORMAT_BTP:
                        continue
                    if track.target != material.name:
                        continue
                    _add(animation_registry._track_action(track))
    except Exception:
        pass
    return actions


def retarget_slot(material, old, new):
    """Move this material's animation from texture slot *old* to *new*.

    The move is atomic: when any action already animates *new*, nothing is
    changed and ``False`` is returned, so the caller can restore the field.
    """
    if material is None:
        return False
    old = max(0, min(bc.BTP_SLOT_COUNT - 1, int(old)))
    new = max(0, min(bc.BTP_SLOT_COUNT - 1, int(new)))
    if old == new:
        return True
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return False

    # Another field on the target slot would fight over the same curves.
    if sum(1 for track in bmd.tracks
           if track.type == "BTP" and int(track.tex_no) == new) > 1:
        return False

    try:
        value = int(getattr(bmd, bc.btp_index_prop(old)))
    except (AttributeError, TypeError, ValueError):
        value = 0

    old_paths = set(bc.btp_index_paths(old))
    new_paths = set(bc.btp_index_paths(new))
    moves = []
    for action in _btp_actions_for_material(material):
        try:
            curves = list(action.fcurves)
        except Exception:
            continue
        if any(curve.data_path in new_paths for curve in curves):
            # The destination already has keys in this animation.
            return False
        old_curves = [curve for curve in curves
                      if curve.data_path in old_paths]
        if old_curves:
            moves.append((action, old_curves))

    new_path = f"bmd.{bc.btp_index_prop(new)}"
    for action, curves in moves:
        keep = None
        for curve in curves:
            if keep is None:
                curve.data_path = new_path
                keep = curve
            else:
                # A legacy alias and the current path both described this slot.
                action.fcurves.remove(curve)

    old_key = f"{BASE_PROP}_{old}"
    new_key = f"{BASE_PROP}_{new}"
    base = slot_base(material, old)
    if old_key in material:
        del material[old_key]
    if old == 0:
        material.pop(BASE_PROP, None)
    material[new_key] = int(base)
    if new == 0:
        material[BASE_PROP] = int(base)

    owner = _owner_for_material(material, bpy.context)
    if owner is not None:
        prepare_preview(material, owner, None, new)
    begin_update()
    try:
        setattr(bmd, bc.btp_index_prop(new), int(value))
    except Exception:
        pass
    finally:
        end_update()
    show_index(material, value, new)
    return True


def restore_slot_visual(material, tex_no):
    """Show the material's own texture for a slot (no BTP preview)."""
    if material is None:
        return
    tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(tex_no)))
    slots = bc.material_texture_slots(material)
    slot_index = slots[tex_no] if 0 <= tex_no < len(slots) else None
    raw = material.get(IMAGES_PROP)
    mapping = {}
    if raw:
        try:
            mapping = json.loads(raw)
        except Exception:
            mapping = {}
    image = None
    if slot_index is not None:
        image = _base_image(mapping, slot_index)
        if image is None:
            owner = _owner_for_material(material, bpy.context)
            if (owner is not None
                    and 0 <= slot_index < len(owner.bmd_texture_list)):
                image = owner.bmd_texture_list[slot_index].image
    node = texture_node(material, tex_no, fallback=(tex_no == 0))
    if node is not None:
        # Clearing is intentional for an empty/runtime slot.
        node.image = image
    value = int(slot_index) if slot_index is not None else 0
    begin_update()
    try:
        setattr(material.bmd, bc.btp_index_prop(tex_no), value)
    except Exception:
        pass
    finally:
        end_update()


def has_animation(material):
    """True when *material* has Texture Index fields or an active BTP action."""
    if material is None:
        return False
    bmd = getattr(material, "bmd", None)
    if bmd is not None:
        for track in bmd.tracks:
            if track.type == "BTP":
                return True
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    if action is None:
        return False
    try:
        return any(bc.material_curve_format(curve.data_path)
                   for curve in action.fcurves)
    except Exception:
        return False


# Copy and assignment paths only strip animation from the new material.  Moving
# tracks to another material is a separate, explicit operation: it must move
# the track fields, retag ``j3d_material`` on every action and update all
# registry track targets.  It must never run automatically here.
def strip_animation(material):
    """Remove material animation from a copy without touching its source.

    The copy shares the action datablock with the original; only the copy's
    assignment and Texture Index fields are removed.  Keys and the action stay
    with the original material.
    """
    if material is None:
        return False
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return False
    slots = {int(track.tex_no) for track in bmd.tracks
             if track.type == "BTP"}
    animation_data = material.animation_data
    action = animation_data.action if animation_data is not None else None
    if action is not None:
        slots.update(bc.btp_curve_slots(action))
    slots = sorted(slots)
    had = bool(slots) or animation_data is not None
    if action is not None:
        # Keep the shared action alive for the original material.
        action.use_fake_user = True
    while len(bmd.tracks):
        bmd.tracks.remove(0)
    if material.animation_data is not None:
        material.animation_data_clear()
    for tex_no in slots:
        restore_slot_visual(material, tex_no)
    for key in (SLOT_PROP, OWNER_PROP, IMAGES_PROP, BASE_PROP):
        material.pop(key, None)
    for key in [key for key in material.keys()
                if key.startswith(BASE_PROP + "_")]:
        material.pop(key, None)
    return had


def remove_slot_keys(material, tex_no):
    """Delete a slot's BTP curves from every animation of the material."""
    if material is None:
        return 0
    tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(tex_no)))
    paths = set(bc.btp_index_paths(tex_no))
    removed = 0
    for action in _btp_actions_for_material(material):
        try:
            curves = list(action.fcurves)
        except Exception:
            continue
        for curve in curves:
            if curve.data_path in paths:
                action.fcurves.remove(curve)
                removed += 1

    # Restore the material's own texture for this slot.  Do not fall back to
    # the node's current image: that is the BTP frame being removed.
    restore_slot_visual(material, tex_no)
    material.pop(f"{BASE_PROP}_{tex_no}", None)
    if tex_no == 0:
        material.pop(BASE_PROP, None)
    return removed


def sync_material_track_fields(material):
    """Add Texture Index fields for slots animated in any material action."""
    if material is None:
        return []
    for track in material.bmd.tracks:
        if track.type == "BTP" and "bmd_prev_tex_no" not in track:
            track["bmd_prev_tex_no"] = int(track.tex_no)
    slots = set()
    for action in _btp_actions_for_material(material):
        slots.update(bc.btp_curve_slots(action))
    added = []
    for tex_no in sorted(slots):
        if bc.ensure_material_track(material, "BTP", tex_no):
            added.append(tex_no)
    return added

