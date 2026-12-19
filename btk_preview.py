"""Preview and native-property helpers for BTK texture-matrix animation."""

from __future__ import annotations

import json
import math

import bpy

from . import blender_common as bc
from . import blender_mat as bm

ACTIVE_PROP = "bmd_btk_active"
_SUPPRESS = 0
_UPDATING = False
_HANDLER = None
_DEPSGRAPH_HANDLER = None
_UNDO_BUSY = False
_UNDO_TIMER = False
# pointer -> (frame, {matrix_index: (location, rotation, scale, center)})
_HOLD = {}


def begin_update():
    global _SUPPRESS
    _SUPPRESS += 1


def end_update():
    global _SUPPRESS
    if _SUPPRESS:
        _SUPPRESS -= 1


def updates_suppressed():
    return _SUPPRESS > 0 or _UNDO_BUSY


def _action_for(material):
    animation_data = material.animation_data
    return animation_data.action if animation_data is not None else None


def _material_actions(material):
    actions = []
    seen = set()

    def add(action):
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
        add(animation_data.action)
        try:
            for nla_track in animation_data.nla_tracks:
                for strip in nla_track.strips:
                    add(strip.action)
        except Exception:
            pass
    for action in bpy.data.actions:
        try:
            if action.get("j3d_material") == material.name:
                add(action)
        except Exception:
            pass
    try:
        from . import anim_registry

        for obj in bpy.data.objects:
            registry = getattr(obj, "j3d_animations", None)
            if registry is None:
                continue
            for entry in registry.animations:
                for track in entry.tracks:
                    if (track.format in anim_registry.MATERIAL_FORMATS
                            and track.target == material.name):
                        add(bpy.data.actions.get(track.action_name))
    except Exception:
        pass
    return actions


def _curve_matrix(path):
    return bc.btk_curve_index(path)


def owner_for_material(material, context=None):
    try:
        from . import anim_registry
    except Exception:
        return None
    context = context or bpy.context
    obj = getattr(context, "active_object", None)
    if obj is not None:
        owner = anim_registry.owner_for(obj)
        if owner is not None:
            return owner
    for obj in bpy.data.objects:
        if obj.type not in {"MESH", "ARMATURE"}:
            continue
        if any(slot.material is material for slot in obj.material_slots):
            owner = anim_registry.owner_for(obj)
            if owner is not None:
                return owner
    return None


def matrix_text(material, index):
    """Clipboard text for the whole Location/Rotation/Scale/center matrix."""
    if material is None:
        return ""
    location, rotation, scale, center = current_values(material, int(index))
    payload = {
        "bmd_shader": bm.SHADER_CLIP_FORMAT,
        "kind": "matrix",
        "location": [float(location[0]), float(location[1])],
        "rotation": math.degrees(float(rotation)),
        "scale": [float(scale[0]), float(scale[1])],
        "center": [float(value) for value in center],
    }
    return json.dumps(payload, separators=(",", ":"))


def clipboard_values(text):
    """``(location, rotation, scale, center)`` from copied matrix text.

    ``center`` is ``None`` when the source copied only the Mapping values.
    """
    data = bm.matrix_clipboard_data(text)
    if data is None:
        return None
    center = data.get("center")
    center = tuple(center) if center else None
    return (tuple(data["location"]), math.radians(float(data["rotation"])),
            tuple(data["scale"]), center)


def _find_curves(action):
    result = {}
    if action is None:
        return result
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return result
    for curve in fcurves:
        index = _curve_matrix(curve.data_path)
        if index is None:
            continue
        result.setdefault(index, {})[curve.array_index] = curve
    return result


def present_matrices(material):
    result = set()
    for action in _material_actions(material):
        result.update(_find_curves(action))
    return result


def current_values(material, index):
    """Track value: location, rotation, scale, center."""
    values = value_vector(material, index)
    return (tuple(values[0:2]), float(values[2]), tuple(values[3:5]),
            tuple(values[5:8]))


def _set_props(material, index, values):
    location, rotation, scale, center = values
    stored = bc.btk_values(material, index)
    stored[0:2] = [float(value) for value in location]
    stored[2] = float(rotation)
    stored[3:5] = [float(value) for value in scale]
    stored[5:8] = [float(value) for value in center]
    begin_update()
    try:
        bc.set_btk_values(material, index, stored)
    finally:
        end_update()


def _apply(material, index, values):
    bm.apply_btk_values(material, index, values)


def refresh(material, index, values=None):
    if material is None or not bc.material_preview_supported(material):
        return
    material[ACTIVE_PROP] = 1
    if values is None:
        values = current_values(material, index)
    _apply(material, index, values)


def initialize_track(material, index):
    """Start a new BTK track from the material's stored texture matrix."""
    if (material is None or _UNDO_BUSY
            or not bc.material_preview_supported(material)):
        return
    if not has_keys(material, int(index)):
        values = _base_values(material, int(index))
        _set_props(material, int(index), values)
    material[ACTIVE_PROP] = 1
    refresh(material, int(index))


def set_track_value(material, index, values, frame=None):
    if (material is None or _UNDO_BUSY
            or not bc.material_preview_supported(material)):
        return
    index = int(index)
    if frame is None:
        frame = bpy.context.scene.frame_current
    hold_frame(material, frame, index, values)
    _set_props(material, index, values)
    material[ACTIVE_PROP] = 1
    _apply(material, index, values)


def auto_key(material, index, values, context=None, force=False):
    if (material is None or updates_suppressed()
            or not bc.material_preview_supported(material)):
        return
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    frame = int(scene.frame_current)
    index = int(index)
    bc.ensure_material_track(material, "BTK", btk_no=index)
    _set_props(material, index, values)
    path = bc.btk_curve_path(index)
    begin_update()
    try:
        for component in (0, 1, 3, 4, 2):
            material.keyframe_insert(data_path=path, index=component,
                                     frame=frame)
    finally:
        end_update()
    release_hold(material, index)
    material[ACTIVE_PROP] = 1
    action = _action_for(material)
    if action is not None:
        action.use_fake_user = True
        for curve in _find_curves(action).get(int(index), {}).values():
            for point in curve.keyframe_points:
                try:
                    point.interpolation = "BEZIER"
                except Exception:
                    pass
    _apply(material, index, values)
    owner = owner_for_material(material, context)
    if owner is None:
        return
    try:
        from . import anim_registry
        registry = anim_registry.registry_for(owner)
        if registry is None:
            return
        entry = anim_registry._active_entry(registry)
        if entry is None:
            entry = anim_registry.ensure_default_animation(
                context, owner, select=False)
        if entry is not None:
            anim_registry._attach_active_actions(entry, owner, registry)
        anim_registry.sort_animations(registry)
    except Exception:
        pass


def keyed_at(material, index, frame):
    curves = _find_curves(_action_for(material)).get(int(index), {})
    for curve in curves.values():
        try:
            if any(abs(float(point.co[0]) - float(frame)) < 0.5
                   for point in curve.keyframe_points):
                return True
        except (ReferenceError, RuntimeError):
            continue
    return False


def has_keys(material, index):
    return bool(_find_curves(_action_for(material)).get(int(index)))


def hold_frame(material, frame, index=None, values=None):
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        frame = int(frame)
        state = _HOLD.get(pointer)
        if state is None or state[0] != frame:
            state = (frame, {})
            _HOLD[pointer] = state
        if index is not None and values is not None:
            state[1][int(index)] = tuple(values)
    except Exception:
        pass


def held_values(material, index, frame=None):
    if material is None:
        return None
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _HOLD.get(material.as_pointer())
        if state is None or int(state[0]) != int(frame):
            return None
        return state[1].get(int(index))
    except Exception:
        return None


def has_hold(material, frame=None):
    if material is None:
        return False
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _HOLD.get(material.as_pointer())
        return bool(state and int(state[0]) == int(frame) and state[1])
    except Exception:
        return False


def release_hold(material, index):
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        state = _HOLD.get(pointer)
        if state is not None:
            state[1].pop(int(index), None)
            if not state[1]:
                _HOLD.pop(pointer, None)
    except Exception:
        pass


def remove_key_at(material, index, frame):
    action = _action_for(material)
    if action is None:
        return 0
    removed = 0
    for curve in list(action.fcurves):
        if _curve_matrix(curve.data_path) != int(index):
            continue
        for point in reversed(list(curve.keyframe_points)):
            try:
                if abs(float(point.co[0]) - float(frame)) < 0.5:
                    curve.keyframe_points.remove(point)
                    removed += 1
            except (ReferenceError, RuntimeError):
                continue
        curve.update()
        try:
            if not len(curve.keyframe_points):
                action.fcurves.remove(curve)
        except Exception:
            pass
    return removed


def remove_matrix_keys(material, index):
    """Delete every BTK curve for one matrix from all material actions."""
    if material is None:
        return 0
    removed = 0
    for action in _material_actions(material):
        for curve in list(action.fcurves):
            if _curve_matrix(curve.data_path) != int(index):
                continue
            try:
                action.fcurves.remove(curve)
                removed += 1
            except Exception:
                pass
    return removed


def reset_matrix(material, index):
    """Restore one matrix preview from the stored MAT3 data."""
    if material is None:
        return
    values = _base_values(material, int(index))
    _set_props(material, int(index), values)
    _apply(material, int(index), values)


def remove_matrix_values(material, index):
    """Drop the stored vector after its BTK track is removed."""
    bc.clear_btk_values(material, int(index))


def move_matrix(material, old, new):
    """Move one BTK matrix's values and curves to another matrix index."""
    if material is None:
        return False
    old = int(old)
    new = int(new)
    if old == new:
        return True
    if not (0 <= old < bc.BTK_MATRIX_COUNT
            and 0 <= new < bc.BTK_MATRIX_COUNT):
        return False
    values = value_vector(material, old)
    old_path = bc.btk_curve_path(old)
    new_path = bc.btk_curve_path(new)
    moved_actions = []
    for action in _material_actions(material):
        moved = False
        for curve in list(action.fcurves):
            if _curve_matrix(curve.data_path) != old:
                continue
            try:
                curve.data_path = new_path
                curve.update()
                moved = True
            except Exception:
                return False
        if moved:
            moved_actions.append(action)
    animation_data = material.animation_data
    if animation_data is not None:
        for driver in animation_data.drivers:
            if driver.data_path != old_path:
                continue
            try:
                driver.data_path = new_path
            except Exception:
                return False
        action = animation_data.action
        if action in moved_actions:
            # Renaming an F-curve path does not rebuild the animation system's
            # binding to the custom property.  Re-assigning the action makes
            # the evaluated values update on the next frame change.
            animation_data.action = None
            animation_data.action = action
    bc.set_btk_values(material, new, values)
    bc.clear_btk_values(material, old)
    # The track no longer drives the old matrix; restore its preview from the
    # stored MAT3 values instead of leaving the last animated frame behind.
    bm.apply_btk_values(material, old, _base_values(material, old))
    material[ACTIVE_PROP] = 1
    return True


def clear_values(material):
    """Drop every stored BTK matrix vector of *material*."""
    if material is None:
        return
    for key in list(material.keys()):
        suffix = str(key)[len("bmd_btk_"):]
        if str(key).startswith("bmd_btk_") and suffix.isdigit():
            material.pop(key, None)


def _evaluated_values(material, index, frame, curves=None):
    if curves is None:
        curves = _find_curves(_action_for(material)).get(int(index), {})
    values = value_vector(material, index)
    for component, curve in curves.items():
        if 0 <= int(component) < len(values):
            values[int(component)] = float(curve.evaluate(frame))
    return (tuple(values[0:2]), float(values[2]), tuple(values[3:5]),
            tuple(values[5:8]))


def prepare_material(material, keep_holds=False):
    """Enable the BTK preview and show the matrix at the current frame.

    *keep_holds* preserves a manually edited matrix already held on this
    frame; scanning or adding another track must not discard it.
    """
    if (material is None or _UNDO_BUSY
            or not bc.material_preview_supported(material)):
        return
    material[ACTIVE_PROP] = 1
    if not keep_holds:
        try:
            _HOLD.pop(material.as_pointer(), None)
        except Exception:
            pass
    update_material(material, bpy.context.scene.frame_current, full=True)


def update_material(material, frame, full=False):
    global _UPDATING
    if (material is None or _UNDO_BUSY or _UPDATING
            or material.node_tree is None
            or not bc.material_preview_supported(material)):
        return
    if not material.get(ACTIVE_PROP):
        return
    pointer = material.as_pointer()
    state = _HOLD.get(pointer)
    if state is not None:
        if int(state[0]) == int(frame):
            for index, values in state[1].items():
                _set_props(material, index, values)
                _apply(material, index, values)
            return
        _HOLD.pop(pointer, None)
    action = _action_for(material)
    curves = _find_curves(action)
    if full:
        indices = sorted(present_matrices(material)) or list(range(1))
        for track in material.bmd.tracks:
            if track.type == "BTK":
                indices.append(int(track.btk_no))
    else:
        indices = []
        for index, channels in curves.items():
            if any(len(curve.keyframe_points) > 1
                   for curve in channels.values()):
                indices.append(index)
        driver_paths = set()
        animation_data = material.animation_data
        if animation_data is not None:
            try:
                driver_paths = {driver.data_path
                                for driver in animation_data.drivers}
            except Exception:
                driver_paths = set()
        for index in range(bc.BTK_MATRIX_COUNT):
            if bc.btk_curve_path(index) in driver_paths:
                indices.append(index)
    _UPDATING = True
    try:
        for index in sorted(set(int(item) for item in indices)):
            values = _evaluated_values(material, index, frame,
                                       curves.get(index, {}))
            _apply(material, index, values)
    finally:
        _UPDATING = False


def _base_values(material, index):
    """Stored MAT3 matrix as native ``(location, rotation, scale, center)``."""
    value = bm.get_shader_matrix(material, int(index))
    data = bm.material_data(material) or {}
    entry = bm._shader_matrix_entry(data, int(index)) or {}
    center = tuple(float(item) for item in
                   (entry.get("center") or (0.5, 0.5, 0.5)))[:3]
    return ((float(value[0]), float(value[1])), float(value[2]),
            (float(value[3]), float(value[4])), center)


def value_vector(material, index):
    """Full BTK vector, falling back to MAT3 when the track has no property."""
    values = bc.btk_values(material, int(index))
    if material is None or material.get(bc.btk_value_key(index)) is not None:
        return values
    location, rotation, scale, center = _base_values(material, int(index))
    values[0:2] = [float(value) for value in location]
    values[2] = float(rotation)
    values[3:5] = [float(value) for value in scale]
    values[5:8] = [float(value) for value in center]
    return values


def reset_material(material):
    if (material is None or _UNDO_BUSY
            or not bc.material_preview_supported(material)):
        return
    try:
        _HOLD.pop(material.as_pointer(), None)
    except Exception:
        pass
    indices = set(present_matrices(material))
    try:
        indices.update(int(track.btk_no) for track in material.bmd.tracks
                       if track.type == "BTK")
    except Exception:
        pass
    for index in sorted(indices):
        values = _base_values(material, index)
        _set_props(material, index, values)
        _apply(material, index, values)
    try:
        material.pop(ACTIVE_PROP, None)
    except Exception:
        pass


def sync_material_track_fields(material):
    added = []
    for index in sorted(present_matrices(material)):
        if bc.ensure_material_track(material, "BTK", btk_no=index):
            added.append(index)
    return added


def has_animation(material):
    if material is None:
        return False
    try:
        for track in material.bmd.tracks:
            if track.type == "BTK":
                return True
    except Exception:
        pass
    return bool(present_matrices(material))


def strip_animation(material):
    if material is None:
        return False
    had = has_animation(material)
    try:
        tracks = material.bmd.tracks
        for index in reversed(range(len(tracks))):
            if tracks[index].type == "BTK":
                tracks.remove(index)
    except Exception:
        pass
    reset_material(material)
    clear_values(material)
    return had


def _active_materials():
    for material in bpy.data.materials:
        try:
            if (material.get(ACTIVE_PROP)
                    and bc.material_preview_supported(material)):
                yield material
        except Exception:
            continue


@bpy.app.handlers.persistent
def _frame_change(scene, _depsgraph=None):
    if _UNDO_BUSY:
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    for material in _active_materials():
        update_material(material, frame)


@bpy.app.handlers.persistent
def _depsgraph_update(scene, _depsgraph=None):
    if _UNDO_BUSY or updates_suppressed() or bc.animation_playing():
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    for material in _active_materials():
        update_material(material, frame)


def _finish_undo():
    """Resume the preview from a timer after undo/redo finished restoring."""
    global _UNDO_BUSY, _UNDO_TIMER
    _UNDO_TIMER = False
    _UNDO_BUSY = False
    try:
        frame = int(bpy.context.scene.frame_current)
        materials = list(_active_materials())
    except Exception:
        return None
    for material in materials:
        try:
            if has_animation(material):
                prepare_material(material)
                update_material(material, frame, full=True)
            else:
                reset_material(material)
        except Exception:
            pass
    return None


def _cancel_undo_timer():
    global _UNDO_TIMER
    try:
        if bpy.app.timers.is_registered(_finish_undo):
            bpy.app.timers.unregister(_finish_undo)
    except Exception:
        pass
    _UNDO_TIMER = False


@bpy.app.handlers.persistent
def _undo_busy_pre(*_args):
    global _UNDO_BUSY, _UPDATING
    _cancel_undo_timer()
    _UNDO_BUSY = True
    _UPDATING = False
    _HOLD.clear()


@bpy.app.handlers.persistent
def _undo_finished(*_args):
    global _UNDO_TIMER
    if _UNDO_TIMER:
        return
    _UNDO_TIMER = True
    try:
        bpy.app.timers.register(_finish_undo, first_interval=0.3)
    except Exception:
        global _UNDO_BUSY
        _UNDO_BUSY = False
        _UNDO_TIMER = False


def install():
    global _HANDLER, _DEPSGRAPH_HANDLER
    _HOLD.clear()
    if _HANDLER is None:
        _HANDLER = _frame_change
        _DEPSGRAPH_HANDLER = _depsgraph_update
        bpy.app.handlers.frame_change_post.append(_HANDLER)
        bpy.app.handlers.depsgraph_update_post.append(_DEPSGRAPH_HANDLER)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre not in handlers:
            handlers.append(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_finished not in handlers:
            handlers.append(_undo_finished)


def uninstall():
    global _HANDLER, _DEPSGRAPH_HANDLER, _UNDO_BUSY, _UNDO_TIMER
    _HOLD.clear()
    _UNDO_BUSY = False
    _UNDO_TIMER = False
    _cancel_undo_timer()
    for handler, owner in ((_HANDLER, bpy.app.handlers.frame_change_post),
                           (_DEPSGRAPH_HANDLER,
                            bpy.app.handlers.depsgraph_update_post),
                           (_undo_busy_pre, bpy.app.handlers.undo_pre),
                           (_undo_busy_pre, bpy.app.handlers.redo_pre),
                           (_undo_finished, bpy.app.handlers.undo_post),
                           (_undo_finished, bpy.app.handlers.redo_post)):
        if handler is not None:
            try:
                owner.remove(handler)
            except Exception:
                pass
    _HANDLER = None
    _DEPSGRAPH_HANDLER = None
