"""BPK preview: animate the material colour inside the shader preview.

The BPK keys live on the material action as ``bmd_bpk_color`` keyframes.  The
MAT3 data keeps the base colour (the game gets the animation from the BPK file),
while this handler mirrors the evaluated colour to the generated
``bmd_bpk_mat*`` preview nodes.  Nothing is written to the material JSON.
"""

from __future__ import annotations

import json

import bpy

from . import blender_common as bc

ACTIVE_PROP = "bmd_bpk_active"
HOLD_PROP = "bmd_bpk_hold"
COLOR_PATH = bc.BPK_COLOR_PATH
CHANNELS = ("R", "G", "B", "A")
_HANDLER = None
_DEPSGRAPH_HANDLER = None
_SUPPRESS = 0
_UPDATING = False
# Materials with an active BPK preview: pointer -> name.
_ACTIVE_INDEX = {}
_INDEX_READY = False
# Manually edited BPK values stay visible until the frame/clip changes.
_HOLD = {}


def _index_material(material):
    try:
        _ACTIVE_INDEX[material.as_pointer()] = material.name
    except Exception:
        pass


def _unindex_material(material):
    try:
        _ACTIVE_INDEX.pop(material.as_pointer(), None)
    except Exception:
        pass


def _active_materials():
    """Previewed BPK materials without scanning the whole file every frame."""
    global _INDEX_READY
    if not _INDEX_READY:
        _ACTIVE_INDEX.clear()
        for material in bpy.data.materials:
            if (material.get(ACTIVE_PROP)
                    and bc.material_preview_supported(material)):
                _index_material(material)
        _INDEX_READY = True
    result = []
    stale = False
    for pointer, name in tuple(_ACTIVE_INDEX.items()):
        material = bpy.data.materials.get(name)
        if material is None or material.as_pointer() != pointer:
            _ACTIVE_INDEX.pop(pointer, None)
            stale = True
            continue
        if (not material.get(ACTIVE_PROP)
                or not bc.material_preview_supported(material)):
            _ACTIVE_INDEX.pop(pointer, None)
            continue
        result.append(material)
    if stale:
        _INDEX_READY = False
    return result


@bpy.app.handlers.persistent
def _reset_index(*_args):
    global _INDEX_READY
    _INDEX_READY = False


def begin_update():
    global _SUPPRESS
    _SUPPRESS += 1


def end_update():
    global _SUPPRESS
    if _SUPPRESS:
        _SUPPRESS -= 1


def updates_suppressed():
    return _SUPPRESS > 0


def _clamp(value):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def base_color(material):
    """The material's stored MAT3 material colour (0..1 RGBA)."""
    try:
        from . import blender_mat as bm
        data = bm.material_data(material)
        if data is not None:
            raw = bm._shader_color_values(data, "matColor", 0)
            return bm._bmd_rgba(raw)
    except Exception:
        pass
    return (1.0, 1.0, 1.0, 1.0)


def set_field(material, rgba):
    """Set ``bmd_bpk_color`` without inserting keys or recursing."""
    if material is None:
        return
    values = tuple(_clamp(value) for value in rgba)
    try:
        if tuple(float(value) for value in material.bmd_bpk_color) == values:
            return
    except Exception:
        pass
    begin_update()
    try:
        material.bmd_bpk_color = values
    except Exception:
        pass
    finally:
        end_update()


def show_color(material, rgba):
    """Mirror an RGBA colour to the generated BPK preview nodes."""
    if (material is None or material.node_tree is None
            or not bc.material_preview_supported(material)):
        return
    color = tuple(_clamp(value) for value in rgba)
    for node in material.node_tree.nodes:
        if node.get("bmd_anim_role") != "bpk":
            continue
        if node.get("bmd_anim_table") != "mat":
            continue
        component = node.get("bmd_anim_component")
        try:
            if component == "rgb":
                current = tuple(float(value)
                                for value in node.outputs[0].default_value)
                if current != color:
                    node.outputs[0].default_value = color
            elif component == "alpha":
                if float(node.outputs[0].default_value) != color[3]:
                    node.outputs[0].default_value = color[3]
        except Exception:
            pass


def _find_curves(action):
    curves = {}
    if action is None:
        return curves
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return curves
    for fcurve in fcurves:
        if fcurve.data_path == COLOR_PATH and 0 <= fcurve.array_index < 4:
            curves[fcurve.array_index] = fcurve
    return curves


def _action_for(material):
    animation_data = material.animation_data
    return animation_data.action if animation_data is not None else None


def _evaluated_color(material, frame):
    curves = _find_curves(_action_for(material))
    if not curves:
        return tuple(material.bmd_bpk_color)
    base = None
    values = []
    for index in range(4):
        curve = curves.get(index)
        if curve is not None:
            values.append(_clamp(curve.evaluate(frame)))
        else:
            if base is None:
                base = base_color(material)
            values.append(base[index])
    return tuple(values)


def prepare_material(material, keep_holds=False):
    """Enable the BPK preview and show the colour at the current frame.

    *keep_holds* preserves a manually edited colour already held on this
    frame; adding another track must not discard it.
    """
    if material is None or not bc.material_preview_supported(material):
        return
    material[ACTIVE_PROP] = 1
    _index_material(material)
    if not keep_holds:
        _clear_hold(material)
    if not _find_curves(_action_for(material)):
        # No keys yet: start from the material's stored colour.
        set_field(material, base_color(material))
    update_material(material, bpy.context.scene.frame_current)


def refresh_material(material):
    """Reapply the BPK preview after the material graph was rebuilt."""
    if material is None or not bc.material_preview_supported(material):
        return
    frame = int(bpy.context.scene.frame_current)
    held = _hold_state(material)
    if held is not None and int(held[0]) == frame:
        set_field(material, held[1])
        show_color(material, held[1])
        return
    if held is not None:
        _clear_hold(material)
    if material.get(ACTIVE_PROP):
        update_material(material, frame)


def _restore_held_color(material, values):
    """Write a held colour back to both the field and preview nodes."""
    try:
        current = tuple(float(value) for value in material.bmd_bpk_color)
    except Exception:
        current = None
    if current != tuple(values):
        set_field(material, values)
    # The field may already match while the node output still shows the
    # evaluated action colour after undo/redo.
    show_color(material, values)


def update_material(material, frame):
    global _UPDATING
    if (material is None or _UPDATING or material.node_tree is None
            or not bc.material_preview_supported(material)):
        return
    if not material.get(ACTIVE_PROP):
        return
    held = _hold_state(material)
    if held is not None:
        if int(held[0]) == int(frame):
            # Blender's animation evaluation overwrote the animated property;
            # put the edited colour back until the frame or clip changes.
            _restore_held_color(material, held[1])
            return
        _clear_hold(material)
    _UPDATING = True
    try:
        color = _evaluated_color(material, frame)
        set_field(material, color)
        show_color(material, color)
    finally:
        _UPDATING = False


def set_track_value(material, rgba):
    """Apply a Material Color edit without inserting keys (Auto Keying off)."""
    if material is None or not bc.material_preview_supported(material):
        return
    values = tuple(_clamp(value) for value in rgba)
    # Keep the edited value until the frame or the clip changes.
    hold_frame(material, bpy.context.scene.frame_current, values)
    material[ACTIVE_PROP] = 1
    _index_material(material)
    set_field(material, values)
    show_color(material, values)


def keyed_at(material, frame):
    """True when the material colour has a key on *frame*."""
    if material is None:
        return False
    for curve in _find_curves(_action_for(material)).values():
        try:
            if any(abs(float(point.co[0]) - float(frame)) < 0.5
                   for point in curve.keyframe_points):
                return True
        except (ReferenceError, RuntimeError):
            continue
    return False


def has_keys(material):
    """True when the material colour is animated in the current action."""
    if material is None:
        return False
    return any(len(curve.keyframe_points)
               for curve in _find_curves(_action_for(material)).values())


def _read_hold(material):
    """Persistent hold state restored from the material's undo data."""
    try:
        raw = material.get(HOLD_PROP)
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(str(raw))
        color = data.get("color")
        if not isinstance(color, list):
            return None
        return (int(data.get("frame", 0)),
                tuple(float(value) for value in color[:4]))
    except (TypeError, ValueError):
        return None


def _write_hold(material, state):
    if material is None:
        return
    try:
        if not state or not state[1]:
            material.pop(HOLD_PROP, None)
            return
        material[HOLD_PROP] = json.dumps(
            {"frame": int(state[0]), "color": list(state[1])},
            separators=(",", ":"))
    except Exception:
        pass


def _clear_hold(material):
    if material is None:
        return
    try:
        _HOLD.pop(material.as_pointer(), None)
    except Exception:
        pass
    try:
        material.pop(HOLD_PROP, None)
    except Exception:
        pass


def _hold_state(material):
    if material is None:
        return None
    pointer = material.as_pointer()
    state = _HOLD.get(pointer)
    if state is None:
        state = _read_hold(material)
        if state is not None:
            _HOLD[pointer] = state
    return state


def hold_frame(material, frame, rgba=None):
    """Keep a manually edited colour until the frame or clip changes."""
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        frame = int(frame)
        state = _hold_state(material)
        if state is None or state[0] != frame:
            state = (frame, ())
            _HOLD[pointer] = state
        if rgba is not None:
            state = (frame, tuple(float(value) for value in rgba))
            _HOLD[pointer] = state
        _write_hold(material, state)
    except Exception:
        pass


def held_color(material, frame=None):
    """The manually edited colour held on *frame*, or ``None``."""
    if material is None:
        return None
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _hold_state(material)
        if state is None or int(state[0]) != int(frame) or not state[1]:
            return None
        return state[1]
    except Exception:
        return None


def release_held_color(material):
    """Forget a held colour once a real key takes over."""
    if material is None:
        return
    try:
        _HOLD.pop(material.as_pointer(), None)
    except Exception:
        pass
    try:
        material.pop(HOLD_PROP, None)
    except Exception:
        pass


def has_hold(material, frame=None):
    """True when an edited colour is being kept on *frame*."""
    if material is None:
        return False
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _hold_state(material)
        return bool(state and int(state[0]) == int(frame) and state[1])
    except Exception:
        return False


def remove_key_at(material, frame):
    """Delete the Material Color key on *frame*; return the removed count."""
    if material is None:
        return 0
    action = _action_for(material)
    if action is None:
        return 0
    removed = 0
    for curve in list(action.fcurves):
        if curve.data_path != COLOR_PATH:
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


def auto_key(material, rgba, context=None):
    """Store the edited colour as a BPK key at the current frame."""
    if (material is None or updates_suppressed()
            or not bc.material_preview_supported(material)):
        return
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    frame = int(scene.frame_current)
    bc.ensure_material_track(material, "BPK")
    material[ACTIVE_PROP] = 1
    _index_material(material)
    try:
        for index in range(4):
            material.keyframe_insert(data_path=COLOR_PATH, index=index,
                                     frame=frame)
    except Exception:
        return
    release_held_color(material)
    action = _action_for(material)
    if action is not None:
        action.use_fake_user = True
        for fcurve in _find_curves(action).values():
            for point in fcurve.keyframe_points:
                try:
                    point.interpolation = "BEZIER"
                except Exception:
                    pass
    show_color(material, rgba)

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
    for action in bpy.data.actions:
        try:
            if action.get("j3d_material") == material.name:
                add(action)
        except Exception:
            pass
    return actions


def remove_keys(material):
    """Delete the BPK curves from every animation of *material*."""
    if material is None:
        return 0
    removed = 0
    for action in _material_actions(material):
        try:
            fcurves = list(action.fcurves)
        except Exception:
            continue
        for fcurve in fcurves:
            if fcurve.data_path == COLOR_PATH:
                action.fcurves.remove(fcurve)
                removed += 1
    reset_material(material)
    return removed


def reset_material(material):
    """Stop the BPK preview and restore the stored material colour."""
    if material is None or not bc.material_preview_supported(material):
        return
    _clear_hold(material)
    show_color(material, base_color(material))
    set_field(material, base_color(material))
    try:
        material.pop(ACTIVE_PROP, None)
    except Exception:
        pass
    _unindex_material(material)


def has_animation(material):
    if material is None:
        return False
    try:
        for track in material.bmd.tracks:
            if track.type == "BPK":
                return True
    except Exception:
        pass
    for action in _material_actions(material):
        if _find_curves(action):
            return True
    return False


def strip_animation(material):
    """Remove BPK fields from a copied material without touching its source."""
    if material is None:
        return False
    had = has_animation(material)
    try:
        tracks = material.bmd.tracks
        for index in reversed(range(len(tracks))):
            if tracks[index].type == "BPK":
                tracks.remove(index)
    except Exception:
        pass
    reset_material(material)
    return had


def sync_material_track_fields(material):
    """Add a Material Color field when an action animates this material."""
    if material is None:
        return []
    if not any(_find_curves(action) for action in _material_actions(material)):
        return []
    if bc.ensure_material_track(material, "BPK"):
        prepare_material(material)
        return ["BPK"]
    prepare_material(material)
    return []


_UNDO_BUSY = False
_UNDO_TIMER = False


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
            update_material(material, frame)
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
    """Stop writing material-colour fields/nodes during undo/redo."""
    global _UNDO_BUSY, _INDEX_READY
    _cancel_undo_timer()
    _UNDO_BUSY = True
    _HOLD.clear()
    _ACTIVE_INDEX.clear()
    _INDEX_READY = False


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
    if _UNDO_BUSY or updates_suppressed():
        return
    if bc.animation_playing():
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    for material in _active_materials():
        held = _hold_state(material)
        if held is None:
            continue
        if int(held[0]) == frame:
            _restore_held_color(material, held[1])
        else:
            _clear_hold(material)


def install():
    global _HANDLER, _DEPSGRAPH_HANDLER, _INDEX_READY
    global _UNDO_BUSY, _UNDO_TIMER
    _UNDO_BUSY = False
    _UNDO_TIMER = False
    _ACTIVE_INDEX.clear()
    _HOLD.clear()
    _INDEX_READY = False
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
    if _reset_index not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_reset_index)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre not in handlers:
            handlers.append(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_finished not in handlers:
            handlers.append(_undo_finished)


def uninstall():
    global _INDEX_READY, _UNDO_BUSY, _UNDO_TIMER
    _UNDO_BUSY = False
    _UNDO_TIMER = False
    _cancel_undo_timer()
    _ACTIVE_INDEX.clear()
    _HOLD.clear()
    _INDEX_READY = False
    if _reset_index in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reset_index)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre in handlers:
            handlers.remove(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_finished in handlers:
            handlers.remove(_undo_finished)
    handlers = bpy.app.handlers.frame_change_post
    if _HANDLER in handlers:
        handlers.remove(_HANDLER)
    depsgraph_handlers = bpy.app.handlers.depsgraph_update_post
    if _DEPSGRAPH_HANDLER in depsgraph_handlers:
        depsgraph_handlers.remove(_DEPSGRAPH_HANDLER)
