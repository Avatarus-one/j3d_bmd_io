"""BRK preview: TEV register and konst color animation.

The keys live on the material as ``bmd_brk_c<N>`` / ``bmd_brk_k<N>`` raw s16
color properties.  The MAT3 data keeps the base colors (the game gets the
animation from the BRK file), while this handler mirrors the evaluated values
to the generated TEV color nodes (``bmd_brk_*``) and to the material
properties shown by the panel.
"""

from __future__ import annotations

import json

import bpy

from . import blender_common as bc

ACTIVE_PROP = "bmd_brk_active"
HOLD_PROP = "bmd_brk_hold"
COLOR_ITEMS = tuple((table, index)
                    for table in ("c", "k") for index in range(4))
COLOR_SET = frozenset(COLOR_ITEMS)
_HANDLER = None
_DEPSGRAPH_HANDLER = None
_SUPPRESS = 0
_UPDATING = False
# Cached node lookup per material so the frame handler never rescans the node
# tree.  Key: material pointer, value: (node tree pointer, targets).
_TARGET_CACHE = {}
# Materials with an active BRK preview.  Key: material pointer, value: name.
_ACTIVE_INDEX = {}
_INDEX_READY = False
# Visible materials (pointer sets) rebuilt when the depsgraph changes.
_VISIBLE = set()
_VISIBLE_USED = set()
_VISIBLE_READY = False
# Parsed BRK fcurves per action: pointer -> (fcurve count, {(table, index): curves}).
_CURVE_CACHE = {}
# Last mirrored color per material/color so unchanged frames skip node writes.
_LAST_COLOR = {}
# Materials whose preview was manually edited on a frame: keep the displayed
# value until the frame changes or another clip is activated.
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
    """Materials whose BRK preview is active, without scanning the whole file.

    New/loaded files and renamed materials are picked up with a single full
    scan, then the frame handler only touches the indexed materials.
    """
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
        # A rename (or a replaced datablock) invalidated a name; rescan next
        # time instead of silently dropping the preview.
        _INDEX_READY = False
    return result


@bpy.app.handlers.persistent
def _reset_index(*_args):
    global _INDEX_READY, _VISIBLE_READY
    _INDEX_READY = False
    _VISIBLE_READY = False
    _CURVE_CACHE.clear()
    _LAST_COLOR.clear()


def _refresh_visible():
    """Rebuild the visible/used material sets of the current view layer."""
    global _VISIBLE_READY
    _VISIBLE.clear()
    _VISIBLE_USED.clear()
    view_layer = getattr(bpy.context, "view_layer", None)
    visible_objects = None
    if view_layer is not None:
        try:
            visible_objects = {obj.as_pointer()
                               for obj in view_layer.objects}
        except Exception:
            visible_objects = None
    try:
        objects = list(bpy.data.objects)
    except Exception:
        objects = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        try:
            pointer = obj.as_pointer()
        except Exception:
            continue
        visible = True
        if visible_objects is not None:
            visible = pointer in visible_objects
        if visible:
            try:
                visible = bool(obj.visible_get())
            except Exception:
                visible = True
        for slot in obj.material_slots:
            material = slot.material
            if material is None:
                continue
            try:
                material_pointer = material.as_pointer()
            except Exception:
                continue
            _VISIBLE_USED.add(material_pointer)
            if visible:
                _VISIBLE.add(material_pointer)
    _VISIBLE_READY = True


def _material_visible(material):
    """True when the material is on a visible mesh (or not used by meshes)."""
    try:
        pointer = material.as_pointer()
    except Exception:
        return True
    if not _VISIBLE_READY:
        _refresh_visible()
    return pointer in _VISIBLE or pointer not in _VISIBLE_USED


def _material_view_visible():
    """True when some 3D viewport displays materials or rendered shading."""
    if getattr(bpy.app, "background", False):
        # Headless: keep updating for scripts, tests and renders.
        return True
    try:
        windows = list(bpy.context.window_manager.windows)
    except Exception:
        return True
    if not windows:
        return True
    for window in windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            shading = getattr(space, "shading", None)
            if (shading is not None
                    and shading.type in {"MATERIAL", "RENDERED"}):
                return True
    return False


def invalidate_curves(material=None):
    """Forget cached BRK fcurves after keys/curves were added or removed."""
    if material is None:
        _CURVE_CACHE.clear()
        return
    for action in _material_actions(material):
        try:
            _CURVE_CACHE.pop(action.as_pointer(), None)
        except Exception:
            pass


def _clamp_raw(value):
    try:
        return max(-32768.0, min(32767.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _c_band(value):
    """Signed 256-wide byte band of one raw C component.

    ``-256..-1`` is band -1, ``0..255`` is band 0, ``256..511`` is band 1.
    """
    return int(round(_clamp_raw(value))) // 256


def _clamp_register(value, table):
    """Clamp one animated TEV component like the game.

    C registers keep their signed range; the TEV input conversion wraps them
    when they feed an A/B/C operand.  K registers go through ``GXColor``, so
    the engine clamps the interpolated value to 0..255 instead of wrapping it.
    A negative K tangent (common in fast fades) must therefore preview as
    black, not as a near-white wrapped byte.
    """
    value = _clamp_raw(value)
    if table == "k":
        value = max(0.0, min(255.0, value))
    return value


def base_colors(material):
    """Raw MAT3 colors for every register and konst entry."""
    defaults = {("c", index): (0.0, 0.0, 0.0, 255.0) for index in range(4)}
    defaults.update({("k", index): (255.0, 255.0, 255.0, 255.0)
                     for index in range(4)})
    try:
        from . import blender_mat as bm
        data = bm.material_data(material)
        if data is not None:
            for table, kind in (("c", "tevColor"), ("k", "kColor")):
                for index in range(4):
                    defaults[(table, index)] = tuple(
                        bm._shader_color_values(data, kind, index))
    except Exception:
        pass
    return defaults


def _field(material, table, index):
    if material is None:
        return (0.0, 0.0, 0.0, 1.0) if table == "c" else (1.0, 1.0, 1.0, 1.0)
    if material.get(bc.brk_color_path(table, index)) is None:
        # No BRK track owns this color.  The preview still has to start from
        # the material's MAT3 color, not from the generic register defaults.
        raw = base_colors(material).get(
            (table, index),
            (0.0, 0.0, 0.0, 255.0) if table == "c"
            else (255.0, 255.0, 255.0, 255.0))
        return _prop_color(raw, table)
    return bc.brk_values(material, table, index)


def _prop_color(raw, table=None):
    """Raw s16 TEV color -> native 0..1 material color."""
    return tuple(_clamp_register(value, table) / 255.0 for value in raw)


def _raw_color(values):
    """Native 0..1 material color -> raw s16 TEV color."""
    return tuple(_clamp_raw(float(value) * 255.0) for value in values)


def set_field(material, table, index, raw):
    """Set one raw color property without inserting keys."""
    if material is None:
        return
    values = _prop_color(raw, table)
    try:
        if tuple(float(value) for value in _field(material, table, index)) == values:
            return
    except Exception:
        pass
    begin_update()
    try:
        bc.set_brk_values(material, table, index, values)
    except Exception:
        pass
    finally:
        end_update()


def _clear_last_colors(cache_key):
    for key in [item for item in _LAST_COLOR if item[0] == cache_key]:
        _LAST_COLOR.pop(key, None)


def _node_targets(material):
    """Cached ``(table, index, component) -> [(node name, wrap)]`` lookup."""
    tree = material.node_tree
    if tree is None:
        return {}
    cache_key = material.as_pointer()
    tree_pointer = tree.as_pointer()
    cached = _TARGET_CACHE.get(cache_key)
    if cached is not None and cached[0] == tree_pointer:
        return cached[1]
    targets = {}
    for node in tree.nodes:
        if node.get("bmd_anim_role") != "brk":
            continue
        table = node.get("bmd_anim_table")
        component = node.get("bmd_anim_component")
        try:
            index = int(node.get("bmd_anim_index", -1))
        except (TypeError, ValueError):
            continue
        if (table not in {"c", "k"} or index < 0 or index > 3
                or component not in {"rgb", "alpha"}):
            continue
        targets.setdefault((table, index, component), []).append(
            (node.name, not str(node.name).endswith("_d")))
    _TARGET_CACHE[cache_key] = (tree_pointer, targets)
    _clear_last_colors(cache_key)
    return targets


def _raw_component(value, wrap):
    """One raw BRK color component in 0..1, matching ``blender_mat``."""
    from . import blender_mat as bm

    return bm._bmd_component(value, wrap)


def _apply_color(material, targets, table, index, raw,
                 components=("rgb", "alpha")):
    """Write one raw color to its cached node outputs.

    *components* limits the writes to the TEV sockets whose channel actually
    animates.  Returns ``False`` when a cached node no longer exists, so the
    caller can rebuild the lookup after a material rebuild.
    """
    tree = material.node_tree
    if tree is None:
        return True
    if table == "k":
        # getTevKonstReg() clamps the interpolated value to GXColor 0..255.
        raw = tuple(_clamp_register(value, table) for value in raw)
    valid = True
    for component in components:
        for name, wrap in targets.get((table, index, component), ()):
            node = tree.nodes.get(name)
            if node is None:
                valid = False
                continue
            try:
                if component == "rgb":
                    if node.bl_idname == "ShaderNodeCombineXYZ":
                        for channel, socket_name in enumerate(("X", "Y", "Z")):
                            node.inputs[socket_name].default_value = (
                                _raw_component(raw[channel], wrap))
                    elif node.bl_idname == "ShaderNodeCombineColor":
                        for channel, socket_name in enumerate(
                                ("Red", "Green", "Blue")):
                            node.inputs[socket_name].default_value = (
                                _raw_component(raw[channel], wrap))
                    else:
                        node.outputs[0].default_value = tuple(
                            _raw_component(raw[channel], wrap)
                            for channel in range(4))
                else:
                    node.outputs[0].default_value = _raw_component(raw[3], wrap)
            except Exception:
                valid = False
    return valid


def show_color(material, table, index, raw):
    """Mirror one raw color to the generated TEV color nodes."""
    if (material is None or material.node_tree is None
            or not bc.material_preview_supported(material)):
        return
    targets = _node_targets(material)
    if _apply_color(material, targets, table, index, raw):
        return
    # The node tree was rebuilt with different names; refresh the cache once.
    _TARGET_CACHE.pop(material.as_pointer(), None)
    _apply_color(material, _node_targets(material), table, index, raw)


def _build_curves(action):
    curves = {}
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return curves
    for fcurve in fcurves:
        item = bc.brk_curve_item(fcurve.data_path)
        if item is not None and 0 <= fcurve.array_index < 4:
            curves.setdefault(item, {})[fcurve.array_index] = fcurve
    return curves


def _find_curves(action):
    """BRK fcurves of *action*, cached until curves are added or removed."""
    if action is None:
        return {}
    try:
        count = len(action.fcurves)
        key = action.as_pointer()
    except Exception:
        return {}
    cached = _CURVE_CACHE.get(key)
    if cached is not None and cached[0] == count:
        return cached[1]
    curves = _build_curves(action)
    _CURVE_CACHE[key] = (count, curves)
    return curves


def present_colours(material):
    """Every TEV color with BRK curves in any action of *material*.

    Constants count: a color present in the imported BRK keeps its UI track
    even when it only has a single key.
    """
    result = set()
    for action in _material_actions(material):
        try:
            result.update(_find_curves(action))
        except (ReferenceError, RuntimeError):
            invalidate_curves(material)
    return result


def _track_for_colour(material, number):
    try:
        for track in material.bmd.tracks:
            if track.type == "BRK" and int(track.brk_no) == int(number):
                return track
    except Exception:
        pass
    return None


def _action_for(material):
    animation_data = material.animation_data
    return animation_data.action if animation_data is not None else None


def _evaluated_color(material, table, index, frame, base=None, curves=None):
    if curves is None:
        curves = _find_curves(_action_for(material)).get((table, index), {})
    if base is None:
        base = base_colors(material)
    fallback = base.get((table, index), (0.0, 0.0, 0.0, 255.0))
    values = []
    for channel in range(4):
        curve = curves.get(channel)
        values.append(_clamp_register(curve.evaluate(frame) * 255.0, table)
                      if curve is not None else float(fallback[channel]))
    return tuple(values)


def current_color(material, table, index, frame=None):
    """Exact raw color shown by a BRK track at *frame*.

    Held edits win, then the animated curve, then the static MAT3 value.  This
    keeps signed C values (and K bytes) visible even though the color swatch
    can only show a wrapped 0..1 preview.
    """
    if material is None:
        return (0.0, 0.0, 0.0, 255.0)
    table = "k" if str(table).lower().startswith("k") else "c"
    index = max(0, min(3, int(index)))
    if frame is None:
        frame = bpy.context.scene.frame_current
    held = held_color(material, table, index, frame)
    if held is not None:
        return tuple(float(value) for value in held)
    curves = _find_curves(_action_for(material)).get((table, index), {})
    if curves:
        return _evaluated_color(material, table, index, frame, curves=curves)
    try:
        return _raw_color(_field(material, table, index))
    except Exception:
        return base_colors(material).get(
            (table, index),
            (0.0, 0.0, 0.0, 255.0) if table == "c"
            else (255.0, 255.0, 255.0, 255.0))


def prepare_material(material, keep_holds=False):
    """Enable the BRK preview and show the colors at the current frame.

    *keep_holds* preserves manually edited colors already held on this frame;
    adding another track must not discard edits of the existing colors.
    """
    if material is None or not bc.material_preview_supported(material):
        return
    material[ACTIVE_PROP] = 1
    _index_material(material)
    if not keep_holds:
        _clear_hold(material)
    update_material(material, bpy.context.scene.frame_current, full=True)


def _restore_held_colors(material, colors):
    """Write held colors back to both fields and preview nodes."""
    for (table, index), raw in colors.items():
        current = _field(material, table, index)
        target = _prop_color(raw, table)
        if tuple(float(value) for value in current) != target:
            begin_update()
            try:
                bc.set_brk_values(material, table, index, target)
            except Exception:
                pass
            finally:
                end_update()
        # The field can already hold the restored value while the node output
        # still shows the evaluated action color.
        show_color(material, table, index, raw)
        try:
            # Keep the redundant-write cache in sync with what is displayed;
            # otherwise the next frame would skip re-applying the evaluated
            # color and leave the held color on the nodes.
            _LAST_COLOR[(material.as_pointer(), table, index)] = (
                tuple(int(round(float(value))) for value in raw),
                ("rgb", "alpha"))
        except Exception:
            pass


def update_material(material, frame, full=False):
    """Mirror the evaluated BRK colors to the material's TEV nodes.

    Playback only refreshes the colors the action actually animates.  A
    ``full`` refresh (import, clip activation, reset) also writes the base
    colors and stores them in the raw material properties.
    """
    global _UPDATING
    if (material is None or _UPDATING or material.node_tree is None
            or not bc.material_preview_supported(material)):
        return
    if not material.get(ACTIVE_PROP):
        return
    held = _hold_state(material)
    if held is not None:
        if int(held[0]) != int(frame):
            _clear_hold(material)
            held = None
        elif not full:
            # Blender's animation evaluation overwrote the animated properties
            # at this frame; put the edited values back so the fields and the
            # preview stay unchanged until the frame moves.
            _restore_held_colors(material, held[1])
            return
        # A full refresh (including undo/redo) restores the held color after
        # the regular per-color update below.
    if not full and not _material_visible(material):
        # Hidden meshes do not need node updates; the next visible frame
        # refreshes them.
        return
    action = _action_for(material)
    curves = _find_curves(action)
    if full:
        items = COLOR_ITEMS
        stored_items = set(curves)
        try:
            stored_items.update(
                bc.brk_track_item(int(track.brk_no))
                for track in material.bmd.tracks if track.type == "BRK")
        except Exception:
            pass
    else:
        # Per-frame path: refresh every keyed color, including single-key
        # constants.  A constant still has to be applied after a clip switch,
        # node rebuild or material reset; _LAST_COLOR suppresses redundant
        # writes.
        items = []
        for item in curves:
            if item not in COLOR_SET:
                continue
            try:
                if any(len(curve.keyframe_points) > 0
                       for curve in curves[item].values()):
                    items.append(item)
            except (ReferenceError, RuntimeError):
                invalidate_curves(material)
                return
        # A native color property may be driven instead of keyed.
        driver_paths = set()
        animation_data = material.animation_data
        if animation_data is not None:
            try:
                driver_paths = {driver.data_path
                                for driver in animation_data.drivers}
            except Exception:
                driver_paths = set()
        for item in COLOR_ITEMS:
            path = bc.brk_curve_path(*item)
            if path in driver_paths and item not in items:
                items.append(item)
        if not items:
            return
    targets = _node_targets(material)
    _UPDATING = True
    try:
        for table, index in items:
            channel_curves = curves.get((table, index), {})
            try:
                fallback = _raw_color(_field(material, table, index))
            except Exception:
                fallback = base_colors(material).get(
                    (table, index), (0.0, 0.0, 0.0, 255.0))
            values = []
            try:
                for channel in range(4):
                    curve = channel_curves.get(channel)
                    if curve is not None:
                        values.append(_clamp_register(
                            curve.evaluate(frame) * 255.0, table))
                    else:
                        values.append(float(fallback[channel]))
            except (ReferenceError, RuntimeError):
                # A curve was replaced without changing the fcurve count;
                # rebuild the cache and let the next update retry.
                invalidate_curves(material)
                return
            color = tuple(values)
            constant = not any(
                len(curve.keyframe_points) > 1
                for curve in channel_curves.values())
            components = ("rgb", "alpha")
            if not full:
                animated = set()
                for channel in (0, 1, 2):
                    curve = channel_curves.get(channel)
                    if curve is not None and len(curve.keyframe_points) > 0:
                        animated.add("rgb")
                        break
                curve = channel_curves.get(3)
                if curve is not None and len(curve.keyframe_points) > 0:
                    animated.add("alpha")
                if not animated:
                    continue
                components = tuple(name for name in ("rgb", "alpha")
                                   if name in animated)
            cache_key = (material.as_pointer(), table, index)
            quantized = tuple(int(round(value)) for value in color)
            if (not full and not constant
                    and _LAST_COLOR.get(cache_key) == (quantized, components)):
                # The displayed color did not change between these frames.
                continue
            if full and (table, index) in stored_items:
                set_field(material, table, index, color)
            if not _apply_color(material, targets, table, index, color,
                                components):
                # The node tree was rebuilt with different names; refresh the
                # cache once and retry the write.
                _TARGET_CACHE.pop(material.as_pointer(), None)
                targets = _node_targets(material)
                _apply_color(material, targets, table, index, color,
                             components)
            _LAST_COLOR[cache_key] = (quantized, components)
    finally:
        _UPDATING = False
    if full and held is not None:
        _restore_held_colors(material, held[1])


def set_track_value(material, table, index, raw):
    """Apply a TEV color edit without inserting keys (Auto Keying off)."""
    if material is None or not bc.material_preview_supported(material):
        return
    # The edited value stays visible until the frame or the clip changes,
    # even though the color is animated at this frame.
    values = tuple(_clamp_register(value, table) for value in raw)
    hold_frame(material, bpy.context.scene.frame_current, table, index, values)
    begin_update()
    try:
        bc.set_brk_values(material, table, index, _prop_color(values, table))
    except Exception:
        return
    finally:
        end_update()
    show_color(material, table, index, values)
    material[ACTIVE_PROP] = 1
    _index_material(material)
    try:
        _LAST_COLOR[(material.as_pointer(), table, index)] = (
            tuple(int(round(value)) for value in values), ("rgb", "alpha"))
    except Exception:
        pass


def keyed_at(material, table, index, frame):
    """True when this TEV color has a key on *frame*."""
    if material is None:
        return False
    curves = _find_curves(_action_for(material)).get((table, index), {})
    for curve in curves.values():
        try:
            if any(abs(float(point.co[0]) - float(frame)) < 0.5
                   for point in curve.keyframe_points):
                return True
        except (ReferenceError, RuntimeError):
            continue
    return False


def has_keys(material, table, index):
    """True when this TEV color is animated in the current action."""
    if material is None:
        return False
    curves = _find_curves(_action_for(material)).get((table, index), {})
    return any(len(curve.keyframe_points) for curve in curves.values())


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
        frame = int(data.get("frame", 0))
        colors = {}
        for key, value in (data.get("colors") or {}).items():
            item = _internal_key_parts(key)
            if item is None or not isinstance(value, list):
                continue
            colors[item] = tuple(float(component)
                                 for component in list(value)[:4])
        return (frame, colors) if colors else None
    except (TypeError, ValueError):
        return None


def _write_hold(material, state):
    if material is None:
        return
    try:
        if not state or not state[1]:
            material.pop(HOLD_PROP, None)
            return
        colors = {f"{table}{index}": list(values)
                  for (table, index), values in state[1].items()}
        material[HOLD_PROP] = json.dumps(
            {"frame": int(state[0]), "colors": colors},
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


def hold_frame(material, frame, table=None, index=None, raw=None):
    """Keep manually edited colors until the frame or clip changes."""
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        frame = int(frame)
        state = _hold_state(material)
        if state is None or state[0] != frame:
            state = (frame, {})
            _HOLD[pointer] = state
        if table is not None and raw is not None:
            state[1][(table, int(index))] = tuple(float(value)
                                                   for value in raw)
        _write_hold(material, state)
    except Exception:
        pass


def held_color(material, table, index, frame=None):
    """The manually edited color held on *frame*, or ``None``."""
    if material is None:
        return None
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _hold_state(material)
        if state is None or int(state[0]) != int(frame):
            return None
        return state[1].get((table, int(index)))
    except Exception:
        return None


def release_held_color(material, table, index):
    """Forget a held color once a real key takes over."""
    if material is None:
        return
    try:
        pointer = material.as_pointer()
        state = _hold_state(material)
        if state is not None:
            state[1].pop((table, int(index)), None)
            if not state[1]:
                _HOLD.pop(pointer, None)
            _write_hold(material, state)
    except Exception:
        pass


def has_hold(material, frame=None):
    """True when an edited color is being kept on *frame*."""
    if material is None:
        return False
    if frame is None:
        frame = bpy.context.scene.frame_current
    try:
        state = _hold_state(material)
        return bool(state and int(state[0]) == int(frame) and state[1])
    except Exception:
        return False


def remove_key_at(material, table, index, frame):
    """Delete the TEV color key on *frame*; return the removed count."""
    if material is None:
        return 0
    path = bc.brk_curve_path(table, index)
    action = _action_for(material)
    if action is None:
        return 0
    removed = 0
    for curve in list(action.fcurves):
        if curve.data_path != path:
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
    if removed:
        invalidate_curves(material)
        _LAST_COLOR.pop((material.as_pointer(), table, index), None)
    return removed


def auto_key(material, kind, index, raw, context=None):
    """Store an edited TEV color as a BRK key at the current frame."""
    if (material is None or updates_suppressed()
            or not bc.material_preview_supported(material)):
        return
    if kind not in {"tevColor", "kColor"}:
        return
    table = "k" if kind == "kColor" else "c"
    number = bc.brk_track_number(table, index)
    if _track_for_colour(material, number) is None:
        # Only a color with its own TEV Colors track is animated; editing an
        # untracked color changes the material's base color instead.
        return
    context = context or bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    frame = int(scene.frame_current)
    material[ACTIVE_PROP] = 1
    _index_material(material)
    path = bc.brk_curve_path(table, index)
    values = tuple(_clamp_register(value, table) for value in raw)
    begin_update()
    try:
        bc.set_brk_values(material, table, index, _prop_color(values, table))
        for channel in range(4):
            material.keyframe_insert(data_path=path, index=channel,
                                     frame=frame)
    except Exception:
        return
    finally:
        end_update()
    release_held_color(material, table, index)
    invalidate_curves(material)
    action = _action_for(material)
    if action is not None:
        action.use_fake_user = True
        for fcurve in _find_curves(action).get((table, index), {}).values():
            for point in fcurve.keyframe_points:
                try:
                    point.interpolation = "BEZIER"
                except Exception:
                    pass
    show_color(material, table, index, values)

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


def _color_actions(material):
    """Every action that can contain this material's color curves."""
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


def _color_path(kind, number):
    """``(path, table, index)`` for a BPK or BRK color target."""
    if kind == "BPK":
        from . import bpk_preview

        return bpk_preview.COLOR_PATH, None, None
    table, index = bc.brk_track_item(int(number))
    return bc.brk_curve_path(table, index), table, index


def _color_curve_value(value, from_kind, from_table, to_kind, to_table,
                       channel=0, c_base_raw=None, c_base_display=None,
                       source_c_base_raw=None):
    """Convert one normalized F-curve value between color track kinds.

    ``c_base_raw`` is the target C register's MAT3 base.  ``source_c_base_raw``
    is the source C register's base.  For C -> C, a value is kept unchanged
    while both MAT3 bases are in the same 256-wide signed band (for example
    -256..-1); crossing a band shifts the value by whole bands only.
    """
    value = float(value)
    if from_kind == "BPK":
        if to_kind == "BRK" and to_table == "c":
            base_raw = (c_base_raw or (0.0,) * 4)[channel]
            base_display = (c_base_display or (0.0,) * 4)[channel]
            raw = base_raw + (value - base_display) * 255.0
            return _clamp_raw(raw) / 255.0
        return value
    if to_kind == "BPK":
        return _raw_component(value * 255.0, True)
    if from_table == "c" and to_table == "k":
        return _raw_component(value * 255.0, True)
    if to_table == "c":
        if from_table == "c":
            if source_c_base_raw is None or c_base_raw is None:
                return value
            source_band = _c_band(source_c_base_raw[channel])
            target_band = _c_band(c_base_raw[channel])
            if source_band == target_band:
                return value
            source_raw = _clamp_raw(value * 255.0)
            target_raw = source_raw + (target_band - source_band) * 256.0
            return _clamp_raw(target_raw) / 255.0
        base_raw = (c_base_raw or (0.0,) * 4)[channel]
        base_display = (c_base_display or (0.0,) * 4)[channel]
        raw = base_raw + (value - base_display) * 255.0
        return _clamp_raw(raw) / 255.0
    return value


def _internal_key_parts(key):
    """``(table, index)`` for an internal BRK key such as ``c2``/``k3``."""
    text = str(key or "")
    if (len(text) >= 2 and text[0] in ("c", "k")
            and text[1:].isdigit()):
        return text[0], int(text[1:])
    return None


def material_curve_converter(fmt, source_material, target_material,
                             source_key, target_key, channel):
    """Value converter shared by Copy Animation and Retarget Animations."""
    if fmt == "BPK":
        return lambda value: value
    if fmt != "BRK":
        return None
    source_parts = _internal_key_parts(source_key)
    target_parts = _internal_key_parts(target_key)
    if source_parts is None or target_parts is None:
        return None
    from_table, from_index = source_parts
    to_table, to_index = target_parts

    source_base_raw = None
    if from_table == "c" and to_table == "c":
        if source_material is None:
            return None
        source_base_raw = base_colors(source_material).get(
            ("c", from_index), (0.0, 0.0, 0.0, 255.0))
    target_base_raw = target_base_display = None
    if to_table == "c":
        target_base_raw = base_colors(target_material).get(
            ("c", to_index), (0.0, 0.0, 0.0, 255.0))
        target_base_display = tuple(
            _raw_component(value, True) for value in target_base_raw)

    def convert(value):
        return _color_curve_value(
            value, "BRK", from_table, "BRK", to_table, channel,
            target_base_raw, target_base_display, source_base_raw)

    return convert


def retarget_color(material, from_kind, from_no, to_kind, to_no):
    """Move one color track's values and keys to another color register."""
    if material is None:
        return False
    from_path, from_table, from_index = _color_path(from_kind, from_no)
    to_path, to_table, to_index = _color_path(to_kind, to_no)
    if from_path == to_path:
        return True

    from . import bpk_preview

    if from_kind == "BPK":
        current_unit = tuple(float(value) for value in material.bmd_bpk_color)
        current_raw = tuple(_clamp_raw(value * 255.0) for value in current_unit)
    else:
        current_raw = tuple(
            float(value)
            for value in current_color(material, from_table, from_index))
    c_base_raw = c_base_display = None
    source_c_base_raw = None
    if to_kind == "BRK" and to_table == "c":
        c_base_raw = base_colors(material).get(
            ("c", to_index), (0.0, 0.0, 0.0, 255.0))
        c_base_display = tuple(_raw_component(value, True)
                               for value in c_base_raw)
    if from_kind == "BRK" and from_table == "c":
        source_c_base_raw = base_colors(material).get(
            ("c", from_index), (0.0, 0.0, 0.0, 255.0))
    source_unit = (current_unit if from_kind == "BPK"
                   else tuple(float(value) / 255.0
                              for value in current_raw))
    target_kind = "BPK" if to_kind == "BPK" else "BRK"
    target_table = None if target_kind == "BPK" else to_table
    target_unit = tuple(
        _color_curve_value(
            source_unit[channel], from_kind, from_table,
            target_kind, target_table, channel,
            c_base_raw, c_base_display, source_c_base_raw)
        for channel in range(4))
    target_raw = tuple(_clamp_raw(value * 255.0)
                       for value in target_unit)

    moved_actions = []
    for action in _color_actions(material):
        moved = False
        for curve in list(action.fcurves):
            if curve.data_path != from_path:
                continue
            for point in curve.keyframe_points:
                channel = int(curve.array_index)
                point.co[1] = _color_curve_value(
                    point.co[1], from_kind, from_table, to_kind, to_table,
                    channel, c_base_raw, c_base_display,
                    source_c_base_raw)
                point.handle_left[1] = _color_curve_value(
                    point.handle_left[1], from_kind, from_table,
                    to_kind, to_table, channel, c_base_raw, c_base_display,
                    source_c_base_raw)
                point.handle_right[1] = _color_curve_value(
                    point.handle_right[1], from_kind, from_table,
                    to_kind, to_table, channel, c_base_raw, c_base_display,
                    source_c_base_raw)
            curve.data_path = to_path
            curve.update()
            moved = True
        if moved:
            moved_actions.append(action)
    animation_data = material.animation_data
    if animation_data is not None:
        for driver in animation_data.drivers:
            if driver.data_path != from_path:
                continue
            try:
                driver.data_path = to_path
            except Exception:
                return False
        if animation_data.action in moved_actions:
            action = animation_data.action
            animation_data.action = None
            animation_data.action = action

    if to_kind == "BPK":
        bpk_preview.set_field(material, target_unit)
        bpk_preview.show_color(material, target_unit)
        bpk_preview.release_held_color(material)
    else:
        set_field(material, to_table, to_index, target_raw)

    if from_kind == "BPK":
        base = bpk_preview.base_color(material)
        bpk_preview.set_field(material, base)
        bpk_preview.show_color(material, base)
    else:
        bc.clear_brk_values(material, from_table, from_index)
        base = base_colors(material).get(
            (from_table, from_index),
            (0.0, 0.0, 0.0, 255.0) if from_table == "c"
            else (255.0, 255.0, 255.0, 255.0))
        show_color(material, from_table, from_index, base)
        release_held_color(material, from_table, from_index)
    invalidate_curves(material)
    return True


def remove_keys(material):
    """Delete every BRK curve from all animations of *material*."""
    if material is None:
        return 0
    removed = 0
    for action in _material_actions(material):
        try:
            fcurves = list(action.fcurves)
        except Exception:
            continue
        for fcurve in fcurves:
            if bc.material_curve_format(fcurve.data_path) == "BRK":
                action.fcurves.remove(fcurve)
                removed += 1
    invalidate_curves(material)
    reset_material(material)
    return removed


def remove_color_keys(material, number):
    """Delete only one TEV color's curves from all animations of *material*."""
    if material is None:
        return 0
    table, index = bc.brk_track_item(number)
    path = bc.brk_curve_path(table, index)
    removed = 0
    for action in _material_actions(material):
        try:
            fcurves = list(action.fcurves)
        except Exception:
            continue
        for fcurve in fcurves:
            if fcurve.data_path == path:
                action.fcurves.remove(fcurve)
                removed += 1
    invalidate_curves(material)
    reset_color(material, table, index)
    bc.clear_brk_values(material, table, index)
    return removed


def reset_color(material, table, index):
    """Restore one TEV color to its stored MAT3 value."""
    if material is None:
        return
    value = base_colors(material)[(table, index)]
    _LAST_COLOR.pop((material.as_pointer(), table, index), None)
    release_held_color(material, table, index)
    show_color(material, table, index, value)
    set_field(material, table, index, value)


def refresh_material(material):
    """Forget cached nodes after the material graph was rebuilt."""
    if material is None or not bc.material_preview_supported(material):
        return
    pointer = material.as_pointer()
    _TARGET_CACHE.pop(pointer, None)
    _clear_last_colors(pointer)
    _HOLD.pop(pointer, None)
    if material.get(ACTIVE_PROP):
        update_material(material, bpy.context.scene.frame_current, full=True)


def reset_material(material):
    """Stop the BRK preview and restore the stored TEV colors."""
    if material is None or not bc.material_preview_supported(material):
        return
    _clear_hold(material)
    _clear_last_colors(material.as_pointer())
    base = base_colors(material)
    for table, index in COLOR_ITEMS:
        show_color(material, table, index, base[(table, index)])
        bc.clear_brk_values(material, table, index)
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
            if track.type == "BRK":
                return True
    except Exception:
        pass
    for action in _material_actions(material):
        if _find_curves(action):
            return True
    return False


def strip_animation(material):
    """Remove BRK fields from a copied material without touching its source."""
    if material is None:
        return False
    had = has_animation(material)
    try:
        tracks = material.bmd.tracks
        for index in reversed(range(len(tracks))):
            if tracks[index].type == "BRK":
                tracks.remove(index)
    except Exception:
        pass
    reset_material(material)
    return had


def sync_material_track_fields(material):
    """Mirror every BRK color present in the actions into the track list."""
    if material is None:
        return []
    present = present_colours(material)
    added = []
    for table, index in sorted(present):
        number = bc.brk_track_number(table, index)
        if bc.ensure_material_track(material, "BRK", brk_no=number):
            added.append(bc.brk_track_label(number))
    # The preview itself is enabled by the clip activation/import path; syncing
    # the fields must not re-enable it for a non-BRK clip.
    return added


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
            update_material(material, frame, full=True)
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
    """Stop writing TEV nodes while undo/redo is restoring the data."""
    global _UNDO_BUSY, _INDEX_READY, _VISIBLE_READY
    _cancel_undo_timer()
    _UNDO_BUSY = True
    _HOLD.clear()
    _LAST_COLOR.clear()
    # Actions/fcurves and node trees may have been replaced.  Drop every
    # pointer-based cache so the post-undo refresh rebuilds it from the
    # restored data instead of dereferencing freed RNA.
    _CURVE_CACHE.clear()
    _TARGET_CACHE.clear()
    _ACTIVE_INDEX.clear()
    _INDEX_READY = False
    _VISIBLE_READY = False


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


def _restore_holds(frame):
    """Put manually edited colors back even while TEV preview is hidden."""
    for material in _active_materials():
        held = _hold_state(material)
        if held is None:
            continue
        if int(held[0]) == int(frame):
            _restore_held_colors(material, held[1])
        else:
            _clear_hold(material)


@bpy.app.handlers.persistent
def _frame_change(scene, _depsgraph=None):
    if _UNDO_BUSY:
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    if not _material_view_visible():
        # Solid shading does not use the TEV nodes; only keep the edited
        # field values alive, skip the node writes.
        _restore_holds(frame)
        return
    for material in _active_materials():
        update_material(material, frame)


@bpy.app.handlers.persistent
def _depsgraph_update(scene, _depsgraph=None):
    global _VISIBLE_READY
    if _UNDO_BUSY or updates_suppressed():
        return
    if bc.animation_playing():
        # The frame handler updates the preview once per played frame.
        return
    if scene is None:
        scene = bpy.context.scene
    frame = int(scene.frame_current)
    if not _material_view_visible():
        _restore_holds(frame)
        return
    # Visibility and scene composition may have changed; rebuild lazily.
    _VISIBLE_READY = False
    for material in _active_materials():
        update_material(material, frame)


def install():
    global _HANDLER, _DEPSGRAPH_HANDLER, _INDEX_READY, _VISIBLE_READY
    global _UNDO_BUSY, _UNDO_TIMER
    _UNDO_BUSY = False
    _UNDO_TIMER = False
    _TARGET_CACHE.clear()
    _LAST_COLOR.clear()
    _HOLD.clear()
    _ACTIVE_INDEX.clear()
    _INDEX_READY = False
    _VISIBLE_READY = False
    if _HANDLER is None:
        _HANDLER = _frame_change
        _DEPSGRAPH_HANDLER = _depsgraph_update
        bpy.app.handlers.frame_change_post.append(_HANDLER)
        bpy.app.handlers.depsgraph_update_post.append(_DEPSGRAPH_HANDLER)
    if _reset_index not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_reset_index)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre not in handlers:
            handlers.append(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_finished not in handlers:
            handlers.append(_undo_finished)


def uninstall():
    global _HANDLER, _DEPSGRAPH_HANDLER, _INDEX_READY, _VISIBLE_READY
    global _UNDO_BUSY, _UNDO_TIMER
    _UNDO_BUSY = False
    _UNDO_TIMER = False
    _cancel_undo_timer()
    _TARGET_CACHE.clear()
    _LAST_COLOR.clear()
    _HOLD.clear()
    _ACTIVE_INDEX.clear()
    _VISIBLE.clear()
    _VISIBLE_USED.clear()
    _INDEX_READY = False
    _VISIBLE_READY = False
    if _reset_index in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reset_index)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre in handlers:
            handlers.remove(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_finished in handlers:
            handlers.remove(_undo_finished)
    _cancel_undo_timer()
    for handler, owner in ((_HANDLER, bpy.app.handlers.frame_change_post),
                           (_DEPSGRAPH_HANDLER,
                            bpy.app.handlers.depsgraph_update_post)):
        if handler is not None:
            try:
                owner.remove(handler)
            except Exception:
                pass
    _HANDLER = None
    _DEPSGRAPH_HANDLER = None
