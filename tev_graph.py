from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import math

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatVectorProperty,
                       IntProperty, IntVectorProperty, StringProperty)
from bpy.types import Menu, Node, NodeTree, Operator

from . import blender_common as bc
from . import blender_mat as bm

TREE_IDNAME = "BMDTevTree"
TREE_COLOR = (0.314, 0.274, 0.537)


TEV_COLOR_IO = (0.501961, 0.501961, 0.501961)
TEV_COLOR_TEXTURE_MATRIX = (0.4, 0.160784, 0.168627)
TEV_COLOR_SWAP_TABLE = (0.184314, 0.4, 0.160784)
TEV_COLOR_INDIRECT = (0.160784, 0.223529, 0.4)

_TEV_MATH_TYPES = {
    "BMDTevLerp", "BMDTevCombine", "BMDTevBias",
    "BMDTevScale", "BMDTevClamp",
}
_TEV_OUTPUT_TYPES = {"BMDTevColorOut", "BMDTevAlphaOut"}
_TEV_INDIRECT_TYPES = {
    "BMDTevIndirectMap", "BMDTevIndirectMatrix", "BMDTevIndirectEffect",
}


def _node_color_for_type(type_name):
    name = str(type_name or "")
    if name.startswith("BMDTevInput") or name in _TEV_MATH_TYPES:
        return TEV_COLOR_IO
    if name in _TEV_OUTPUT_TYPES:
        return TEV_COLOR_IO
    if name == "BMDTevTextureMatrix":
        return TEV_COLOR_TEXTURE_MATRIX
    if name == "BMDTevSwapTable":
        return TEV_COLOR_SWAP_TABLE
    if name in _TEV_INDIRECT_TYPES:
        return TEV_COLOR_INDIRECT
    if name == "NodeFrame":
        return TREE_COLOR
    return None


def _apply_node_color(node):
    if node is None:
        return
    if (getattr(node, "type", "") == "FRAME"
            and node.get("bmd_tev_stage") is not None):
        _apply_stage_frame_color(node)
        return
    color = _node_color_for_type(getattr(node, "bl_idname", ""))
    if color is None:
        return
    try:
        if (bool(getattr(node, "use_custom_color", False))
                and all(abs(float(a) - float(b)) < 1e-6
                        for a, b in zip(node.color, color))):
            return
        node.use_custom_color = True
        node.color = color
    except Exception:
        pass


_BUILDING = False
_IN_TREE_UPDATE = False
# True while the add-on is registering/unregistering its custom node classes.
# Blender turns those nodes into NodeUndefined during class unregistration and
# may run BMDTevTree.update in that state; treating those nodes as user-deleted
# helpers would erase material matrices, swap tables and indirect data.
_LIFECYCLE_SUSPENDED = False


@contextmanager
def _suppress_tree_updates():
    """Suppress BMDTevTree.update while refreshing generated node fields.

    Writing node properties from Python otherwise triggers the full
    structure/model check for every single property assignment.
    """
    global _IN_TREE_UPDATE
    previous = _IN_TREE_UPDATE
    _IN_TREE_UPDATE = True
    try:
        yield
    finally:
        _IN_TREE_UPDATE = previous


def _undo_active():
    """True while Blender is restoring data; callbacks must not write."""
    return bool(getattr(bm, "_UNDO_BUSY", False))


def _source_icon(source):
    if source in {"prev", "prev_alpha"}:
        return "COLOR"
    if source in {"tex", "tex_alpha"}:
        return "TEXTURE"
    if source in {"raster", "raster_alpha"}:
        return "MATERIAL"
    if source == "konst":
        return "COLOR"
    if source in {"zero", "half", "white"}:
        return "NODE"
    return "COLOR"


_KONST_CHANNELS = ("R", "G", "B", "A")


def _konst_selector_value(text):
    """Decode the editor's Konst text into a GX KCSEL/KASEL value."""
    text = str(text or "").lower()
    if text.startswith("gx") and text[2:].isdigit():
        value = int(text[2:])
        if 0 <= value <= 7:
            return value
    if len(text) == 2 and text[0] == "k" and text[1].isdigit():
        index = int(text[1])
        if 0 <= index <= 3:
            return 12 + index
    if len(text) == 3 and text[0] == "k" and text[1].isdigit():
        index = int(text[1])
        channel = text[2]
        if 0 <= index <= 3 and channel in "rgba":
            return 16 + "rgba".index(channel) * 4 + index
    return None


def _konst_text(selector):
    """Encode a GX KCSEL/KASEL value for the node property and menus."""
    selector = _int(selector, -1)
    if 0 <= selector <= 7:
        return f"gx{selector}"
    if 12 <= selector <= 15:
        return f"k{selector - 12}"
    if 16 <= selector <= 31:
        channel = "rgba"[(selector - 16) // 4]
        return f"k{(selector - 16) % 4}{channel}"
    return ""


def _konst_channel(selector):
    """Return ``RGB``/``R``/``G``/``B``/``A`` for a K selector."""
    selector = _int(selector, -1)
    if 12 <= selector <= 15:
        return "RGB"
    if 16 <= selector <= 31:
        return _KONST_CHANNELS[(selector - 16) // 4]
    return None


def _konst_kind(selector):
    """Classify a Konst value as a K register or a fixed GX constant."""
    selector = _int(selector, -1)
    if 0 <= selector <= 7:
        return "gx"
    if 12 <= selector <= 31:
        return "k"
    return None


def _color_arg_source(argument):
    mapping = {
        0: "prev", 1: "prev_alpha",
        2: "c0", 3: "c0_alpha", 4: "c1", 5: "c1_alpha",
        6: "c2", 7: "c2_alpha",
        8: "tex", 9: "tex_alpha", 10: "raster", 11: "raster_alpha",
        12: "white", 13: "half", 14: "konst", 15: "zero",
    }
    return mapping.get(_int(argument, 15), "zero")


def _alpha_arg_source(argument):
    mapping = {
        0: "prev_alpha", 1: "c0", 2: "c1", 3: "c2",
        4: "tex_alpha", 5: "raster_alpha", 6: "konst", 7: "zero",
    }
    return mapping.get(_int(argument, 7), "zero")


def _hex_color(rgb):
    return "#{:02X}{:02X}{:02X}".format(*_raw_color(rgb)[:3])


def _preview_icon(image):
    try:
        if image.preview is None:
            image.preview_ensure()
        preview = image.preview
        if preview is not None:
            return preview.icon_id
    except Exception:
        pass
    return 0


def _texture_slot_info(material, slot):
    """Return ``(slot, owner_index, image, label, missing)`` for one slot."""
    owner = _material_owner(material) if material is not None else None
    slot = max(0, min(7, _int(slot, 0)))
    if material is None or owner is None:
        return slot, None, None, None, True
    try:
        slots = bc.material_texture_slots(material, owner)
        index = slots[slot] if 0 <= slot < len(slots) else None
        if index is None:
            return slot, None, None, None, True
        index = int(index)
        if not (0 <= index < len(owner.bmd_texture_list)):
            return slot, None, None, None, True
        image = owner.bmd_texture_list[index].image
    except Exception:
        return slot, None, None, None, True
    from . import ui as ui_module
    label = ui_module._btp_slot_label(material, owner, slot)
    return slot, index, image, label, False


def _texture_slot_info_for_node(node):
    """Return ``(slot, owner_index, image, label, missing)`` for one input."""
    return _texture_slot_info(
        _material_for_node(node), _int(getattr(node, "texmap", 0), 0))


def _material_for_node(node):
    return bpy.data.materials.get(
        str(node.get("bmd_material", "") or
            getattr(node, "material_name", "")))


def _texture_source_label_for_node(node):
    material = _material_for_node(node)
    if material is None:
        return "UV0"
    return bm.texture_slot_source_label(
        material, _int(getattr(node, "texmap", 0), 0))


def _texture_source_icon_for_node(node):
    material = _material_for_node(node)
    if material is None:
        return "NOT_FOUND"
    return bm.texture_slot_source_icon(
        material, _int(getattr(node, "texmap", 0), 0))


def _stage_texture_slot(material, stage_index, data=None):
    """MAT3 texture slot sampled by one TEV stage, if it has a texture."""
    if data is None and material is not None:
        data = bm.material_data(material) or {}
    orders = (data or {}).get("tevOrder") or []
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return None
    order = orders[stage_index] if 0 <= stage_index < len(orders) else None
    if not order or len(order) < 2:
        return None
    slot = _int(order[1], 0xFF)
    return max(0, min(7, slot)) if 0 <= slot < 8 else None


def _stage_uses_texture(material, stage_index, data=None):
    if data is None and material is not None:
        data = bm.material_data(material) or {}
    stages = (data or {}).get("tevStage") or []
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False
    stage = stages[stage_index] if 0 <= stage_index < len(stages) else None
    return bool(bm._stage_uses_texture(stage))


def _stage_matrix_index(material, stage_index, data=None):
    """Matrix index of the texcoord generator sampled by one TEV stage."""
    if material is None:
        return None
    if data is None:
        data = bm.material_data(material) or {}
    if not _stage_uses_texture(material, stage_index, data):
        return None
    orders = data.get("tevOrder") or []
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return None
    order = orders[stage_index] if 0 <= stage_index < len(orders) else None
    if not order or order[0] is None:
        return None
    texcoord = _int(order[0], 0xFF)
    if not 0 <= texcoord < 8:
        return None
    info = bm._texgen_info(data, texcoord)
    index = info.get("matrix_index")
    if index is None:
        return None
    index = int(index)
    if info.get("matrix_post"):
        index += bc.BTK_NORMAL_MATRIX_COUNT
    return index


def _stage_swap_indices(material, stage_index, data=None):
    """``(texture, raster)`` Swap Table indices used by one TEV stage."""
    if data is None and material is not None:
        data = bm.material_data(material) or {}
    tex = bm.stage_swap_table_index(
        material, stage_index, "TEXTURE", data)
    ras = bm.stage_swap_table_index(
        material, stage_index, "RASTER", data)
    return (0 if tex is None else int(tex),
            0 if ras is None else int(ras))


def _swap_table_is_identity(data, index=0):
    entry = bm._swap_table_entry(data or {}, int(index))
    values = bm._swap_table_values(entry) or bm._SWAP_TABLE_IDENTITY
    return tuple(values) == tuple(bm._SWAP_TABLE_IDENTITY)


def _matrix_node_index(node):
    """Matrix selected in a Texture Matrix node (``None`` for None)."""
    value = _int(getattr(node, "matrix_index", -1), -1)
    return value if value >= 0 else None


def _texture_matrix_label_for_node(node):
    material = _material_for_node(node)
    if material is None:
        return "None"
    data = bm.material_data(material) or {}
    if node.bl_idname == "BMDTevTextureMatrix":
        matrix_index = _matrix_node_index(node)
    else:
        matrix_index = bm.texture_matrix_index(
            material, _int(getattr(node, "texmap", 0), 0))
    if matrix_index is None:
        return "None"
    if node.bl_idname == "BMDTevTextureMatrix":
        return bm.texture_matrix_label(data, matrix_index)
    return bm.texture_matrix_short_label(data, matrix_index)


def _matrix_node_label(stage_index):
    stage = _int(stage_index, -1)
    if stage < 0:
        return "Texture Matrix"
    return f"Stage {int(stage)} \u00b7 Texture Matrix"


def _matrix_stage_texture_inputs(tree, stage_index):
    """Texture Color/Alpha input nodes of one TEV stage with Matrix pins."""
    result = []
    if tree is None:
        return result
    stage = _int(stage_index, -1)
    if stage < 0:
        return result
    for node in getattr(tree, "nodes", ()):
        if not _is_input_node(node):
            continue
        if _int(getattr(node, "stage", -1), -1) != stage:
            continue
        if str(getattr(node, "source", "")) not in {"tex", "tex_alpha"}:
            continue
        if "Tex Matrix" not in getattr(node, "inputs", {}):
            continue
        result.append(node)
    return result


def _is_texture_matrix_target(node):
    return (node is not None and _is_input_node(node)
            and str(getattr(node, "source", "")) in {"tex", "tex_alpha"}
            and "Tex Matrix" in getattr(node, "inputs", {}))


def _matrix_node_slot(material, node):
    """Texture slot controlled by a matrix selector node."""
    if node.bl_idname == "BMDTevTextureMatrix":
        data = bm.material_data(material) or {}
        stage = _int(getattr(node, "stage", -1), -1)
        if stage < 0 or not _stage_uses_texture(material, stage, data):
            return None
        return _stage_texture_slot(material, stage, data)
    return _int(getattr(node, "texmap", 0), 0)


def _matrix_node_is_attached(tree, node):
    """True when a Texture Matrix output is wired into a Texture input pin."""
    if tree is None or node is None:
        return False
    name = node.name
    for link in tree.links:
        try:
            if (link.from_node.name == name
                    and link.from_socket.name == "Tex Matrix"
                    and link.to_socket.name == "Tex Matrix"
                    and _is_texture_matrix_target(link.to_node)):
                return True
        except Exception:
            continue
    return False


def _matrix_node_target_stages(tree, node):
    """TEV stages of Texture input pins currently linked from this node."""
    stages = set()
    if tree is None or node is None:
        return stages
    name = node.name
    for link in tree.links:
        try:
            if (link.from_node.name != name
                    or link.from_socket.name != "Tex Matrix"
                    or link.to_socket.name != "Tex Matrix"):
                continue
            target = link.to_node
            if not _is_texture_matrix_target(target):
                continue
            stage = _int(getattr(target, "stage", -1), -1)
            if stage >= 0:
                stages.add(stage)
        except Exception:
            continue
    return stages


def _link_matrix_node_to_stage(tree, node, stage_index):
    """Connect a Texture Matrix output to every Texture pin of one stage."""
    if tree is None or node is None or "Tex Matrix" not in node.outputs:
        return False
    changed = False
    for target in tree.nodes:
        if not _is_input_node(target):
            continue
        if _int(getattr(target, "stage", -1), -1) != int(stage_index):
            continue
        if str(getattr(target, "source", "")) not in {"tex", "tex_alpha"}:
            continue
        if "Tex Matrix" not in target.inputs:
            continue
        exists = False
        for link in tree.links:
            try:
                if (link.from_node.name == node.name
                        and link.from_socket.name == "Tex Matrix"
                        and link.to_node.name == target.name
                        and link.to_socket.name == "Tex Matrix"):
                    exists = True
                    break
            except Exception:
                continue
        if exists:
            continue
        tree.links.new(node.outputs["Tex Matrix"], target.inputs["Tex Matrix"])
        changed = True
    return changed


def _new_matrix_node(tree, material, stage_index=None, matrix_index=None):
    """Create one detached or linked Texture Matrix node for a TEV stage."""
    node = tree.nodes.new("BMDTevTextureMatrix")
    _apply_node_color(node)
    try:
        node.width = _HELPER_WIDTHS.get("BMDTevTextureMatrix", 300.0)
    except Exception:
        pass
    stage = -1 if stage_index is None else int(stage_index)
    node.stage = stage
    node.matrix_index = (-1 if matrix_index is None else int(matrix_index))
    if material is not None:
        node.material_name = material.name
        node["bmd_material"] = material.name
    node.label = _matrix_node_label(stage)
    node.location = (-400.0, 0.0)
    _refresh_helper_node(node)
    return node


def _new_swap_table_node(tree, material, stage_index=None, table_index=0):
    """Create one detached or linked Swap Table node for a TEV stage."""
    node = tree.nodes.new("BMDTevSwapTable")
    _apply_node_color(node)
    try:
        node.width = _HELPER_WIDTHS.get("BMDTevSwapTable", 220.0)
    except Exception:
        pass
    stage = -1 if stage_index is None else int(stage_index)
    node.stage = stage
    node.table_index = max(0, min(3, int(table_index)))
    if material is not None:
        node.material_name = material.name
        node["bmd_material"] = material.name
    node.label = _swap_node_label(stage)
    node.location = (-400.0, 0.0)
    _refresh_helper_node(node)
    return node


def _link_swap_node_to_stage(tree, node, stage_index, sides=None):
    """Connect a Swap Table output to the Swap pins of one stage."""
    if tree is None or node is None or "Swap Table" not in node.outputs:
        return False
    stage_index = _int(stage_index, -1)
    if stage_index < 0:
        return False
    want_sides = tuple(sides) if sides else ("TEXTURE", "RASTER")
    changed = False
    for side in want_sides:
        for target in _swap_side_inputs(tree, stage_index, side):
            exists = any(
                link.from_node.name == node.name
                and link.from_socket.name == "Swap Table"
                and link.to_node.name == target.name
                and link.to_socket.name == "Swap Table"
                for link in tree.links)
            if exists:
                continue
            tree.links.new(node.outputs["Swap Table"],
                           target.inputs["Swap Table"])
            changed = True
    return changed


def _stage_matrix_nodes(tree, stage_index):
    return [node for node in getattr(tree, "nodes", ())
            if node.bl_idname == "BMDTevTextureMatrix"
            and _int(getattr(node, "stage", -1), -1) == int(stage_index)]


def _set_stage_texture_matrix(material, stage_index, matrix_index):
    """Assign a matrix (or None) to the texture sampled by a TEV stage."""
    if material is None:
        return False
    data = bm.material_data(material)
    if data is None:
        return False
    if not _stage_uses_texture(material, stage_index, data):
        return False
    slot = _stage_texture_slot(material, stage_index, data)
    if slot is None:
        return False
    return bool(bm.set_texture_matrix(material, int(slot), matrix_index))


def _set_stage_matrix_data(material, stage_index, matrix_index):
    """Write only the MAT3 texcoord source for one stage texture.

    Used when rolling back an async matrix assignment during Undo: the undo
    step already restored the shader preview tree, so touching generated node
    groups here would be unsafe/redundant.
    """
    data = bm.material_data(material)
    if data is None or not _stage_uses_texture(material, stage_index, data):
        return False
    orders = data.get("tevOrder") or []
    try:
        order = orders[int(stage_index)]
    except (IndexError, TypeError, ValueError):
        return False
    if not order or len(order) < 2:
        return False
    try:
        texcoord = int(order[0])
    except (TypeError, ValueError):
        return False
    if not 0 <= texcoord < 8:
        return False
    if matrix_index is None:
        source_value = 60
    else:
        table, matrix_slot = bm._shader_matrix_table(int(matrix_index))
        if table is None:
            return False
        source_value = (64 if table == "postTexMtx" else 30) + 3 * int(matrix_slot)
    coords = [entry for entry in (data.get("texCoord") or [])]
    while len(coords) < 8:
        coords.append(None)
    entry = coords[texcoord]
    if not entry or len(entry) < 3:
        return False
    row = list(entry)
    if int(row[2]) == source_value:
        return False
    row[2] = source_value
    coords[texcoord] = row
    data["texCoord"] = coords
    bc.set_active_mat3_json(
        material, json.dumps(data, separators=(",", ":")))
    try:
        material.update_tag()
    except Exception:
        pass
    return True


def _update_matrix_nodes_for_texture(tree, material, stage_index,
                                     old_attached_names):
    """Follow the selected texture's matrix with the stage Texture Matrix node.

    A node detached by the user is left completely untouched.
    """
    stage_nodes = _stage_matrix_nodes(tree, stage_index)
    old_names = set(old_attached_names or ())
    user_detached = [
        node for node in stage_nodes
        if node.name not in old_names
        and not _matrix_node_is_attached(tree, node)]
    if user_detached:
        return False
    new_matrix = _stage_matrix_index(material, stage_index)
    if new_matrix is not None:
        candidates = [
            node for node in stage_nodes
            if node.name in old_names
            or _matrix_node_is_attached(tree, node)]
        node = candidates[0] if candidates else None
        if node is None:
            node = _new_matrix_node(
                tree, material, stage_index, new_matrix)
            _link_matrix_node_to_stage(tree, node, stage_index)
            return True
        changed = False
        if _int(getattr(node, "matrix_index", -1), -1) != int(new_matrix):
            node.matrix_index = int(new_matrix)
            changed = True
        if _int(getattr(node, "stage", -1), -1) != int(stage_index):
            node.stage = int(stage_index)
            changed = True
        if _link_matrix_node_to_stage(tree, node, stage_index):
            changed = True
        if changed:
            _refresh_helper_node(node)
        return changed
    to_remove = [
        node for node in stage_nodes
        if node.name in old_names or _matrix_node_is_attached(tree, node)]
    if not to_remove:
        return False
    for node in to_remove:
        try:
            tree.nodes.remove(node)
        except Exception:
            pass
    return True


def _hide_input_values(node):
    """Show TEV pins without their editable numeric default fields."""
    for socket in getattr(node, "inputs", ()):
        try:
            socket.hide_value = True
        except Exception:
            pass


def _hide_helper_input_values(node):
    _hide_input_values(node)


def _is_stage_helper_node(node):
    return str(getattr(node, "bl_idname", "")) in {
        "BMDTevTextureMatrix",
        "BMDTevSwapTable",
        "BMDTevIndirectEffect",
        "BMDTevIndirectMap",
        "BMDTevIndirectMatrix",
    }


HELPER_FIXED_POS_PROP = "bmd_helper_pos_fixed"


def _helper_position_fixed(node):
    """True once a Texture Matrix / Swap Table node got its permanent spot."""
    return bool(node is not None
                and _is_stage_helper_node(node)
                and _int(node.get(HELPER_FIXED_POS_PROP, 0)))


def _mark_helper_position_fixed(node):
    if node is not None and _is_stage_helper_node(node):
        try:
            node[HELPER_FIXED_POS_PROP] = 1
        except Exception:
            pass


# (material name, stage) -> (previous matrix, matrix written by async repair)
_ASYNC_MATRIX_ASSIGNMENTS = {}
# (material name, stage, side) -> (previous table, table written asynchronously)
_ASYNC_SWAP_ASSIGNMENTS = {}
# (material name, TEV stage) -> (previous effect state, assigned state)
_ASYNC_INDIRECT_ASSIGNMENTS = {}


def _clear_async_assignments_for_material(material):
    """Drop pending rollback entries once the edit is in the undo snapshot."""
    if material is None:
        return
    name = material.name
    for table in (_ASYNC_INDIRECT_ASSIGNMENTS, _ASYNC_MATRIX_ASSIGNMENTS,
                  _ASYNC_SWAP_ASSIGNMENTS):
        for key in list(table):
            try:
                if key[0] == name:
                    table.pop(key, None)
            except Exception:
                continue


def _indirect_item_state(item):
    return {
        "enabled": bool(item.enabled),
        "indirect_stage": str(item.indirect_stage),
        "format": str(item.format),
        "bias": str(item.bias),
        "matrix_id": str(item.matrix_id),
        "matrix_choice": str(item.matrix_choice),
        "matrix_mode": str(item.matrix_mode),
        "wrap_s": str(item.wrap_s),
        "wrap_t": str(item.wrap_t),
        "add_prev": bool(item.add_prev),
        "utc_lod": bool(item.utc_lod),
        "alpha_sel": str(item.alpha_sel),
    }


def _set_indirect_item_state(item, state):
    item.enabled = bool(state.get("enabled"))
    item.indirect_stage = str(state.get("indirect_stage", "0"))
    item.format = str(state.get("format", "0"))
    item.bias = str(state.get("bias", "0"))
    item.matrix_id = str(state.get("matrix_id", "0"))
    item.matrix_choice = str(state.get("matrix_choice", "1"))
    item.matrix_mode = str(state.get("matrix_mode", "OFFSET"))
    item.wrap_s = str(state.get("wrap_s", "0"))
    item.wrap_t = str(state.get("wrap_t", "0"))
    item.add_prev = bool(state.get("add_prev"))
    item.utc_lod = bool(state.get("utc_lod"))
    item.alpha_sel = str(state.get("alpha_sel", "0"))


def _remember_async_swap_assignment(material, stage, side, previous, assigned):
    if material is None:
        return
    try:
        _ASYNC_SWAP_ASSIGNMENTS[(material.name, int(stage), str(side))] = (
            previous, assigned)
    except Exception:
        pass


def _remember_async_matrix_assignment(material, stage, previous, assigned):
    if material is None:
        return
    try:
        _ASYNC_MATRIX_ASSIGNMENTS[(material.name, int(stage))] = (
            previous, assigned)
    except Exception:
        pass


def _reconcile_pending_matrix_assignments(material, trees, undo=False):
    """Roll back an async matrix assignment when its connection was undone.

    Connecting a node writes the stage matrix outside the link operator's undo
    step.  If Undo restores a graph with no attached matrix node for that
    stage, MAT3 must go back to the value it had before that connection.  The
    rollback only happens while processing an actual Undo/Redo, never during a
    regular structure-guard pass.
    """
    if material is None:
        return False
    changed = False
    for (name, stage), values in list(_ASYNC_MATRIX_ASSIGNMENTS.items()):
        if name != material.name:
            continue
        if not undo:
            continue
        previous, assigned = values
        attached = any(
            node.bl_idname == "BMDTevTextureMatrix"
            and _int(getattr(node, "stage", -1), -1) == int(stage)
            and _matrix_node_is_attached(tree, node)
            for tree in trees for node in getattr(tree, "nodes", ()))
        if attached:
            _ASYNC_MATRIX_ASSIGNMENTS.pop((name, stage), None)
            continue
        current = _stage_matrix_index(material, int(stage))
        _ASYNC_MATRIX_ASSIGNMENTS.pop((name, stage), None)
        if current != assigned:
            continue
        if previous != assigned:
            if _set_stage_matrix_data(material, int(stage), previous):
                changed = True
    return changed


def _reconcile_pending_swap_assignments(material, trees, undo=False):
    """Roll back an async Swap Mode write when its connection was undone."""
    if material is None:
        return False
    changed = False
    for (name, stage, side), values in list(_ASYNC_SWAP_ASSIGNMENTS.items()):
        if name != material.name or not undo:
            continue
        previous, assigned = values
        attached = any(
            _is_swap_table_node(node)
            and side in _swap_node_sides(tree, node).get(int(stage), set())
            for tree in trees for node in getattr(tree, "nodes", ()))
        if attached:
            _ASYNC_SWAP_ASSIGNMENTS.pop((name, stage, side), None)
            continue
        current = bm.stage_swap_table_index(material, int(stage), side)
        _ASYNC_SWAP_ASSIGNMENTS.pop((name, stage, side), None)
        if current != assigned or previous == assigned:
            continue
        if bm.set_stage_swap_table(material, int(stage), side, previous):
            changed = True
    return changed


def _reconcile_pending_indirect_assignments(material, trees, undo=False):
    if material is None or not undo:
        return False
    attached = set()
    for tree in trees or ():
        for node in getattr(tree, "nodes", ()):
            if node.bl_idname == "BMDTevIndirectEffect":
                attached.update(_indirect_effect_stages(tree, node))
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None:
        return False
    restored = False
    for (name, stage), values in list(_ASYNC_INDIRECT_ASSIGNMENTS.items()):
        if name != material.name:
            continue
        if not (0 <= int(stage) < len(bmd.indirect_tevs)):
            _ASYNC_INDIRECT_ASSIGNMENTS.pop((name, stage), None)
            continue
        previous, assigned = values
        item = bmd.indirect_tevs[int(stage)]
        current = _indirect_item_state(item)
        if stage in attached:
            _ASYNC_INDIRECT_ASSIGNMENTS.pop((name, stage), None)
            # Undo of a disconnect restores the link; reconnect the effect.
            if (previous.get("enabled") and not assigned.get("enabled")
                    and current == assigned):
                bm.begin_sync()
                try:
                    _set_indirect_item_state(item, previous)
                finally:
                    bm.end_sync()
                restored = True
            continue
        _ASYNC_INDIRECT_ASSIGNMENTS.pop((name, stage), None)
        if current != assigned or previous == assigned:
            continue
        if previous.get("enabled") and not assigned.get("enabled"):
            # Graph is detached: disabling was committed, keep it.
            continue
        bm.begin_sync()
        try:
            _set_indirect_item_state(item, previous)
        finally:
            bm.end_sync()
        restored = True
    if restored:
        try:
            # Let the safe undo-preview pass rebuild material preview nodes
            # after the restored MAT3 data has been written.
            bm.mark_tev_undo_sync(material)
            bm.write_indirect_props(material)
        except Exception:
            pass
    return restored


def _is_swap_table_node(node):
    return node is not None and node.bl_idname == "BMDTevSwapTable"


def _swap_side_for_input_source(source):
    source = str(source or "")
    if source in {"tex", "tex_alpha"}:
        return "TEXTURE"
    if source in {"raster", "raster_alpha"}:
        return "RASTER"
    return None


def _swap_side_for_input(node):
    return _swap_side_for_input_source(getattr(node, "source", ""))


def _swap_side_inputs(tree, stage_index, side):
    result = []
    if tree is None:
        return result
    stage_index = _int(stage_index, -1)
    for node in getattr(tree, "nodes", ()):
        if not _is_input_node(node):
            continue
        if _int(getattr(node, "stage", -1), -1) != stage_index:
            continue
        if _swap_side_for_input(node) != side:
            continue
        if "Swap Table" not in getattr(node, "inputs", {}):
            continue
        result.append(node)
    return result


def _stage_swap_specs(tree, material, stage_index, data=None):
    """Desired ``(sides, table_index)`` Swap Table nodes for one TEV stage."""
    if material is None:
        return []
    if data is None:
        data = bm.material_data(material) or {}
    stage_index = _int(stage_index, -1)
    if stage_index < 0:
        return []
    tex, ras = _stage_swap_indices(material, stage_index, data)
    table0_identity = _swap_table_is_identity(data, 0)
    texture_inputs = _swap_side_inputs(tree, stage_index, "TEXTURE")
    raster_inputs = _swap_side_inputs(tree, stage_index, "RASTER")
    tex_needs = bool(texture_inputs) and (tex != 0 or not table0_identity)
    ras_needs = bool(raster_inputs) and (ras != 0 or not table0_identity)
    specs = []
    if tex == ras:
        sides = set()
        if tex_needs:
            sides.add("TEXTURE")
        if ras_needs:
            sides.add("RASTER")
        if sides:
            specs.append((frozenset(sides), int(tex)))
    else:
        if tex_needs:
            specs.append((frozenset({"TEXTURE"}), int(tex)))
        if ras_needs:
            specs.append((frozenset({"RASTER"}), int(ras)))
    # Track Swap Table nodes that are already wired to stage inputs even when
    # the table is the identity/default (index 0) and MAT3 asks for no swap.
    # They must keep following new/removed Texture/Raster inputs of their side.
    linked_sides = {}
    for node in getattr(tree, "nodes", ()):
        if node.bl_idname != "BMDTevSwapTable":
            continue
        sides = set(_swap_node_sides(tree, node).get(stage_index, set()))
        if not sides:
            continue
        index = _swap_node_index(node)
        linked_sides.setdefault(index, set()).update(sides)
    if linked_sides:
        merged = {}
        for sides, index in specs:
            merged.setdefault(index, set()).update(sides)
        for index, sides in linked_sides.items():
            merged.setdefault(index, set()).update(sides)
        specs = [(frozenset(sides), index)
                 for index, sides in sorted(merged.items()) if sides]
    return specs


def _sync_swap_nodes_for_stage(tree, material, stage_index):
    """Recreate/remove Swap Table nodes after an input source type change."""
    if tree is None or material is None:
        return False
    stage_index = _int(stage_index, -1)
    if stage_index < 0:
        return False
    data = bm.material_data(material) or {}
    specs = _stage_swap_specs(tree, material, stage_index, data)
    candidates = []
    for node in tree.nodes:
        if node.bl_idname != "BMDTevSwapTable":
            continue
        linked_stage = stage_index in _swap_node_sides(tree, node)
        if linked_stage or _int(getattr(node, "stage", -1), -1) == stage_index:
            candidates.append(node)
    used = set()
    changed = False
    for sides, table_index in specs:
        best = None
        for node in candidates:
            if node in used or _swap_node_index(node) != table_index:
                continue
            node_sides = set(_swap_node_sides(tree, node).get(stage_index, set()))
            score = 0
            if sides & node_sides:
                score += 2
            if node_sides and node_sides <= sides:
                score += 1
            if (not node_sides
                    and _int(getattr(node, "stage", -1), -1) == stage_index):
                score += 1
            if best is None or score > best[0]:
                best = (score, node)
        if best is None:
            node = _new_swap_table_node(
                tree, material, stage_index, table_index)
            changed = True
        else:
            node = best[1]
            if _int(getattr(node, "stage", -1), -1) != stage_index:
                node.stage = stage_index
                changed = True
            if _swap_node_index(node) != table_index:
                node.table_index = table_index
                changed = True
        used.add(node)
        desired = set()
        for side in sides:
            for target in _swap_side_inputs(tree, stage_index, side):
                desired.add((node.name, "Swap Table",
                             target.name, "Swap Table"))
        current = set()
        for link in list(tree.links):
            if (link.from_node.name == node.name
                    and link.from_socket.name == "Swap Table"):
                key = (link.from_node.name, link.from_socket.name,
                       link.to_node.name, link.to_socket.name)
                if key not in desired:
                    tree.links.remove(link)
                    changed = True
                else:
                    current.add(key)
        for target_name in desired:
            if target_name in current:
                continue
            target = tree.nodes.get(target_name[2])
            if target is None or "Swap Table" not in target.inputs:
                continue
            tree.links.new(node.outputs["Swap Table"],
                           target.inputs["Swap Table"])
            changed = True
        _refresh_helper_node(node)
    for node in candidates:
        if node in used:
            continue
        try:
            tree.nodes.remove(node)
            changed = True
        except Exception:
            continue
    return changed


def _swap_node_sides(tree, node):
    """``{stage: {side}}`` for the inputs this Swap Table node feeds."""
    sides = {}
    if (tree is None or node is None
            or "Swap Table" not in getattr(node, "outputs", {})):
        return sides
    name = node.name
    for link in tree.links:
        try:
            if (link.from_node.name != name
                    or link.from_socket.name != "Swap Table"
                    or link.to_socket.name != "Swap Table"):
                continue
            side = _swap_side_for_input(link.to_node)
            stage = _int(getattr(link.to_node, "stage", -1), -1)
            if side is not None and stage >= 0:
                sides.setdefault(stage, set()).add(side)
        except Exception:
            continue
    return sides


def _swap_node_index(node):
    return max(0, min(3, _int(getattr(node, "table_index", 0), 0)))


def _swap_node_label(stage_index):
    stage = _int(stage_index, -1)
    if stage < 0:
        return "Swap Table"
    return f"Stage {int(stage)} \u00b7 Swap Table"


def _swap_table_label_for_node(node):
    material = _material_for_node(node)
    if material is None:
        return "None"
    return bm.swap_table_label(material, _swap_node_index(node))


def _indirect_map_node_index(node):
    return max(0, min(3, _int(getattr(node, "map_index", 0), 0)))


def _indirect_matrix_node_index(node):
    return max(1, min(3, _int(getattr(node, "matrix_index", 1), 1)))


def _indirect_matrix_node_mode(node):
    return bc.normalize_indirect_matrix_mode(
        getattr(node, "matrix_mode", "OFFSET"))


def _set_indirect_matrix_node_mode(node, mode):
    """Set a matrix helper's mode without triggering its write callback."""
    mode = bc.normalize_indirect_matrix_mode(mode)
    try:
        current = bc.normalize_indirect_matrix_mode(node.matrix_mode)
    except Exception:
        current = None
    if current == mode:
        return False
    previous = bool(node.get("bmd_syncing"))
    node["bmd_syncing"] = True
    try:
        with _suppress_tree_updates():
            node.matrix_mode = mode
    except Exception:
        return False
    finally:
        node["bmd_syncing"] = previous
    return True


def _indirect_effect_node_stage(node):
    return _int(getattr(node, "stage", -1), -1)


def _indirect_effect_label(stage_index):
    stage = _int(stage_index, -1)
    if stage < 0:
        return "Indirect Effect"
    return f"Stage {int(stage)} \u00b7 Indirect Effect"


def _indirect_map_label_for_node(node):
    index = _indirect_map_node_index(node)
    return f"Map {index}"


def _indirect_matrix_label_for_node(node):
    index = _indirect_matrix_node_index(node)
    return f"Matrix {max(0, index - 1)}"


def _is_indirect_effect_target(node):
    return (node is not None and _is_input_node(node)
            and str(getattr(node, "source", "")) in {"tex", "tex_alpha"}
            and "Indirect Effect" in getattr(node, "inputs", {}))


def _indirect_effect_targets(tree, stage_index):
    result = []
    if tree is None:
        return result
    stage = _int(stage_index, -1)
    if stage < 0:
        return result
    for node in getattr(tree, "nodes", ()):
        if not _is_indirect_effect_target(node):
            continue
        if _int(getattr(node, "stage", -1), -1) != stage:
            continue
        result.append(node)
    return result


def _indirect_effect_is_attached(tree, node):
    if (tree is None or node is None
            or node.bl_idname != "BMDTevIndirectEffect"):
        return False
    name = node.name
    for link in tree.links:
        try:
            if (link.from_node.name == name
                    and link.from_socket.name == "Indirect Effect"
                    and link.to_socket.name == "Indirect Effect"
                    and _is_indirect_effect_target(link.to_node)):
                return True
        except Exception:
            continue
    return False


def _indirect_effect_stages(tree, node):
    stages = set()
    if tree is None or node is None:
        return stages
    name = node.name
    for link in tree.links:
        try:
            if (link.from_node.name != name
                    or link.from_socket.name != "Indirect Effect"
                    or link.to_socket.name != "Indirect Effect"):
                continue
            target = link.to_node
            if not _is_indirect_effect_target(target):
                continue
            stage = _int(getattr(target, "stage", -1), -1)
            if stage >= 0:
                stages.add(stage)
        except Exception:
            continue
    return stages


def _link_indirect_effect_to_stage(tree, node, stage_index):
    if tree is None or node is None or "Indirect Effect" not in node.outputs:
        return False
    changed = False
    targets = _indirect_effect_targets(tree, stage_index)
    desired = {(node.name, "Indirect Effect", target.name, "Indirect Effect")
               for target in targets}
    for link in list(tree.links):
        if (link.from_node.name == node.name
                and link.from_socket.name == "Indirect Effect"):
            key = (link.from_node.name, link.from_socket.name,
                   link.to_node.name, link.to_socket.name)
            if key not in desired:
                tree.links.remove(link)
                changed = True
    current = {(link.from_node.name, link.from_socket.name,
                link.to_node.name, link.to_socket.name)
               for link in tree.links
               if link.from_node.name == node.name
               and link.from_socket.name == "Indirect Effect"}
    for target in targets:
        key = (node.name, "Indirect Effect",
               target.name, "Indirect Effect")
        if key in current:
            continue
        tree.links.new(node.outputs["Indirect Effect"],
                       target.inputs["Indirect Effect"])
        changed = True
    return changed


def _new_indirect_effect_node(tree, material, stage_index=None):
    node = tree.nodes.new("BMDTevIndirectEffect")
    _apply_node_color(node)
    try:
        node.width = _HELPER_WIDTHS.get("BMDTevIndirectEffect", 300.0)
    except Exception:
        pass
    stage = -1 if stage_index is None else int(stage_index)
    node.stage = stage
    if material is not None:
        node.material_name = material.name
        node["bmd_material"] = material.name
    node.location = (-400.0, 0.0)
    _refresh_helper_node(node)
    return node


def _new_indirect_map_node(tree, material, stage_index=None, map_index=0):
    node = tree.nodes.new("BMDTevIndirectMap")
    _apply_node_color(node)
    try:
        node.width = _HELPER_WIDTHS.get("BMDTevIndirectMap", 320.0)
    except Exception:
        pass
    node.stage = -1 if stage_index is None else int(stage_index)
    node.map_index = max(0, min(3, int(map_index)))
    if material is not None:
        node.material_name = material.name
        node["bmd_material"] = material.name
    node.location = (-400.0, 0.0)
    _refresh_helper_node(node)
    return node


def _new_indirect_matrix_node(tree, material, stage_index=None,
                              matrix_index=1, matrix_mode="OFFSET"):
    node = tree.nodes.new("BMDTevIndirectMatrix")
    _apply_node_color(node)
    try:
        node.width = _HELPER_WIDTHS.get("BMDTevIndirectMatrix", 280.0)
    except Exception:
        pass
    node.stage = -1 if stage_index is None else int(stage_index)
    node.matrix_index = max(1, min(3, int(matrix_index)))
    _set_indirect_matrix_node_mode(node, matrix_mode)
    if material is not None:
        node.material_name = material.name
        node["bmd_material"] = material.name
    node.location = (-400.0, 0.0)
    _refresh_helper_node(node)
    return node


def _stage_indirect_effect(material, stage_index, data=None):
    if material is None:
        return None
    if data is None:
        data = bm.material_data(material) or {}
    stage_index = _int(stage_index, -1)
    for entry in bm._indirect_stages(data):
        if _int(entry.get("tev_stage", -1), -1) == stage_index:
            return entry
    return None


def _indirect_map_source_for_effect(tree, effect_node):
    if tree is None or effect_node is None:
        return None
    for link in tree.links:
        try:
            if (link.to_node.name == effect_node.name
                    and link.to_socket.name == "Ind Map"
                    and link.from_node.bl_idname == "BMDTevIndirectMap"
                    and link.from_socket.name == "Ind Map"):
                return link.from_node
        except Exception:
            continue
    return None


def _indirect_matrix_source_for_effect(tree, effect_node):
    if tree is None or effect_node is None:
        return None
    for link in tree.links:
        try:
            if (link.to_node.name == effect_node.name
                    and link.to_socket.name == "Ind Matrix"
                    and link.from_node.bl_idname == "BMDTevIndirectMatrix"
                    and link.from_socket.name == "Ind Matrix"):
                return link.from_node
        except Exception:
            continue
    return None


def _sync_indirect_nodes_for_stage(tree, material, stage_index):
    """Create/remove/rewire the three Indirect helpers for one TEV stage."""
    if tree is None or material is None:
        return False
    stage_index = _int(stage_index, -1)
    if stage_index < 0:
        return False
    data = bm.material_data(material) or {}
    entry = _stage_indirect_effect(material, stage_index, data)
    targets = _indirect_effect_targets(tree, stage_index)
    candidates = [
        node for node in tree.nodes
        if node.bl_idname == "BMDTevIndirectEffect"
        and (_int(getattr(node, "stage", -1), -1) == stage_index
             or stage_index in _indirect_effect_stages(tree, node))]
    changed = False
    if entry is None and targets:
        # A disconnected Map/Matrix pin means None for the Effect.  Keep the
        # still-attached Effect node so those pins can be reconnected.
        keep = [
            node for node in candidates
            if _indirect_effect_is_attached(tree, node)
            and (_indirect_map_source_for_effect(tree, node) is None
                 or _indirect_matrix_source_for_effect(tree, node) is None)]
        if keep:
            for node in keep:
                _refresh_helper_node(node)
            candidates = [node for node in candidates if node not in keep]
    if entry is None or not targets:
        # Changing a Texture Input to another source detaches its Indirect
        # Effect instead of deleting it.  Keep the helper nodes in the editor
        # so the user can switch the Input back to Texture and reconnect the
        # Effect manually; disabling the TEV stage is handled below.
        for node in candidates:
            try:
                for link in list(tree.links):
                    if (link.from_node == node
                            and link.from_socket.name == "Indirect Effect"):
                        tree.links.remove(link)
                        changed = True
            except Exception:
                continue
        for node in list(tree.nodes):
            if node.bl_idname not in {"BMDTevIndirectMap",
                                      "BMDTevIndirectMatrix"}:
                continue
            if any(socket.links for socket in node.outputs):
                continue
            if _int(getattr(node, "stage", -1), -1) < 0:
                continue
            try:
                tree.nodes.remove(node)
                changed = True
            except Exception:
                pass
        if (material is not None and not _BUILDING
                and (changed or entry is not None)):
            try:
                _absorb_indirect_node_edits(tree, _tree_model(tree), material)
            except Exception:
                pass
        return changed
    map_slot = max(0, min(3, _int(entry.get("stage_slot", 0), 0)))
    matrix_id = max(1, min(3, _int(entry.get("matrix", 1), 1)))
    matrix_mode = bc.normalize_indirect_matrix_mode(
        entry.get("matrix_mode", "OFFSET"))
    raw_matrix_id = _int(entry.get("matrix_id", 0), 0)
    if bc.indirect_matrix_is_active(raw_matrix_id):
        matrix_id = bc.indirect_matrix_slot(raw_matrix_id, matrix_id)
        matrix_mode = bc.indirect_matrix_mode(raw_matrix_id)
    effect_node = next(
        (node for node in candidates
         if _indirect_effect_is_attached(tree, node)), None)
    if effect_node is None and candidates:
        effect_node = candidates[0]
    if effect_node is None:
        detached = sorted(
            (node for node in tree.nodes
             if node.bl_idname == "BMDTevIndirectEffect"
             and _int(getattr(node, "stage", -1), -1) < 0
             and not any(socket.links for socket in node.outputs)),
            key=lambda node: node.name)
        if detached:
            effect_node = detached[0]
    if effect_node is None:
        effect_node = _new_indirect_effect_node(tree, material, stage_index)
        changed = True
    else:
        if _int(getattr(effect_node, "stage", -1), -1) != stage_index:
            effect_node.stage = stage_index
            changed = True
    for node in candidates:
        if node is effect_node:
            continue
        try:
            tree.nodes.remove(node)
            changed = True
        except Exception:
            pass

    map_node = _indirect_map_source_for_effect(tree, effect_node)
    if map_node is None:
        map_node = next(
            (node for node in tree.nodes
             if node.bl_idname == "BMDTevIndirectMap"
             and _indirect_map_node_index(node) == map_slot
             and _int(getattr(node, "stage", -1), -1) == stage_index), None)
    if map_node is None:
        map_node = next(
            (node for node in sorted(tree.nodes, key=lambda item: item.name)
             if node.bl_idname == "BMDTevIndirectMap"
             and _indirect_map_node_index(node) == map_slot
             and _int(getattr(node, "stage", -1), -1) < 0
             and not any(socket.links for socket in node.outputs)), None)
    if map_node is None:
        map_node = _new_indirect_map_node(
            tree, material, stage_index, map_slot)
        changed = True
    else:
        if _indirect_map_node_index(map_node) != map_slot:
            map_node.map_index = map_slot
            changed = True
        linked = set()
        for link in tree.links:
            if (link.from_node == map_node
                    and link.from_socket.name == "Ind Map"
                    and link.to_node.bl_idname == "BMDTevIndirectEffect"):
                linked.add(_indirect_effect_node_stage(link.to_node))
        linked.discard(-1)
        linked.add(stage_index)
        desired_stage = min(linked)
        if _int(getattr(map_node, "stage", -1), -1) != desired_stage:
            map_node.stage = desired_stage
            changed = True
    if not any(link.from_node == map_node
               and link.from_socket.name == "Ind Map"
               and link.to_node == effect_node
               and link.to_socket.name == "Ind Map"
               for link in tree.links):
        tree.links.new(map_node.outputs["Ind Map"], effect_node.inputs["Ind Map"])
        changed = True

    matrix_node = _indirect_matrix_source_for_effect(tree, effect_node)
    if matrix_node is None:
        matrix_node = next(
            (node for node in tree.nodes
             if node.bl_idname == "BMDTevIndirectMatrix"
             and _indirect_matrix_node_index(node) == matrix_id
             and _int(getattr(node, "stage", -1), -1) == stage_index), None)
    if matrix_node is None:
        matrix_node = next(
            (node for node in sorted(tree.nodes, key=lambda item: item.name)
             if node.bl_idname == "BMDTevIndirectMatrix"
             and _indirect_matrix_node_index(node) == matrix_id
             and _int(getattr(node, "stage", -1), -1) < 0
             and not any(socket.links for socket in node.outputs)), None)
    if matrix_node is None:
        matrix_node = _new_indirect_matrix_node(
            tree, material, stage_index, matrix_id, matrix_mode)
        changed = True
    else:
        if _indirect_matrix_node_index(matrix_node) != matrix_id:
            matrix_node.matrix_index = matrix_id
            changed = True
        if _set_indirect_matrix_node_mode(matrix_node, matrix_mode):
            changed = True
        linked = set()
        for link in tree.links:
            if (link.from_node == matrix_node
                    and link.from_socket.name == "Ind Matrix"
                    and link.to_node.bl_idname == "BMDTevIndirectEffect"):
                linked.add(_indirect_effect_node_stage(link.to_node))
        linked.discard(-1)
        linked.add(stage_index)
        desired_stage = min(linked)
        if _int(getattr(matrix_node, "stage", -1), -1) != desired_stage:
            matrix_node.stage = desired_stage
            changed = True
    if not any(link.from_node == matrix_node
               and link.from_socket.name == "Ind Matrix"
               and link.to_node == effect_node
               and link.to_socket.name == "Ind Matrix"
               for link in tree.links):
        tree.links.new(matrix_node.outputs["Ind Matrix"],
                       effect_node.inputs["Ind Matrix"])
        changed = True

    if _link_indirect_effect_to_stage(tree, effect_node, stage_index):
        changed = True
    for node in (effect_node, map_node, matrix_node):
        _refresh_helper_node(node)
    return changed


def _stage_frame_for_index(tree, stage_index):
    stage_index = _int(stage_index, -1)
    if tree is None or stage_index < 0:
        return None
    for item in getattr(tree, "nodes", ()):
        if (item.type == "FRAME"
                and _int(item.get("bmd_tev_stage", -1), -1) == stage_index):
            return item
    return None


def _stage_member_index(node):
    """TEV Stage index owning a generated stage member or register pin."""
    if node is None:
        return -1
    if _is_register_reroute(node):
        return _int(node.get("bmd_register_stage", -1), -1)
    return _int(getattr(node, "stage", -1), -1)


_STAGE_MUTE_COLOR_PROP = "bmd_mute_color"
_STAGE_MUTE_ALPHA_PROP = "bmd_mute_alpha"
_STAGE_MUTE_USED_PROP = "bmd_mute_used"
_TREE_UPDATE_ACTIVE = False
_MUTE_TRACE_REFRESH = set()
_MUTE_FLUSH_PENDING = False


def _branch_lane(node):
    """Return COLOR/ALPHA for one branch node of a TEV Stage, else None."""
    if node is None or getattr(node, "type", "") == "FRAME":
        return None
    idname = str(getattr(node, "bl_idname", "") or "")
    if _is_register_reroute(node) or _is_stage_helper_node(node):
        return None
    if not (_is_input_node(node) or idname in _MATH_IDNAMES
            or idname in {"BMDTevColorOut", "BMDTevAlphaOut"}):
        return None
    lane = str(getattr(node, "lane", "") or "").upper()
    if lane == "ALPHA" or idname == "BMDTevAlphaOut":
        return "ALPHA"
    if lane == "COLOR" or idname == "BMDTevColorOut":
        return "COLOR"
    return None


def _frame_branch_muted(frame, lane):
    if frame is None:
        return False
    prop = (_STAGE_MUTE_COLOR_PROP if lane == "COLOR"
            else _STAGE_MUTE_ALPHA_PROP)
    return bool(_int(frame.get(prop, 0), 0))


def _apply_stage_frame_color(frame):
    if frame is None or getattr(frame, "type", "") != "FRAME":
        return
    muted = (_frame_branch_muted(frame, "COLOR")
             and _frame_branch_muted(frame, "ALPHA"))
    try:
        if muted:
            frame.use_custom_color = False
        else:
            frame.use_custom_color = True
            frame.color = TREE_COLOR
    except Exception:
        pass


def _apply_stage_mute_state(frame, color_muted, alpha_muted, tree=None):
    """Store one Stage's branch mute flags and mirror them on its nodes."""
    if frame is None or getattr(frame, "type", "") != "FRAME":
        return False
    old_color = _frame_branch_muted(frame, "COLOR")
    old_alpha = _frame_branch_muted(frame, "ALPHA")
    color_muted = bool(color_muted)
    alpha_muted = bool(alpha_muted)
    tree = tree or getattr(frame, "id_data", None)
    try:
        frame[_STAGE_MUTE_COLOR_PROP] = 1 if color_muted else 0
        frame[_STAGE_MUTE_ALPHA_PROP] = 1 if alpha_muted else 0
    except Exception:
        pass
    if tree is not None:
        for node in tree.nodes:
            if node.parent != frame:
                continue
            lane = _branch_lane(node)
            if lane == "COLOR":
                desired = color_muted
            elif lane == "ALPHA":
                desired = alpha_muted
            else:
                continue
            try:
                if bool(node.mute) != desired:
                    node.mute = desired
            except Exception:
                pass
    both = bool(color_muted and alpha_muted)
    try:
        if bool(frame.mute) != both:
            frame.mute = both
    except Exception:
        pass
    _apply_stage_frame_color(frame)
    return old_color != color_muted or old_alpha != alpha_muted


def _sync_stage_mute_from_tree(tree):
    """Propagate native node/frame Mute toggles across Stage branches."""
    if (tree is None or _BUILDING or _REPAIRING or _IN_TREE_UPDATE
            or _undo_active() or _LIFECYCLE_SUSPENDED):
        return False
    changed_stages = set()
    any_used = bool(tree.get(_STAGE_MUTE_USED_PROP, 0))
    with _suppress_tree_updates():
        for frame in _stage_frames(tree):
            stage = _int(frame.get("bmd_tev_stage", -1), -1)
            old_color = _frame_branch_muted(frame, "COLOR")
            old_alpha = _frame_branch_muted(frame, "ALPHA")
            color_muted = old_color
            alpha_muted = old_alpha
            by_lane = {"COLOR": [], "ALPHA": []}
            for node in tree.nodes:
                if node.parent != frame:
                    continue
                lane = _branch_lane(node)
                if lane is not None:
                    by_lane[lane].append(node)
            for lane in ("COLOR", "ALPHA"):
                canonical = old_color if lane == "COLOR" else old_alpha
                nodes = by_lane[lane]
                mismatched = [n for n in nodes
                              if bool(n.mute) != canonical]
                if mismatched:
                    new_value = bool(mismatched[0].mute)
                    if lane == "COLOR":
                        color_muted = new_value
                    else:
                        alpha_muted = new_value
            frame_changed = bool(frame.mute) != bool(old_color and old_alpha)
            if frame_changed:
                if bool(frame.mute):
                    color_muted = True
                    alpha_muted = True
                else:
                    color_muted = False
                    alpha_muted = False
            if color_muted != old_color or alpha_muted != old_alpha:
                changed_stages.add(stage)
                any_used = True
            _apply_stage_mute_state(frame, color_muted, alpha_muted, tree)
        if any_used:
            try:
                tree[_STAGE_MUTE_USED_PROP] = 1
            except Exception:
                pass
    if changed_stages:
        # Rebuild register traces immediately for the new Mute state so an
        # already-shown Stage Connections view never keeps stale links/pins.
        try:
            _snapshot_structure(tree)
            if _TREE_UPDATE_ACTIVE:
                _MUTE_TRACE_REFRESH.add(str(tree.name))
                _schedule_mute_trace_flush()
            tree.update_tag()
            bm._tag_redraw_all()
        except Exception:
            pass
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is not None:
            try:
                bm._PREVIEW_DEFERRED = True
                bm._note_mute_preview_material(material)
                bm._queue_preview_job(
                    material, "mute", tuple(sorted(changed_stages)))
            except Exception:
                pass
            try:
                _request_structure_guard()
            except Exception:
                pass
    if (not _TREE_UPDATE_ACTIVE
            and str(getattr(tree, "name", "")) in _MUTE_TRACE_REFRESH):
        flush_mute_trace_refresh()
    return bool(changed_stages)


def flush_mute_trace_refresh():
    """Apply deferred mute pin visibility outside Blender's tree.update.

    Output socket ``hide`` writes are ignored while a NodeTree.update callback
    is running, so the link rebuild happens immediately there and the socket
    visibility is re-applied from the next timer tick afterwards.
    """
    changed = False
    for name in list(_MUTE_TRACE_REFRESH):
        _MUTE_TRACE_REFRESH.discard(name)
        tree = bpy.data.node_groups.get(name)
        if (tree is None
                or str(getattr(tree, "bl_idname", "")) != TREE_IDNAME):
            continue
        try:
            if _sync_register_links(tree):
                changed = True
        except Exception:
            pass
    return changed


def _mute_trace_flush_timer():
    """Flush deferred pin visibility on the next event-loop tick (0 ms)."""
    global _MUTE_FLUSH_PENDING
    if _LIFECYCLE_SUSPENDED:
        _MUTE_FLUSH_PENDING = False
        return None
    if _BUILDING or _REPAIRING or _undo_active():
        return 0.02
    _MUTE_FLUSH_PENDING = False
    had_pending = bool(_MUTE_TRACE_REFRESH)
    changed = flush_mute_trace_refresh()
    if had_pending or changed:
        try:
            bm._tag_redraw_all()
        except Exception:
            pass
    return None


def _schedule_mute_trace_flush():
    global _MUTE_FLUSH_PENDING
    if _MUTE_FLUSH_PENDING:
        return
    try:
        _MUTE_FLUSH_PENDING = True
        bpy.app.timers.register(
            _mute_trace_flush_timer, first_interval=0.0)
    except Exception:
        _MUTE_FLUSH_PENDING = False


def _stage_branch_mute_map(tree):
    """Effective ``{stage: (color_muted, alpha_muted)}`` without editing.

    Mirrors ``_sync_stage_mute_from_tree`` so trace/band calculations see
    native node/frame Mute toggles immediately, even before the next sync.
    """
    result = {}
    if tree is None:
        return result
    for frame in _stage_frames(tree):
        stage = _int(frame.get("bmd_tev_stage", -1), -1)
        if stage < 0:
            continue
        old_color = _frame_branch_muted(frame, "COLOR")
        old_alpha = _frame_branch_muted(frame, "ALPHA")
        color_muted = old_color
        alpha_muted = old_alpha
        by_lane = {"COLOR": [], "ALPHA": []}
        for node in getattr(tree, "nodes", ()):
            if node.parent != frame:
                continue
            lane = _branch_lane(node)
            if lane is not None:
                by_lane[lane].append(node)
        for lane in ("COLOR", "ALPHA"):
            canonical = old_color if lane == "COLOR" else old_alpha
            nodes = by_lane[lane]
            mismatched = [node for node in nodes
                          if bool(node.mute) != bool(canonical)]
            if mismatched:
                value = bool(mismatched[0].mute)
                if lane == "COLOR":
                    color_muted = value
                else:
                    alpha_muted = value
        frame_changed = bool(frame.mute) != bool(old_color and old_alpha)
        if frame_changed:
            color_muted = bool(frame.mute)
            alpha_muted = bool(frame.mute)
        result[stage] = (bool(color_muted), bool(alpha_muted))
    return result


def _is_stage_member_node(node):
    """Generated nodes that belong to a TEV Stage frame, or its helpers."""
    if node is None:
        return False
    if _is_register_reroute(node):
        return _int(node.get("bmd_register_stage", -1), -1) >= 0
    if _is_stage_helper_node(node) or _is_input_node(node):
        return True
    if node.bl_idname in _MATH_IDNAMES:
        return True
    return node.bl_idname in {BMDTevColorOut.bl_idname, BMDTevAlphaOut.bl_idname}


def _helper_expected_frame(node):
    if not _is_stage_member_node(node):
        return None, False
    tree = getattr(node, "id_data", None)
    stage = _stage_member_index(node)
    frame = _stage_frame_for_index(tree, stage) if stage >= 0 else None
    return frame, True


def _helper_parent_is_invalid(node):
    frame, is_helper = _helper_expected_frame(node)
    return bool(is_helper and node.parent != frame)


def _enforce_helper_frame_parents(tree):
    """Keep stage members in their frames and detached helpers outside."""
    if tree is None:
        return False
    changed = False
    for node in list(getattr(tree, "nodes", ())):
        if not _helper_parent_is_invalid(node):
            continue
        if _sync_helper_frame_parent(node):
            changed = True
    return changed


def _sync_helper_frame_parent(node):
    """Keep a stage member in its frame, or a detached helper outside frames."""
    if not _is_stage_member_node(node):
        return False
    tree = getattr(node, "id_data", None)
    stage = _stage_member_index(node)
    frame = _stage_frame_for_index(tree, stage) if stage >= 0 else None
    if node.parent == frame:
        return False
    try:
        abs_x, abs_y = _absolute_location(node)
    except Exception:
        abs_x = abs_y = None
    try:
        node.parent = frame
    except Exception:
        return False
    if abs_x is not None:
        try:
            if frame is not None:
                node.location = (float(abs_x) - float(frame.location.x),
                                 float(abs_y) - float(frame.location.y))
            else:
                node.location = (float(abs_x), float(abs_y))
        except Exception:
            pass
    return True


def _refresh_helper_node(node):
    with _suppress_tree_updates():
        return _refresh_helper_node_impl(node)


def _refresh_helper_node_impl(node):
    if not _is_stage_helper_node(node):
        return
    _sync_helper_frame_parent(node)
    material = _material_for_node(node)
    if node.bl_idname == "BMDTevTextureMatrix":
        if material is None:
            node["bmd_matrix_index"] = -1
            node["bmd_matrix_label"] = "None"
            node.label = _matrix_node_label(-1)
            return
        index = _matrix_node_index(node)
        stage = _int(getattr(node, "stage", -1), -1)
        node.label = _matrix_node_label(stage)
        node["bmd_matrix_index"] = -1 if index is None else int(index)
        node["bmd_matrix_label"] = _texture_matrix_label_for_node(node)
        return
    if node.bl_idname == "BMDTevSwapTable":
        if material is None:
            node["bmd_swap_table"] = _swap_node_index(node)
            node["bmd_swap_label"] = "None"
            node.label = _swap_node_label(-1)
            return
        stage = _int(getattr(node, "stage", -1), -1)
        index = _swap_node_index(node)
        node.label = _swap_node_label(stage)
        node["bmd_swap_table"] = int(index)
        node["bmd_swap_label"] = _swap_table_label_for_node(node)
        return
    if node.bl_idname == "BMDTevIndirectEffect":
        stage = _indirect_effect_node_stage(node)
        attached = (_indirect_effect_is_attached(getattr(node, "id_data", None),
                                                 node))
        node.label = _indirect_effect_label(stage if attached else -1)
        node["bmd_indirect_stage"] = int(stage)
        node["bmd_indirect_attached"] = 1 if attached else 0
        map_src = _indirect_map_source_for_effect(
            getattr(node, "id_data", None), node)
        matrix_src = _indirect_matrix_source_for_effect(
            getattr(node, "id_data", None), node)
        node["bmd_effect_map"] = (
            _indirect_map_node_index(map_src) if map_src is not None else -1)
        node["bmd_effect_matrix"] = (
            _indirect_matrix_node_index(matrix_src)
            if matrix_src is not None else 0)
        if material is None or stage < 0:
            return
        data = bm.material_data(material) or {}
        if data.get("indirect"):
            info = bm._indirect_info(data)
            stages = list(info.get("TevStages") or [])
            entry = (stages[stage] if 0 <= stage < len(stages) else {}) or {}
            fmt = max(0, min(3, _int(entry.get("IndTexFormat", 0), 0)))
            bias = max(0, min(7, _int(entry.get("IndTexBiasSel", 0), 0)))
            wrap_s = max(0, min(6, _int(entry.get("IndTexWrapS", 0), 0)))
            wrap_t = max(0, min(6, _int(entry.get("IndTexWrapT", 0), 0)))
            add_prev = bool(entry.get("AddPrev"))
            utc_lod = bool(entry.get("UtcLod"))
            alpha_sel = max(0, min(3, _int(entry.get("AlphaSel", 0), 0)))
        else:
            bmd = getattr(material, "bmd", None)
            item = None
            if bmd is not None:
                try:
                    item = bmd.indirect_tevs[stage]
                except Exception:
                    item = None
            if item is None:
                return
            fmt = max(0, min(3, _int(getattr(item, "format", 0), 0)))
            bias = max(0, min(7, _int(getattr(item, "bias", 0), 0)))
            wrap_s = max(0, min(6, _int(getattr(item, "wrap_s", 0), 0)))
            wrap_t = max(0, min(6, _int(getattr(item, "wrap_t", 0), 0)))
            add_prev = bool(getattr(item, "add_prev", False))
            utc_lod = bool(getattr(item, "utc_lod", False))
            alpha_sel = max(0, min(3, _int(getattr(item, "alpha_sel", 0), 0)))
        syncing = node.get("bmd_syncing")
        node["bmd_syncing"] = True
        try:
            node.format = str(fmt)
            node.bias = str(bias)
            node.wrap_s = str(wrap_s)
            node.wrap_t = str(wrap_t)
            node.add_prev = add_prev
            node.utc_lod = utc_lod
            node.alpha_sel = str(alpha_sel)
        except Exception:
            pass
        finally:
            node["bmd_syncing"] = syncing
        return
    if node.bl_idname == "BMDTevIndirectMap":
        index = _indirect_map_node_index(node)
        stage = _int(getattr(node, "stage", -1), -1)
        node.label = (f"Stage {stage} \u00b7 Indirect Map {index}"
                      if stage >= 0 else "Indirect Map")
        node["bmd_indirect_map"] = int(index)
        node["bmd_indirect_map_label"] = _indirect_map_label_for_node(node)
        if material is None:
            return
        data = bm.material_data(material) or {}
        if data.get("indirect"):
            info = bm._indirect_info(data)
            orders = list(info.get("TevOrders") or [])
            scales = list(info.get("Scales") or [])
            order = (orders[index] if 0 <= index < len(orders) else {}) or {}
            scale = (scales[index] if 0 <= index < len(scales) else {}) or {}
            texcoord = _int(order.get("TexCoord", 255), 255)
            texmap = _int(order.get("TexMap", 255), 255)
            scale_s = max(0, min(8, _int(scale.get("ScaleS", 0), 0)))
            scale_t = max(0, min(8, _int(scale.get("ScaleT", 0), 0)))
        else:
            bmd = getattr(material, "bmd", None)
            stage_rec = None
            if bmd is not None:
                try:
                    stage_rec = bmd.indirect_stages[index]
                except Exception:
                    stage_rec = None
            if stage_rec is not None:
                texcoord = _int(getattr(stage_rec, "tex_coord", 255), 255)
                texmap = _int(getattr(stage_rec, "tex_map", 255), 255)
                scale_s = max(0, min(8, _int(
                    getattr(stage_rec, "scale_s", 0), 0)))
                scale_t = max(0, min(8, _int(
                    getattr(stage_rec, "scale_t", 0), 0)))
            else:
                texcoord = 255
                texmap = 255
                scale_s = 0
                scale_t = 0
        syncing = node.get("bmd_syncing")
        node["bmd_syncing"] = True
        try:
            node.tex_coord = str(texcoord if 0 <= texcoord < 8 else 255)
            node.tex_map = str(texmap if 0 <= texmap < 8 else 255)
            node.scale_s = str(scale_s)
            node.scale_t = str(scale_t)
        except Exception:
            pass
        finally:
            node["bmd_syncing"] = syncing
        return
    if node.bl_idname == "BMDTevIndirectMatrix":
        index = _indirect_matrix_node_index(node)
        stage = _int(getattr(node, "stage", -1), -1)
        node.label = (f"Stage {stage} \u00b7 Indirect Matrix {max(0, index - 1)}"
                      if stage >= 0 else "Indirect Matrix")
        node["bmd_indirect_matrix"] = int(index)
        node["bmd_indirect_matrix_label"] = (
            _indirect_matrix_label_for_node(node))
        if material is None:
            return
        data = bm.material_data(material) or {}
        if data.get("indirect"):
            info = bm._indirect_info(data)
            matrices = list(info.get("Matrices") or [])
            entry = (matrices[index - 1]
                     if 0 <= index - 1 < len(matrices) else {}) or {}
            rows = list(entry.get("Matrix") or [])
            flat = []
            for row in range(2):
                values = list(rows[row]) if row < len(rows) else []
                values = [float(value) for value in values][:3]
                values += [0.0] * (3 - len(values))
                flat.extend(values)
            exponent = max(-16, min(15, _int(
                entry.get("Exponent", 0), 0)))
        else:
            bmd = getattr(material, "bmd", None)
            item = None
            if bmd is not None:
                try:
                    item = bmd.indirect_matrices[index - 1]
                except Exception:
                    item = None
            if item is not None:
                flat = [float(value) for value in item.matrix][:6]
                flat += [0.0] * (6 - len(flat))
                exponent = max(-16, min(15, _int(
                    getattr(item, "exponent", 0), 0)))
            else:
                flat = [0.0] * 6
                exponent = 0
        modes = []
        bmd_props = getattr(material, "bmd", None)
        linked_effects = _indirect_matrix_effect_targets(
            getattr(node, "id_data", None), node)
        for effect in sorted(linked_effects, key=lambda item: item.name):
            effect_stage = _indirect_effect_node_stage(effect)
            if effect_stage < 0:
                continue
            effect_mode = None
            if data.get("indirect"):
                stages_info = list(
                    bm._indirect_info(data).get("TevStages") or [])
                stage_entry = (stages_info[effect_stage]
                               if effect_stage < len(stages_info) else None) or {}
                raw = _int(stage_entry.get("IndTexMtxId", 0), 0)
                if bc.indirect_matrix_is_active(raw):
                    effect_mode = bc.indirect_matrix_mode(raw)
            elif bmd_props is not None:
                try:
                    prop_item = bmd_props.indirect_tevs[effect_stage]
                except Exception:
                    prop_item = None
                if prop_item is not None:
                    raw = _int(getattr(prop_item, "matrix_id", 0), 0)
                    if bc.indirect_matrix_is_active(raw):
                        effect_mode = bc.indirect_matrix_mode(raw)
            if effect_mode is not None and effect_stage == stage:
                modes.insert(0, effect_mode)
            elif effect_mode is not None:
                modes.append(effect_mode)
        syncing = bool(node.get("bmd_syncing"))
        node["bmd_syncing"] = True
        try:
            node.matrix = tuple(flat)
            node.exponent = exponent
            node.matrix_scale = str(exponent)
            node.matrix_preset = bm.indirect_matrix_preset(flat)
            if modes:
                node.matrix_mode = bc.normalize_indirect_matrix_mode(modes[0])
        except Exception:
            pass
        finally:
            node["bmd_syncing"] = syncing
        return


_KONST_TEXTS = ("1.0", "0.875", "0.75", "0.625",
                "0.5", "0.375", "0.25", "0.125")


def _konst_label(selector, alpha=False):
    selector = _int(selector, 0)
    if 0 <= selector <= 7:
        # Fixed GX constants are lane-independent; the node header already
        # says Alpha, so the value itself carries no suffix.
        return _KONST_TEXTS[selector]
    if 12 <= selector <= 31:
        # The R/G/B/A switch below the colour field shows the channel.
        return f"K{selector % 4}"
    return f"Invalid {selector}"


def _material_owner(material):
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material == material:
                return bc.target_armature(obj) or obj
    return None


def _texture_slot_image(material, texmap):
    if material is None or texmap is None or texmap < 0:
        return None
    owner = _material_owner(material)
    if owner is None:
        return None
    try:
        slots = bc.material_texture_slots(material, owner)
        index = slots[texmap] if texmap < len(slots) else None
        if index is None or index >= len(owner.bmd_texture_list):
            return None
        return owner.bmd_texture_list[index].image
    except Exception:
        return None


def _k_register_rgba(data, selector):
    """Full K-register colour for the editor's colour field."""
    selector = _int(selector, 0)
    if 0 <= selector <= 7:
        value = bm._KONST_VALUES[selector]
        component = value * 255.0
        return (component, component, component, 255.0)
    if 12 <= selector <= 31:
        index = selector % 4
        colors = data.get("kColor") or []
        if index < len(colors) and colors[index]:
            return _wrapped_color(colors[index])
        return (255.0, 255.0, 255.0, 255.0)
    return (0.0, 0.0, 0.0, 0.0)


def _k_rgb(data, selector, alpha=False):
    selector = _int(selector, 0)
    if 0 <= selector <= 7:
        value = bm._KONST_VALUES[selector]
        component = value * 255.0
        return (component, component, component,
                component if alpha else 255.0)
    if 8 <= selector <= 11:
        # Reserved GX selector values: no K register is selected.
        return (0.0, 0.0, 0.0, 0.0)
    if 12 <= selector <= 31:
        colors = data.get("kColor") or []
        index = selector % 4
        if index < len(colors) and colors[index]:
            raw = _wrapped_color(colors[index])
        else:
            raw = (255.0, 255.0, 255.0, 255.0)
        if selector < 16:
            # K[RGB] register.
            return (raw[0], raw[1], raw[2],
                    raw[3] if alpha else 255.0)
        slot = (selector - 16) // 4
        value = raw[slot]
        return (value, value, value, value if alpha else 255.0)
    return (0.0, 0.0, 0.0, 0.0)


def _tev_source_register(source_id, lane="COLOR"):
    """Return ``(register_field, register_value)`` for a register source."""
    source = str(source_id or "")
    lane = str(lane or "COLOR")
    if source == "prev":
        return "colorReg", 0
    if source == "prev_alpha":
        return "alphaReg", 0
    if source in ("c0", "c1", "c2"):
        index = int(source[1])
        field = "alphaReg" if lane == "ALPHA" else "colorReg"
        return field, index + 1
    if source in ("c0_alpha", "c1_alpha", "c2_alpha"):
        return "alphaReg", int(source[1]) + 1
    return None


def _tev_source_writer_stage(data, stage, source_id, lane="COLOR"):
    """Stage index of the last earlier stage writing this register."""
    if not isinstance(data, dict):
        return None
    target = _tev_source_register(source_id, lane)
    if target is None:
        return None
    field, register = target
    try:
        current = int(stage)
    except (TypeError, ValueError):
        return None
    writer = None
    for index, entry in bm._used_stages(data):
        if index >= current:
            break
        if not isinstance(entry, dict):
            continue
        try:
            value = int(entry.get(field, 0) or 0)
        except (TypeError, ValueError):
            value = 0
        if value == register:
            writer = index
    return writer


def _source_stage_suffix(data, stage, source_id, lane="COLOR"):
    writer = _tev_source_writer_stage(data, stage, source_id, lane)
    return f" ← Stage {writer}" if writer is not None else ""


def _source_info(material, data, stage, source_id, lane, texmap=None,
                 konst_selector=""):
    """Short label, display RGBA, TEV output RGBA, detail and image name."""
    stage = int(stage)
    values = data.get("tevColor") or []
    mat_colors = data.get("matColor") or []
    orders = data.get("tevOrder") or []
    order = orders[stage] if 0 <= stage < len(orders) else None
    texcoord = _int(order[0], 0xFF) if order else 0xFF
    if texmap is None:
        texmap = _int(order[1], 0xFF) if order and len(order) > 1 else 0xFF
    texmap = _int(texmap, 0xFF)
    image_name = ""

    if source_id in ("c0", "c1", "c2"):
        index = int(source_id[1])
        raw = (values[index] if index < len(values) and values[index]
               else [255, 255, 255, 255])
        display = _wrapped_color(raw)
        short = ("C{0} Alpha".format(index) if lane == "ALPHA"
                 else "C{0}".format(index))
        short += _source_stage_suffix(data, stage, source_id, lane)
        return (short, display, display,
                f"C{index} {_hex_color(display)}", "")
    if source_id in ("c0_alpha", "c1_alpha", "c2_alpha"):
        index = int(source_id[1])
        raw = (values[index] if index < len(values) and values[index]
               else [255, 255, 255, 255])
        display = _wrapped_color(raw)
        alpha = display[3]
        output = (alpha, alpha, alpha, alpha)
        short = f"C{index} Alpha" + _source_stage_suffix(
            data, stage, source_id, lane)
        return (short, display, output,
                f"C{index} alpha {int(alpha)}", "")
    if source_id in ("tex", "tex_alpha"):
        names = data.get("texNames") or []
        name = (names[texmap] if 0 <= texmap < len(names)
                and names[texmap] else "")
        image = _texture_slot_image(material, texmap)
        if image is not None:
            image_name = image.name
        if name:
            detail = f"TEX {texmap}: {name} / UV {texcoord}"
        elif texmap != 0xFF:
            detail = f"TEX {texmap} / UV {texcoord}"
        else:
            detail = "TEX (none)"
        white = (255, 255, 255, 255)
        if source_id == "tex_alpha":
            return "Texture Alpha", white, white, detail, image_name
        return "Texture", white, white, detail, image_name
    if source_id in ("raster", "raster_alpha"):
        color_mode, color_channel, alpha_mode, alpha_channel = (
            bm.raster_channel_sources(data, stage))
        if color_mode == "channel":
            color_raw = (mat_colors[color_channel]
                         if color_channel < len(mat_colors)
                         and mat_colors[color_channel]
                         else [255, 255, 255, 255])
        elif color_mode == "one":
            color_raw = [255, 255, 255, 255]
        else:
            color_raw = [0, 0, 0, 255]
        if alpha_mode == "channel":
            alpha_raw = (mat_colors[alpha_channel]
                         if alpha_channel < len(mat_colors)
                         and mat_colors[alpha_channel]
                         else [255, 255, 255, 255])
        elif alpha_mode == "one":
            alpha_raw = [255, 255, 255, 255]
        else:
            alpha_raw = [0, 0, 0, 0]
        color_raw = _raw_color(color_raw)
        alpha_raw = _raw_color(alpha_raw)
        display = (color_raw[0], color_raw[1], color_raw[2], alpha_raw[3])
        label = _raster_channel_label(_raster_channel_id(data, stage))
        if source_id == "raster_alpha":
            alpha = display[3]
            output = (alpha, alpha, alpha, alpha)
            return ("Raster Alpha", display, output,
                    f"{label} alpha {int(alpha)}", "")
        return ("Raster", display, display,
                f"{label} {_hex_color(display)}", "")
    if source_id == "white":
        white = (255, 255, 255, 255)
        return "One", white, white, "One 1.0", ""
    if source_id == "half":
        half = (128, 128, 128, 255)
        return "Half", half, half, "Half 0.5", ""
    if source_id == "konst":
        selector = _konst_selector_value(konst_selector)
        if selector is None:
            selector = _selector(
                data.get("kAlphaSel") if lane == "ALPHA"
                else data.get("kColorSel"), stage)
        display = _k_register_rgba(data, selector)
        output = _k_rgb(data, selector, lane == "ALPHA")
        short = "Konst Alpha" if lane == "ALPHA" else "Konst"
        return (short, display, output,
                f"KONST selector {selector} {_hex_color(output)}", "")
    if source_id in ("prev", "prev_alpha"):
        values = data.get("tevColor") or []
        raw = (values[3] if len(values) > 3 and values[3]
               else [0, 0, 0, 0])
        display = _wrapped_color(raw)
        if source_id == "prev_alpha":
            alpha = display[3]
            output = (alpha, alpha, alpha, alpha)
            short = "Prev Alpha" + _source_stage_suffix(
                data, stage, source_id, lane)
            return (short, display, output,
                    f"Prev alpha {int(alpha)}", "")
        short = "Prev" + _source_stage_suffix(
            data, stage, source_id, lane)
        return (short, display, display,
                f"Prev {_hex_color(display)}", "")
    zero = (0, 0, 0, 0)
    return "Zero", zero, zero, "Zero", ""


def _refresh_input(node, force=False, material=None, data=None):
    with _suppress_tree_updates():
        return _refresh_input_impl(node, force, material, data)


def _refresh_input_impl(node, force=False, material=None, data=None):
    _hide_input_values(node)
    if _BUILDING and not force:
        return
    if material is None or data is None:
        material_name = str(node.get("bmd_material", "") or
                            getattr(node, "material_name", ""))
        material = bpy.data.materials.get(material_name)
        data = bm.material_data(material) if material else None
    if material is None or data is None:
        return
    lane = ("ALPHA" if str(getattr(node, "lane", "COLOR")) == "ALPHA"
            else "COLOR")
    source = str(getattr(node, "source", "zero"))
    stage = _int(getattr(node, "stage", 0))
    label = str(node.get("bmd_input_label", "Input"))

    # One TevOrder supplies TexMap for the whole stage; all texture Inputs
    # read the same slot back from MAT3.
    texmap = max(0, min(7, _int(getattr(node, "texmap", 0), 0)))
    if source in {"tex", "tex_alpha"}:
        orders = data.get("tevOrder") or []
        order = orders[stage] if 0 <= stage < len(orders) else None
        if order and len(order) > 1:
            slot = _int(order[1], texmap)
            if slot != 0xFF:
                texmap = max(0, min(7, slot))

    # One kColorSel/kAlphaSel supplies Konst for the whole stage/lane.
    konst_selector = str(getattr(node, "konst_selector", ""))
    if source == "konst":
        selector = _selector(
            data.get("kAlphaSel") if lane == "ALPHA"
            else data.get("kColorSel"), stage)
        konst_selector = _konst_text(selector)
    node.texmap = texmap
    node.konst_selector = konst_selector

    short, display_raw, output_raw, detail, image_name = _source_info(
        material, data, stage, source, lane,
        texmap=texmap, konst_selector=konst_selector)
    header_short = short.split(" ← Stage ", 1)[0]
    node.label = f"{label} · {header_short}"
    node["bmd_short"] = short
    node["bmd_icon"] = _source_icon(source)
    if source == "konst":
        selector = _konst_selector_value(konst_selector)
        if selector is None:
            selector = _selector(
                data.get("kAlphaSel") if lane == "ALPHA"
                else data.get("kColorSel"), stage)
        node["bmd_konst_short"] = _konst_label(selector, lane == "ALPHA")
    else:
        node["bmd_konst_short"] = ""
    node["bmd_text"] = detail
    node["bmd_image"] = image_name
    node["bmd_show_color"] = source not in {"tex", "tex_alpha"}
    node["bmd_texmap"] = texmap
    raster_channel = 0
    channel_id = _raster_channel_id(data, stage)
    use_vertex = False
    use_ambient_vertex = False
    ambient_display = (255, 255, 255, 255)
    if source in {"raster", "raster_alpha"}:
        color_mode, color_channel, alpha_mode, _ac = (
            bm.raster_channel_sources(data, stage))
        raster_channel = color_channel
        mode = color_mode if lane == "COLOR" else alpha_mode
        if mode == "channel":
            entry = bm._color_channel_entry(data, raster_channel,
                                            lane == "ALPHA")
            use_vertex = bool(entry and len(entry) > 1
                              and int(entry[1]) == 1)
            use_ambient_vertex = bool(entry and len(entry) > 5
                                      and int(entry[5]) == 1)
            amb_colors = data.get("ambColor") or []
            amb_raw = (amb_colors[raster_channel]
                       if raster_channel < len(amb_colors)
                       and amb_colors[raster_channel]
                       else [255, 255, 255, 255])
            ambient_display = _raw_color(amb_raw)
        else:
            ambient_display = ((255, 255, 255, 255) if mode == "one"
                               else (0, 0, 0, 255))
    node["bmd_syncing"] = True
    try:
        node.raster_channel = raster_channel
        node.channel_id = channel_id
        node.use_vertex_color = use_vertex
        node.use_vertex_ambient = use_ambient_vertex
        node.preview_color = _color_field(display_raw)
        node.ambient_color = _color_field(ambient_display)
    finally:
        node["bmd_syncing"] = False
    color = tuple(value / 255.0 for value in output_raw[:4])
    try:
        if lane == "ALPHA":
            if "Alpha" in node.outputs:
                node.outputs["Alpha"].default_value = color[3]
        else:
            if "Color" in node.outputs:
                node.outputs["Color"].default_value = color
            if "Alpha" in node.outputs:
                node.outputs["Alpha"].default_value = color[3]
    except Exception:
        pass


def _node_konst_selector(node):
    """Return the KCSEL/KASEL value for this input, reading MAT3 if needed."""
    selector = _konst_selector_value(getattr(node, "konst_selector", ""))
    if selector is not None:
        return selector
    material_name = str(node.get("bmd_material", "") or
                        getattr(node, "material_name", ""))
    material = bpy.data.materials.get(material_name)
    data = bm.material_data(material) if material is not None else None
    if data is None:
        return None
    key = ("kAlphaSel" if str(getattr(node, "lane", "COLOR")) == "ALPHA"
           else "kColorSel")
    return _selector(data.get(key), _int(getattr(node, "stage", 0)))


def _konst_index_for_node(node):
    """Return the K0..K3 index used by this input, or None for other konst."""
    selector = _node_konst_selector(node)
    if selector is not None and 12 <= selector <= 31:
        return selector % 4
    return None


def _refresh_tev_inputs(tree):
    with _suppress_tree_updates():
        cache = {}
        for item in getattr(tree, "nodes", ()):
            if _is_input_node(item):
                owner = str(item.get("bmd_material", "") or
                            getattr(item, "material_name", ""))
                if owner not in cache:
                    material = bpy.data.materials.get(owner)
                    cache[owner] = (
                        material,
                        bm.material_data(material) if material else None)
                material, data = cache[owner]
                _refresh_input(item, material=material, data=data)
            elif _is_stage_helper_node(item):
                _refresh_helper_node(item)


def sync_color(material, kind, index, data=None):
    """Refresh only TEV Editor Input nodes displaying one changed colour."""
    if (material is None or _undo_active() or _REPAIRING or _BUILDING
            or _IN_TREE_UPDATE):
        return
    name = material.name
    if data is None:
        data = bm.material_data(material)
    if data is None:
        return
    kind = str(kind)
    try:
        index = int(index)
    except (TypeError, ValueError):
        return
    with _suppress_tree_updates():
        for group in bpy.data.node_groups:
            if group.bl_idname != TREE_IDNAME:
                continue
            changed = False
            for item in group.nodes:
                if not _is_input_node(item):
                    continue
                owner = str(item.get("bmd_material", "") or
                            getattr(item, "material_name", ""))
                if owner != name:
                    continue
                source = str(getattr(item, "source", "") or "")
                if kind == "tevColor":
                    if index == 3:
                        matched = source in {"prev", "prev_alpha"}
                    else:
                        matched = source in {
                            f"c{index}", f"c{index}_alpha"}
                elif kind == "matColor":
                    matched = (source in {"raster", "raster_alpha"}
                               and _int(getattr(item, "raster_channel", 0))
                               == index)
                elif kind == "kColor":
                    matched = (source == "konst"
                               and _konst_index_for_node(item) == index)
                else:
                    matched = False
                if not matched:
                    continue
                _refresh_input(item, material=material, data=data)
                changed = True
            if changed:
                try:
                    group.update_tag()
                except Exception:
                    pass


def _refresh_targeted_inputs(material, match, data=None):
    if (material is None or _undo_active() or _REPAIRING or _BUILDING
            or _IN_TREE_UPDATE):
        return
    name = material.name
    if data is None:
        data = bm.material_data(material)
    if data is None:
        return
    with _suppress_tree_updates():
        for group in bpy.data.node_groups:
            if group.bl_idname != TREE_IDNAME:
                continue
            changed = False
            for item in group.nodes:
                if not _is_input_node(item):
                    continue
                owner = str(item.get("bmd_material", "") or
                            getattr(item, "material_name", ""))
                if owner != name or not match(item):
                    continue
                _refresh_input(item, material=material, data=data)
                changed = True
            if changed:
                try:
                    group.update_tag()
                except Exception:
                    pass


def sync_raster(material, data=None):
    """Refresh only Raster/Raster Alpha Input nodes of one material."""
    _refresh_targeted_inputs(
        material,
        lambda item: str(getattr(item, "source", "")) in {
            "raster", "raster_alpha"},
        data=data)


def sync_swap_table(material, index=None, data=None):
    """Refresh only Swap Table helper nodes of one material."""
    if (material is None or _undo_active() or _REPAIRING or _BUILDING
            or _IN_TREE_UPDATE):
        return
    name = material.name
    with _suppress_tree_updates():
        for group in bpy.data.node_groups:
            if group.bl_idname != TREE_IDNAME:
                continue
            changed = False
            for item in group.nodes:
                if item.bl_idname != "BMDTevSwapTable":
                    continue
                owner = str(item.get("bmd_material", "") or
                            getattr(item, "material_name", ""))
                if owner != name:
                    continue
                if index is not None:
                    try:
                        table = _swap_node_index(item)
                    except Exception:
                        table = None
                    if table is not None and int(table) != int(index):
                        # A stage may still reference the edited table via a
                        # shared placement; refreshing is cheap, so keep it.
                        pass
                _refresh_helper_node(item)
                changed = True
            if changed:
                try:
                    group.update_tag()
                except Exception:
                    pass


def sync_texture_matrix(material, index=None, data=None):
    """Refresh only Texture Matrix helper nodes of one material."""
    if (material is None or _undo_active() or _REPAIRING or _BUILDING
            or _IN_TREE_UPDATE):
        return
    name = material.name
    with _suppress_tree_updates():
        for group in bpy.data.node_groups:
            if group.bl_idname != TREE_IDNAME:
                continue
            changed = False
            for item in group.nodes:
                if item.bl_idname != "BMDTevTextureMatrix":
                    continue
                owner = str(item.get("bmd_material", "") or
                            getattr(item, "material_name", ""))
                if owner != name:
                    continue
                _refresh_helper_node(item)
                changed = True
            if changed:
                try:
                    group.update_tag()
                except Exception:
                    pass


def sync_material(material):
    """Refresh open TEV Editor trees after a MAT3/BMD Material edit."""
    if (material is None or _undo_active() or _REPAIRING or _BUILDING
            or _IN_TREE_UPDATE):
        return
    with _suppress_tree_updates():
        _sync_material_impl(material)


def _sync_material_impl(material):
    if material is None or _undo_active() or _REPAIRING or _BUILDING:
        return
    name = material.name
    data = bm.material_data(material)
    swap_visible = {row[0] for row in bm.swap_table_parameters(material)}
    indirect_maps = {row[0] for row in bm.indirect_map_parameters(material)}
    indirect_matrices = {
        row[0] for row in bm.indirect_matrix_parameters(material)}
    for group in bpy.data.node_groups:
        if group.bl_idname != TREE_IDNAME:
            continue
        for item in group.nodes:
            _apply_node_color(item)
            if not (_is_input_node(item) or _is_stage_helper_node(item)):
                continue
            owner = str(item.get("bmd_material", "") or
                        getattr(item, "material_name", ""))
            if owner != name:
                continue
            if _is_input_node(item):
                _refresh_input(item, material=material, data=data)
            else:
                if item.bl_idname == "BMDTevTextureMatrix":
                    if _matrix_node_is_attached(group, item):
                        stage = _int(getattr(item, "stage", 0), 0)
                        index = _stage_matrix_index(material, stage)
                        target = -1 if index is None else int(index)
                        if _int(getattr(item, "matrix_index", -1), -1) != target:
                            item.matrix_index = target
                    else:
                        index = _matrix_node_index(item)
                        if (index is not None and data is not None
                                and not bm._matrix_has_data(data, index)):
                            item.matrix_index = -1
                elif _is_swap_table_node(item):
                    index = _swap_node_index(item)
                    if index not in swap_visible:
                        item.table_index = 0
                    values = {
                        bm.stage_swap_table_index(material, stage, side)
                        for stage, sides in _swap_node_sides(group, item).items()
                        for side in sides}
                    values.discard(None)
                    if len(values) == 1:
                        target = int(next(iter(values)))
                        if _swap_node_index(item) != target:
                            item.table_index = target
                elif item.bl_idname == "BMDTevIndirectMap":
                    if _indirect_map_node_index(item) not in indirect_maps:
                        item.map_index = 0
                elif item.bl_idname == "BMDTevIndirectMatrix":
                    if (_indirect_matrix_node_index(item)
                            not in indirect_matrices):
                        item.matrix_index = 1
                _refresh_helper_node(item)
        try:
            group.update_tag()
        except Exception:
            pass


def _tev_indirect_alpha_items(self, context):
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


def _finish_indirect_node_edit(node, material):
    if not bm.write_indirect_props(material):
        _refresh_helper_node(node)
        return False
    try:
        bm.update_indirect_preview(material)
    except Exception:
        pass
    return True


def _tev_indirect_effect_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    stage = _indirect_effect_node_stage(self)
    if stage < 0:
        return
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None or stage >= len(bmd.indirect_tevs):
        return
    item = bmd.indirect_tevs[stage]
    bm.begin_sync()
    try:
        item.format = str(self.format)
        item.bias = str(self.bias)
        item.wrap_s = str(self.wrap_s)
        item.wrap_t = str(self.wrap_t)
        item.add_prev = bool(self.add_prev)
        item.utc_lod = bool(self.utc_lod)
        item.alpha_sel = str(self.alpha_sel)
    finally:
        bm.end_sync()
    _finish_indirect_node_edit(self, material)


def _tev_indirect_map_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    index = _indirect_map_node_index(self)
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None or index >= len(bmd.indirect_stages):
        return
    stage = bmd.indirect_stages[index]
    bm.begin_sync()
    try:
        stage.tex_coord = str(self.tex_coord)
        stage.tex_map = str(self.tex_map)
        stage.scale_s = str(self.scale_s)
        stage.scale_t = str(self.scale_t)
    finally:
        bm.end_sync()
    _finish_indirect_node_edit(self, material)


def _tev_indirect_matrix_write(self, material, index):
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None or not (1 <= index <= len(bmd.indirect_matrices)):
        return False
    item = bmd.indirect_matrices[index - 1]
    bm.begin_sync()
    try:
        values = [float(value) for value in self.matrix][:6]
        values += [0.0] * (6 - len(values))
        item.matrix = tuple(values)
        item.exponent = max(-16, min(15, int(self.exponent)))
        item.matrix_scale = str(item.exponent)
        item.matrix_preset = str(self.matrix_preset)
    finally:
        bm.end_sync()
    return _finish_indirect_node_edit(self, material)


def _tev_indirect_matrix_values_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    preset = bm.indirect_matrix_preset(self.matrix)
    if str(self.matrix_preset) != preset:
        syncing = self.get("bmd_syncing")
        self["bmd_syncing"] = True
        try:
            self.matrix_preset = preset
        finally:
            self["bmd_syncing"] = syncing
    index = _indirect_matrix_node_index(self)
    _tev_indirect_matrix_write(self, material, index)


def _tev_indirect_matrix_preset_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    preset = str(self.matrix_preset)
    shape = bm.INDIRECT_MATRIX_PRESETS.get(preset)
    index = _indirect_matrix_node_index(self)
    bmd = bm._ensure_indirect_collections(material)
    if shape is not None and bmd is not None and 1 <= index <= 3:
        exponent = max(-16, min(15, int(bmd.indirect_matrices[index - 1].exponent)))
        scale = 2.0 ** exponent
        a, b, c, d = shape
        values = (a / scale, b / scale, 0.0,
                  c / scale, d / scale, 0.0)
        syncing = self.get("bmd_syncing")
        self["bmd_syncing"] = True
        try:
            self.matrix = values
        finally:
            self["bmd_syncing"] = syncing
    _tev_indirect_matrix_write(self, material, index)


def _tev_indirect_matrix_scale_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    exponent = max(-16, min(15, _int(self.matrix_scale, 0)))
    syncing = self.get("bmd_syncing")
    self["bmd_syncing"] = True
    try:
        self.exponent = exponent
        self.matrix_preset = bm.indirect_matrix_preset(self.matrix)
    finally:
        self["bmd_syncing"] = syncing
    index = _indirect_matrix_node_index(self)
    _tev_indirect_matrix_write(self, material, index)


def _tev_indirect_matrix_mode_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _material_for_node(self)
    if material is None:
        return
    mode = bc.normalize_indirect_matrix_mode(self.matrix_mode)
    tree = self.id_data
    changed = _apply_indirect_matrix_mode_to_effects(
        tree, material, self, mode)
    if not changed:
        _refresh_helper_node(self)
    try:
        _snapshot_structure(tree)
    except Exception:
        pass


def _tev_input_color_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    source = str(getattr(self, "source", ""))
    lane = str(getattr(self, "lane", "COLOR"))
    material_name = str(self.get("bmd_material", "") or
                        getattr(self, "material_name", ""))
    material = bpy.data.materials.get(material_name)
    if material is None:
        return
    color = tuple(self.preview_color)
    if source == "konst":
        index = _konst_index_for_node(self)
        if index is None:
            return
        changed = write_tev_color_component(
            material, "kColor", index, color)
    elif source in {"c0", "c1", "c2",
                    "c0_alpha", "c1_alpha", "c2_alpha"}:
        index = int(source[1])
        changed = write_tev_color_component(
            material, "tevColor", index, color)
    elif source in {"prev", "prev_alpha"}:
        changed = write_tev_color_component(
            material, "tevColor", 3, color)
    elif source in {"raster", "raster_alpha"}:
        data = bm.material_data(material)
        if data is None:
            return
        color_mode, color_channel, alpha_mode, _ac = (
            bm.raster_channel_sources(data, _int(getattr(self, "stage", 0))))
        mode = color_mode if lane == "COLOR" else alpha_mode
        if mode != "channel":
            return
        changed = write_tev_color_component(
            material, "matColor", color_channel, color)
    else:
        return
    if changed:
        material = bpy.data.materials.get(material_name)
        if source in {"raster", "raster_alpha"}:
            sync_raster(material, data=bm.material_data(material))


def _tev_ambient_color_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    source = str(getattr(self, "source", ""))
    if source not in {"raster", "raster_alpha"}:
        return
    material_name = str(self.get("bmd_material", "") or
                        getattr(self, "material_name", ""))
    material = bpy.data.materials.get(material_name)
    if material is None:
        return
    data = bm.material_data(material)
    if data is None:
        return
    lane = str(getattr(self, "lane", "COLOR"))
    color_mode, color_channel, alpha_mode, _ac = (
        bm.raster_channel_sources(data, _int(getattr(self, "stage", 0))))
    mode = color_mode if lane == "COLOR" else alpha_mode
    if mode != "channel":
        return
    channel = color_channel
    if write_ambient_component(
            material, channel, tuple(self.ambient_color)):
        sync_raster(material, data=bm.material_data(material))


def _tev_vertex_color_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    if str(getattr(self, "source", "")) not in {"raster", "raster_alpha"}:
        return
    material_name = str(self.get("bmd_material", "") or
                        getattr(self, "material_name", ""))
    material = bpy.data.materials.get(material_name)
    if material is None:
        return
    lane = str(getattr(self, "lane", "COLOR"))
    data = bm.material_data(material)
    if data is not None:
        color_mode, _cc, alpha_mode, _ac = bm.raster_channel_sources(
            data, _int(getattr(self, "stage", 0)))
        if (color_mode if lane == "COLOR" else alpha_mode) != "channel":
            return
    if not set_color_channel_source(
            material, int(getattr(self, "raster_channel", 0)),
            lane == "ALPHA", bool(self.use_vertex_color)):
        return
    sync_raster(material, data=bm.material_data(material))


def _tev_vertex_ambient_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    if str(getattr(self, "source", "")) not in {"raster", "raster_alpha"}:
        return
    material_name = str(self.get("bmd_material", "") or
                        getattr(self, "material_name", ""))
    material = bpy.data.materials.get(material_name)
    if material is None:
        return
    lane = str(getattr(self, "lane", "COLOR"))
    data = bm.material_data(material)
    if data is not None:
        color_mode, _cc, alpha_mode, _ac = bm.raster_channel_sources(
            data, _int(getattr(self, "stage", 0)))
        if (color_mode if lane == "COLOR" else alpha_mode) != "channel":
            return
    if not set_color_channel_ambient_source(
            material, int(getattr(self, "raster_channel", 0)),
            lane == "ALPHA", bool(self.use_vertex_ambient)):
        return
    sync_raster(material, data=bm.material_data(material))


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def _tev_show_stage_connections_updated(self, context):
    if _BUILDING or _REPAIRING or _undo_active():
        return
    try:
        _snapshot_structure(self)
        self.update_tag()
    except Exception:
        pass
    try:
        bm._tag_redraw_all()
    except Exception:
        pass


class BMDTevTree(NodeTree):
    bl_idname = TREE_IDNAME
    bl_label = "BMD TEV Stage Editor"
    bl_icon = "NODETREE"
    bl_description = "TEV Stage Editor"

    show_stage_connections: BoolProperty(
        name="Show Stage Connections",
        description="Show TEV Stage connection traces",
        default=False,
        options=set(),
        update=_tev_show_stage_connections_updated)

    def update(self):
        global _TREE_UPDATE_ACTIVE
        previous_update = _TREE_UPDATE_ACTIVE
        _TREE_UPDATE_ACTIVE = True
        try:
            if not (_BUILDING or _IN_TREE_UPDATE or _REPAIRING
                    or _undo_active()):
                _sync_stage_mute_from_tree(self)
            _sync_material_from_tree_update(self)
        finally:
            _TREE_UPDATE_ACTIVE = previous_update


def _tev_color_field_param(node, field="preview"):
    """Return ``(material, kind, index)`` for one TEV input color field."""
    material = _material_for_node(node)
    if material is None:
        return None
    source = str(getattr(node, "source", ""))
    if field == "ambient":
        if source in {"raster", "raster_alpha"}:
            channel = max(0, min(1, _int(getattr(node, "raster_channel", 0), 0)))
            return material, "ambColor", channel
        return None
    if source in {"raster", "raster_alpha"}:
        channel = max(0, min(1, _int(getattr(node, "raster_channel", 0), 0)))
        return material, "matColor", channel
    if source in {"c0", "c1", "c2",
                  "c0_alpha", "c1_alpha", "c2_alpha"}:
        return material, "tevColor", int(source[1])
    if source in {"prev", "prev_alpha"}:
        return material, "tevColor", 3
    if source == "konst":
        index = _konst_index_for_node(node)
        if index is None:
            return None
        return material, "kColor", int(index)
    return None


def _tev_raw_color_target(node):
    """``(kind, index)`` of a TEV Input color field that has raw MAT3 values."""
    source = str(getattr(node, "source", ""))
    if source in {"c0", "c1", "c2",
                  "c0_alpha", "c1_alpha", "c2_alpha"}:
        return "tevColor", int(source[1])
    if source in {"prev", "prev_alpha"}:
        return "tevColor", 3
    if source == "konst":
        index = _konst_index_for_node(node)
        if index is not None:
            return "kColor", int(index)
    return None


def _draw_tev_color_ops(layout, node, field="preview"):
    target = _tev_color_field_param(node, field)
    if target is None:
        return
    material, kind, index = target
    try:
        clipboard = bpy.context.window_manager.clipboard or ""
    except Exception:
        clipboard = ""
    copy_cell = layout.row(align=True)
    copy_op = copy_cell.operator(
        "bmd.shader_value_copy", text="", icon="COPYDOWN")
    copy_op.material_name = material.name
    copy_op.kind = kind
    copy_op.index = int(index)
    paste_cell = layout.row(align=True)
    paste_cell.enabled = bm.shader_clipboard_matches(kind, clipboard)
    paste_op = paste_cell.operator(
        "bmd.shader_value_paste", text="", icon="PASTEDOWN")
    paste_op.material_name = material.name
    paste_op.kind = kind
    paste_op.index = int(index)
    reset_cell = layout.row(align=True)
    reset_cell.enabled = not bm.shader_parameter_is_default(
        material, kind, int(index))
    reset_op = reset_cell.operator(
        "bmd.shader_param_reset", text="", icon="LOOP_BACK")
    reset_op.material_name = material.name
    reset_op.kind = kind
    reset_op.index = int(index)


class BMDTevInput(Node):
    bl_idname = "BMDTevInput"
    bl_label = "TEV Input"
    bl_icon = "NONE"

    lane: EnumProperty(
        name="Lane", items=(("COLOR", "Color", ""),
                            ("ALPHA", "Alpha", "")),
        default="COLOR", options={"HIDDEN"})
    stage: IntProperty(name="Stage", default=0, min=0, max=15,
                       options={"HIDDEN"})
    slot: IntProperty(name="Slot", default=0, min=0, max=3,
                      options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    source: StringProperty(name="Source", default="zero", options=set())
    texmap: IntProperty(name="Texture", default=0, min=0, max=7,
                        options=set())
    konst_selector: StringProperty(name="Konst", default="", options=set())
    raster_channel: IntProperty(name="Raster Color", default=0, min=0, max=1,
                                options=set())
    channel_id: IntProperty(name="ChannelId", default=4, min=0, max=255,
                            options=set())
    use_vertex_color: BoolProperty(
        name="Use Vertex Color", default=False,
        update=_tev_vertex_color_updated, options=set())
    use_vertex_ambient: BoolProperty(
        name="Use Vertex Ambient", default=False,
        update=_tev_vertex_ambient_updated, options=set())
    preview_color: FloatVectorProperty(
        name="Color", size=4, subtype="COLOR",
        min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_tev_input_color_updated, options=set())
    ambient_color: FloatVectorProperty(
        name="Ambient Color", size=4, subtype="COLOR",
        min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        update=_tev_ambient_color_updated, options=set())

    def init(self, context):
        self.outputs.new("NodeSocketColor", "Color")
        self.outputs.new("NodeSocketFloat", "Alpha")

    def draw_buttons(self, context, layout):
        short = str(self.get("bmd_short", "Source"))
        icon = str(self.get("bmd_icon", _source_icon(self.source)))
        layout.context_pointer_set("bmd_tev_input", self)
        layout.menu("BMD_MT_tev_input_source", text=short, icon=icon)
        if self.source in {"tex", "tex_alpha"}:
            slot, texture_index, texture_image, texture_label, missing = (
                _texture_slot_info_for_node(self))
            if missing:
                texture_label = f"[{slot}] \u00b7 (missing)"
                texture_icon = 0
            else:
                texture_icon = (_preview_icon(texture_image)
                                if texture_image is not None else 0)
            material = _material_for_node(self)
            owner = (_material_owner(material)
                     if material is not None else None)
            texture_row_layout = layout.row(align=True)
            texture_row_layout.context_pointer_set("bmd_tev_input", self)
            if missing:
                texture_row_layout.menu("BMD_MT_tev_input_textures",
                                        text=texture_label,
                                        icon="NOT_FOUND")
            elif texture_icon:
                texture_row_layout.menu("BMD_MT_tev_input_textures",
                                        text=texture_label,
                                        icon_value=texture_icon)
            else:
                texture_row_layout.menu("BMD_MT_tev_input_textures",
                                        text=texture_label, icon="TEXTURE")
            add_cell = texture_row_layout.row(align=True)
            add_cell.context_pointer_set("bmd_tev_input", self)
            add_cell.menu("BMD_MT_tev_input_add_texture",
                          text="", icon="ADD")
            settings_cell = texture_row_layout.row(align=True)
            settings_cell.enabled = (
                not missing and texture_index is not None and owner is not None)
            settings_op = settings_cell.operator(
                "bmd.texture_focus", text="", icon="PREFERENCES")
            settings_op.owner_name = owner.name if owner is not None else ""
            settings_op.texture_index = (
                int(texture_index) if texture_index is not None else -1)
            remove_cell = texture_row_layout.row(align=True)
            remove_cell.enabled = not missing and material is not None
            remove_op = remove_cell.operator(
                "bmd.material_remove_texture", text="", icon="X")
            remove_op.slot = int(slot)
            remove_op.material_name = (
                material.name if material is not None else "")
            remove_op.owner_name = owner.name if owner is not None else ""
            layout.context_pointer_set("bmd_tev_input", self)
            layout.menu("BMD_MT_tev_input_uv",
                        text=_texture_source_label_for_node(self),
                        icon=_texture_source_icon_for_node(self))
            return
        if self.source == "konst":
            layout.context_pointer_set("bmd_tev_input", self)
            layout.menu("BMD_MT_tev_input_konst",
                        text=str(self.get("bmd_konst_short", "Konst")),
                        icon="COLOR")
        if self.source in {"raster", "raster_alpha"}:
            layout.context_pointer_set("bmd_tev_input", self)
            layout.menu("BMD_MT_tev_input_raster",
                        text=_raster_channel_label(self.channel_id),
                        icon="COLOR")
            material = bpy.data.materials.get(
                str(self.get("bmd_material", "") or
                    getattr(self, "material_name", "")))
            data = bm.material_data(material) if material is not None else None
            mode = "channel"
            if data is not None:
                color_mode, _cc, alpha_mode, _ac = (
                    bm.raster_channel_sources(
                        data, _int(getattr(self, "stage", 0))))
                mode = (color_mode if self.lane == "COLOR"
                        else alpha_mode)
            source_column = layout.column(align=True)
            source_column.enabled = mode == "channel"
            source_column.label(
                text=("Use Vertex Alpha" if self.lane == "ALPHA"
                      else "Use Vertex Color"))
            source_cells = source_column.row(align=True)
            source_cells.prop(self, "use_vertex_color",
                              text="Material", toggle=True)
            source_cells.prop(self, "use_vertex_ambient",
                              text="Ambient", toggle=True)
            color_row = layout.row(align=True)
            color_row.enabled = mode == "channel"
            mat_cell = color_row.column(align=True)
            mat_cell.label(text="Material Color")
            mat_row = mat_cell.row(align=True)
            mat_row.prop(self, "preview_color", text="")
            _draw_tev_color_ops(mat_row, self, "preview")
            amb_cell = color_row.column(align=True)
            amb_cell.label(text="Ambient Color")
            amb_row = amb_cell.row(align=True)
            amb_row.prop(self, "ambient_color", text="")
            _draw_tev_color_ops(amb_row, self, "ambient")
            return
        if self.source in {"zero", "half", "white"}:
            return
        if _register_read_target(self) is not None:
            if bool(self.get("bmd_register_fed", 0)):
                # A previous TEV stage wrote this register: the Prev/C# pin
                # is the value source, so no MAT3 colour field is shown even
                # while a wire is detached/being repaired.
                return
            row = layout.row(align=True)
            row.prop(self, "preview_color", text="")
            op = row.operator("bmd.tev_input_edit_raw", text="",
                              icon="OPTIONS")
            op.tree_name = self.id_data.name
            op.node_name = self.name
            _draw_tev_color_ops(row, self, "preview")
            return
        row = layout.row(align=True)
        if (self.source == "konst"
                and _konst_index_for_node(self) is None):
            # Fixed GX constants (1, 7/8 ...) have no K register to edit.
            row.enabled = False
        row.prop(self, "preview_color", text="")
        _draw_tev_color_ops(row, self, "preview")
        if self.source == "konst":
            channel = _konst_channel(_node_konst_selector(self))
            if channel is not None:
                channels = (("R", "G", "B", "A")
                            if str(self.lane) == "ALPHA"
                            else ("RGB", "R", "G", "B", "A"))
                channel_row = layout.row(align=True)
                for value in channels:
                    op = channel_row.operator(
                        "bmd.tev_input_set_konst_channel", text=value,
                        depress=(channel == value))
                    op.tree_name = self.id_data.name
                    op.node_name = self.name
                    op.channel = value


class BMDTevInputRaster(BMDTevInput):
    bl_idname = "BMDTevInputRaster"
    bl_label = "TEV Input"
    bl_icon = "NONE"

    def init(self, context):
        super().init(context)
        self.inputs.new("NodeSocketInt", "Swap Table")
        _hide_helper_input_values(self)


class BMDTevInputRegister(BMDTevInput):
    bl_idname = "BMDTevInputRegister"
    bl_label = "TEV Input"
    bl_icon = "NONE"

    def init(self, context):
        super().init(context)
        self.inputs.new("NodeSocketColor", "Prev")
        _hide_input_values(self)


class BMDTevInputKonst(BMDTevInput):
    bl_idname = "BMDTevInputKonst"
    bl_label = "TEV Input"
    bl_icon = "NONE"


class BMDTevInputConstant(BMDTevInput):
    bl_idname = "BMDTevInputConstant"
    bl_label = "TEV Input"
    bl_icon = "NONE"


class BMDTevInputPrevious(BMDTevInput):
    bl_idname = "BMDTevInputPrevious"
    bl_label = "TEV Input"
    bl_icon = "NONE"

    def init(self, context):
        super().init(context)
        self.inputs.new("NodeSocketColor", "Prev")
        _hide_input_values(self)


class BMDTevInputTexture(BMDTevInput):
    bl_idname = "BMDTevInputTexture"
    bl_label = "TEV Input"
    bl_icon = "NONE"

    def init(self, context):
        super().init(context)
        self.inputs.new("NodeSocketMatrix", "Tex Matrix")
        self.inputs.new("NodeSocketInt", "Swap Table")
        self.inputs.new("NodeSocketVector", "Indirect Effect")
        _hide_helper_input_values(self)


def _tev_label_row(layout, text, width=2.4):
    row = layout.row(align=True)
    label_cell = row.column(align=True)
    try:
        label_cell.ui_units_x = width
    except Exception:
        pass
    try:
        label_cell.alignment = "RIGHT"
    except Exception:
        pass
    label_cell.label(text=text)
    separator = getattr(row, "separator", None)
    if separator is not None:
        try:
            separator(factor=0.4)
        except Exception:
            pass
    else:
        spacer = row.column()
        try:
            spacer.ui_units_x = 0.4
        except Exception:
            pass
    return row.row(align=True)


def _tev_vertical_spacer(layout, factor=1.0):
    separator = getattr(layout, "separator", None)
    if separator is None:
        return
    try:
        separator(factor=factor)
    except TypeError:
        try:
            separator()
        except Exception:
            pass
    except Exception:
        pass


def _draw_tev_matrix_fields(layout, material, index, context=None):
    """Matrix fields matching the BMD Material Matrices tab."""
    try:
        bm.schedule_shader_parameter_sync(material)
    except Exception:
        pass
    params = getattr(getattr(material, "bmd", None), "shader_params", None)
    if params is None:
        layout.label(text="Matrix fields unavailable", icon="INFO")
        return
    group = getattr(params, f"tex{int(index)}", None)
    if group is None:
        layout.label(text="Matrix fields unavailable", icon="INFO")
        return
    column = layout.column(align=True)
    location = _tev_label_row(column, "Location")
    location.prop(group, "location", index=0, text="X")
    location.prop(group, "location", index=1, text="Y")
    rotation_values = _tev_label_row(column, "Rotation")
    rotation_values.prop(group, "rotation", text="")
    scale = _tev_label_row(column, "Scale")
    scale.prop(group, "scale", index=0, text="X")
    scale.prop(group, "scale", index=1, text="Y")
    center = _tev_label_row(column, "Center")
    center.prop(group, "center", index=0, text="X")
    center.prop(group, "center", index=1, text="Y")
    center.prop(group, "center", index=2, text="Z")
    _tev_vertical_spacer(column)
    maya = _tev_label_row(column, "")
    maya.prop(group, "maya", text="Maya Mode", toggle=True)

    _tev_vertical_spacer(column)
    effect_values = _tev_label_row(column, "Effect")
    effect_values.prop(group, "effect", text="")
    effect = _int(getattr(group, "effect", 0), 0)
    used_rows = bc.tex_effect_used_rows(effect)
    uses_matrix = bc.tex_effect_uses_matrix(effect)
    if uses_matrix:
        for column_index, name in enumerate(
                ("X Axis", "Y Axis", "Z Axis", "Offset")):
            values = _tev_label_row(column, name)
            for row in range(used_rows):
                values.prop(group, "matrix", index=row * 4 + column_index,
                            text=("X", "Y", "Z", "W")[row])


def _draw_tev_swap_fields(layout, material, index):
    """R/G/B/A channel selectors matching the BMD Material Swap Tables."""
    try:
        bm.schedule_shader_parameter_sync(material)
    except Exception:
        pass
    params = getattr(getattr(material, "bmd", None), "shader_params", None)
    if params is None:
        layout.label(text="Swap fields unavailable", icon="INFO")
        return
    group = getattr(params, f"swap{int(index)}", None)
    if group is None:
        layout.label(text="Swap fields unavailable", icon="INFO")
        return
    column = layout.column(align=True)
    for part in ("r", "g", "b", "a"):
        values = _tev_label_row(column, part.upper(), 0.6)
        values.prop(group, part, expand=True)


class _TevStageHelper(Node):
    bl_icon = "NONE"

    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})

    def init(self, context):
        pass


class BMDTevTextureMatrix(_TevStageHelper):
    bl_idname = "BMDTevTextureMatrix"
    bl_label = "Texture Matrix"

    matrix_index: IntProperty(
        name="Matrix", default=-1, min=-1, options={"HIDDEN"})

    def init(self, context):
        self.outputs.new("NodeSocketMatrix", "Tex Matrix")

    def draw_buttons(self, context, layout):
        material = _material_for_node(self)
        if material is None:
            layout.label(text="Material unavailable")
            return
        matrix_index = _matrix_node_index(self)
        menu_row = layout.row(align=True)
        menu_row.context_pointer_set("bmd_tev_helper", self)
        menu_row.menu("BMD_MT_tev_input_matrix",
                      text=_texture_matrix_label_for_node(self))
        actions = menu_row.row(align=True)
        try:
            clipboard = bpy.context.window_manager.clipboard or ""
        except Exception:
            clipboard = ""
        copy_cell = actions.row(align=True)
        copy_cell.enabled = matrix_index is not None
        copy_op = copy_cell.operator(
            "bmd.shader_value_copy", text="", icon="COPYDOWN")
        copy_op.material_name = material.name
        copy_op.kind = "texMtx"
        copy_op.index = -1 if matrix_index is None else int(matrix_index)
        paste_cell = actions.row(align=True)
        paste_cell.enabled = (matrix_index is not None
                              and bm.shader_clipboard_matches(
                                  "texMtx", clipboard))
        paste_op = paste_cell.operator(
            "bmd.shader_value_paste", text="", icon="PASTEDOWN")
        paste_op.material_name = material.name
        paste_op.kind = "texMtx"
        paste_op.index = -1 if matrix_index is None else int(matrix_index)
        reset_cell = actions.row(align=True)
        reset_cell.enabled = (
            matrix_index is not None
            and not bm.shader_parameter_is_default(
                material, "texMtx", matrix_index))
        reset_op = reset_cell.operator(
            "bmd.shader_param_reset", text="", icon="LOOP_BACK")
        reset_op.material_name = material.name
        reset_op.kind = "texMtx"
        reset_op.index = -1 if matrix_index is None else int(matrix_index)
        remove_cell = actions.row(align=True)
        remove_cell.enabled = matrix_index is not None
        remove_op = remove_cell.operator(
            "bmd.tev_matrix_remove", text="", icon="X")
        remove_op.tree_name = self.id_data.name
        remove_op.node_name = self.name
        if matrix_index is not None:
            _draw_tev_matrix_fields(layout, material, matrix_index, context)


class BMDTevSwapTable(_TevStageHelper):
    bl_idname = "BMDTevSwapTable"
    bl_label = "Swap Table"

    table_index: IntProperty(default=0, min=0, max=3, options={"HIDDEN"})

    def init(self, context):
        self.outputs.new("NodeSocketInt", "Swap Table")

    def draw_buttons(self, context, layout):
        material = _material_for_node(self)
        if material is None:
            layout.label(text="Material unavailable")
            return
        table_index = _swap_node_index(self)
        menu_row = layout.row(align=True)
        menu_row.context_pointer_set("bmd_tev_helper", self)
        menu_row.menu("BMD_MT_tev_swap_table",
                      text=_swap_table_label_for_node(self))
        actions = menu_row.row(align=True)
        reset_cell = actions.row(align=True)
        reset_cell.enabled = not bm.shader_parameter_is_default(
            material, "swapTable", table_index)
        reset_op = reset_cell.operator(
            "bmd.shader_param_reset", text="", icon="LOOP_BACK")
        reset_op.material_name = material.name
        reset_op.kind = "swapTable"
        reset_op.index = int(table_index)
        remove_cell = actions.row(align=True)
        remove_cell.enabled = int(table_index) != 0
        remove_op = remove_cell.operator(
            "bmd.shader_swap_table_remove", text="", icon="X")
        remove_op.material_name = material.name
        remove_op.index = int(table_index)
        _draw_tev_swap_fields(layout, material, table_index)


class BMDTevIndirectMap(_TevStageHelper):
    bl_idname = "BMDTevIndirectMap"
    bl_label = "Indirect Map"

    map_index: IntProperty(default=0, min=0, max=3, options={"HIDDEN"})
    tex_map: EnumProperty(
        name="Texture", items=tuple(bc.INDIRECT_TEXMAP_ITEMS), default="0",
        options=set(), update=_tev_indirect_map_updated)
    tex_coord: EnumProperty(
        name="Tex Coord",
        items=(tuple((str(index), f"TexCoord {index}", "")
                     for index in range(8))
               + (("255", "None", ""),)),
        default="255",
        options=set(), update=_tev_indirect_map_updated)
    scale_s: EnumProperty(
        name="Scale Horizontal", items=tuple(bc.INDIRECT_SCALE_ITEMS),
        default="0", options=set(), update=_tev_indirect_map_updated)
    scale_t: EnumProperty(
        name="Scale Vertical", items=tuple(bc.INDIRECT_SCALE_ITEMS),
        default="0", options=set(), update=_tev_indirect_map_updated)

    def init(self, context):
        self.outputs.new("NodeSocketTexture", "Ind Map")

    def draw_buttons(self, context, layout):
        material = _material_for_node(self)
        if material is None:
            layout.label(text="Material unavailable")
            return
        index = _indirect_map_node_index(self)
        menu_row = layout.row(align=True)
        menu_row.context_pointer_set("bmd_tev_helper", self)
        menu_row.menu("BMD_MT_tev_indirect_map",
                      text=_indirect_map_label_for_node(self))
        actions = menu_row.row(align=True)
        reset_cell = actions.row(align=True)
        reset_cell.enabled = not bm.shader_parameter_is_default(
            material, "indirectStage", index)
        reset_op = reset_cell.operator(
            "bmd.shader_param_reset", text="", icon="LOOP_BACK")
        reset_op.material_name = material.name
        reset_op.kind = "indirectStage"
        reset_op.index = int(index)
        remove_cell = actions.row(align=True)
        remove_cell.enabled = int(index) != 0
        remove_op = remove_cell.operator(
            "bmd.tev_indirect_map_remove", text="", icon="X")
        remove_op.tree_name = self.id_data.name
        remove_op.node_name = self.name

        tex_map = _int(self.tex_map, 255)
        texture_index = None
        texture_image = None
        missing = False
        if 0 <= tex_map < 8:
            slot, texture_index, texture_image, texture_label, missing = (
                _texture_slot_info(material, tex_map))
            if missing:
                texture_label = f"[{slot}] \u00b7 (missing)"
        else:
            texture_label = "None"

        owner = _material_owner(material)
        texture_row_layout = layout.row(align=True)
        texture_row_layout.context_pointer_set("bmd_tev_helper", self)
        icon_value = (_preview_icon(texture_image)
                      if not missing and texture_image is not None else 0)
        if missing:
            texture_row_layout.menu("BMD_MT_tev_indirect_map_texture",
                                    text=texture_label, icon="NOT_FOUND")
        elif icon_value:
            texture_row_layout.menu("BMD_MT_tev_indirect_map_texture",
                                    text=texture_label,
                                    icon_value=icon_value)
        else:
            texture_row_layout.menu("BMD_MT_tev_indirect_map_texture",
                                    text=texture_label, icon="TEXTURE")
        add_cell = texture_row_layout.row(align=True)
        add_cell.context_pointer_set("bmd_tev_helper", self)
        add_cell.menu("BMD_MT_tev_indirect_map_add_texture",
                      text="", icon="ADD")
        settings_cell = texture_row_layout.row(align=True)
        settings_cell.enabled = (
            not missing and texture_index is not None and owner is not None)
        settings_op = settings_cell.operator(
            "bmd.texture_focus", text="", icon="PREFERENCES")
        settings_op.owner_name = owner.name if owner is not None else ""
        settings_op.texture_index = (
            int(texture_index) if texture_index is not None else -1)
        remove_cell = texture_row_layout.row(align=True)
        remove_cell.enabled = (
            not missing and 0 <= tex_map < 8 and material is not None)
        remove_op = remove_cell.operator(
            "bmd.material_remove_texture", text="", icon="X")
        remove_op.slot = int(tex_map) if 0 <= tex_map < 8 else 0
        remove_op.material_name = material.name
        remove_op.owner_name = owner.name if owner is not None else ""

        data = bm.material_data(material) or {}
        texcoord_value = _int(self.tex_coord, 255)
        texcoord_label = None
        for identifier, label, _description in (
                bm.indirect_texcoord_items(material)):
            if str(identifier) == str(texcoord_value):
                texcoord_label = label
                break
        if texcoord_label is None:
            texcoord_label = (
                "None" if texcoord_value == 255
                else bm.indirect_texcoord_label(data, texcoord_value))
        layout.context_pointer_set("bmd_tev_helper", self)
        layout.menu("BMD_MT_tev_indirect_map_texcoord",
                    text=texcoord_label)
        layout.prop(self, "scale_s", text="")
        layout.prop(self, "scale_t", text="")


class BMDTevIndirectMatrix(_TevStageHelper):
    bl_idname = "BMDTevIndirectMatrix"
    bl_label = "Indirect Matrix"

    matrix_index: IntProperty(default=1, min=1, max=3, options={"HIDDEN"})
    matrix_mode: EnumProperty(
        name="Mode", items=tuple(bc.INDIRECT_MATRIX_MODE_ITEMS),
        default="OFFSET", options=set(),
        update=_tev_indirect_matrix_mode_updated)
    matrix: FloatVectorProperty(
        name="Matrix", size=6, default=(0.5, 0.0, 0.0, 0.0, 0.5, 0.0),
        options=set(), update=_tev_indirect_matrix_values_updated)
    matrix_preset: EnumProperty(
        name="Preset", items=tuple(bc.INDIRECT_MATRIX_PRESET_ITEMS),
        default="CUSTOM", options=set(),
        update=_tev_indirect_matrix_preset_updated)
    exponent: IntProperty(
        name="Exponent", default=0, min=-16, max=15, options={"HIDDEN"})
    matrix_scale: EnumProperty(
        name="Scale", items=tuple(bc.INDIRECT_MATRIX_SCALE_ITEMS),
        default="0", options=set(),
        update=_tev_indirect_matrix_scale_updated)

    def init(self, context):
        self.outputs.new("NodeSocketMatrix", "Ind Matrix")

    def draw_buttons(self, context, layout):
        material = _material_for_node(self)
        if material is None:
            layout.label(text="Material unavailable")
            return
        index = _indirect_matrix_node_index(self)
        menu_row = layout.row(align=True)
        menu_row.context_pointer_set("bmd_tev_helper", self)
        menu_row.menu("BMD_MT_tev_indirect_matrix",
                      text=_indirect_matrix_label_for_node(self))
        actions = menu_row.row(align=True)
        reset_cell = actions.row(align=True)
        reset_cell.enabled = (
            not bm.shader_parameter_is_default(
                material, "indirectMatrix", index)
            or not _indirect_matrix_node_mode_is_default(
                material, self.id_data, self))
        reset_op = reset_cell.operator(
            "bmd.tev_indirect_matrix_reset", text="", icon="LOOP_BACK")
        reset_op.tree_name = self.id_data.name
        reset_op.node_name = self.name
        remove_cell = actions.row(align=True)
        remove_cell.enabled = int(index) != 1
        remove_op = remove_cell.operator(
            "bmd.tev_indirect_matrix_remove", text="", icon="X")
        remove_op.tree_name = self.id_data.name
        remove_op.node_name = self.name
        mode_row = layout.row(align=True)
        mode_row.prop(self, "matrix_mode", expand=True)
        layout.prop(self, "matrix_preset", text="")
        layout.prop(self, "matrix_scale", text="")
        matrix_grid = layout.column(align=True)
        for row_index in range(2):
            row = matrix_grid.row(align=True)
            for column in range(3):
                row.prop(self, "matrix", index=row_index * 3 + column,
                         text="")


class BMDTevIndirectEffect(_TevStageHelper):
    bl_idname = "BMDTevIndirectEffect"
    bl_label = "Indirect Effect"

    format: EnumProperty(
        name="Precision", items=tuple(bc.INDIRECT_FORMAT_ITEMS),
        default="0", options=set(), update=_tev_indirect_effect_updated)
    bias: EnumProperty(
        name="Bias", items=tuple(bc.INDIRECT_BIAS_ITEMS), default="0",
        options=set(), update=_tev_indirect_effect_updated)
    wrap_s: EnumProperty(
        name="Wrap Horizontal", items=tuple(bc.INDIRECT_WRAP_ITEMS),
        default="0", options=set(), update=_tev_indirect_effect_updated)
    wrap_t: EnumProperty(
        name="Wrap Vertical", items=tuple(bc.INDIRECT_WRAP_ITEMS),
        default="0", options=set(), update=_tev_indirect_effect_updated)
    add_prev: BoolProperty(
        name="Add Previous", default=False,
        description="Add this offset to the previous indirect stage instead "
                    "of replacing it",
        options=set(), update=_tev_indirect_effect_updated)
    utc_lod: BoolProperty(
        name="UTC LOD", default=False,
        description="Use the unmodified texture coordinate LOD",
        options=set(), update=_tev_indirect_effect_updated)
    alpha_sel: EnumProperty(
        name="Bump Alpha", items=_tev_indirect_alpha_items, default=0,
        description="Texture channel used as bump alpha for this TEV stage",
        options=set(), update=_tev_indirect_effect_updated)

    def init(self, context):
        self.inputs.new("NodeSocketTexture", "Ind Map")
        self.inputs.new("NodeSocketMatrix", "Ind Matrix")
        self.outputs.new("NodeSocketVector", "Indirect Effect")
        _hide_helper_input_values(self)

    def draw_buttons(self, context, layout):
        material = _material_for_node(self)
        if material is None:
            layout.label(text="Material unavailable")
            return
        tree = self.id_data
        stage = _indirect_effect_node_stage(self)
        attached = (_indirect_effect_is_attached(tree, self)
                    and stage >= 0)
        row = layout.row(align=True)
        row.alignment = "RIGHT"
        reset_cell = row.row(align=True)
        is_default = True
        if attached:
            try:
                is_default = bm.shader_parameter_is_default(
                    material, "indirectEffect", stage)
            except Exception:
                is_default = True
        reset_cell.enabled = bool(attached and not is_default)
        reset_op = reset_cell.operator(
            "bmd.shader_param_reset", text="", icon="LOOP_BACK")
        reset_op.material_name = material.name
        reset_op.kind = "indirectEffect"
        reset_op.index = max(0, stage) if stage >= 0 else 0
        field_column = layout.column()
        cell = _tev_label_row(field_column, "Precision", 3.3)
        cell.prop(self, "format", text="")
        bias_row = field_column.row(align=True)
        bias_row.enabled = attached
        bias_buttons = _tev_label_row(bias_row, "Bias", 3.3)
        bias_value = _int(self.bias, 0)
        for mask, label in ((1, "Horizontal"), (2, "Vertical")):
            op = bias_buttons.operator(
                "bmd.indirect_toggle_bias", text=label,
                depress=bool(bias_value & mask))
            op.material_name = material.name
            op.tev_stage = max(0, stage)
            op.mask = int(mask)
        cell = _tev_label_row(field_column, "Wrap H", 3.3)
        cell.prop(self, "wrap_s", text="")
        cell = _tev_label_row(field_column, "Wrap V", 3.3)
        cell.prop(self, "wrap_t", text="")
        cell = _tev_label_row(field_column, "Bump Alpha", 3.3)
        cell.prop(self, "alpha_sel", text="")
        cell = _tev_label_row(field_column, "", 3.3)
        cell.prop(self, "add_prev", text="Add Previous", toggle=True)
        cell = _tev_label_row(field_column, "", 3.3)
        cell.prop(self, "utc_lod", text="Unmodified LOD", toggle=True)


def _input_class_for_source(source):
    if source in {"raster", "raster_alpha"}:
        return BMDTevInputRaster
    if source in {"c0", "c1", "c2", "c0_alpha", "c1_alpha", "c2_alpha"}:
        return BMDTevInputRegister
    if source == "konst":
        return BMDTevInputKonst
    if source in {"zero", "half", "white"}:
        return BMDTevInputConstant
    if source in {"prev", "prev_alpha"}:
        return BMDTevInputPrevious
    if source in {"tex", "tex_alpha"}:
        return BMDTevInputTexture
    return BMDTevInput


def _is_input_node(node):
    return str(getattr(node, "bl_idname", "")).startswith("BMDTevInput")


def _input_node_width(source):
    return 220.0


def _replace_input_node(node):
    """Swap the node type so the header icon follows the selected source."""
    cls = _input_class_for_source(str(getattr(node, "source", "zero")))
    if node.bl_idname == cls.bl_idname:
        return node
    tree = node.id_data
    old_name = node.name
    links = []
    for socket in node.outputs:
        for link in socket.links:
            links.append((socket.name, link.to_socket))
    location = tuple(node.location)
    parent = node.parent
    muted = bool(node.mute)
    selected = bool(node.select)
    active = tree.nodes.active == node
    try:
        width = float(node.width)
    except Exception:
        width = 0.0
    props = {name: getattr(node, name)
             for name in ("lane", "stage", "slot", "material_name", "source",
                          "texmap", "konst_selector", "preview_color",
                          "ambient_color", "raster_channel", "channel_id",
                          "use_vertex_color", "use_vertex_ambient")}
    custom = {key: node[key] for key in node.keys() if key != "_RNA_UI"}

    # Create the replacement before removing the old node.  Removing a node
    # while its popup menu is still unwinding can leave Blender with a stale
    # pointer; keeping both alive until the links are rebuilt avoids the
    # occasional crash when switching Input types.
    replacement = tree.nodes.new(cls.bl_idname)
    _apply_node_color(replacement)
    try:
        replacement.mute = muted
    except Exception:
        pass
    if parent is not None:
        try:
            replacement.parent = parent
        except Exception:
            pass
    replacement.location = location
    # Editing the Input type or parameters must not change its width.  Keep
    # whatever width the node has (including a user-resized one); only a
    # full graph rebuild recreates Input nodes with their default width.
    if width > 0.0:
        try:
            replacement.width = width
        except Exception:
            pass
    for key, value in custom.items():
        try:
            replacement[key] = value
        except Exception:
            pass
    replacement["bmd_syncing"] = True
    try:
        for name, value in props.items():
            setattr(replacement, name, value)
    finally:
        replacement["bmd_syncing"] = False
    lane = str(props["lane"])
    for socket in list(replacement.outputs):
        if lane == "COLOR" and socket.name == "Alpha":
            replacement.outputs.remove(socket)
        elif lane == "ALPHA" and socket.name == "Color":
            replacement.outputs.remove(socket)
    for socket_name, target in links:
        if socket_name in replacement.outputs:
            tree.links.new(replacement.outputs[socket_name], target)
    tree.nodes.remove(node)
    try:
        replacement.name = old_name
    except Exception:
        pass
    replacement.select = selected
    if active:
        tree.nodes.active = replacement
    _refresh_input(replacement)
    return replacement


_TEV_OP_ITEMS = (("ADD", "Add", "D + lerp"),
                 ("SUB", "Subtract", "D − lerp"))
_TEV_EQUAL_ITEMS = (("GT", "A > B", "D + C when A > B"),
                    ("EQ", "A = B", "D + C when A = B"))
_TEV_COMPARE_MODE_ITEMS = (
    ("R8", "R8", "Compare red (R8)"),
    ("GR16", "GR16", "Compare packed green/red (GR16)"),
    ("BGR24", "BGR24", "Compare packed blue/green/red (BGR24)"),
    ("RGB8", "RGB8", "Compare each RGB channel (RGB8)"),
)
_COMPARE_MODE_BASE = {"R8": 8, "GR16": 10, "BGR24": 12, "RGB8": 14,
                      "A8": 14}


def _compare_mode_for_op(op, lane="COLOR"):
    base = _int(op, 0) & 0xFE
    for key, value in _COMPARE_MODE_BASE.items():
        if value == base:
            return key
    return "RGB8" if str(lane) == "ALPHA" else "R8"
_TEV_SCALE_ITEMS = (("XH", "x0.5", ""), ("X1", "x1", ""),
                    ("X2", "x2", ""), ("X4", "x4", ""))


def _set_math_props(node, **values):
    with _suppress_tree_updates():
        node["bmd_syncing"] = True
        try:
            for key, value in values.items():
                setattr(node, key, value)
        finally:
            node["bmd_syncing"] = False


def write_tev_color_component(material, kind, index, color):
    """Write a TEV Input colour field as full RGBA."""
    data = bm.material_data(material)
    if data is None:
        return False
    incoming = [max(0.0, min(1.0, float(value)))
                for value in list(color)[:4]]
    while len(incoming) < 4:
        incoming.append(1.0)
    bm.write_shader_color_local(material, kind, int(index), incoming)
    return True


def write_ambient_component(material, channel, color):
    """Write one MAT3 ambient register from an Input colour field."""
    data = bm.material_data(material)
    if data is None:
        return False
    entries = list(data.get("ambColor") or [])
    while len(entries) <= int(channel):
        entries.append([255, 255, 255, 255])
    incoming = [max(0, min(255, int(round(float(value) * 255.0))))
                for value in list(color)[:4]]
    while len(incoming) < 4:
        incoming.append(255)
    entries[int(channel)] = incoming
    data["ambColor"] = entries
    bm._write_shader_data(material, data)
    bm.sync_ambient_properties(material, data)
    return True


TEV_COLOR_ARGUMENTS = {
    "prev": 0, "prev_alpha": 1,
    "c0": 2, "c0_alpha": 3, "c1": 4, "c1_alpha": 5,
    "c2": 6, "c2_alpha": 7,
    "tex": 8, "tex_alpha": 9, "raster": 10, "raster_alpha": 11,
    "white": 12, "half": 13, "konst": 14, "zero": 15,
}
TEV_ALPHA_ARGUMENTS = {
    "prev_alpha": 0,
    "c0": 1, "c1": 2, "c2": 3,
    "tex_alpha": 4, "raster_alpha": 5,
    "konst": 6, "zero": 7,
}


def tev_source_argument(source, lane):
    table = TEV_ALPHA_ARGUMENTS if str(lane) == "ALPHA" else TEV_COLOR_ARGUMENTS
    return table.get(str(source))


_RASTER_CHANNEL_ITEMS = (
    (0, "Color 0"),
    (1, "Color 1"),
    (2, "Alpha 0"),
    (3, "Alpha 1"),
    (4, "Color 0 + Alpha 0"),
    (5, "Color 1 + Alpha 1"),
    (6, "Color Zero"),
    (7, "Alpha Bump"),
    (8, "Alpha Bump N"),
    (0xFF, "None"),
)


def _raster_channel_label(channel_id):
    channel_id = _int(channel_id, 4)
    for value, label in _RASTER_CHANNEL_ITEMS:
        if value == channel_id:
            return label
    return f"Channel {channel_id}"


def _raster_channel_id(data, stage_index):
    """Return the raw TevOrder.ChannelId for one stage."""
    orders = data.get("tevOrder") or []
    try:
        order = orders[int(stage_index)]
    except (IndexError, TypeError, ValueError):
        order = None
    if order and len(order) > 2:
        return _int(order[2], 4)
    return 4


def set_tev_raster_channel(material, stage_index, channel_id):
    """Set TevOrder.ChannelId to any GXChannelID value."""
    data = bm.material_data(material)
    if data is None:
        return False
    try:
        stage = int(stage_index)
        channel_id = int(channel_id)
    except (TypeError, ValueError):
        return False
    if channel_id not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 0xFF):
        return False
    orders = list(data.get("tevOrder") or [])
    while len(orders) <= stage:
        orders.append(None)
    order = list(orders[stage] or [])
    while len(order) < 4:
        order.append(0xFF)
    order[2] = channel_id
    orders[stage] = order
    data["tevOrder"] = orders
    bm._write_shader_data(material, data)
    bm.sync_shader_parameters(material, force=True)
    bm.sync_color_channel_properties(material, data)
    bm.schedule_tev_stage_preview(material, stage)
    return True


def _tev_konst_selector(text, alpha):
    return _konst_selector_value(text)


def set_tev_input(material, stage_index, lane, slot, source,
                  texmap=None, konst_selector="", channel_id=None):
    """Write one TEV Editor Input choice into MAT3.

    A TEV stage has one TexMap and one K selector per lane, so writing one
    Input also normalizes the other Inputs: the next node refresh reads the
    shared values back from MAT3.
    """
    data = bm.material_data(material)
    if data is None:
        return False
    try:
        stage_index = int(stage_index)
        slot = max(0, min(3, int(slot)))
    except (TypeError, ValueError):
        return False
    lane = "ALPHA" if str(lane) == "ALPHA" else "COLOR"
    argument = tev_source_argument(source, lane)
    if argument is None:
        return False

    stages = list(data.get("tevStage") or [])
    while len(stages) <= stage_index:
        stages.append(None)
    stage = dict(stages[stage_index] or {})
    key = "alphaIn" if lane == "ALPHA" else "colorIn"
    default = 7 if lane == "ALPHA" else 15
    values = list(stage.get(key) or [])
    while len(values) < 4:
        values.append(default)
    values[slot] = int(argument)
    stage[key] = values[:4]
    stages[stage_index] = stage
    data["tevStage"] = stages
    try:
        count = int(data.get("tevStageCount", 0) or 0)
    except (TypeError, ValueError):
        count = 0
    data["tevStageCount"] = max(count, stage_index + 1)

    orders = list(data.get("tevOrder") or [])
    while len(orders) <= stage_index:
        orders.append(None)
    order = list(orders[stage_index] or [])
    while len(order) < 4:
        order.append(0xFF)

    source = str(source)
    if source in {"tex", "tex_alpha"}:
        old_texmap = _int(order[1], 0xFF)
        old_texcoord = _int(order[0], 0xFF)
        if 0 <= old_texmap < 8 and 0 <= old_texcoord < 8:
            bm.remember_texture_texcoord(
                material, old_texmap, old_texcoord)
        try:
            new_texmap = (max(0, min(7, int(texmap)))
                          if texmap is not None else old_texmap)
        except (TypeError, ValueError):
            new_texmap = old_texmap
        if not 0 <= new_texmap < 8:
            return False
        if texmap is not None or order[0] in (0xFF, 0xFFFF):
            # A texture slot owns its own texcoord generator.  Keep the old
            # stage's generator with its old texture instead of moving the
            # matrix to whichever texture is selected here.
            texcoord = bm.texture_slot_texcoord(material, data, new_texmap)
            if texcoord < 0:
                return False
            order[0] = int(texcoord)
        order[1] = new_texmap
    elif source in {"raster", "raster_alpha"} and channel_id is not None:
        try:
            value = int(channel_id)
        except (TypeError, ValueError):
            value = 4
        if value in (0, 1, 2, 3, 4, 5, 6, 7, 8, 0xFF):
            order[2] = value
    elif source == "konst":
        selector = _tev_konst_selector(konst_selector, lane == "ALPHA")
        if selector is not None:
            key = "kAlphaSel" if lane == "ALPHA" else "kColorSel"
            selectors = list(data.get(key) or [])
            while len(selectors) <= stage_index:
                selectors.append(0)
            selectors[stage_index] = int(selector)
            data[key] = selectors

    orders[stage_index] = order
    data["tevOrder"] = orders
    bm._write_shader_data(material, data)
    bm.sync_shader_parameters(material, force=True)
    bm.sync_color_channel_properties(material, data)
    bm.sync_ambient_properties(material, data)
    bm.schedule_tev_stage_preview(material, stage_index)
    return True


def set_tev_stage_field(material, stage_index, lane, field, value):
    """Write one TEV stage scalar (op/bias/scale/clamp/register) into MAT3."""
    data = bm.material_data(material)
    if data is None:
        return False
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False
    if stage_index < 0:
        return False
    lane = "ALPHA" if str(lane) == "ALPHA" else "COLOR"
    prefix = "alpha" if lane == "ALPHA" else "color"
    key = f"{prefix}{field}"
    if key not in ("colorOp", "colorBias", "colorScale", "colorClamp",
                   "colorReg", "alphaOp", "alphaBias", "alphaScale",
                   "alphaClamp", "alphaReg"):
        return False
    stages = list(data.get("tevStage") or [])
    while len(stages) <= stage_index:
        stages.append(None)
    stage = dict(stages[stage_index] or {})
    stage[key] = int(value)
    stages[stage_index] = stage
    data["tevStage"] = stages
    try:
        count = int(data.get("tevStageCount", 0) or 0)
    except (TypeError, ValueError):
        count = 0
    data["tevStageCount"] = max(count, stage_index + 1)
    bm._write_shader_data(material, data)
    bm.sync_shader_parameters(material, force=True)
    if field in ("Op", "Scale", "Clamp", "Bias"):
        bm.schedule_tev_stage_update(material, stage_index)
    else:
        # Register writes change what the later stages read, so the stage
        # inputs are reconnected; the stage groups themselves stay untouched.
        bm.schedule_tev_stage_preview(material, stage_index)
    return True


def set_tev_stage_bias(material, stage_index, lane, bias, equal=False,
                       compare_mode=None):
    """Write the bias mode; entering/leaving compare also fixes the op bits."""
    data = bm.material_data(material)
    if data is None:
        return False
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False
    if stage_index < 0:
        return False
    lane = "ALPHA" if str(lane) == "ALPHA" else "COLOR"
    prefix = "alpha" if lane == "ALPHA" else "color"
    stages = list(data.get("tevStage") or [])
    while len(stages) <= stage_index:
        stages.append(None)
    stage = dict(stages[stage_index] or {})
    bias = max(0, min(3, int(bias)))
    stage[f"{prefix}Bias"] = bias
    try:
        op = int(stage.get(f"{prefix}Op", 0) or 0)
    except (TypeError, ValueError):
        op = 0
    key = f"{stage_index}:{prefix}"
    try:
        saved = json.loads(str(material.get("bmd_tev_saved_ops", "{}")))
    except (TypeError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    if bias == 3:
        if op in (0, 1):
            saved[key] = int(op)
            try:
                material["bmd_tev_saved_ops"] = json.dumps(saved)
            except Exception:
                pass
        base = _COMPARE_MODE_BASE.get(str(compare_mode or "").upper())
        if base is None and 8 <= op <= 15:
            base = op & 0xFE
            if base not in _COMPARE_MODE_BASE.values():
                base = None
        if base is None:
            # Entering compare defaults to R8 for colour and A8 for alpha.
            base = 14 if lane == "ALPHA" else 8
        stage[f"{prefix}Op"] = base | (1 if equal else 0)
    elif 8 <= op <= 15:
        # Compare uses Add only.  Restore the regular Add/Subtract choice the
        # stage had before it entered Compare.
        stage[f"{prefix}Op"] = int(saved.get(key, 0) or 0)
    stages[stage_index] = stage
    data["tevStage"] = stages
    try:
        count = int(data.get("tevStageCount", 0) or 0)
    except (TypeError, ValueError):
        count = 0
    data["tevStageCount"] = max(count, stage_index + 1)
    bm._write_shader_data(material, data)
    bm.sync_shader_parameters(material, force=True)
    bm.schedule_tev_stage_update(material, stage_index)
    return True
    channels = data.get("colorChan") or []
    index = int(channel) * 2 + (1 if alpha else 0)
    if 0 <= index < len(channels):
        return channels[index]
    return None


def set_color_channel_source(material, channel, alpha, use_vertex):
    """Set MAT3 MaterialSrcColor for one Color/Alpha channel entry."""
    data = bm.material_data(material)
    if data is None:
        return False
    index = int(channel) * 2 + (1 if alpha else 0)
    entries = list(data.get("colorChan") or [])
    while len(entries) <= index:
        entries.append(None)
    entry = list(entries[index] or [])
    while len(entry) < 8:
        entry.append(0)
    if len(entries[index] or []) < 7:
        entry[6] = 255
    if len(entries[index] or []) < 8:
        entry[7] = 255
    entry[1] = 1 if use_vertex else 0
    entries[index] = entry
    data["colorChan"] = entries
    bm._write_shader_data(material, data)
    bm.sync_color_channel_properties(material, data)
    bm.schedule_tev_rewire(material)
    return True


def set_color_channel_ambient_source(material, channel, alpha, use_vertex):
    """Set MAT3 AmbientSrcColor for one Color/Alpha channel entry."""
    data = bm.material_data(material)
    if data is None:
        return False
    index = int(channel) * 2 + (1 if alpha else 0)
    entries = list(data.get("colorChan") or [])
    while len(entries) <= index:
        entries.append(None)
    entry = list(entries[index] or [])
    while len(entry) < 8:
        entry.append(0)
    if len(entries[index] or []) < 7:
        entry[6] = 255
    if len(entries[index] or []) < 8:
        entry[7] = 255
    entry[5] = 1 if use_vertex else 0
    entries[index] = entry
    data["colorChan"] = entries
    bm._write_shader_data(material, data)
    bm.sync_color_channel_properties(material, data)
    bm.schedule_tev_rewire(material)
    return True


def _tev_stage_node_material(node):
    return bpy.data.materials.get(
        str(node.get("bmd_material", "") or
            getattr(node, "material_name", "")))


def _combine_node_label(lane, operation):
    prefix = "Alpha" if str(lane) == "ALPHA" else "Color"
    is_sub = str(operation) in {"SUB", "1"}
    text = "Subtract" if is_sub else "Add"
    return f"{prefix} \u00b7 {text}"


def _tev_math_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _tev_stage_node_material(self)
    if material is None:
        return
    lane = str(getattr(self, "lane", "COLOR"))
    stage = _int(getattr(self, "stage", 0))
    idname = self.bl_idname
    if idname == BMDTevCombine.bl_idname:
        set_tev_stage_field(material, stage, lane, "Op",
                               0 if self.operation == "ADD" else 1)
        self.label = _combine_node_label(lane, self.operation)
    elif idname == BMDTevScale.bl_idname:
        value = {"X1": 0, "X2": 1, "X4": 2, "XH": 3}.get(self.scale, 0)
        set_tev_stage_field(material, stage, lane, "Scale", value)
    elif idname == BMDTevClamp.bl_idname:
        set_tev_stage_field(material, stage, lane, "Clamp",
                               1 if self.clamp else 0)


class _TevMathBase(Node):
    bl_icon = "NONE"
    stage: IntProperty(default=0, min=0, max=15, options={"HIDDEN"})
    lane: StringProperty(default="COLOR", options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    INPUT_LABELS = ("In",)

    def init(self, context):
        self._rebuild_sockets()

    def _rebuild_sockets(self):
        for socket in list(self.inputs):
            self.inputs.remove(socket)
        for socket in list(self.outputs):
            self.outputs.remove(socket)
        alpha = str(self.lane) == "ALPHA"
        socket_type = "NodeSocketFloat" if alpha else "NodeSocketColor"
        for label in self.input_labels(alpha):
            self.inputs.new(socket_type, label)
        _hide_input_values(self)
        self.outputs.new(socket_type, "Out")

    def input_labels(self, alpha):
        return self.INPUT_LABELS

    def draw_buttons(self, context, layout):
        pass


class BMDTevLerp(_TevMathBase):
    bl_idname = "BMDTevLerp"
    bl_label = "Lerp"
    INPUT_LABELS = ("A", "B", "Factor")

    mode: EnumProperty(
        name="Mode", items=(("LERP", "Lerp", ""),
                            ("COMPARE", "Compare", "")),
        default="LERP", options=set())
    equal: EnumProperty(name="Compare", items=_TEV_EQUAL_ITEMS,
                        default="GT", options=set())
    compare_mode: EnumProperty(name="Compare Mode",
                               items=_TEV_COMPARE_MODE_ITEMS,
                               default="R8", options=set())

    def input_labels(self, alpha):
        prefix = "Alpha" if alpha else "Color"
        if str(self.mode) == "COMPARE":
            return (f"{prefix} A", f"{prefix} B", "True")
        return (f"{prefix} A", f"{prefix} B", "Factor")

    def _switch(self, layout, text, bias, equal, active, compare_mode=None):
        layout.context_pointer_set("bmd_tev_stage_node", self)
        op = layout.operator(BMD_OT_tev_stage_bias.bl_idname, text=text,
                             depress=bool(active))
        op.tree_name = self.id_data.name
        op.node_name = self.name
        op.bias = int(bias)
        op.equal = bool(equal)
        op.compare_mode = str(compare_mode or self.compare_mode or "R8")

    def draw_buttons(self, context, layout):
        compare = str(self.mode) == "COMPARE"
        row = layout.row(align=True)
        self._switch(row, "Lerp", 0, False, not compare)
        self._switch(row, "Compare", 3, str(self.equal) == "EQ", compare)
        if not compare:
            return
        row = layout.row(align=True)
        current = str(self.compare_mode or "R8")
        alpha = str(self.lane) == "ALPHA"
        for value, text in (
                ("R8", "R8"), ("GR16", "GR16"), ("BGR24", "BGR24"),
                ("RGB8", "A8" if alpha else "RGB8")):
            self._switch(row, text, 3, str(self.equal) == "EQ",
                         current == value, compare_mode=value)
        row = layout.row(align=True)
        self._switch(row, "A > B", 3, False, str(self.equal) != "EQ",
                     compare_mode=current)
        self._switch(row, "A = B", 3, True, str(self.equal) == "EQ",
                     compare_mode=current)


class BMDTevCombine(_TevMathBase):
    bl_idname = "BMDTevCombine"
    bl_label = "Operation"
    INPUT_LABELS = ("D", "In")

    operation: EnumProperty(name="Operation", items=_TEV_OP_ITEMS,
                            default="ADD", update=_tev_math_updated,
                            options=set())
    compare: BoolProperty(default=False, options={"HIDDEN"})

    def input_labels(self, alpha):
        return ("Alpha D" if alpha else "Color D", "In")

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        for value, text in (("ADD", "Add"), ("SUB", "Subtract")):
            cell = row.row(align=True)
            cell.enabled = not (value == "SUB" and self.compare)
            op = cell.operator("bmd.tev_stage_set_operation", text=text,
                               depress=str(self.operation) == value)
            op.tree_name = self.id_data.name
            op.node_name = self.name
            op.value = value


class BMDTevBias(_TevMathBase):
    bl_idname = "BMDTevBias"
    bl_label = "Bias"
    INPUT_LABELS = ("In",)

    bias: IntProperty(name="Bias", default=0, min=0, max=2, options=set())

    def input_labels(self, alpha):
        return ("In",)

    def _switch(self, layout, text, value, active):
        layout.context_pointer_set("bmd_tev_stage_node", self)
        op = layout.operator(BMD_OT_tev_stage_bias.bl_idname, text=text,
                             depress=bool(active))
        op.tree_name = self.id_data.name
        op.node_name = self.name
        op.bias = int(value)
        op.equal = False

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        for value, text in ((0, "None"), (1, "+0.5"), (2, "-0.5")):
            self._switch(row, text, value, int(self.bias) == value)


class BMDTevScale(_TevMathBase):
    bl_idname = "BMDTevScale"
    bl_label = "Scale"
    INPUT_LABELS = ("In",)

    scale: EnumProperty(name="Scale", items=_TEV_SCALE_ITEMS,
                        default="X1", update=_tev_math_updated,
                        options=set())

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        for value, text, _desc in _TEV_SCALE_ITEMS:
            op = row.operator(BMD_OT_tev_stage_scale.bl_idname, text=text,
                              depress=str(self.scale) == value)
            op.tree_name = self.id_data.name
            op.node_name = self.name
            op.value = value


class BMDTevClamp(_TevMathBase):
    bl_idname = "BMDTevClamp"
    bl_label = "Clamp"
    INPUT_LABELS = ("In",)

    clamp: BoolProperty(name="Clamp", default=False,
                        update=_tev_math_updated, options=set())

    def draw_buttons(self, context, layout):
        layout.prop(self, "clamp", text="Clamp", toggle=True)


_TEV_REG_SWITCH = (("0", "Prev", ""), ("1", "C0", ""),
                   ("2", "C1", ""), ("3", "C2", ""))


def _tev_output_reg_updated(self, context):
    if _BUILDING or _undo_active() or self.get("bmd_syncing"):
        return
    material = _tev_stage_node_material(self)
    if material is None:
        return
    set_tev_stage_field(material, _int(getattr(self, "stage", 0)),
                           str(getattr(self, "lane", "COLOR")), "Reg",
                           _int(self.reg))
    tree = getattr(self, "id_data", None)
    if tree is not None:
        try:
            _snapshot_structure(tree)
            tree.update_tag()
        except Exception:
            pass


class _TevOutputBase(Node):
    bl_icon = "NONE"
    stage: IntProperty(default=0, min=0, max=15, options={"HIDDEN"})
    lane: StringProperty(default="COLOR", options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    reg: EnumProperty(name="Register", items=_TEV_REG_SWITCH,
                      default="0", update=_tev_output_reg_updated,
                      options=set())
    INPUT_NAME = "Color"
    SOCKET_TYPE = "NodeSocketColor"

    def init(self, context):
        self.inputs.new(self.SOCKET_TYPE, self.INPUT_NAME)
        self.outputs.new(self.SOCKET_TYPE, "Prev")
        _hide_input_values(self)

    def draw_buttons(self, context, layout):
        row = layout.row(align=True)
        for value, text, _desc in _TEV_REG_SWITCH:
            op = row.operator(BMD_OT_tev_output_set_reg.bl_idname, text=text,
                              depress=str(self.reg) == value)
            op.tree_name = self.id_data.name
            op.node_name = self.name
            op.value = value


class BMDTevColorOut(_TevOutputBase):
    bl_idname = "BMDTevColorOut"
    bl_label = "Color Output"
    INPUT_NAME = "Color"
    SOCKET_TYPE = "NodeSocketColor"


class BMDTevAlphaOut(_TevOutputBase):
    bl_idname = "BMDTevAlphaOut"
    bl_label = "Alpha Output"
    INPUT_NAME = "Alpha"
    SOCKET_TYPE = "NodeSocketFloat"


_MATH_CLASSES = (BMDTevLerp, BMDTevCombine, BMDTevBias,
                 BMDTevScale, BMDTevClamp)
_MATH_IDNAMES = {cls.bl_idname for cls in _MATH_CLASSES}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _selector(values, index):
    try:
        return _int(values[index])
    except (IndexError, TypeError):
        return 0


def _raw_color(values):
    values = list(values or [])[:4]
    values += [255] * (4 - len(values))
    return tuple(max(0, min(255, _int(value))) for value in values)


def _wrapped_color(values):
    """C-register colour as the 8-bit value GX actually feeds to TEV."""
    values = list(values or [])[:4]
    values += [255] * (4 - len(values))
    return tuple(float(_int(value) & 0xFF) for value in values)


def _color_field(values):
    return tuple(value / 255.0 for value in list(values)[:4])


# TEV Editor layout.  Node bodies are stacked with a fixed gap, ``location``
# is the top-left corner, and heights are rounded up to 20 units.  Input
# nodes draw variable content (texture preview, colour fields, toggles), so
# their layout height always comes from the source table below.  Using one
# stable estimate keeps every relayout pass identical before and after draw.
STAGE_BLOCK_GAP = 100.0
EDITOR_V_GAP = 20.0
EDITOR_BLOCK_GAP = 60.0
EDITOR_INPUT_X = 0.0
EDITOR_INPUT_GAP = 80.0
EDITOR_MATH_GAP = 40.0
EDITOR_OUTPUT_GAP = 80.0
EDITOR_HELPER_WIDTH = 320.0
EDITOR_HELPER_GAP = 120.0
_HELPER_WIDTHS = {
    "BMDTevTextureMatrix": 280.0,
    "BMDTevSwapTable": 200.0,
    "BMDTevIndirectEffect": 280.0,
    "BMDTevIndirectMap": 280.0,
    "BMDTevIndirectMatrix": 200.0,
}
_INPUT_HEIGHT_ESTIMATES = {
    "tex": 200.0, "tex_alpha": 200.0,
    "raster": 220.0, "raster_alpha": 220.0,
    "konst": 160.0,
    "c0": 100.0, "c1": 100.0, "c2": 100.0,
    "c0_alpha": 100.0, "c1_alpha": 100.0, "c2_alpha": 100.0,
    "prev": 100.0, "prev_alpha": 100.0,
    "zero": 80.0, "half": 80.0, "white": 80.0,
}
_HELPER_HEIGHT_ESTIMATES = {
    "BMDTevTextureMatrix": 300.0,
    "BMDTevSwapTable": 160.0,
    "BMDTevIndirectEffect": 280.0,
    "BMDTevIndirectMap": 200.0,
    "BMDTevIndirectMatrix": 200.0,
}


def _round_node_height(value):
    """Round a node body height up to the node editor's 20 unit grid."""
    return 20.0 * math.ceil(max(float(value or 0.0), 20.0) / 20.0)


def _editor_node_width(node):
    try:
        return max(float(getattr(node, "width", 0.0) or 0.0),
                   float(bm._node_extent(node)[0]))
    except Exception:
        return 220.0


def _editor_node_height(node):
    if node.bl_idname.startswith("BMDTevInput"):
        source = str(getattr(node, "source", "zero"))
        return _round_node_height(
            _INPUT_HEIGHT_ESTIMATES.get(source, 100.0))
    raw = 0.0
    try:
        raw = float(getattr(node, "dimensions", (0.0, 0.0)).y or 0.0)
    except Exception:
        raw = 0.0
    if node.bl_idname in _HELPER_HEIGHT_ESTIMATES:
        estimate = _HELPER_HEIGHT_ESTIMATES[node.bl_idname]
        if node.bl_idname == "BMDTevTextureMatrix":
            index = _matrix_node_index(node)
            estimate = 320.0 if index is not None else 100.0
        raw = max(raw, estimate)
    if raw <= 0.0:
        try:
            raw = float(bm._node_extent(node)[1])
        except Exception:
            raw = 140.0
    return _round_node_height(raw)


def _absolute_location(node):
    parent = getattr(node, "parent", None)
    if parent is not None:
        return (parent.location.x + node.location.x,
                parent.location.y + node.location.y)
    return (node.location.x, node.location.y)


def _set_absolute_location(node, x, y):
    parent = getattr(node, "parent", None)
    if parent is not None:
        node.location = (float(x) - parent.location.x,
                         float(y) - parent.location.y)
    else:
        node.location = (float(x), float(y))


def _first_input_with_source(inputs, sources):
    for node in inputs:
        if str(getattr(node, "source", "")) in sources:
            return node
    return None


def _layout_stage_helpers(helper_nodes, color_inputs, alpha_inputs,
                          input_tops, top):
    """Place stage Matrix/Swap nodes outside the frame exactly once.

    Helper nodes get a permanent position when the graph is built (or when a
    new helper appears); later graph relayouts never move them again.
    """
    helper_nodes = [node for node in (helper_nodes or []) if node is not None]
    if not helper_nodes:
        return []
    inputs = list(color_inputs) + list(alpha_inputs)
    texture_target = _first_input_with_source(
        inputs, {"tex", "tex_alpha"})
    raster_target = _first_input_with_source(
        inputs, {"raster", "raster_alpha"})
    texture_y = input_tops.get(texture_target, top)
    raster_y = input_tops.get(raster_target, top)
    matrix_node = next(
        (node for node in helper_nodes
         if node.bl_idname == BMDTevTextureMatrix.bl_idname), None)
    matrix_height = (_editor_node_height(matrix_node)
                     if matrix_node is not None else 0.0)
    entries = []
    indirect_left = []
    for order, node in enumerate(helper_nodes):
        if node.bl_idname == BMDTevTextureMatrix.bl_idname:
            desired = texture_y
            priority = 0
        elif node.bl_idname == BMDTevSwapTable.bl_idname:
            sides = set()
            for stage_sides in _swap_node_sides(
                    getattr(node, "id_data", None), node).values():
                sides.update(stage_sides)
            if "TEXTURE" in sides or not sides:
                desired = texture_y
                if matrix_node is not None:
                    desired -= matrix_height + EDITOR_V_GAP
                priority = 1
            else:
                desired = raster_y
                priority = 2
        elif node.bl_idname == "BMDTevIndirectEffect":
            desired = texture_y
            priority = 3
        elif node.bl_idname == "BMDTevIndirectMap":
            desired = texture_y
            indirect_left.append((float(desired), 4, order, node))
            continue
        elif node.bl_idname == "BMDTevIndirectMatrix":
            desired = texture_y
            indirect_left.append((float(desired), 5, order, node))
            continue
        else:
            desired = top
            priority = 3
        entries.append((float(desired), priority, order, node))
    effect_anchor = next(
        (node for node in helper_nodes
         if node.bl_idname == "BMDTevIndirectEffect"), None)
    if effect_anchor is None:
        entries.extend(indirect_left)
        indirect_left = []
    entries.sort(key=lambda item: (-item[0], item[1], item[2]))
    indirect_left.sort(key=lambda item: (-item[0], item[1], item[2]))
    right = EDITOR_INPUT_X - EDITOR_HELPER_GAP

    def rect(node):
        x, y = _absolute_location(node)
        return (float(x), float(y), _editor_node_width(node),
                _editor_node_height(node))

    obstacles = [rect(node) for node in helper_nodes
                 if _helper_position_fixed(node)]
    effect_rect = None
    limit = None
    for desired, _priority, _order, node in entries:
        width = _editor_node_width(node)
        height = _editor_node_height(node)
        x = right - width
        if _helper_position_fixed(node):
            if node is effect_anchor:
                effect_rect = rect(node)
            continue
        y = desired
        if limit is not None and y > limit:
            y = limit
        # Never overlap an already fixed/placed helper (for example a new
        # Texture Matrix added to a stage whose Swap nodes are already fixed).
        for _ in range(len(obstacles) + 2):
            moved = False
            for ox, oy, ow, oh in obstacles:
                if x < ox + ow and ox < x + width:
                    if (y - height) < oy and (oy - oh) < y:
                        y = oy + EDITOR_V_GAP
                        moved = True
                        break
            if not moved:
                break
        _set_absolute_location(node, x, y)
        _mark_helper_position_fixed(node)
        obstacles.append((x, y, width, height))
        limit = y - height - EDITOR_V_GAP
        if node is effect_anchor:
            effect_rect = (float(x), float(y), width, height)

    # Indirect Map/Matrix sit in a column directly to the left of their
    # Indirect Effect node, aligned to its top and to each other's right edge.
    if indirect_left and effect_rect is not None:
        effect_x, effect_y = effect_rect[0], effect_rect[1]
        column_right = effect_x - EDITOR_MATH_GAP
        cursor_y = effect_y
        for _desired, _priority, _order, node in indirect_left:
            width = _editor_node_width(node)
            height = _editor_node_height(node)
            if _helper_position_fixed(node):
                _nx, ny = _absolute_location(node)
                cursor_y = min(cursor_y, ny - height - EDITOR_V_GAP)
                continue
            x = column_right - width
            y = cursor_y
            for _ in range(len(obstacles) + 2):
                moved = False
                for ox, oy, ow, oh in obstacles:
                    if x < ox + ow and ox < x + width:
                        if (y - height) < oy and (oy - oh) < y:
                            y = oy - height - EDITOR_V_GAP
                            moved = True
                            break
                if not moved:
                    break
            _set_absolute_location(node, x, y)
            _mark_helper_position_fixed(node)
            obstacles.append((x, y, width, height))
            cursor_y = y - height - EDITOR_V_GAP
    return helper_nodes


def _layout_stage_nodes(frame, color_inputs, alpha_inputs,
                        color_chain, alpha_chain, color_out, alpha_out,
                        top=None, x=None, helper_nodes=None):
    """Place one TEV stage: inputs stacked, math rows aligned with A inputs.

    Colour math sits on the Color A row, alpha math on the Alpha A row and the
    output nodes end both rows.  Inputs use their drawn (or estimated) height
    so a texture input gets the same clearance as a register input.
    """
    color_inputs = list(color_inputs)
    alpha_inputs = list(alpha_inputs)
    color_chain = list(color_chain)
    alpha_chain = list(alpha_chain)
    nodes = [node for node in color_inputs + alpha_inputs
             + color_chain + alpha_chain + [color_out, alpha_out]
             if node is not None]
    if not nodes:
        return None
    if top is None:
        top = (_absolute_location(color_inputs[0])[1]
               if color_inputs else 0.0)
    if x is None:
        x = (_absolute_location(color_inputs[0])[0]
             if color_inputs else EDITOR_INPUT_X)
    top = float(top)
    x = float(x)

    input_tops = {}
    y = top
    for node in color_inputs:
        _set_absolute_location(node, x, y)
        input_tops[node] = y
        y -= _editor_node_height(node) + EDITOR_V_GAP
    # Colour and alpha blocks are separated by EDITOR_BLOCK_GAP, not by the
    # regular node gap.
    y += EDITOR_V_GAP - EDITOR_BLOCK_GAP
    alpha_top = y
    for node in alpha_inputs:
        _set_absolute_location(node, x, y)
        input_tops[node] = y
        y -= _editor_node_height(node) + EDITOR_V_GAP

    input_width = max((_editor_node_width(node)
                       for node in color_inputs + alpha_inputs),
                      default=220.0)
    chain_x = x + input_width + EDITOR_INPUT_GAP
    ends = []
    for chain, row in ((color_chain, top), (alpha_chain, alpha_top)):
        cursor = chain_x
        for node in chain:
            _set_absolute_location(node, cursor, row)
            cursor += _editor_node_width(node) + EDITOR_MATH_GAP
        ends.append(cursor - EDITOR_MATH_GAP if chain else chain_x)
    if color_out is not None or alpha_out is not None:
        out_x = (max(ends) + EDITOR_OUTPUT_GAP) if ends else chain_x
        if color_out is not None:
            _set_absolute_location(color_out, out_x, top)
        if alpha_out is not None:
            _set_absolute_location(alpha_out, out_x, alpha_top)
    helpers = _layout_stage_helpers(
        helper_nodes, color_inputs, alpha_inputs, input_tops, top)
    return min(_absolute_location(node)[1] - _editor_node_height(node)
               for node in nodes + helpers)


def _stage_frames(tree):
    frames = [node for node in getattr(tree, "nodes", ())
              if node.type == "FRAME"
              and node.get("bmd_tev_stage") is not None]
    return sorted(frames,
                  key=lambda item: _int(item.get("bmd_tev_stage"), 0))


def _math_lane(node):
    lane = str(getattr(node, "lane", "") or "")
    if lane in {"COLOR", "ALPHA"}:
        return lane
    return "COLOR"


def _ordered_math_chain(nodes):
    """Order a stage's math nodes by data flow, not by current position.

    Newly created nodes start at the default location, so sorting by X puts
    them in arbitrary slots and makes Lerp/Compare nodes swap places.
    """
    nodes = list(nodes)
    if len(nodes) <= 1:
        return nodes
    node_set = set(nodes)
    incoming = {node: [] for node in nodes}
    outgoing = {node: [] for node in nodes}
    for node in nodes:
        for socket in node.outputs:
            for link in socket.links:
                target = link.to_node
                if target in node_set and target is not node:
                    incoming[target].append(node)
                    outgoing[node].append(target)
    ordered = []
    visited = set()

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        ordered.append(node)
        for target in sorted(outgoing[node],
                             key=lambda item: (_absolute_location(item)[0],
                                               item.name)):
            visit(target)

    roots = sorted((node for node in nodes if not incoming[node]),
                   key=lambda item: (_absolute_location(item)[0], item.name))
    for root in roots:
        visit(root)
    for node in nodes:
        if node not in visited:
            ordered.append(node)
    return ordered


def relayout_editor_tree(tree, top=None):
    """Re-place every stage in an existing tree without recreating nodes."""
    with _suppress_tree_updates():
        return _relayout_editor_tree_impl(tree, top)


def _relayout_editor_tree_impl(tree, top=None):
    if tree is None or _BUILDING or _undo_active():
        return
    frames = _stage_frames(tree)
    if not frames:
        return
    
    band_counts = _register_band_counts(tree)
    placed = 0
    cursor = top
    for frame in frames:
        children = [node for node in tree.nodes
                    if node.parent == frame and not _is_register_reroute(node)]
        inputs = [node for node in children
                  if node.bl_idname.startswith("BMDTevInput")]
        color_inputs = sorted(
            (node for node in inputs if node.lane == "COLOR"),
            key=lambda item: _int(getattr(item, "slot", 0)))
        alpha_inputs = sorted(
            (node for node in inputs if node.lane != "COLOR"),
            key=lambda item: _int(getattr(item, "slot", 0)))
        color_chain = _ordered_math_chain(
            (node for node in children
             if node.bl_idname in _MATH_IDNAMES
             and _math_lane(node) == "COLOR"))
        alpha_chain = _ordered_math_chain(
            (node for node in children
             if node.bl_idname in _MATH_IDNAMES
             and _math_lane(node) == "ALPHA"))
        color_out = next((node for node in children
                          if node.bl_idname == BMDTevColorOut.bl_idname), None)
        alpha_out = next((node for node in children
                          if node.bl_idname == BMDTevAlphaOut.bl_idname), None)
        if cursor is None:
            cursor = 0.0
        x = EDITOR_INPUT_X
        stage_index = _int(frame.get("bmd_tev_stage", -1))
        block_top = float(cursor)
        if placed:
            block_top -= 20.0 * float(band_counts.get(stage_index, 0))
        helpers = [node for node in tree.nodes
                   if _is_stage_helper_node(node)
                   and _int(getattr(node, "stage", -1)) == stage_index]
        for helper in helpers:
            _refresh_helper_node(helper)
        bottom = _layout_stage_nodes(
            frame, color_inputs, alpha_inputs, color_chain, alpha_chain,
            color_out, alpha_out, top=block_top, x=x,
            helper_nodes=helpers)
        if bottom is None:
            continue
        placed += 1
        cursor = bottom - STAGE_BLOCK_GAP
    try:
        _sync_register_links(tree)
    except Exception:
        pass


def _stage_reorder_mapping(count, source, target):
    """Map old TEV stage index to its index after popping/inserting source."""
    mapping = {index: index for index in range(max(0, int(count)))}
    if source < target:
        for index in range(source + 1, target + 1):
            mapping[index] = index - 1
    elif source > target:
        for index in range(target, source):
            mapping[index] = index + 1
    mapping[source] = target
    return mapping


def _indirect_map_matrix_targets(tree, node):
    effects = []
    if tree is None or node is None:
        return effects
    socket = ("Ind Map" if node.bl_idname == "BMDTevIndirectMap"
              else "Ind Matrix")
    for link in tree.links:
        try:
            if (link.from_node == node
                    and link.from_socket.name == socket
                    and link.to_node.bl_idname == "BMDTevIndirectEffect"):
                effects.append(link.to_node)
        except Exception:
            continue
    return effects


def reorder_tev_stage_frames(material, source, target, tree=None):
    """Move existing TEV Editor stage frames without rebuilding their nodes."""
    if material is None:
        return False
    if tree is None:
        name = str(material.get("bmd_tev_editor_tree", "") or "")
        tree = bpy.data.node_groups.get(name) if name else None
        if tree is not None and (tree.bl_idname != TREE_IDNAME
                or str(tree.get("bmd_material", "") or "") not in
                ("", material.name)):
            tree = None
    if tree is None:
        return False
    try:
        source = int(source)
        target = int(target)
    except (TypeError, ValueError):
        return False
    if source == target:
        return False
    frames = _stage_frames(tree)
    frames_by_stage = {}
    for frame in frames:
        stage = _int(frame.get("bmd_tev_stage", -1), -1)
        if stage >= 0:
            frames_by_stage[stage] = frame
    if not frames_by_stage:
        return False
    if source not in frames_by_stage or target not in frames_by_stage:
        return False
    count = max(max(frames_by_stage), source, target) + 1
    mapping = _stage_reorder_mapping(count, source, target)

    children_by_stage = {}
    old_highs = {}
    old_lows = {}
    for old, frame in frames_by_stage.items():
        children = [node for node in tree.nodes
                    if node.parent == frame and not _is_register_reroute(node)]
        children_by_stage[old] = children
        nodes = list(children)
        for node in tree.nodes:
            if (node not in nodes and _is_stage_helper_node(node)
                    and node.parent is None
                    and _int(getattr(node, "stage", -1), -1) == old):
                nodes.append(node)
        if not nodes:
            nodes = [frame]
        high = max(_absolute_location(node)[1] for node in nodes)
        low = min(_absolute_location(node)[1] - _editor_node_height(node)
                  for node in nodes)
        old_highs[old] = high
        old_lows[old] = low

    effect_stage = {}
    for node in tree.nodes:
        if node.bl_idname != "BMDTevIndirectEffect":
            continue
        old = _int(getattr(node, "stage", -1), -1)
        if old in mapping:
            effect_stage[node.name] = mapping[old]

    helper_stage = {}
    for node in tree.nodes:
        if not _is_stage_helper_node(node):
            continue
        old = _int(getattr(node, "stage", -1), -1)
        if old < 0:
            continue
        if node.bl_idname in ("BMDTevIndirectMap", "BMDTevIndirectMatrix"):
            linked = [effect_stage[effect.name]
                      for effect in _indirect_map_matrix_targets(tree, node)
                      if effect.name in effect_stage]
            new_stage = min(linked) if linked else mapping.get(old, old)
        else:
            new_stage = mapping.get(old, old)
        helper_stage[node.name] = new_stage

    global _BUILDING
    previous_building = _BUILDING
    _BUILDING = True
    try:
        for old, frame in frames_by_stage.items():
            new = mapping.get(old, old)
            frame["bmd_tev_stage"] = int(new)
            frame.label = f"TEV Stage {int(new)}"
        for old, children in children_by_stage.items():
            new = mapping.get(old, old)
            if new == old:
                continue
            for node in children:
                if _is_stage_helper_node(node):
                    continue
                try:
                    if hasattr(node, "stage"):
                        node.stage = int(new)
                except Exception:
                    pass
        for node in tree.nodes:
            if not _is_stage_helper_node(node):
                continue
            new = helper_stage.get(node.name)
            if new is None:
                continue
            old = _int(getattr(node, "stage", -1), -1)
            if new != old:
                try:
                    node.stage = int(new)
                except Exception:
                    pass
        for node in tree.nodes:
            if not _is_input_node(node):
                continue
            try:
                _refresh_input(node, force=True)
            except Exception:
                pass
        for node in tree.nodes:
            if (_is_stage_helper_node(node)
                    and _int(getattr(node, "stage", -1), -1) >= 0):
                try:
                    _refresh_helper_node(node)
                except Exception:
                    pass
        
        inverse = {}
        for old in frames_by_stage:
            inverse[mapping.get(old, old)] = old
        band_counts = _register_band_counts(tree)
        ordered_new = sorted(inverse)
        cursor = max(old_highs.values())
        for position, new_index in enumerate(ordered_new):
            old = inverse[new_index]
            frame = frames_by_stage[old]
            high = old_highs[old]
            low = old_lows[old]
            delta = float(cursor) - float(high)
            location = frame.location
            frame.location = (float(location.x),
                              float(location.y) + delta)
            next_reserve = 0.0
            if position + 1 < len(ordered_new):
                next_index = ordered_new[position + 1]
                next_reserve = 20.0 * float(band_counts.get(next_index, 0))
            cursor = (cursor - (high - low) - STAGE_BLOCK_GAP
                      - next_reserve)
        _snapshot_structure(tree)
    finally:
        _BUILDING = previous_building
    try:
        tree.update_tag()
    except Exception:
        pass
    return True


def append_tev_stage_frame(material, stage_index=None, tree=None):
    """Create only the new TEV Stage frame at the bottom of the graph."""
    if material is None:
        return False
    data = bm.material_data(material)
    if data is None:
        return False
    if tree is None:
        name = str(material.get("bmd_tev_editor_tree", "") or "")
        tree = bpy.data.node_groups.get(name) if name else None
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
    if tree is None:
        return False
    used = bm._used_stages(data)
    if not used:
        return False
    if stage_index is None:
        stage_index = max(index for index, _stage in used)
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False
    if not any(index == stage_index for index, _stage in used):
        return False
    if _stage_frame_for_index(tree, stage_index) is not None:
        return False
    stages = data.get("tevStage") or []
    stage = (stages[stage_index]
             if 0 <= stage_index < len(stages) else None) or {}
    frames = _stage_frames(tree)
    if frames:
        last = max(frames, key=lambda item: _int(
            item.get("bmd_tev_stage", -1), -1))
        old_index = _int(last.get("bmd_tev_stage", -1), -1)
        children = [node for node in tree.nodes
                    if (node.parent == last and not _is_register_reroute(node))
                    or (_is_stage_member_node(node)
                        and _int(getattr(node, "stage", -1), -1) == old_index)]
        if children:
            bottom = min(_absolute_location(node)[1]
                         - _editor_node_height(node) for node in children)
        else:
            bottom = float(last.location.y) - 100.0
        top = bottom - STAGE_BLOCK_GAP
        try:
            counts = _register_band_counts_from_data(
                data, _stage_branch_mute_map(tree))
            top -= 20.0 * float(counts.get(stage_index, 0))
        except Exception:
            pass
    else:
        top = 0.0
    global _BUILDING
    previous_building = _BUILDING
    _BUILDING = True
    try:
        builder = _EditorBuilder(material, data, tree)
        builder._stage_body(stage_index, stage, top)
        _snapshot_structure(tree)
    finally:
        _BUILDING = previous_building
    try:
        tree.update_tag()
    except Exception:
        pass
    return True


def _stage_index_map_without(deleted):
    removed = sorted({int(index) for index in deleted})

    def remap(old):
        return int(old) - sum(1 for item in removed if item < int(old))
    return remap


def _reindex_tev_tree_after_delete(tree, material, deleted):
    """Shift remaining TEV Stage frames and nodes after stage removal."""
    if tree is None:
        return
    remap = _stage_index_map_without(deleted)
    frames_by_old = {}
    for frame in _stage_frames(tree):
        old = _int(frame.get("bmd_tev_stage", -1), -1)
        if old >= 0 and old not in deleted:
            frames_by_old[old] = frame
    effect_new = {}
    for node in tree.nodes:
        if node.bl_idname != "BMDTevIndirectEffect":
            continue
        old = _int(getattr(node, "stage", -1), -1)
        if old >= 0 and old not in deleted:
            effect_new[node.name] = remap(old)
    helper_new = {}
    for node in tree.nodes:
        if not _is_stage_helper_node(node):
            continue
        old = _int(getattr(node, "stage", -1), -1)
        if old < 0 or old in deleted:
            continue
        if node.bl_idname in ("BMDTevIndirectMap", "BMDTevIndirectMatrix"):
            linked = [effect_new[effect.name]
                      for effect in _indirect_map_matrix_targets(tree, node)
                      if effect.name in effect_new]
            helper_new[node.name] = min(linked) if linked else remap(old)
        else:
            helper_new[node.name] = remap(old)
    children_by_old = {}
    old_highs = {}
    old_lows = {}
    for old, frame in frames_by_old.items():
        children = [node for node in tree.nodes
                    if node.parent == frame and not _is_register_reroute(node)]
        children_by_old[old] = children
        nodes = list(children)
        if not nodes:
            nodes = [frame]
        old_highs[old] = max(_absolute_location(node)[1] for node in nodes)
        old_lows[old] = min(_absolute_location(node)[1]
                            - _editor_node_height(node) for node in nodes)
    for old, frame in frames_by_old.items():
        new = remap(old)
        frame["bmd_tev_stage"] = int(new)
        frame.label = f"TEV Stage {int(new)}"
    for old, children in children_by_old.items():
        new = remap(old)
        if new == old:
            continue
        for node in children:
            if _is_stage_helper_node(node):
                continue
            try:
                if hasattr(node, "stage"):
                    node.stage = int(new)
            except Exception:
                pass
    for node in tree.nodes:
        if not _is_stage_helper_node(node):
            continue
        new = helper_new.get(node.name)
        if new is None:
            continue
        if _int(getattr(node, "stage", -1), -1) != new:
            try:
                node.stage = int(new)
            except Exception:
                pass
    for node in tree.nodes:
        if not _is_input_node(node):
            continue
        try:
            _refresh_input(node, force=True)
        except Exception:
            pass
    for node in tree.nodes:
        if (_is_stage_helper_node(node)
                and _int(getattr(node, "stage", -1), -1) >= 0):
            try:
                _refresh_helper_node(node)
            except Exception:
                pass
    inverse = {remap(old): old for old in frames_by_old}
    if inverse:
        band_counts = _register_band_counts(tree)
        ordered_new = sorted(inverse)
        cursor = old_highs[min(frames_by_old)]
        for position, new_index in enumerate(ordered_new):
            old = inverse[new_index]
            frame = frames_by_old[old]
            high = old_highs[old]
            low = old_lows[old]
            delta = float(cursor) - float(high)
            location = frame.location
            frame.location = (float(location.x),
                              float(location.y) + delta)
            next_reserve = 0.0
            if position + 1 < len(ordered_new):
                next_index = ordered_new[position + 1]
                next_reserve = 20.0 * float(band_counts.get(next_index, 0))
            cursor = (cursor - (high - low) - STAGE_BLOCK_GAP
                      - next_reserve)


def _absorb_deleted_stage_frames(tree, model, material):
    """Delete TEV stages whose frames were removed by the user."""
    if _LIFECYCLE_SUSPENDED:
        return False
    if tree is None or model is None or material is None:
        return False
    data = bm.material_data(material)
    if data is None:
        return False
    expected_frames = {}
    for entry in model.get("nodes") or []:
        if (str(entry.get("node_type", "")) != "FRAME"
                or _int(entry.get("stage", -1), -1) < 0):
            continue
        expected_frames[str(entry.get("name", ""))] = _int(
            entry.get("stage", -1), -1)
    if not expected_frames:
        return False
    actual_frames = {node.name for node in tree.nodes if node.type == "FRAME"}
    missing = {name: stage for name, stage in expected_frames.items()
               if name not in actual_frames}
    if not missing:
        return False
    used = bm._used_stages(data)
    deleted = sorted({stage for stage in missing.values() if stage >= 0},
                     reverse=True)
    if not deleted or len(used) <= len(deleted):
        # Never remove the last TEV Stage (or all stages at once).
        return False
    stages = list(data.get("tevStage") or [])
    deleted = [stage for stage in deleted
               if 0 <= stage < len(stages) and stages[stage]]
    if not deleted or len(used) <= len(deleted):
        return False
    frame_names = {name for name, stage in missing.items()
                   if stage in deleted}
    model_by_name = {str(entry.get("name", "")): entry
                     for entry in (model.get("nodes") or [])}
    global _BUILDING
    previous_building = _BUILDING
    _BUILDING = True
    try:
        for node in list(tree.nodes):
            entry = model_by_name.get(node.name)
            parent_name = str(entry.get("parent", "") or "") if entry else ""
            belongs_parent = parent_name in frame_names
            node_stage = _stage_member_index(node)
            belongs_stage = (_is_stage_member_node(node)
                             and node_stage in deleted)
            if not (belongs_parent or belongs_stage):
                continue
            try:
                tree.nodes.remove(node)
            except Exception:
                pass
        removed = []
        for stage in sorted(deleted, reverse=True):
            if bm.delete_tev_stage(material, stage):
                removed.append(stage)
        if not removed:
            return False
        _reindex_tev_tree_after_delete(tree, material, removed)
        _snapshot_structure(tree)
    finally:
        _BUILDING = previous_building
    try:
        tree.update_tag()
    except Exception:
        pass
    try:
        bm.schedule_tev_preview_rebuild(material)
    except Exception:
        pass
    try:
        bm._tag_redraw_all()
    except Exception:
        pass
    return True


class _EditorBuilder:
    """Per-stage TEV editor preview with explicit A/B/C/D input nodes."""

    def __init__(self, material, data, tree):
        self.material = material
        self.data = data
        self.tree = tree
        self.count = min(_int(data.get("tevStageCount", 0)), 16)
        self.stages = list(data.get("tevStage") or [])[:16]

    def _node(self, idname, location, frame=None, color=None):
        node = self.tree.nodes.new(idname)
        if color is None:
            _apply_node_color(node)
        else:
            try:
                node.use_custom_color = True
                node.color = color
            except Exception:
                pass
        node.location = location
        try:
            node.width = 220.0
        except Exception:
            pass
        if frame is not None:
            try:
                node.parent = frame
            except Exception:
                pass
        return node

    def _frame(self, index, top):
        try:
            frame = self.tree.nodes.new("NodeFrame")
        except Exception:
            return None
        frame.label = f"TEV Stage {index}"
        try:
            frame["bmd_tev_stage"] = int(index)
        except Exception:
            pass
        frame.use_custom_color = True
        frame.color = TREE_COLOR
        try:
            frame[_STAGE_MUTE_COLOR_PROP] = 0
            frame[_STAGE_MUTE_ALPHA_PROP] = 0
        except Exception:
            pass
        frame.location = (EDITOR_INPUT_X - 30.0, top + 100.0)
        return frame

    def _input(self, index, lane, label, source, location, frame, slot=0):
        cls = _input_class_for_source(source)
        node = self._node(cls.bl_idname, location, frame)
        try:
            node.width = _input_node_width(source)
        except Exception:
            pass
        node.material_name = self.material.name
        node["bmd_material"] = self.material.name
        node.stage = int(index)
        node.slot = int(slot)
        node.lane = lane
        node["bmd_input_label"] = label
        orders = self.data.get("tevOrder") or []
        order = orders[index] if index < len(orders) else None
        texmap = _int(order[1], 0xFF) if order and len(order) > 1 else 0
        if texmap == 0xFF:
            texmap = 0
        texmap = max(0, min(7, texmap))
        global _BUILDING
        previous_building = _BUILDING
        _BUILDING = True
        try:
            node.texmap = int(texmap)
            node.source = source
            if source == "konst":
                if lane == "ALPHA":
                    selector = _selector(self.data.get("kAlphaSel"), index)
                    node.konst_selector = (
                        f"k{selector - 28}a"
                        if 28 <= selector <= 31 else "k0a")
                else:
                    selector = _selector(self.data.get("kColorSel"), index)
                    node.konst_selector = (
                        f"k{selector - 12}" if 12 <= selector <= 15 else "k0")
        finally:
            _BUILDING = previous_building
        if lane == "COLOR":
            for socket in list(node.outputs):
                if socket.name == "Alpha":
                    node.outputs.remove(socket)
        else:
            for socket in list(node.outputs):
                if socket.name == "Color":
                    node.outputs.remove(socket)
        _refresh_input(node, force=True)
        return node

    def _helper(self, idname, index, label, matrix_index=None):
        node = self._node(idname, (-400.0, 0.0), None)
        try:
            node.width = _HELPER_WIDTHS.get(idname, EDITOR_HELPER_WIDTH)
        except Exception:
            pass
        node.stage = int(index)
        if idname == BMDTevTextureMatrix.bl_idname:
            node.matrix_index = (-1 if matrix_index is None
                                 else int(matrix_index))
        node.material_name = self.material.name
        node["bmd_material"] = self.material.name
        node.label = f"Stage {index} \u00b7 {label}"
        _refresh_helper_node(node)
        return node

    def _math(self, cls, index, lane, label, frame):
        node = self.tree.nodes.new(cls.bl_idname)
        _apply_node_color(node)
        _set_math_props(node, stage=int(index),
                        lane="ALPHA" if lane == "ALPHA" else "COLOR")
        node.material_name = self.material.name
        node["bmd_material"] = self.material.name
        try:
            node.width = 200.0 if cls is BMDTevLerp else 140.0
        except Exception:
            pass
        try:
            node.parent = frame
        except Exception:
            pass
        prefix = "Alpha" if lane == "ALPHA" else "Color"
        node.label = f"{prefix} · {label}"
        if cls is BMDTevLerp:
            try:
                node.compare_mode = ("RGB8" if lane == "ALPHA" else "R8")
            except Exception:
                pass
        try:
            node._rebuild_sockets()
        except Exception:
            pass
        return node

    @staticmethod
    def _lane_input(node, name, lane):
        return node.inputs[name]

    @staticmethod
    def _lane_output(node, lane):
        return node.outputs["Out"]

    def _outputs(self, index, stage, frame):
        color_out = self._node(BMDTevColorOut.bl_idname, (0.0, 0.0), frame)
        color_out.stage = int(index)
        color_out.lane = "COLOR"
        color_out.material_name = self.material.name
        color_out["bmd_material"] = self.material.name
        color_out.label = "Color Output"
        color_reg = _int(stage.get("colorReg", 0))
        _set_math_props(color_out, reg=str(max(0, min(3, color_reg))))

        alpha_out = self._node(BMDTevAlphaOut.bl_idname, (0.0, 0.0), frame)
        alpha_out.stage = int(index)
        alpha_out.lane = "ALPHA"
        alpha_out.material_name = self.material.name
        alpha_out["bmd_material"] = self.material.name
        alpha_out.label = "Alpha Output"
        alpha_reg = _int(stage.get("alphaReg", 0))
        _set_math_props(alpha_out, reg=str(max(0, min(3, alpha_reg))))
        return color_out, alpha_out

    def _bias_chain(self, index, stage, lane, inputs, frame):
        tree = self.tree
        prefix = "alpha" if lane == "ALPHA" else "color"
        op = _int(stage.get(f"{prefix}Op", 0))
        bias = _int(stage.get(f"{prefix}Bias", 0))
        source = "Color" if lane == "COLOR" else "Alpha"
        lane_prefix = "Alpha" if lane == "ALPHA" else "Color"

        lerp = self._math(BMDTevLerp, index, lane,
                          "Compare" if bias == 3 else "Lerp", frame)
        combine = self._math(BMDTevCombine, index, lane, "Operation", frame)
        if bias == 3:
            _set_math_props(
                lerp, mode="COMPARE", equal="EQ" if (op & 1) else "GT",
                compare_mode=_compare_mode_for_op(op, lane))
            lerp._rebuild_sockets()
            for slot, label in enumerate(
                    (f"{lane_prefix} A", f"{lane_prefix} B", "True")):
                tree.links.new(inputs[slot].outputs[source],
                               lerp.inputs[label])
            _set_math_props(combine, operation="ADD", compare=True)
            combine.label = _combine_node_label(lane, "ADD")
            tree.links.new(self._lane_output(lerp, lane),
                           combine.inputs["In"])
            tree.links.new(inputs[3].outputs[source],
                           combine.inputs[f"{lane_prefix} D"])
            return self._lane_output(combine, lane), [lerp, combine]

        _set_math_props(lerp, mode="LERP", equal="GT")
        lerp._rebuild_sockets()
        tree.links.new(inputs[0].outputs[source],
                       lerp.inputs[f"{lane_prefix} A"])
        tree.links.new(inputs[1].outputs[source],
                       lerp.inputs[f"{lane_prefix} B"])
        tree.links.new(inputs[2].outputs[source], lerp.inputs["Factor"])

        _set_math_props(combine, operation="SUB" if op == 1 else "ADD",
                        compare=False)
        combine.label = _combine_node_label(lane, "SUB" if op == 1 else "ADD")
        tree.links.new(self._lane_output(lerp, lane), combine.inputs["In"])
        tree.links.new(inputs[3].outputs[source],
                       combine.inputs[f"{lane_prefix} D"])

        bias_node = self._math(BMDTevBias, index, lane, "Bias", frame)
        _set_math_props(bias_node, bias=max(0, min(2, bias)))
        bias_node._rebuild_sockets()
        tree.links.new(self._lane_output(combine, lane),
                       bias_node.inputs["In"])
        return self._lane_output(bias_node, lane), [lerp, combine, bias_node]

    def _lane_chain(self, index, stage, lane, inputs, frame):
        prefix = "alpha" if lane == "ALPHA" else "color"
        scale = _int(stage.get(f"{prefix}Scale", 0))
        clamp = bool(_int(stage.get(f"{prefix}Clamp", 0)))
        result, chain = self._bias_chain(index, stage, lane, inputs, frame)

        scale_node = self._math(BMDTevScale, index, lane, "Scale", frame)
        _set_math_props(
            scale_node,
            scale={0: "X1", 1: "X2", 2: "X4", 3: "XH"}.get(scale, "X1"))
        self.tree.links.new(result, scale_node.inputs["In"])
        result = self._lane_output(scale_node, lane)
        chain.append(scale_node)

        clamp_node = self._math(BMDTevClamp, index, lane, "Clamp", frame)
        _set_math_props(clamp_node, clamp=clamp)
        self.tree.links.new(result, clamp_node.inputs["In"])
        result = self._lane_output(clamp_node, lane)
        chain.append(clamp_node)
        return result, chain

    def _stage_body(self, index, stage, top):
        tree = self.tree
        frame = self._frame(index, top)
        color_args = list(stage.get("colorIn") or [])[:4]
        color_args += [15] * (4 - len(color_args))
        alpha_args = list(stage.get("alphaIn") or [])[:4]
        alpha_args += [7] * (4 - len(alpha_args))

        color_inputs = []
        for slot, label in enumerate("ABCD"):
            source = _color_arg_source(color_args[slot])
            node = self._input(
                index, "COLOR", f"Color {label}", source,
                (EDITOR_INPUT_X, 0.0), frame, slot)
            color_inputs.append(node)
        alpha_inputs = []
        for slot, label in enumerate("ABCD"):
            source = _alpha_arg_source(alpha_args[slot])
            node = self._input(
                index, "ALPHA", f"Alpha {label}", source,
                (EDITOR_INPUT_X, 0.0), frame, slot)
            alpha_inputs.append(node)

        color_out, alpha_out = self._outputs(index, stage, frame)
        color_result, color_chain = self._lane_chain(
            index, stage, "COLOR", color_inputs, frame)
        alpha_result, alpha_chain = self._lane_chain(
            index, stage, "ALPHA", alpha_inputs, frame)
        tree.links.new(color_result, color_out.inputs["Color"])
        tree.links.new(alpha_result, alpha_out.inputs["Alpha"])
        matrix_index = _stage_matrix_index(self.material, index, self.data)
        helper_nodes = []
        matrix_node = None
        if matrix_index is not None:
            matrix_node = self._helper(
                BMDTevTextureMatrix.bl_idname, index, "Texture Matrix",
                matrix_index=matrix_index)
            helper_nodes.append(matrix_node)
        tex_swap, ras_swap = _stage_swap_indices(
            self.material, index, self.data)
        table0_identity = _swap_table_is_identity(self.data, 0)
        tex_needs = tex_swap != 0 or not table0_identity
        ras_needs = ras_swap != 0 or not table0_identity
        if tex_swap == ras_swap:
            if tex_needs:
                swap_node = _new_swap_table_node(
                    tree, self.material, index, tex_swap)
                _link_swap_node_to_stage(tree, swap_node, index)
                helper_nodes.append(swap_node)
        else:
            if tex_needs:
                tex_node = _new_swap_table_node(
                    tree, self.material, index, tex_swap)
                _link_swap_node_to_stage(
                    tree, tex_node, index, ("TEXTURE",))
                helper_nodes.append(tex_node)
            if ras_needs:
                ras_node = _new_swap_table_node(
                    tree, self.material, index, ras_swap)
                _link_swap_node_to_stage(
                    tree, ras_node, index, ("RASTER",))
                helper_nodes.append(ras_node)
        if matrix_node is not None:
            _link_matrix_node_to_stage(tree, matrix_node, index)
        _sync_indirect_nodes_for_stage(tree, self.material, index)
        helper_nodes.extend(
            node for node in tree.nodes
            if _is_stage_helper_node(node)
            and _int(getattr(node, "stage", -1), -1) == index
            and node not in helper_nodes)
        return _layout_stage_nodes(
            frame, color_inputs, alpha_inputs, color_chain, alpha_chain,
            color_out, alpha_out, top=top, x=EDITOR_INPUT_X,
            helper_nodes=helper_nodes)

    def build(self):
        top = 0.0
        band_counts = _register_band_counts_from_data(self.data)
        for index in range(self.count):
            if index:
                top -= 20.0 * float(band_counts.get(index, 0))
            stage = self.stages[index] if index < len(self.stages) else {}
            bottom = self._stage_body(index, stage or {}, top)
            if bottom is not None:
                top = bottom - STAGE_BLOCK_GAP


def rebuild_stage_bias(tree, stage_index, lane):
    """Rebuild only the bias-dependent part of one lane's math chain."""
    if tree is None or _BUILDING:
        return
    material = bpy.data.materials.get(str(tree.get("bmd_material", "") or ""))
    data = bm.material_data(material) if material is not None else None
    if data is None:
        return
    stage_index = _int(stage_index)
    stages = list(data.get("tevStage") or [])
    stage = (dict(stages[stage_index] or {})
             if 0 <= stage_index < len(stages) else {})
    lane = "ALPHA" if str(lane) == "ALPHA" else "COLOR"
    prefix = "alpha" if lane == "ALPHA" else "color"
    bias = _int(stage.get(f"{prefix}Bias", 0))
    op = _int(stage.get(f"{prefix}Op", 0))
    frame = next((node for node in tree.nodes
                  if node.type == "FRAME"
                  and _int(node.get("bmd_tev_stage", -1)) == stage_index), None)
    if frame is None:
        return
    children = [node for node in tree.nodes
                if node.parent == frame and not _is_register_reroute(node)]
    inputs = sorted(
        (node for node in children
         if node.bl_idname.startswith("BMDTevInput")
         and _math_lane(node) == lane),
        key=lambda item: _int(item.slot))
    if len(inputs) != 4:
        return
    scale = next((node for node in children
                  if node.bl_idname == BMDTevScale.bl_idname
                  and _math_lane(node) == lane), None)
    if scale is None:
        try:
            build_tev_tree(material)
        except Exception:
            pass
        return

    def lane_node(cls):
        return next((node for node in children
                     if node.bl_idname == cls.bl_idname
                     and _math_lane(node) == lane), None)

    lerp = lane_node(BMDTevLerp)
    combine = lane_node(BMDTevCombine)
    bias_node = lane_node(BMDTevBias)
    builder = _EditorBuilder(material, data, tree)
    lane_prefix = "Alpha" if lane == "ALPHA" else "Color"
    source = "Color" if lane == "COLOR" else "Alpha"

    if lerp is None:
        lerp = builder._math(BMDTevLerp, stage_index, lane, "Lerp", frame)
    if combine is None:
        combine = builder._math(BMDTevCombine, stage_index, lane,
                                "Operation", frame)

    def relink(socket, source_value):
        for link in list(socket.links):
            tree.links.remove(link)
        tree.links.new(source_value, socket)

    compare = bias == 3
    if compare:
        previous = str(lerp.mode)
        _set_math_props(
            lerp, mode="COMPARE", equal="EQ" if (op & 1) else "GT",
            compare_mode=_compare_mode_for_op(op, lane))
        if previous != "COMPARE":
            lerp._rebuild_sockets()
        lerp.label = f"{lane_prefix} · Compare"
        for slot, label in enumerate(
                (f"{lane_prefix} A", f"{lane_prefix} B", "True")):
            relink(lerp.inputs[label], inputs[slot].outputs[source])
        _set_math_props(combine, operation="ADD", compare=True)
        combine.label = _combine_node_label(lane, "ADD")
        relink(combine.inputs["In"], builder._lane_output(lerp, lane))
        relink(combine.inputs[f"{lane_prefix} D"],
               inputs[3].outputs[source])
        if bias_node is not None:
            tree.nodes.remove(bias_node)
        result = builder._lane_output(combine, lane)
    else:
        previous = str(lerp.mode)
        _set_math_props(lerp, mode="LERP", equal="GT")
        if previous != "LERP":
            lerp._rebuild_sockets()
        lerp.label = f"{lane_prefix} · Lerp"
        relink(lerp.inputs[f"{lane_prefix} A"], inputs[0].outputs[source])
        relink(lerp.inputs[f"{lane_prefix} B"], inputs[1].outputs[source])
        relink(lerp.inputs["Factor"], inputs[2].outputs[source])
        if bias_node is None:
            bias_node = builder._math(BMDTevBias, stage_index, lane,
                                      "Bias", frame)
        _set_math_props(bias_node, bias=max(0, min(2, bias)))
        bias_node._rebuild_sockets()
        bias_node.label = f"{lane_prefix} · Bias"
        _set_math_props(combine, operation="SUB" if op == 1 else "ADD",
                        compare=False)
        combine.label = _combine_node_label(lane, "SUB" if op == 1 else "ADD")
        relink(combine.inputs["In"], builder._lane_output(lerp, lane))
        relink(combine.inputs[f"{lane_prefix} D"],
               inputs[3].outputs[source])
        relink(bias_node.inputs["In"], builder._lane_output(combine, lane))
        result = builder._lane_output(bias_node, lane)

    for link in list(scale.inputs["In"].links):
        tree.links.remove(link)
    tree.links.new(result, scale.inputs["In"])
    relayout_editor_tree(tree)
    _snapshot_structure(tree)


_REGISTER_FLOW_SYNCING = False
_REGISTER_REROUTE_PREFIX = "RegFlow "
_REGISTER_SOCKET_NAMES = ("Prev", "C0", "C1", "C2")


def _register_socket_name(register):
    reg = _int(register, -1)
    if 0 <= reg < len(_REGISTER_SOCKET_NAMES):
        return _REGISTER_SOCKET_NAMES[reg]
    return _REGISTER_SOCKET_NAMES[0]


def _is_register_socket_name(name):
    return str(name or "") in _REGISTER_SOCKET_NAMES


def _register_sockets_on(sockets):
    found = []
    try:
        for socket in sockets:
            if _is_register_socket_name(getattr(socket, "name", "")):
                found.append(socket)
    except Exception:
        pass
    return found


def _expected_register_socket_name(node, direction):
    if direction == "INPUT":
        target = _register_read_target(node)
        if target is None:
            return None
        return _register_socket_name(target[1])
    return _register_socket_name(_int(getattr(node, "reg", 0), 0))


def _find_register_socket(node, direction="INPUT"):
    if node is None:
        return None
    sockets = node.inputs if direction == "INPUT" else node.outputs
    expected = _expected_register_socket_name(node, direction)
    if expected:
        try:
            socket = sockets.get(expected)
        except Exception:
            socket = None
        if socket is not None:
            return socket
    candidates = _register_sockets_on(sockets)
    return candidates[0] if candidates else None


def _is_register_link(link):
    try:
        return (_is_register_socket_name(link.from_socket.name)
                or _is_register_socket_name(link.to_socket.name)
                or str(link.from_node.name).startswith(
                    _REGISTER_REROUTE_PREFIX)
                or str(link.to_node.name).startswith(
                    _REGISTER_REROUTE_PREFIX))
    except Exception:
        return False


def _is_register_reroute(node):
    """True for a generated register-flow pin (Reroute) node."""
    return bool(node is not None
                and str(getattr(node, "name", "")).startswith(
                    _REGISTER_REROUTE_PREFIX))


def _register_target_for_source(source, lane):
    """Return ``(producer_lane, register)`` read by a source, or None."""
    source = str(source or "")
    lane = "ALPHA" if str(lane or "COLOR") == "ALPHA" else "COLOR"
    if lane == "COLOR":
        if source == "prev":
            return ("COLOR", 0)
        if source in ("c0", "c1", "c2"):
            return ("COLOR", int(source[1]) + 1)
        if source == "prev_alpha":
            return ("ALPHA", 0)
        if source in ("c0_alpha", "c1_alpha", "c2_alpha"):
            return ("ALPHA", int(source[1]) + 1)
        return None
    # ALPHA lane sources: prev_alpha and c0..c2 (alpha components).
    if source in ("prev", "prev_alpha"):
        return ("ALPHA", 0)
    if source in ("c0", "c1", "c2"):
        return ("ALPHA", int(source[1]) + 1)
    if source in ("c0_alpha", "c1_alpha", "c2_alpha"):
        return ("ALPHA", int(source[1]) + 1)
    return None


def _register_read_target(node):
    """Return ``(lane, register)`` read by a register Input node or None.

    lane is the producer output lane (COLOR/ALPHA), register is the hardware
    TEV register id: 0 = Prev, 1..3 = C0..C2.
    """
    return _register_target_for_source(
        getattr(node, "source", ""), getattr(node, "lane", "COLOR"))


def _register_connection_groups(stage_lanes, inputs_by_stage,
                               stage_mutes=None):
    """Resolve active Input readers to nearest earlier active writers."""
    connections = []
    writers = {}
    for stage in sorted(set(stage_lanes) | set(inputs_by_stage)):
        color_muted, alpha_muted = (stage_mutes or {}).get(
            stage, (False, False))
        outputs = stage_lanes.get(stage, {})
        for node in inputs_by_stage.get(stage, ()):
            reader_lane = _branch_lane(node) or "COLOR"
            if (alpha_muted if reader_lane == "ALPHA" else color_muted):
                continue
            target = _register_read_target(node)
            if target is None:
                continue
            writer = writers.get(target)
            if writer is not None:
                connections.append((writer, stage, node))
        for lane, node in outputs.items():
            if alpha_muted if lane == "ALPHA" else color_muted:
                continue
            reg = _int(getattr(node, "reg", 0), 0)
            if 0 <= reg <= 3:
                writers[(lane, reg)] = node
    return connections


def _register_muted_display_fed_names(stage_lanes, inputs_by_stage,
                                      stage_mutes):
    """Fed-looking readers inside muted branches for UI preservation.

    Muted readers are never wired, but a reader that would be fed by an
    earlier *active* writer must keep its register pin visible and its raw
    colour field hidden.  Active readers whose writers were muted are not
    included: they read the raw register value and show the colour field.
    """
    fed = set()
    if not stage_mutes:
        return fed
    writers = {}
    for stage in sorted(set(stage_lanes) | set(inputs_by_stage)):
        color_muted, alpha_muted = stage_mutes.get(
            stage, (False, False))
        outputs = stage_lanes.get(stage, {})
        for node in inputs_by_stage.get(stage, ()):
            reader_lane = _branch_lane(node) or "COLOR"
            if not (alpha_muted if reader_lane == "ALPHA" else color_muted):
                continue
            target = _register_read_target(node)
            if target is not None and target in writers:
                fed.add(node.name)
        for lane, node in outputs.items():
            if alpha_muted if lane == "ALPHA" else color_muted:
                continue
            reg = _int(getattr(node, "reg", 0), 0)
            if 0 <= reg <= 3:
                writers[(lane, reg)] = node
    return fed


def _band_counts_from_connections(connections):
    """Number of horizontal register traces per consumer Stage."""
    band_writers = {}
    for writer, target_stage, _reader in connections:
        band_writers.setdefault(int(target_stage), set()).add(writer.name)
    return {stage: len(names) for stage, names in band_writers.items()}


def _register_band_counts(tree):
    """Band count per Stage for an existing editor tree (pre-sync)."""
    stage_lanes = {}
    inputs_by_stage = {}
    for node in getattr(tree, "nodes", ()):
        idname = str(getattr(node, "bl_idname", ""))
        stage = _int(getattr(node, "stage", -1), -1)
        if stage < 0:
            continue
        if idname in {"BMDTevColorOut", "BMDTevAlphaOut"}:
            lane = "COLOR" if idname == "BMDTevColorOut" else "ALPHA"
            stage_lanes.setdefault(stage, {})[lane] = node
        elif _is_input_node(node):
            inputs_by_stage.setdefault(stage, []).append(node)
    return _band_counts_from_connections(
        _register_connection_groups(
            stage_lanes, inputs_by_stage, _stage_branch_mute_map(tree)))


def _register_band_counts_from_data(data, stage_mutes=None):
    """Predicted band count per Stage directly from MAT3 stage records."""
    if not isinstance(data, dict):
        return {}
    stages = list(data.get("tevStage") or [])[:16]
    count = min(_int(data.get("tevStageCount", len(stages)), 0), 16)
    writers = {}
    band_writers = {}
    for stage_index in range(max(0, count)):
        stage = stages[stage_index] if stage_index < len(stages) else None
        stage = stage if isinstance(stage, dict) else {}
        color_args = list(stage.get("colorIn") or [])[:4]
        color_args += [15] * (4 - len(color_args))
        alpha_args = list(stage.get("alphaIn") or [])[:4]
        alpha_args += [7] * (4 - len(alpha_args))
        color_muted, alpha_muted = (stage_mutes or {}).get(
            stage_index, (False, False))
        if not color_muted:
            for arg in color_args:
                target = _register_target_for_source(
                    _color_arg_source(arg), "COLOR")
                if target is not None and target in writers:
                    band_writers.setdefault(
                        stage_index, set()).add(writers[target])
        if not alpha_muted:
            for arg in alpha_args:
                target = _register_target_for_source(
                    _alpha_arg_source(arg), "ALPHA")
                if target is not None and target in writers:
                    band_writers.setdefault(
                        stage_index, set()).add(writers[target])
        if not color_muted:
            color_reg = max(0, min(3, _int(stage.get("colorReg", 0), 0)))
            writers[("COLOR", color_reg)] = (stage_index, "COLOR")
        if not alpha_muted:
            alpha_reg = max(0, min(3, _int(stage.get("alphaReg", 0), 0)))
            writers[("ALPHA", alpha_reg)] = (stage_index, "ALPHA")
    return {stage: len(names) for stage, names in band_writers.items()}


def _ensure_register_socket(node, direction):
    """Ensure one dynamic register pin (Prev/C0/C1/C2) and its data type.

    Color registers use a Color pin; Alpha registers (Alpha Output and any
    Input reading an alpha component, including C# Alpha in the Color lane)
    use a Float pin.
    """
    if node is None:
        return None
    expected_name = _expected_register_socket_name(node, direction)
    if expected_name is None:
        return None
    if direction == "INPUT":
        target = _register_read_target(node)
        lane = target[0] if target is not None else "COLOR"
    else:
        lane = ("ALPHA" if str(getattr(node, "bl_idname", "")) ==
                "BMDTevAlphaOut" else "COLOR")
    desired = "NodeSocketFloat" if lane == "ALPHA" else "NodeSocketColor"
    desired_type = "VALUE" if lane == "ALPHA" else "RGBA"
    sockets = node.inputs if direction == "INPUT" else node.outputs
    candidates = _register_sockets_on(sockets)
    keep = None
    for socket in candidates:
        if (str(getattr(socket, "name", "")) == expected_name
                and getattr(socket, "type", "") == desired_type):
            keep = socket
            break
    for socket in candidates:
        if socket is keep:
            continue
        try:
            sockets.remove(socket)
        except Exception:
            pass
    if keep is not None:
        if direction == "INPUT":
            try:
                keep.hide_value = True
            except Exception:
                pass
        return keep
    try:
        socket = sockets.new(desired, expected_name)
        if direction == "INPUT":
            try:
                socket.hide_value = True
            except Exception:
                pass
        return socket
    except Exception:
        return None


def _sync_register_socket_visibility(tree, fed_names=None):
    """Show Register pin only when a previous stage writes the register.

    The decision comes from the MAT3 stage order (``fed_names``), not from the
    current wire state: detaching a wire in the editor must not swap the node
    back to the initial MAT3 colour field.
    """
    if fed_names is None:
        fed_names = {
            node.name for node in getattr(tree, "nodes", ())
            if _is_input_node(node) and bool(node.get("bmd_register_fed", 0))
        }
    for node in getattr(tree, "nodes", ()):
        if not _is_input_node(node):
            continue
        socket = _find_register_socket(node, "INPUT")
        if socket is None:
            socket = _ensure_register_socket(node, "INPUT")
        if socket is None:
            continue
        fed = node.name in fed_names
        try:
            node["bmd_register_fed"] = 1 if fed else 0
        except Exception:
            pass
        try:
            socket.hide = not fed
        except Exception:
            pass


def _sync_register_output_visibility(tree, stage_mutes=None):
    """Keep output register pins visible while Stage Connections are shown.

    Deactivating a branch must not make its existing output pins disappear;
    only the generated traces are omitted for muted branches.
    """
    if tree is None:
        return
    for node in getattr(tree, "nodes", ()):
        idname = str(getattr(node, "bl_idname", ""))
        if idname not in {"BMDTevColorOut", "BMDTevAlphaOut"}:
            continue
        stage = _int(getattr(node, "stage", -1), -1)
        if stage < 0:
            continue
        _ensure_register_socket(node, "OUTPUT")
        socket = _find_register_socket(node, "OUTPUT")
        if socket is None:
            continue
        try:
            socket.hide = False
        except Exception:
            pass


def _stage_connections_visible(tree):
    if tree is None:
        return False
    return bool(getattr(tree, "show_stage_connections", False))


def _clear_stage_connections(tree, fed_names=None):
    """Hide Register pins, drop generated traces and restore block spacing.

    ``bmd_register_fed`` still mirrors the MAT3 flow so nodes fed by an
    earlier Stage keep their colour field hidden while connections are off.
    """
    if tree is None:
        return False
    changed = False
    for link in list(tree.links):
        try:
            if _is_register_link(link):
                tree.links.remove(link)
                changed = True
        except Exception:
            pass
    for node in list(tree.nodes):
        if str(node.name).startswith(_REGISTER_REROUTE_PREFIX):
            try:
                tree.nodes.remove(node)
                changed = True
            except Exception:
                pass
    for node in getattr(tree, "nodes", ()):
        for sockets in (getattr(node, "inputs", None),
                        getattr(node, "outputs", None)):
            if sockets is None:
                continue
            for socket in _register_sockets_on(sockets):
                try:
                    if not bool(socket.hide):
                        socket.hide = True
                        changed = True
                except Exception:
                    pass
        if _is_input_node(node) and _register_read_target(node) is not None:
            fed = bool(fed_names is not None and node.name in fed_names)
            try:
                if bool(node.get("bmd_register_fed", 0)) != fed:
                    node["bmd_register_fed"] = 1 if fed else 0
                    changed = True
            except Exception:
                pass
    try:
        if _sync_stage_block_spacing(tree, {}):
            changed = True
    except Exception:
        pass
    return changed


def _register_reroute(tree, name, x, y, socket_type="NodeSocketColor",
                      stage=None):
    node = tree.nodes.get(name)
    if node is None or node.bl_idname != "NodeReroute":
        if node is not None:
            try:
                tree.nodes.remove(node)
            except Exception:
                pass
        node = tree.nodes.new("NodeReroute")
        node.name = name
        try:
            node.label = ""
        except Exception:
            pass
    try:
        node["bmd_register_stage"] = (-1 if stage is None
                                      else _int(stage, -1))
    except Exception:
        pass
    try:
        if str(getattr(node, "socket_idname", "")) != socket_type:
            node.socket_idname = socket_type
    except Exception:
        pass
    parent = None
    if stage is not None:
        try:
            parent = _stage_frame_for_index(tree, int(stage))
        except Exception:
            parent = None
    if node.parent != parent:
        try:
            node.parent = parent
        except Exception:
            pass
    try:
        _set_absolute_location(node, float(x), float(y))
    except Exception:
        pass
    return node


def _stage_block_metrics(tree, frame):
    """Return (top, bottom) absolute Y of a TEV Stage block without pins.

    The top follows the Input row anchor used by the register router; the
    bottom matches the stage layout extent (nodes + helpers).
    """
    stage = _int(frame.get("bmd_tev_stage", -1), -1)
    members = []
    for node in tree.nodes:
        if _is_register_reroute(node):
            continue
        if node.parent == frame:
            members.append(node)
        elif (node.parent is None and _is_stage_helper_node(node)
              and _int(getattr(node, "stage", -1), -1) == stage):
            members.append(node)
    if not members:
        return None, None
    input_ys = [float(_absolute_location(node)[1])
                for node in members if _is_input_node(node)]
    if input_ys:
        top = max(input_ys)
    else:
        top = max(float(_absolute_location(node)[1]) for node in members)
    bottom = min(float(_absolute_location(node)[1])
                 - _editor_node_height(node) for node in members)
    return float(top), float(bottom)


def _shift_stage_block(tree, frame, delta):
    """Move one TEV Stage block down by *delta* (negative moves it up)."""
    if abs(float(delta)) <= 1e-6:
        return False
    stage = _int(frame.get("bmd_tev_stage", -1), -1)
    detached = [
        node for node in tree.nodes
        if node.parent is None and _is_stage_helper_node(node)
        and _int(getattr(node, "stage", -1), -1) == stage]
    try:
        frame.location = (float(frame.location.x),
                          float(frame.location.y) - float(delta))
    except Exception:
        return False
    for node in detached:
        try:
            x, y = _absolute_location(node)
            _set_absolute_location(node, x, y - float(delta))
        except Exception:
            pass
    return True


def _sync_stage_block_spacing(tree, band_counts):
    """Keep STAGE_BLOCK_GAP between Stage blocks and their register bands.

    Horizontal register traces live in the consumer Stage frame above its
    Input row (20 units per line).  When a Stage gains lines, its visible top
    rises toward the Stage above.  Move that block and every lower Stage down
    as needed (and back up when lines disappear) so the gap between the upper
    block and the lower block's topmost content stays STAGE_BLOCK_GAP.
    """
    frames = _stage_frames(tree)
    if not frames:
        return False
    changed = False
    previous_bottom = None
    for frame in frames:
        stage = _int(frame.get("bmd_tev_stage", -1), -1)
        top, bottom = _stage_block_metrics(tree, frame)
        if top is None:
            previous_bottom = None
            continue
        if previous_bottom is not None:
            lines = int((band_counts or {}).get(stage, 0) or 0)
            desired_top = (float(previous_bottom) - STAGE_BLOCK_GAP
                           - 20.0 * lines)
            delta = float(top) - desired_top
            if abs(delta) > 1e-4:
                if _shift_stage_block(tree, frame, delta):
                    top -= delta
                    bottom -= delta
                    changed = True
        previous_bottom = bottom
    return changed


def _register_route_geometry(tree, stage_mutes=None):
    """Return geometry anchors taken from child nodes, not NodeFrame bounds.

    Blender can move a NodeFrame's own ``location`` when helper children
    extend left/up, while its children keep their absolute positions.
    Anchoring to the Input nodes therefore keeps the routing corridor stable
    across helper add/remove/input edits.  The left corridor is anchored per
    Stage block to that block's own leftmost Input node, not to a global
    ``EDITOR_INPUT_X`` coordinate.
    """
    frames = _stage_frames(tree)
    if stage_mutes is None:
        stage_mutes = _stage_branch_mute_map(tree)
    band_base = {}
    input_left = {}
    overall_left = None
    max_right = None
    for frame in frames:
        stage = _int(frame.get("bmd_tev_stage", -1), -1)
        color_muted, alpha_muted = (stage_mutes or {}).get(
            stage, (False, False))
        children = []
        for node in tree.nodes:
            if node.parent != frame or _is_register_reroute(node):
                continue
            lane = _branch_lane(node)
            if ((lane == "COLOR" and color_muted)
                    or (lane == "ALPHA" and alpha_muted)):
                continue
            children.append(node)
        input_ys = []
        stage_left = None
        for node in children:
            abs_x, abs_y = _absolute_location(node)
            if _is_input_node(node):
                input_ys.append(float(abs_y))
                abs_x = float(abs_x)
                stage_left = (abs_x if stage_left is None
                              else min(stage_left, abs_x))
                overall_left = (abs_x if overall_left is None
                                else min(overall_left, abs_x))
            if str(getattr(node, "bl_idname", "")).startswith("BMDTevInput"):
                node_width = float(getattr(node, "width", 0.0) or 0.0)
                if node_width <= 0.0:
                    node_width = 220.0
            else:
                node_width = _editor_node_width(node)
            right = float(abs_x) + float(node_width)
            max_right = right if max_right is None else max(max_right, right)
        if stage >= 0:
            if stage_left is None:
                if children:
                    stage_left = min(
                        float(_absolute_location(node)[0])
                        for node in children)
                else:
                    stage_left = float(frame.location.x)
            input_left[stage] = float(stage_left)
            if input_ys:
                top = max(input_ys)
            elif children:
                top = max(float(_absolute_location(node)[1])
                          for node in children)
            else:
                top = 0.0
            
            # Base Y for this stage's horizontal register traces: the
            # bottom-most trace sits exactly 20 units above its top Input
            # node; additional traces stack upward in 20-unit steps.
            band_base[stage] = top + 20.0
    if overall_left is None:
        overall_left = (min(input_left.values()) if input_left
                        else float(EDITOR_INPUT_X))
    if max_right is None:
        max_right = float(overall_left) + 1400.0
    right_base = float(max_right) + 40.0
    return right_base, input_left, band_base


def _sync_register_links(tree, material=None):
    with _suppress_tree_updates():
        return _sync_register_links_impl(tree, material)


def _sync_register_links_impl(tree, material=None):
    """Draw the Prev / C# register flow between TEV stages in the editor.

    Each Color/Alpha Output exposes a Prev/C# pin; each Input reading
    Prev or C# gets one.  A reader connects to the nearest earlier stage that
    writes that register.  The connection is routed orthogonally with tiny
    Reroute nodes: out to the right bus, along the blank band above the
    target stage, down the left lane, then into the Input pin.
    """
    global _REGISTER_FLOW_SYNCING
    if tree is None or _REGISTER_FLOW_SYNCING:
        return False
    if material is None:
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
    if material is None:
        return False
    _REGISTER_FLOW_SYNCING = True
    try:
        enabled = _stage_connections_visible(tree)
        stage_mutes = _stage_branch_mute_map(tree)
        stage_lanes = {}
        inputs_by_stage = {}
        for node in tree.nodes:
            idname = str(getattr(node, "bl_idname", ""))
            stage = _int(getattr(node, "stage", -1), -1)
            if stage < 0:
                continue
            if idname in {"BMDTevColorOut", "BMDTevAlphaOut"}:
                lane = "COLOR" if idname == "BMDTevColorOut" else "ALPHA"
                _ensure_register_socket(node, "OUTPUT")
                stage_lanes.setdefault(stage, {})[lane] = node
            elif _is_input_node(node):
                if _register_read_target(node) is not None:
                    sock = _ensure_register_socket(node, "INPUT")
                    if enabled and sock is not None:
                        try:
                            sock.hide = False
                        except Exception:
                            pass
                inputs_by_stage.setdefault(stage, []).append(node)

        connections = _register_connection_groups(
            stage_lanes, inputs_by_stage, stage_mutes)
        fed_names = {reader.name for _writer, _stage, reader in connections}
        display_fed_names = fed_names | _register_muted_display_fed_names(
            stage_lanes, inputs_by_stage, stage_mutes)
        if not enabled:
            _clear_stage_connections(tree, display_fed_names)
            return False
        band_counts = _band_counts_from_connections(connections)
        _sync_stage_block_spacing(tree, band_counts)

        if not connections:
            # Nothing to draw: still drop any old generated wires/reroutes.
            for link in list(tree.links):
                try:
                    if _is_register_link(link):
                        tree.links.remove(link)
                except Exception:
                    pass
            for node in list(tree.nodes):
                if str(node.name).startswith(_REGISTER_REROUTE_PREFIX):
                    try:
                        tree.nodes.remove(node)
                    except Exception:
                        pass
            for node in list(getattr(tree, "nodes", ())):
                if _is_input_node(node) and _register_read_target(node) is not None:
                    try:
                        node["bmd_register_fed"] = (
                            1 if node.name in display_fed_names else 0)
                    except Exception:
                        pass
            _sync_register_output_visibility(tree, stage_mutes)
            _sync_register_socket_visibility(tree, display_fed_names)
            return False

        right_base, input_left_map, band_base_map = _register_route_geometry(
            tree, stage_mutes)
        fallback_left = (min(input_left_map.values()) if input_left_map
                         else float(EDITOR_INPUT_X))

        writer_y = {}
        target_y = {}
        reroute_specs = {}
        link_order = []
        links_spec = set()

        def add_link(key):
            if key not in links_spec:
                links_spec.add(key)
                link_order.append(key)

        def add_reroute(name, x, y, socket_type, stage=None):
            reroute_specs[name] = (float(x), float(y), socket_type, stage)

        writer_order = {}
        for stage, lanes in stage_lanes.items():
            for lane, node in lanes.items():
                writer_order[node.name] = (
                    int(stage), 0 if lane == "COLOR" else 1)

        # Group readers per writer and target stage.
        groups = {}
        for writer, target_stage, reader in connections:
            key = (writer.name, int(target_stage))
            entry = groups.setdefault(key, {
                "writer": writer, "stage": int(target_stage),
                "readers": []})
            entry["readers"].append(reader)

        writers_by_target = {}
        for writer_name, target_stage in groups:
            writers_by_target.setdefault(target_stage, []).append(writer_name)

        band_override = {}
        left_lane_x = {}
        corridor_start_by_stage = {}
        band_slot_spacing = 20.0
        left_slot_spacing = 20.0
        for target_stage, names in writers_by_target.items():
            names.sort(key=lambda n: (writer_order.get(n, (99, 9)), n))
            block_left = float(input_left_map.get(target_stage, fallback_left))
            corridor_start = block_left - 40.0
            corridor_start_by_stage[target_stage] = corridor_start
            stage_base = float(band_base_map.get(target_stage, -34.0))
            # Start the Y layout from the end of the list: the last trace is
            # the bottom-most one and always stays 20 units above the Input
            # nodes. Previous traces stack upward by 20 units each, so adding
            # or removing lines never moves the bottom trace toward the nodes.
            count = len(names)
            for index, writer_name in enumerate(names):
                band_override[(writer_name, target_stage)] = (
                    stage_base + band_slot_spacing * (count - 1 - index))
            used_left = set()
            pending = []
            for writer_name in names:
                key = (writer_name, target_stage)
                turn_name = (f"{_REGISTER_REROUTE_PREFIX}turn "
                             f"{writer_name} s{int(target_stage)}")
                left_slot = None
                turn_node = tree.nodes.get(turn_name)
                if turn_node is not None and turn_node.bl_idname == "NodeReroute":
                    try:
                        x = float(_absolute_location(turn_node)[0])
                        slot = int(round(
                            (corridor_start - x) / left_slot_spacing))
                        if (0 <= slot < 8 and slot not in used_left
                                and abs(x - (corridor_start - left_slot_spacing * slot)) < 1.5):
                            left_slot = slot
                    except Exception:
                        left_slot = None
                if left_slot is not None:
                    used_left.add(left_slot)
                    left_lane_x[key] = corridor_start - left_slot_spacing * left_slot
                pending.append((key, left_slot))
            for key, left_slot in pending:
                if left_slot is None:
                    slot = 0
                    while slot in used_left:
                        slot += 1
                    used_left.add(slot)
                    left_lane_x[key] = corridor_start - left_slot_spacing * slot

        # Right bus lanes: interval colouring so a lane is reused once the
        # previous writer has delivered its last band (no runaway margin).
        writer_top = {}
        writer_bottom = {}
        for (writer_name, target_stage), entry in groups.items():
            writer = entry["writer"]
            top = float(_absolute_location(writer)[1])
            writer_top[writer_name] = top
            band = band_override.get(
                (writer_name, target_stage), top - 100.0)
            bottom = writer_bottom.get(writer_name)
            writer_bottom[writer_name] = (
                float(band) if bottom is None
                else min(float(bottom), float(band)))
        right_lane = {}
        lane_bottoms = []
        ordered_writers = sorted(
            writer_top, key=lambda name: (
                -writer_top[name], writer_order.get(name, (99, 9)), name))
        for writer_name in ordered_writers:
            top = writer_top[writer_name]
            bottom = writer_bottom[writer_name]
            lane_index = None
            for index, lane_bottom in enumerate(lane_bottoms):
                if lane_bottom >= top + 24.0:
                    lane_index = index
                    break
            if lane_index is None:
                lane_bottoms.append(bottom)
                lane_index = len(lane_bottoms) - 1
            else:
                lane_bottoms[lane_index] = bottom
            right_lane[writer_name] = right_base + 20.0 * lane_index

        for (writer_name, target_stage), entry in sorted(
                groups.items(),
                key=lambda item: (
                    writer_order.get(item[0][0], (99, 9)),
                    item[0][0], item[0][1])):
            writer = entry["writer"]
            readers = entry["readers"]
            wy = writer_y.get(writer_name)
            if wy is None:
                wy = float(_absolute_location(writer)[1] - 35.0)
                writer_y[writer_name] = wy
            band = band_override.get((writer_name, target_stage))
            if band is None:
                band = float(band_base_map.get(target_stage, wy - 100.0))
            lane_x = left_lane_x.get(
                (writer_name, target_stage),
                corridor_start_by_stage.get(target_stage, fallback_left - 40.0))
            out_name = f"{_REGISTER_REROUTE_PREFIX}out {writer_name}"
            band_name = (f"{_REGISTER_REROUTE_PREFIX}band "
                         f"{writer_name} s{int(target_stage)}")
            turn_name = (f"{_REGISTER_REROUTE_PREFIX}turn "
                         f"{writer_name} s{int(target_stage)}")
            read_target = _register_read_target(readers[0])
            read_lane = read_target[0] if read_target is not None else "COLOR"
            socket_type = ("NodeSocketFloat" if read_lane == "ALPHA"
                           else "NodeSocketColor")
            writer_stage = _int(getattr(writer, "stage", -1), -1)
            add_reroute(out_name, right_lane[writer_name], wy, socket_type,
                        writer_stage)
            add_reroute(band_name, right_lane[writer_name], band, socket_type,
                        target_stage)
            add_reroute(turn_name, lane_x, band, socket_type, target_stage)
            writer_socket_name = _register_socket_name(
                _int(getattr(writer, "reg", 0), 0))
            add_link((writer_name, writer_socket_name, out_name, "Input"))
            add_link((band_name, "Output", turn_name, "Input"))

            # Chain readers top-to-bottom along the left lane; each Reroute
            # also feeds its Input pin so vertical segments never overlap.
            ordered_readers = sorted(
                readers,
                key=lambda node: (-float(_absolute_location(node)[1]),
                                  node.name))
            previous = turn_name
            for reader in ordered_readers:
                reader_name = reader.name
                ty = target_y.get(reader_name)
                if ty is None:
                    ty = float(_absolute_location(reader)[1] - 84.0)
                    target_y[reader_name] = ty
                in_name = f"{_REGISTER_REROUTE_PREFIX}in {reader_name}"
                reader_stage = _int(getattr(reader, "stage", target_stage),
                                    target_stage)
                add_reroute(in_name, lane_x, ty, socket_type, reader_stage)
                add_link((previous, "Output", in_name, "Input"))
                reader_target = _register_read_target(reader)
                reader_socket_name = _register_socket_name(
                    reader_target[1] if reader_target is not None else 0)
                add_link((in_name, "Output", reader_name,
                          reader_socket_name))
                previous = in_name

        # Chain right-bus band taps per writer top-to-bottom, avoiding
        # overlapping duplicate vertical links.
        groups_by_writer = {}
        for (writer_name, target_stage), entry in groups.items():
            groups_by_writer.setdefault(writer_name, []).append(
                (target_stage, entry))
        for writer_name, entries in groups_by_writer.items():
            entries.sort(key=lambda item: (-float(
                band_override.get((writer_name, item[0]), 0.0)), item[0]))
            previous = f"{_REGISTER_REROUTE_PREFIX}out {writer_name}"
            for target_stage, _entry in entries:
                band_name = (f"{_REGISTER_REROUTE_PREFIX}band "
                             f"{writer_name} s{int(target_stage)}")
                add_link((previous, "Output", band_name, "Input"))
                previous = band_name

        desired_nodes = set(reroute_specs)
        # Remove stale register/reroute links and any stale reroute nodes.
        for link in list(tree.links):
            try:
                key = (link.from_node.name, link.from_socket.name,
                       link.to_node.name, link.to_socket.name)
                if key in links_spec:
                    continue
                if _is_register_link(link):
                    tree.links.remove(link)
            except Exception:
                pass
        for node in list(tree.nodes):
            if str(node.name).startswith(_REGISTER_REROUTE_PREFIX) \
                    and node.name not in desired_nodes:
                try:
                    tree.nodes.remove(node)
                except Exception:
                    pass
        for name, (x, y, socket_type, stage) in reroute_specs.items():
            _register_reroute(tree, name, x, y, socket_type, stage=stage)
        existing = set()
        for link in tree.links:
            try:
                existing.add((link.from_node.name, link.from_socket.name,
                              link.to_node.name, link.to_socket.name))
            except Exception:
                continue
        for from_name, from_sock, to_name, to_sock in link_order:
            if (from_name, from_sock, to_name, to_sock) in existing:
                continue
            from_node = tree.nodes.get(from_name)
            to_node = tree.nodes.get(to_name)
            if from_node is None or to_node is None:
                continue
            try:
                out_socket = from_node.outputs.get(from_sock)
                in_socket = to_node.inputs.get(to_sock)
                if out_socket is None or in_socket is None:
                    continue
                tree.links.new(out_socket, in_socket)
            except Exception:
                continue
        for node in tree.nodes:
            if not _is_input_node(node):
                continue
            if _register_read_target(node) is None:
                continue
            try:
                node["bmd_register_fed"] = (
                    1 if node.name in display_fed_names else 0)
            except Exception:
                pass
        _sync_register_output_visibility(tree, stage_mutes)
        _sync_register_socket_visibility(tree, display_fed_names)
        return True
    finally:
        _REGISTER_FLOW_SYNCING = False


def _node_model(node):
    """Structural identity of one generated node (properties come from MAT3)."""
    parent = node.parent.name if node.parent else ""
    return {
        "name": node.name,
        "type": node.bl_idname,
        "node_type": node.type,
        "label": node.label,
        "location": list(_absolute_location(node)),
        "width": float(getattr(node, "width", 0.0) or 0.0),
        "parent": parent,
        "stage": (_int(node.get("bmd_tev_stage", -1))
                  if node.type == "FRAME"
                  else _int(getattr(node, "stage", -1))),
        "lane": str(getattr(node, "lane", "")),
        "slot": _int(getattr(node, "slot", -1)),
        "input_label": str(node.get("bmd_input_label", "")),
        "text": str(node.get("bmd_text", "")),
        "source": str(getattr(node, "source", "")),
        "matrix_index": _int(getattr(node, "matrix_index", -1), -1),
        "table_index": (_swap_node_index(node)
                        if node.bl_idname == "BMDTevSwapTable" else -1),
        "indirect_map_index": (_indirect_map_node_index(node)
                               if node.bl_idname == "BMDTevIndirectMap"
                               else -1),
        "indirect_matrix_id": (_indirect_matrix_node_index(node)
                               if node.bl_idname == "BMDTevIndirectMatrix"
                               else -1),
        "indirect_matrix_mode": (_indirect_matrix_node_mode(node)
                                 if node.bl_idname == "BMDTevIndirectMatrix"
                                 else "OFFSET"),
    }


def _snapshot_structure(tree):
    """Remember the generated nodes/links for surgical repair."""
    if tree is None:
        return
    with _suppress_tree_updates():
        _snapshot_structure_impl(tree)


def _snapshot_structure_impl(tree):
    try:
        _sync_register_links(tree)
    except Exception:
        pass
    try:
        for item in getattr(tree, "nodes", ()):
            _hide_input_values(item)
            _apply_node_color(item)
            if _is_stage_helper_node(item):
                _mark_helper_position_fixed(item)
                _refresh_helper_node(item)
        model = {
            "nodes": [_node_model(node) for node in tree.nodes],
            "links": [[link.from_node.name, link.from_socket.name,
                       link.to_node.name, link.to_socket.name]
                      for link in tree.links],
        }
        tree["bmd_model"] = json.dumps(model, separators=(",", ":"))
    except Exception:
        pass


def _tree_for_material(material):
    name = str(material.get("bmd_tev_editor_tree", "") or "")
    tree = bpy.data.node_groups.get(name) if name else None
    if tree is not None and tree.bl_idname != TREE_IDNAME:
        tree = None
    if tree is not None and tree.get("bmd_material") not in (None,
                                                             material.name):
        tree = None
    if tree is None:
        tree = bpy.data.node_groups.new(material.name, TREE_IDNAME)
        material["bmd_tev_editor_tree"] = tree.name
    tree.use_fake_user = True
    return tree


def build_tev_tree(material, data=None):
    """Build (or rebuild) the editable TEV graph for *material*."""
    if material is None:
        return None
    if data is None:
        data = bm.material_data(material)
    if data is None:
        return None
    global _BUILDING
    tree = _tree_for_material(material)
    saved_mutes = {}
    saved_used = False
    try:
        saved_used = bool(tree.get(_STAGE_MUTE_USED_PROP, 0))
        for frame in _stage_frames(tree):
            stage = _int(frame.get("bmd_tev_stage", -1), -1)
            if stage < 0:
                continue
            saved_mutes[stage] = (
                _frame_branch_muted(frame, "COLOR"),
                _frame_branch_muted(frame, "ALPHA"))
    except Exception:
        saved_mutes = {}
    previous_building = _BUILDING
    _BUILDING = True
    try:
        tree.nodes.clear()
        tree.links.clear()
        tree["bmd_material"] = material.name
        _EditorBuilder(material, data, tree).build()
        if saved_mutes:
            with _suppress_tree_updates():
                for frame in _stage_frames(tree):
                    stage = _int(frame.get("bmd_tev_stage", -1), -1)
                    if stage in saved_mutes:
                        color_muted, alpha_muted = saved_mutes[stage]
                        _apply_stage_mute_state(
                            frame, color_muted, alpha_muted, tree)
                        if color_muted or alpha_muted:
                            saved_used = True
        if saved_used:
            try:
                tree[_STAGE_MUTE_USED_PROP] = 1
                bm._note_mute_preview_material(material)
            except Exception:
                pass
        _snapshot_structure(tree)
    finally:
        _BUILDING = previous_building
    return tree


def reset_stage_mute(material):
    """Clear every Stage/branch mute before a full material rebuild."""
    if material is None:
        return False
    name = str(material.get("bmd_tev_editor_tree", "") or "")
    tree = bpy.data.node_groups.get(name) if name else None
    if tree is None or tree.bl_idname != TREE_IDNAME:
        return False
    changed = False
    with _suppress_tree_updates():
        for frame in _stage_frames(tree):
            if (_frame_branch_muted(frame, "COLOR")
                    or _frame_branch_muted(frame, "ALPHA")
                    or bool(frame.mute)):
                changed = True
            _apply_stage_mute_state(frame, False, False, tree)
        if _STAGE_MUTE_USED_PROP in tree:
            try:
                del tree[_STAGE_MUTE_USED_PROP]
            except Exception:
                try:
                    tree[_STAGE_MUTE_USED_PROP] = 0
                except Exception:
                    pass
            changed = True
    try:
        bm._MUTE_PREVIEW_MATERIALS.discard(material.name)
    except Exception:
        pass
    return changed


def rebuild_material_graphs(material, data=None):
    """Create/rebuild the editable TEV graph for *material*."""
    if material is None:
        return None
    try:
        return build_tev_tree(material, data=data)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Opening the Node Editor
# ---------------------------------------------------------------------------

def _find_node_editor(context, tree=None):
    screen = getattr(context, "screen", None)
    if screen is None:
        return None
    fallback = None
    tev_fallback = None
    for area in screen.areas:
        if area.type != "NODE_EDITOR":
            continue
        space = area.spaces.active
        current = None
        try:
            current = space.node_tree
        except Exception:
            current = None
        if tree is not None and current == tree:
            return area
        if (current is not None and current.bl_idname == TREE_IDNAME
                and tev_fallback is None):
            tev_fallback = area
        if fallback is None:
            fallback = area
    # Reuse an existing TEV editor before converting an unrelated Shader
    # Editor area into one.
    return tev_fallback or fallback


_SYNC_LAST_ACTIVE = {}
_SYNC_PINNED = {}
_EMPTY_REQUESTED = set()


def _sync_key(area):
    try:
        return area.as_pointer()
    except Exception:
        return id(area)


def _assign_tree(area, tree):
    space = area.spaces.active
    try:
        space.tree_type = tree.bl_idname
    except Exception:
        pass
    space.node_tree = tree
    try:
        space.show_region_ui = False
    except Exception:
        pass
    try:
        material = _active_material_from_context()
        key = _sync_key(area)
        _SYNC_LAST_ACTIVE[key] = material.name if material else ""
        _SYNC_PINNED[key] = bool(getattr(space, "pin", False))
        _EMPTY_REQUESTED.discard(key)
    except Exception:
        pass
    try:
        if _tree_model(tree) is None:
            _snapshot_structure(tree)
    except Exception:
        pass
    try:
        area.tag_redraw()
    except Exception:
        pass


def _node_editor_trees():
    """Open Node Editor areas set up as TEV editors (tree may be empty)."""
    found = []
    try:
        windows = bpy.context.window_manager.windows
    except Exception:
        return found
    for window in windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "NODE_EDITOR":
                continue
            try:
                space = area.spaces.active
                tree = space.node_tree
                tree_type = str(getattr(space, "tree_type", "") or "")
            except Exception:
                continue
            if tree is not None and tree.bl_idname == TREE_IDNAME:
                found.append((area, space, tree))
            elif tree is None and tree_type == TREE_IDNAME:
                found.append((area, space, None))
    return found


def _active_material_from_context():
    obj = None
    try:
        obj = bpy.context.view_layer.objects.active
    except Exception:
        obj = None
    if obj is None:
        obj = getattr(bpy.context, "object", None)
    if obj is None:
        return None
    try:
        return obj.active_material
    except Exception:
        return None


_FOLLOWING = False
_FOLLOW_PENDING = False
_MSGBUS_OWNER = object()
_DRAW_HANDLE = None


def _existing_graph_tree(material):
    """A ready TEV tree for *material*; never creates one (safe in handlers)."""
    name = str(material.get("bmd_tev_editor_tree", "") or "")
    tree = bpy.data.node_groups.get(name) if name else None
    if (tree is not None and tree.bl_idname == TREE_IDNAME
            and str(tree.get("bmd_material", "")) == material.name
            and len(tree.nodes)):
        return tree
    return None


def _follow_active_material(create=False):
    """Show the active material's TEV graph, like the Shader Editor does.

    The graph follows *changes* of the active material.  Opening a TEV graph
    for a material that is not currently active is left alone until the
    selection changes, and pinned editors never follow.
    """
    global _FOLLOWING
    if _FOLLOWING or _BUILDING or _undo_active() or _LIFECYCLE_SUSPENDED:
        return True
    editors = _node_editor_trees()
    if not editors:
        return True
    material = _active_material_from_context()
    if material is None or not bc.is_bmd_material(material):
        return True
    needs_create = False
    for area, space, tree in editors:
        key = _sync_key(area)
        pinned = bool(getattr(space, "pin", False))
        was_pinned = _SYNC_PINNED.get(key, False)
        _SYNC_PINNED[key] = pinned
        if pinned:
            continue
        if tree is None or not len(tree.nodes):
            # A TEV editor opened from the Editor Type menu starts empty.
            # Fill it with the active material's editable graph.
            target = _existing_graph_tree(material)
            if target is None:
                if not create:
                    needs_create = True
                    continue
                try:
                    target = build_tev_tree(material)
                except Exception:
                    target = None
                if target is None:
                    continue
            _FOLLOWING = True
            try:
                _assign_tree(area, target)
            finally:
                _FOLLOWING = False
            _SYNC_LAST_ACTIVE[key] = material.name
            continue
        owner = str(tree.get("bmd_material", ""))
        if owner == material.name:
            _SYNC_LAST_ACTIVE[key] = material.name
            continue
        previous = _SYNC_LAST_ACTIVE.get(key)
        if previous is None and not was_pinned:
            _SYNC_LAST_ACTIVE[key] = material.name
            continue
        if previous == material.name and not was_pinned:
            # The graph was opened for another material while the selection
            # did not change; keep showing it.
            continue
        target = _existing_graph_tree(material)
        if target is None:
            if not create:
                needs_create = True
                continue
            try:
                target = build_tev_tree(material)
            except Exception:
                target = None
            if target is None:
                _SYNC_LAST_ACTIVE[key] = material.name
                continue
        _FOLLOWING = True
        try:
            _assign_tree(area, target)
        finally:
            _FOLLOWING = False
        _SYNC_LAST_ACTIVE[key] = material.name
    if needs_create:
        _request_follow()
    return True


def _request_follow():
    """Run the follow check once, outside the current RNA/depsgraph callback."""
    global _FOLLOW_PENDING
    if _FOLLOW_PENDING or _LIFECYCLE_SUSPENDED:
        return
    _FOLLOW_PENDING = True

    def run():
        global _FOLLOW_PENDING
        _FOLLOW_PENDING = False
        try:
            _follow_active_material(create=True)
        except Exception:
            pass
        return None

    try:
        bpy.app.timers.register(run, first_interval=0.0)
    except Exception:
        _FOLLOW_PENDING = False


@bpy.app.handlers.persistent
def _tev_follow_depsgraph(*_args):
    if _BUILDING or _undo_active() or _LIFECYCLE_SUSPENDED:
        return
    try:
        _follow_active_material(create=False)
    except Exception:
        pass


_STRUCTURE_PENDING = False
_REPAIRING = False


def _modal_active():
    try:
        for window in bpy.context.window_manager.windows:
            if len(window.modal_operators):
                return True
    except Exception:
        pass
    return False


def _open_tev_trees():
    found = []
    try:
        windows = bpy.context.window_manager.windows
    except Exception:
        return found
    for window in windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "NODE_EDITOR":
                continue
            try:
                tree = area.spaces.active.node_tree
            except Exception:
                tree = None
            if tree is not None and tree.bl_idname == TREE_IDNAME:
                found.append(tree)
    return found


def _lifecycle_suspended():
    return bool(_LIFECYCLE_SUSPENDED)


def _tree_model(tree):
    raw = tree.get("bmd_model")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _model_mismatch(tree, model):
    expected = {str(entry.get("name", "")): str(entry.get("type", ""))
                for entry in (model.get("nodes") or [])}
    actual = {node.name: node.bl_idname for node in tree.nodes}
    if expected != actual:
        return True
    expected_links = {tuple(link) for link in (model.get("links") or [])}
    actual_links = {(link.from_node.name, link.from_socket.name,
                     link.to_node.name, link.to_socket.name)
                    for link in tree.links}
    return expected_links != actual_links


def _recreate_node(tree, entry, nodes, material, data):
    type_name = str(entry.get("type", ""))
    stage = _int(entry.get("stage", -1))
    lane = str(entry.get("lane", "") or "")
    slot = _int(entry.get("slot", -1))
    source = None
    if type_name.startswith("BMDTevInput"):
        stages = (data.get("tevStage") or []) if data is not None else []
        stage_data = stages[stage] if 0 <= stage < len(stages) else {}
        args = ((stage_data.get("alphaIn") if lane == "ALPHA"
                 else stage_data.get("colorIn")) or [])
        argument = args[slot] if 0 <= slot < len(args) else None
        source = (_alpha_arg_source(argument) if lane == "ALPHA"
                  else _color_arg_source(argument))
        type_name = _input_class_for_source(source).bl_idname
    if not type_name:
        return None
    try:
        node = tree.nodes.new(type_name)
    except Exception:
        return None
    _apply_node_color(node)
    try:
        node.name = str(entry.get("name", node.name))
    except Exception:
        pass
    label = str(entry.get("label", "") or "")
    if label:
        node.label = label
    try:
        width = float(entry.get("width", 0.0) or 0.0)
        if width:
            node.width = width
    except Exception:
        pass
    if type_name in _HELPER_WIDTHS:
        try:
            node.width = _HELPER_WIDTHS[type_name]
        except Exception:
            pass
    parent_name = str(entry.get("parent", "") or "")
    parent = nodes.get(parent_name) if parent_name else None
    if parent is not None:
        try:
            node.parent = parent
        except Exception:
            pass

    syncing = node.get("bmd_syncing")
    node["bmd_syncing"] = True
    try:
        if material is not None:
            node["bmd_material"] = material.name
        if node.type == "FRAME":
            node["bmd_tev_stage"] = stage
        elif type_name.startswith("BMDTevInput"):
            node.stage = max(0, stage)
            node.lane = "ALPHA" if lane == "ALPHA" else "COLOR"
            node.slot = max(0, min(3, slot))
            if material is not None:
                node.material_name = material.name
            for socket in list(node.outputs):
                if node.lane == "COLOR" and socket.name == "Alpha":
                    node.outputs.remove(socket)
                elif node.lane == "ALPHA" and socket.name == "Color":
                    node.outputs.remove(socket)
            node["bmd_input_label"] = str(
                entry.get("input_label", "") or "Input")
            node.source = str(source or "zero")
        elif type_name in {"BMDTevLerp", "BMDTevCombine", "BMDTevBias",
                           "BMDTevScale", "BMDTevClamp"}:
            node.stage = max(0, stage)
            node.lane = "ALPHA" if lane == "ALPHA" else "COLOR"
            if material is not None:
                node.material_name = material.name
            stages = (data.get("tevStage") or []) if data is not None else []
            stage_data = stages[stage] if 0 <= stage < len(stages) else {}
            prefix = "alpha" if node.lane == "ALPHA" else "color"
            op = _int(stage_data.get(f"{prefix}Op", 0))
            bias = _int(stage_data.get(f"{prefix}Bias", 0))
            scale = _int(stage_data.get(f"{prefix}Scale", 0))
            clamp = bool(_int(stage_data.get(f"{prefix}Clamp", 0)))
            if type_name == "BMDTevCombine":
                node.operation = "SUB" if op == 1 else "ADD"
                node.compare = bias == 3
            elif type_name == "BMDTevScale":
                node.scale = {0: "X1", 1: "X2", 2: "X4",
                              3: "XH"}.get(scale, "X1")
            elif type_name == "BMDTevClamp":
                node.clamp = clamp
            elif type_name == "BMDTevLerp":
                node.mode = "COMPARE" if bias == 3 else "LERP"
                node.equal = "EQ" if (op & 1) else "GT"
                node.compare_mode = _compare_mode_for_op(op, node.lane)
            elif type_name == "BMDTevBias":
                node.bias = max(0, min(2, bias))
            try:
                node._rebuild_sockets()
            except Exception:
                pass
        elif type_name in {"BMDTevColorOut", "BMDTevAlphaOut"}:
            node.stage = max(0, stage)
            node.lane = "COLOR" if type_name == "BMDTevColorOut" else "ALPHA"
            if material is not None:
                node.material_name = material.name
            stages = (data.get("tevStage") or []) if data is not None else []
            stage_data = stages[stage] if 0 <= stage < len(stages) else {}
            reg = (_int(stage_data.get("colorReg", 0))
                   if node.lane == "COLOR"
                   else _int(stage_data.get("alphaReg", 0)))
            node.reg = str(max(0, min(3, reg)))
        elif type_name in {"BMDTevTextureMatrix", "BMDTevSwapTable",
                           "BMDTevIndirectEffect", "BMDTevIndirectMap",
                           "BMDTevIndirectMatrix"}:
            node.stage = stage
            if type_name == "BMDTevTextureMatrix":
                node.matrix_index = _int(
                    entry.get("matrix_index", -1), -1)
            elif type_name == "BMDTevSwapTable":
                node.table_index = _int(entry.get("table_index", 0), 0)
            elif type_name == "BMDTevIndirectMap":
                node.map_index = max(0, min(3, _int(
                    entry.get("indirect_map_index",
                              entry.get("map_index", 0)), 0)))
            elif type_name == "BMDTevIndirectMatrix":
                node.matrix_index = max(1, min(3, _int(
                    entry.get("indirect_matrix_id",
                              entry.get("matrix_index", 1)), 1)))
                _set_indirect_matrix_node_mode(
                    node, entry.get("indirect_matrix_mode", "OFFSET"))
            if material is not None:
                node.material_name = material.name
                node["bmd_material"] = material.name
    finally:
        node["bmd_syncing"] = bool(syncing)

    try:
        location = entry.get("location") or [0.0, 0.0]
        _set_absolute_location(node, float(location[0]), float(location[1]))
    except Exception:
        pass
    if type_name.startswith("BMDTevInput"):
        _refresh_input(node)
    elif _is_stage_helper_node(node):
        _mark_helper_position_fixed(node)
        _refresh_helper_node(node)
    return node


def _helper_node_kind(node):
    if node is None:
        return None
    if node.bl_idname == "BMDTevTextureMatrix":
        return "MATRIX"
    if node.bl_idname == "BMDTevSwapTable":
        return "SWAP"
    return None


def _helper_output_socket(kind):
    return "Tex Matrix" if kind == "MATRIX" else "Swap Table"


def _helper_selected(node, kind):
    if kind == "MATRIX":
        return _matrix_node_index(node)
    return _swap_node_index(node)


def _absorb_matrix_node_edits(tree, model, material):
    """Apply user edits on Matrix/Swap Table helper nodes.

    Matrix and Swap Table nodes share the same connection model: links to the
    stage input pins bind the helper, changes are written to MAT3, and losing
    the links detaches it.  A Swap Table may bind Texture, Raster or both.
    """
    if _LIFECYCLE_SUSPENDED:
        return model, False
    global _REPAIRING
    previous_repairing = _REPAIRING
    _REPAIRING = True
    try:
        model_nodes = [dict(entry) for entry in (model.get("nodes") or [])]
        expected_links = {tuple(link) for link in (model.get("links") or [])}
        actual_nodes = {node.name: node for node in tree.nodes}
        actual_links = {(link.from_node.name, link.from_socket.name,
                         link.to_node.name, link.to_socket.name)
                        for link in tree.links}
        model_by_name = {str(entry.get("name", "")): entry
                         for entry in model_nodes}

        def target_info(name, actual):
            if actual:
                node = actual_nodes.get(name)
                if node is None or not _is_input_node(node):
                    return None
                return (_int(getattr(node, "stage", -1), -1),
                        str(getattr(node, "source", "")))
            entry = model_by_name.get(name) or {}
            if not str(entry.get("type", "")).startswith("BMDTevInput"):
                return None
            return (_int(entry.get("stage", -1), -1),
                    str(entry.get("source", "")))

        def target_role(socket_name, info, kind):
            if info is None:
                return None
            stage, source = info
            if stage < 0:
                return None
            wanted = _helper_output_socket(kind)
            if socket_name != wanted:
                return None
            if kind == "MATRIX":
                if source in {"tex", "tex_alpha"}:
                    return (stage, None)
                return None
            side = _swap_side_for_input_source(source)
            if side is not None:
                return (stage, side)
            return None

        def link_attachments(links, name, kind, actual):
            attached = {}
            preserved = set()
            socket = _helper_output_socket(kind)
            for link in links:
                if link[0] != name or link[1] != socket:
                    continue
                info = target_info(link[2], actual)
                role = target_role(link[3], info, kind)
                if role is None:
                    # A Matrix/Swap output may only feed its matching stage
                    # input pin.  Anything else is an invalid connection and
                    # must be removed by the structure repair pass.
                    continue
                attached.setdefault(role, set()).add(link[2])
            return attached, preserved

        helper_types = {"BMDTevTextureMatrix", "BMDTevSwapTable"}
        expected_helpers = {
            name for name, entry in model_by_name.items()
            if str(entry.get("type", "")) in helper_types}
        actual_helpers = {
            name for name, node in actual_nodes.items()
            if _helper_node_kind(node) is not None}

        # Deleted helpers release whatever they owned; their table data stays.
        deleted_old_keys = []
        deleted = expected_helpers - actual_helpers
        for name in sorted(deleted):
            kind = str(model_by_name.get(name, {}).get("type", ""))
            kind = "MATRIX" if kind == "BMDTevTextureMatrix" else "SWAP"
            old_att, _ = link_attachments(
                expected_links, name, kind, actual=False)
            deleted_old_keys.extend(old_att.keys())
            model_nodes = [entry for entry in model_nodes
                           if str(entry.get("name", "")) != name]
            model_by_name.pop(name, None)

        for name in sorted(actual_helpers - expected_helpers):
            node = actual_nodes[name]
            if material is not None:
                if not getattr(node, "material_name", ""):
                    node.material_name = material.name
                if not node.get("bmd_material"):
                    node["bmd_material"] = material.name
            entry = _node_model(node)
            model_nodes.append(entry)
            model_by_name[name] = entry

        def side_attached(old_set, new_set, targets):
            if not old_set and not new_set:
                return False
            if not old_set:
                return True
            if not new_set:
                return False
            if new_set == old_set:
                return bool(targets and old_set == targets)
            if new_set < old_set:
                return False
            if old_set < new_set:
                return True
            return bool(targets and new_set == targets)

        states = []
        for name in sorted(actual_helpers):
            node = actual_nodes[name]
            kind = _helper_node_kind(node)
            old_att, _ = link_attachments(
                expected_links, name, kind, actual=False)
            actual_att, preserved = link_attachments(
                actual_links, name, kind, actual=True)
            old_keys = {key for key, values in old_att.items() if values}
            actual_keys = {key for key, values in actual_att.items()
                           if values}
            final_keys = set()
            bound_stage = None
            if kind == "MATRIX":
                for stage in sorted({key[0] for key in old_keys | actual_keys}):
                    key = (stage, None)
                    targets = {item.name for item in
                               _matrix_stage_texture_inputs(tree, stage)}
                    if side_attached(old_att.get(key, set()),
                                     actual_att.get(key, set()), targets):
                        final_keys.add(key)
                if final_keys:
                    stages = {key[0] for key in final_keys}
                    current = _int(getattr(node, "stage", -1), -1)
                    bound_stage = (current if current in stages
                                   else sorted(stages)[0])
                    final_keys = {(bound_stage, None)}
            else:
                stage_sides = {}
                for stage in sorted({key[0] for key in old_keys | actual_keys}):
                    sides = set()
                    for side in ("TEXTURE", "RASTER"):
                        key = (stage, side)
                        targets = {item.name for item in
                                   _swap_side_inputs(tree, stage, side)}
                        if side_attached(old_att.get(key, set()),
                                         actual_att.get(key, set()), targets):
                            sides.add(side)
                    if sides:
                        stage_sides[stage] = sides
                if stage_sides:
                    current = _int(getattr(node, "stage", -1), -1)
                    if current in stage_sides:
                        bound_stage = current
                    else:
                        actual_stages = {key[0] for key in actual_keys}
                        choices = sorted(actual_stages & set(stage_sides))
                        bound_stage = (choices[0] if choices
                                       else sorted(stage_sides)[0])
                    final_keys = {(bound_stage, side)
                                  for side in stage_sides[bound_stage]}
            old_entry = model_by_name.get(name) or {}
            old_selected = (_int(old_entry.get("matrix_index", -1), -1)
                            if kind == "MATRIX"
                            else _int(old_entry.get("table_index", 0), 0))
            states.append({
                "name": name,
                "node": node,
                "kind": kind,
                "selected": _helper_selected(node, kind),
                "old_selected": old_selected,
                "old_keys": old_keys,
                "actual_keys": actual_keys,
                "final_keys": final_keys,
                "preserved": preserved,
                "bound_stage": bound_stage,
            })

        # Each stage input side may be owned by only one helper node.
        owner = {}
        for state in states:
            keys = set(state["final_keys"])
            for key in sorted(keys):
                if key in owner:
                    keys.discard(key)
                else:
                    owner[key] = state
            state["final_keys"] = keys
            if not keys:
                state["bound_stage"] = None
            elif state["kind"] == "MATRIX":
                state["bound_stage"] = next(iter(keys))[0]
            else:
                stages = {key[0] for key in keys}
                state["bound_stage"] = sorted(stages)[0]
                state["final_keys"] = {
                    key for key in keys
                    if key[0] == state["bound_stage"]}

        clear_matrix = set()
        clear_swap = set()
        assign_matrix = {}
        assign_swap = {}
        for key in deleted_old_keys:
            if key not in owner:
                (clear_matrix if key[1] is None else clear_swap).add(key)
        for state in states:
            for key in state["old_keys"] | state["actual_keys"]:
                if key not in owner:
                    (clear_matrix if key[1] is None else clear_swap).add(key)
            for key in state["final_keys"]:
                if state["kind"] == "MATRIX":
                    if (key not in state["old_keys"]
                            or state["selected"] != state["old_selected"]):
                        assign_matrix[key[0]] = state["selected"]
                else:
                    if (key not in state["old_keys"]
                            or state["selected"] != state["old_selected"]):
                        assign_swap[key] = state["selected"]
        clear_matrix -= {(stage, None) for stage in assign_matrix}
        clear_swap -= set(assign_swap)

        if material is not None:
            for _key in sorted(clear_matrix):
                stage = _key[0]
                if stage >= 0 and _stage_matrix_index(material, stage) is not None:
                    _set_stage_texture_matrix(material, stage, None)
            # Capture current values before applying assignments: stages that
            # share a texture slot/generator see the same matrix, so a stale
            # no-op assignment on a peer stage must not overwrite a real edit.
            matrix_before = {
                stage: _stage_matrix_index(material, stage)
                for stage in assign_matrix}
            for stage, wanted in sorted(assign_matrix.items()):
                previous = matrix_before.get(stage)
                if previous != wanted:
                    if _set_stage_texture_matrix(material, stage, wanted):
                        _remember_async_matrix_assignment(
                            material, stage, previous, wanted)
            for stage, side in sorted(clear_swap):
                if stage < 0:
                    continue
                if bm.stage_swap_table_index(material, stage, side) not in (None, 0):
                    bm.set_stage_swap_table(material, stage, side, 0)
            for (stage, side), wanted in sorted(assign_swap.items()):
                if stage < 0:
                    continue
                previous = bm.stage_swap_table_index(material, stage, side)
                if previous != wanted:
                    if bm.set_stage_swap_table(material, stage, side, wanted):
                        _remember_async_swap_assignment(
                            material, stage, side, previous, wanted)

            # Shared texture slots make a matrix assignment visible on other
            # stages that sample the same texture slot.
            for state in states:
                if state["kind"] != "MATRIX" or state["bound_stage"] is None:
                    continue
                node = state["node"]
                target = _stage_matrix_index(material, state["bound_stage"])
                raw_target = -1 if target is None else int(target)
                if _int(getattr(node, "matrix_index", -1), -1) != raw_target:
                    node.matrix_index = raw_target
                    _refresh_helper_node(node)

        desired_links = {}
        for state in states:
            name = state["name"]
            node = state["node"]
            kind = state["kind"]
            bound = state["bound_stage"]
            new_stage = bound if bound is not None else -1
            if _int(getattr(node, "stage", -2), -2) != int(new_stage):
                node.stage = int(new_stage)
            if material is not None:
                node.material_name = material.name
                node["bmd_material"] = material.name
            _refresh_helper_node(node)
            links_for_node = set(state["preserved"])
            if bound is not None:
                for key in state["final_keys"]:
                    stage, side = key
                    if kind == "MATRIX":
                        for target in _matrix_stage_texture_inputs(tree, stage):
                            links_for_node.add(
                                (name, "Tex Matrix", target.name,
                                 "Tex Matrix"))
                    else:
                        for target in _swap_side_inputs(tree, stage, side):
                            links_for_node.add(
                                (name, "Swap Table", target.name,
                                 "Swap Table"))
            desired_links[name] = links_for_node

        for index, entry in enumerate(model_nodes):
            name = str(entry.get("name", ""))
            if name in actual_helpers and name in actual_nodes:
                model_nodes[index] = _node_model(actual_nodes[name])

        all_helpers = expected_helpers | actual_helpers
        new_links = {link for link in expected_links
                     if link[0] not in all_helpers}
        for name in sorted(actual_helpers):
            new_links.update(desired_links.get(name, set()))
        return ({"nodes": model_nodes,
                 "links": [list(link) for link in new_links]},
                False)
    finally:
        _REPAIRING = previous_repairing


_INDIRECT_HELPER_TYPES = {
    "BMDTevIndirectEffect", "BMDTevIndirectMap", "BMDTevIndirectMatrix",
}


def _absorb_indirect_node_edits(tree, model, material):
    """Apply user edits on Indirect Effect/Map/Matrix helper nodes."""
    if _LIFECYCLE_SUSPENDED:
        return model, False
    global _REPAIRING
    previous_repairing = _REPAIRING
    _REPAIRING = True
    try:
        model_nodes = [dict(entry) for entry in (model.get("nodes") or [])]
        expected_links = {tuple(link) for link in (model.get("links") or [])}
        actual_nodes = {node.name: node for node in tree.nodes}
        actual_links = {
            (link.from_node.name, link.from_socket.name,
             link.to_node.name, link.to_socket.name)
            for link in tree.links}
        model_by_name = {str(entry.get("name", "")): entry
                         for entry in model_nodes}
        expected_helpers = {
            name for name, entry in model_by_name.items()
            if str(entry.get("type", "")) in _INDIRECT_HELPER_TYPES}
        actual_helpers = {
            name for name, node in actual_nodes.items()
            if node.bl_idname in _INDIRECT_HELPER_TYPES}
        old_effect_stages = {}
        for name in expected_helpers:
            entry = model_by_name.get(name) or {}
            if str(entry.get("type", "")) == "BMDTevIndirectEffect":
                old_effect_stages[name] = _int(entry.get("stage", -1), -1)
        for name in sorted(expected_helpers - actual_helpers):
            model_nodes = [entry for entry in model_nodes
                           if str(entry.get("name", "")) != name]
            model_by_name.pop(name, None)
        for name in sorted(actual_helpers - expected_helpers):
            node = actual_nodes[name]
            if material is not None:
                if not getattr(node, "material_name", ""):
                    node.material_name = material.name
                if not node.get("bmd_material"):
                    node["bmd_material"] = material.name
            entry = _node_model(node)
            model_nodes.append(entry)
            model_by_name[name] = entry

        def input_endpoint(name, actual):
            if actual:
                node = actual_nodes.get(name)
                if node is None or not _is_input_node(node):
                    return None
                return (_int(getattr(node, "stage", -1), -1),
                        str(getattr(node, "source", "")))
            entry = model_by_name.get(name) or {}
            if not str(entry.get("type", "")).startswith("BMDTevInput"):
                return None
            return (_int(entry.get("stage", -1), -1),
                    str(entry.get("source", "")))

        def effect_side_attached(old_set, new_set, targets):
            # Same attachment rules as Texture Matrix/Swap members: the
            # helper owns every Texture pin of its stage.  Connect one pin to
            # attach it to all pins; removing a pin detaches the whole node.
            if not old_set and not new_set:
                return False
            if not old_set:
                return True
            if not new_set:
                return False
            if new_set == old_set:
                return bool(targets and old_set == targets)
            if new_set < old_set:
                return False
            if old_set < new_set:
                return True
            return bool(targets and new_set == targets)

        old_effect_targets = {}
        for link in expected_links:
            if link[1] != "Indirect Effect" or link[3] != "Indirect Effect":
                continue
            source = model_by_name.get(link[0]) or {}
            if str(source.get("type", "")) != "BMDTevIndirectEffect":
                continue
            info = input_endpoint(link[2], actual=False)
            if (info is None or info[0] < 0
                    or info[1] not in {"tex", "tex_alpha"}):
                continue
            old_effect_targets.setdefault(link[0], set()).add(link[2])
        actual_effect_targets = {}
        for link in actual_links:
            if link[1] != "Indirect Effect" or link[3] != "Indirect Effect":
                continue
            source = actual_nodes.get(link[0])
            if source is None or source.bl_idname != "BMDTevIndirectEffect":
                continue
            info = input_endpoint(link[2], actual=True)
            if (info is None or info[0] < 0
                    or info[1] not in {"tex", "tex_alpha"}):
                continue
            actual_effect_targets.setdefault(link[0], set()).add(link[2])

        effect_stages = {}
        for name in actual_helpers:
            node = actual_nodes[name]
            if node.bl_idname != "BMDTevIndirectEffect":
                continue
            old_set = set(old_effect_targets.get(name, ()))
            new_set = set(actual_effect_targets.get(name, ()))
            candidate_stages = set()
            for target_name in old_set:
                info = input_endpoint(target_name, actual=False)
                if info is not None and info[0] >= 0:
                    candidate_stages.add(info[0])
            for target_name in new_set:
                info = input_endpoint(target_name, actual=True)
                if info is not None and info[0] >= 0:
                    candidate_stages.add(info[0])
            attached_stages = []
            for stage in sorted(candidate_stages):
                targets = {item.name for item in
                           _indirect_effect_targets(tree, stage)}
                if effect_side_attached(old_set, new_set, targets):
                    attached_stages.append(stage)
            current = _int(getattr(node, "stage", -1), -1)
            if attached_stages:
                bound = (current if current in attached_stages
                         else attached_stages[0])
            else:
                bound = -1
            effect_stages[name] = bound

        map_links = {}
        matrix_links = {}
        for link in actual_links:
            source = actual_nodes.get(link[0])
            target = actual_nodes.get(link[2])
            if (source is None or target is None
                    or target.bl_idname != "BMDTevIndirectEffect"):
                continue
            if (source.bl_idname == "BMDTevIndirectMap"
                    and link[1] == "Ind Map" and link[3] == "Ind Map"):
                map_links.setdefault(source.name, set()).add(target.name)
            elif (source.bl_idname == "BMDTevIndirectMatrix"
                  and link[1] == "Ind Matrix" and link[3] == "Ind Matrix"):
                matrix_links.setdefault(source.name, set()).add(target.name)
        effect_map = {}
        effect_matrix = {}
        effect_matrix_mode = {}
        for map_name, effects in map_links.items():
            index = _indirect_map_node_index(actual_nodes[map_name])
            for effect_name in effects:
                effect_map[effect_name] = index
        for matrix_name, effects in matrix_links.items():
            matrix_node = actual_nodes[matrix_name]
            index = _indirect_matrix_node_index(matrix_node)
            mode = _indirect_matrix_node_mode(matrix_node)
            for effect_name in effects:
                effect_matrix[effect_name] = index
                effect_matrix_mode[effect_name] = mode

        attached = {}
        for name, stage in effect_stages.items():
            if stage < 0 or stage in attached:
                continue
            attached[stage] = (name, effect_map.get(name),
                               effect_matrix.get(name),
                               effect_matrix_mode.get(name, "OFFSET"))
        changed = False
        if material is not None:
            bmd = bm._ensure_indirect_collections(material)
            if bmd is not None:
                old_stages = {stage for stage in old_effect_stages.values()
                              if stage >= 0}
                to_disable = old_stages - set(attached)
                touched = set(to_disable) | set(attached)
                previous_states = {
                    stage: _indirect_item_state(bmd.indirect_tevs[stage])
                    for stage in touched
                    if 0 <= stage < len(bmd.indirect_tevs)}
                bm.begin_sync()
                try:
                    for stage in sorted(to_disable):
                        item = bmd.indirect_tevs[stage]
                        if (item.enabled
                                or _int(item.matrix_id, 0) != 0
                                or str(item.matrix_choice) != "1"
                                or bc.normalize_indirect_matrix_mode(
                                    getattr(item, "matrix_mode", "OFFSET"))
                                != "OFFSET"):
                            item.enabled = False
                            item.matrix_id = "0"
                            item.matrix_choice = "1"
                            item.matrix_mode = "OFFSET"
                            changed = True
                    for stage, (_name, map_idx, matrix_idx,
                                matrix_mode) in sorted(attached.items()):
                        item = bmd.indirect_tevs[stage]
                        if map_idx is None or matrix_idx is None:
                            # Detaching Map or Matrix from the Effect means
                            # None, mirroring a disconnected Texture Matrix.
                            if (item.enabled
                                    or _int(item.matrix_id, 0) != 0
                                    or _int(item.matrix_choice, 0) != 1
                                    or bc.normalize_indirect_matrix_mode(
                                        getattr(item, "matrix_mode", "OFFSET"))
                                    != "OFFSET"):
                                item.enabled = False
                                item.matrix_id = "0"
                                item.matrix_choice = "1"
                                item.matrix_mode = "OFFSET"
                                changed = True
                            continue
                        desired_map = max(0, min(3, int(map_idx)))
                        desired_matrix = max(1, min(3, int(matrix_idx)))
                        desired_mode = bc.normalize_indirect_matrix_mode(
                            matrix_mode)
                        desired_raw = bc.indirect_matrix_id(
                            desired_mode, desired_matrix)
                        stage_rec = bmd.indirect_stages[desired_map]
                        if not 0 <= _int(stage_rec.tex_map, 255) < 8:
                            stage_rec.tex_map = "0"
                            changed = True
                        if not 0 <= _int(stage_rec.tex_coord, 255) < 8:
                            stage_rec.tex_coord = "0"
                            changed = True
                        if (not item.enabled
                                or _int(item.matrix_id, 0) != desired_raw
                                or _int(item.matrix_choice, 0) != desired_matrix
                                or bc.normalize_indirect_matrix_mode(
                                    getattr(item, "matrix_mode", "OFFSET"))
                                != desired_mode
                                or _int(item.indirect_stage, 0) != desired_map):
                            item.enabled = True
                            item.indirect_stage = str(desired_map)
                            item.matrix_mode = desired_mode
                            item.matrix_id = str(desired_raw)
                            item.matrix_choice = str(desired_matrix)
                            changed = True
                finally:
                    bm.end_sync()
                for stage, previous_state in sorted(
                        previous_states.items()):
                    assigned_state = _indirect_item_state(
                        bmd.indirect_tevs[stage])
                    key = (material.name, int(stage))
                    if assigned_state != previous_state:
                        _ASYNC_INDIRECT_ASSIGNMENTS[key] = (
                            previous_state, assigned_state)
                    elif key in _ASYNC_INDIRECT_ASSIGNMENTS:
                        _ASYNC_INDIRECT_ASSIGNMENTS.pop(key, None)
                if changed:
                    try:
                        bm.write_indirect_props(material)
                    except Exception:
                        pass
                    try:
                        bm.update_indirect_preview(material)
                    except Exception:
                        pass

        for name in sorted(actual_helpers):
            node = actual_nodes[name]
            if node.bl_idname == "BMDTevIndirectEffect":
                bound = effect_stages.get(name, -1)
            elif node.bl_idname == "BMDTevIndirectMap":
                stages = {effect_stages.get(effect_name, -1)
                          for effect_name in map_links.get(name, set())}
                stages.discard(-1)
                bound = min(stages) if stages else -1
            else:
                stages = {effect_stages.get(effect_name, -1)
                          for effect_name in matrix_links.get(name, set())}
                stages.discard(-1)
                bound = min(stages) if stages else -1
            if _int(getattr(node, "stage", -1), -1) != bound:
                node.stage = bound
            if material is not None:
                node.material_name = material.name
                node["bmd_material"] = material.name
            _refresh_helper_node(node)

        all_indirect = expected_helpers | actual_helpers
        new_links = {link for link in expected_links
                     if link[0] not in all_indirect}
        for name in sorted(actual_helpers):
            node = actual_nodes[name]
            if node.bl_idname == "BMDTevIndirectEffect":
                stage = effect_stages.get(name, -1)
                if stage >= 0:
                    for target in _indirect_effect_targets(tree, stage):
                        new_links.add((name, "Indirect Effect",
                                       target.name, "Indirect Effect"))
            elif node.bl_idname == "BMDTevIndirectMap":
                for effect_name in sorted(map_links.get(name, set())):
                    target = actual_nodes.get(effect_name)
                    if target is not None and target.bl_idname == "BMDTevIndirectEffect":
                        new_links.add((name, "Ind Map", effect_name, "Ind Map"))
            elif node.bl_idname == "BMDTevIndirectMatrix":
                for effect_name in sorted(matrix_links.get(name, set())):
                    target = actual_nodes.get(effect_name)
                    if target is not None and target.bl_idname == "BMDTevIndirectEffect":
                        new_links.add((name, "Ind Matrix",
                                       effect_name, "Ind Matrix"))
        for index, entry in enumerate(model_nodes):
            name = str(entry.get("name", ""))
            if name in actual_helpers and name in actual_nodes:
                model_nodes[index] = _node_model(actual_nodes[name])
        return ({"nodes": model_nodes,
                 "links": [list(link) for link in new_links]},
                changed)
    finally:
        _REPAIRING = previous_repairing


def _sync_material_from_tree_update(tree):
    """Apply link edits to MAT3 and the shader preview inside the operator.

    ``BMDTevTree.update`` runs before Blender pushes the operator's undo step.
    Updating MAT3, the helper node bindings/labels and the queued preview here
    keeps them inside that undo snapshot, so Undo cannot restore stale node
    bindings, an old group list, or reuse a modified material node tree.
    When a structural repair is still required (invalid links/removed nodes),
    that part stays in the structure guard timer; normal link/delete edits
    already store the cleaned model directly here.
    """
    global _IN_TREE_UPDATE
    if (tree is None or _BUILDING or _REPAIRING or _IN_TREE_UPDATE
            or _undo_active() or _LIFECYCLE_SUSPENDED):
        return False
    if getattr(bm, "_UNDO_CLEANUP_RUNNING", False):
        return False
    try:
        _request_structure_guard()
    except Exception:
        pass
    model = _tree_model(tree)
    if model is None:
        return False
    owner = str(tree.get("bmd_material", "") or "")
    material = bpy.data.materials.get(owner) if owner else None
    stage_changed = False
    if material is not None:
        try:
            _IN_TREE_UPDATE = True
            stage_changed = _absorb_deleted_stage_frames(
                tree, model, material)
        except Exception:
            stage_changed = False
        finally:
            _IN_TREE_UPDATE = False
    if stage_changed:
        try:
            _clear_async_assignments_for_material(material)
        except Exception:
            pass
        return True
    if not _model_mismatch(tree, model):
        parent_changed = False
        try:
            _IN_TREE_UPDATE = True
            parent_changed = _enforce_helper_frame_parents(tree)
        finally:
            _IN_TREE_UPDATE = False
        if parent_changed:
            try:
                _snapshot_structure(tree)
            except Exception:
                pass
        return bool(parent_changed)
    # Only user edits of links/helper nodes belong to this synchronous path.
    # Our own operators replace TEV Input/Stage nodes in several steps and
    # update their material state directly; do not read a half-rebuilt tree.
    expected_nodes = {str(entry.get("name", "")): str(entry.get("type", ""))
                      for entry in (model.get("nodes") or [])}
    actual_nodes = {node.name: node.bl_idname for node in tree.nodes}
    if expected_nodes != actual_nodes:
        allowed = set(_INDIRECT_HELPER_TYPES) | {
            "BMDTevTextureMatrix", "BMDTevSwapTable"}
        changed = {
            expected_nodes.get(name) or actual_nodes.get(name)
            for name in set(expected_nodes) | set(actual_nodes)
            if expected_nodes.get(name) != actual_nodes.get(name)}
        if not changed <= allowed:
            return False
    owner = str(tree.get("bmd_material", "") or "")
    material = bpy.data.materials.get(owner) if owner else None
    if material is not None:
        _IN_TREE_UPDATE = True
        previous_deferred = getattr(bm, "_PREVIEW_DEFERRED", False)
        try:
            bm._PREVIEW_DEFERRED = True
            updated, _changed = _absorb_indirect_node_edits(
                tree, model, material)
            updated, _matrix_changed = _absorb_matrix_node_edits(
                tree, updated, material)
            # Absorb helper link/binding edits before normalizing frame
            # membership.  A pasted helper starts with the source stage copied,
            # so enforcing its frame first would save it as still bound even
            # though the duplicate has no links to that stage.
            try:
                _enforce_helper_frame_parents(tree)
            except Exception:
                pass
            # When no structural repair is needed (the normal link/delete
            # edit), store the cleaned model right away so the operator's
            # undo snapshot cannot contain stale helper bindings or links.
            if updated is not None and not _model_mismatch(tree, updated):
                _snapshot_structure(tree)
                _clear_async_assignments_for_material(material)
        except Exception:
            pass
        finally:
            bm._PREVIEW_DEFERRED = previous_deferred
            _IN_TREE_UPDATE = False
        try:
            _request_structure_guard()
        except Exception:
            pass
        return True
    return False


def _repair_tree(tree, model):
    global _REPAIRING
    if tree is None or model is None or _REPAIRING or _LIFECYCLE_SUSPENDED:
        return
    material = bpy.data.materials.get(str(tree.get("bmd_material", "") or ""))
    data = bm.material_data(material) if material is not None else None
    _REPAIRING = True
    try:
        model, _indirect_changed = _absorb_indirect_node_edits(
            tree, model, material)
        model, _matrix_changed = _absorb_matrix_node_edits(
            tree, model, material)
        nodes_model = list(model.get("nodes") or [])
        expected = {str(entry.get("name", "")): str(entry.get("type", ""))
                    for entry in nodes_model}
        for node in list(tree.nodes):
            if expected.get(node.name) != node.bl_idname:
                tree.nodes.remove(node)
        nodes = {node.name: node for node in tree.nodes}
        ordered = sorted(nodes_model,
                         key=lambda entry: (0 if entry.get("node_type")
                                            == "FRAME" else 1))
        for entry in ordered:
            name = str(entry.get("name", ""))
            if name in nodes:
                continue
            node = _recreate_node(tree, entry, nodes, material, data)
            if node is not None:
                nodes[node.name] = node

        # Restore frame parenting without recreating existing children.
        for entry in nodes_model:
            node = nodes.get(str(entry.get("name", "")))
            if node is None:
                continue
            parent_name = str(entry.get("parent", "") or "")
            parent = nodes.get(parent_name) if parent_name else None
            if node.parent != parent:
                try:
                    node.parent = parent
                except Exception:
                    continue
                try:
                    location = entry.get("location") or [0.0, 0.0]
                    _set_absolute_location(node, float(location[0]),
                                           float(location[1]))
                except Exception:
                    pass

        expected_links = {tuple(link) for link in (model.get("links") or [])}
        for link in list(tree.links):
            key = (link.from_node.name, link.from_socket.name,
                   link.to_node.name, link.to_socket.name)
            if key not in expected_links:
                tree.links.remove(link)
        current = {(link.from_node.name, link.from_socket.name,
                    link.to_node.name, link.to_socket.name)
                   for link in tree.links}
        for key in expected_links:
            if key in current:
                continue
            from_name, from_socket, to_name, to_socket = key
            source = nodes.get(from_name)
            target = nodes.get(to_name)
            if source is None or target is None:
                continue
            try:
                from_sock = source.outputs[from_socket]
                to_sock = target.inputs[to_socket]
            except Exception:
                continue
            tree.links.new(from_sock, to_sock)
        _snapshot_structure(tree)
    finally:
        _REPAIRING = False
    try:
        bm.flush_deferred_previews()
    except Exception:
        pass


def _reconcile_matrix_node_material(tree, material=None):
    """Repair restored attached helper nodes after Undo/Redo.

    Matrix and Swap Table nodes are authoritative for the stage parameters
    they feed.  Async structure repairs clear those parameters outside the
    undoable operator, so after Undo the node graph can be attached while MAT3
    still holds the cleared value.  The restored node selection is written
    back in that case.
    """
    if tree is None or _BUILDING or _REPAIRING or _undo_active():
        return False
    if material is None:
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
    if material is None:
        return False
    data = bm.material_data(material)
    if data is None:
        return False
    changed = False
    for node in getattr(tree, "nodes", ()):
        if node.bl_idname != "BMDTevTextureMatrix":
            continue
        stage = _int(getattr(node, "stage", -1), -1)
        if stage < 0:
            continue
        if not _matrix_node_is_attached(tree, node):
            continue
        if not _stage_uses_texture(material, stage):
            continue
        node_index = _matrix_node_index(node)
        stage_index = _stage_matrix_index(material, stage)
        if node_index == stage_index:
            continue
        if _set_stage_texture_matrix(material, stage, node_index):
            changed = True
    for node in getattr(tree, "nodes", ()):
        if not _is_swap_table_node(node):
            continue
        node_index = _swap_node_index(node)
        for stage, sides in _swap_node_sides(tree, node).items():
            for side in sorted(sides):
                if bm.stage_swap_table_index(material, stage, side) == node_index:
                    continue
                if bm.set_stage_swap_table(material, stage, side, node_index):
                    changed = True
    return changed


def reconcile_all_matrix_nodes(undo=False):
    """Restore MAT3 helper values of attached nodes after undo/redo settle.

    With *undo* set, also rolls back async assignments made by a connection
    whose undo target no longer contains that attached node.
    """
    if _BUILDING or _REPAIRING or _undo_active():
        return False
    changed = False
    changed_materials = set()
    by_material = {}
    for group in bpy.data.node_groups:
        if group.bl_idname != TREE_IDNAME:
            continue
        owner = str(group.get("bmd_material", "") or "")
        if _reconcile_matrix_node_material(group):
            changed = True
            if owner:
                changed_materials.add(owner)
        if owner:
            by_material.setdefault(owner, []).append(group)
    for owner, groups in by_material.items():
        material = bpy.data.materials.get(owner)
        if material is None:
            continue
        if _reconcile_pending_matrix_assignments(
                material, groups, undo=undo):
            changed = True
            changed_materials.add(owner)
        if _reconcile_pending_swap_assignments(
                material, groups, undo=undo):
            changed = True
            changed_materials.add(owner)
        if _reconcile_pending_indirect_assignments(
                material, groups, undo=undo):
            changed = True
            changed_materials.add(owner)
    for owner in changed_materials:
        try:
            bm.mark_tev_undo_sync(bpy.data.materials.get(owner))
        except Exception:
            pass
    return changed


_HELPER_PARENT_WATCHDOG = False


def _helper_parent_watchdog():
    """Catch node drops into frames that emit no tree/depsgraph update."""
    global _HELPER_PARENT_WATCHDOG
    if not _HELPER_PARENT_WATCHDOG or _LIFECYCLE_SUSPENDED:
        return None
    try:
        if not (_BUILDING or _REPAIRING or _undo_active()
                or _modal_active()):
            for tree in _open_tev_trees():
                if _enforce_helper_frame_parents(tree):
                    _snapshot_structure(tree)
                    try:
                        tree.update_tag()
                    except Exception:
                        pass
                    try:
                        bm._tag_redraw_all()
                    except Exception:
                        pass
    except Exception:
        pass
    return 0.12


def _start_helper_parent_watchdog():
    global _HELPER_PARENT_WATCHDOG
    _HELPER_PARENT_WATCHDOG = True
    try:
        if not bpy.app.timers.is_registered(_helper_parent_watchdog):
            bpy.app.timers.register(
                _helper_parent_watchdog, first_interval=0.12,
                persistent=True)
    except Exception:
        _HELPER_PARENT_WATCHDOG = False


def _structure_guard_tick():
    global _STRUCTURE_PENDING
    if _LIFECYCLE_SUSPENDED:
        _STRUCTURE_PENDING = False
        return None
    if _BUILDING or _REPAIRING:
        _STRUCTURE_PENDING = False
        return None
    if _undo_active():
        # Keep checking until Blender finished restoring undo/redo data.
        return 0.15
    if _modal_active():
        # Keep the timer alive until the modal link drag / picker ends.
        return 0.15
    _STRUCTURE_PENDING = False
    for tree in _open_tev_trees():
        if _enforce_helper_frame_parents(tree):
            _snapshot_structure(tree)
        model = _tree_model(tree)
        if model is None:
            _snapshot_structure(tree)
        elif _model_mismatch(tree, model):
            _repair_tree(tree, model)
    # Undo/redo can restore a closed tree as well; keep every TEV graph's
    # attached matrix nodes and pending async assignments consistent with MAT3.
    reconcile_all_matrix_nodes()
    try:
        bm.flush_deferred_previews()
    except Exception:
        pass
    for tree in _open_tev_trees():
        owner = str(tree.get("bmd_material", "") or "")
        material = bpy.data.materials.get(owner) if owner else None
        if material is not None:
            try:
                bm.sync_stage_mute_preview(material)
            except Exception:
                pass
    try:
        for material_name in list(
                getattr(bm, "_MUTE_PREVIEW_MATERIALS", ())):
            material = bpy.data.materials.get(material_name)
            if material is None:
                bm._MUTE_PREVIEW_MATERIALS.discard(material_name)
                continue
            try:
                bm.sync_stage_mute_preview(material)
            except Exception:
                pass
    except Exception:
        pass
    return None


def _request_structure_guard():
    global _STRUCTURE_PENDING
    if _LIFECYCLE_SUSPENDED:
        return
    try:
        registered = bool(bpy.app.timers.is_registered(_structure_guard_tick))
    except Exception:
        registered = False
    if _STRUCTURE_PENDING and registered:
        return
    _STRUCTURE_PENDING = True
    try:
        if registered:
            bpy.app.timers.unregister(_structure_guard_tick)
        bpy.app.timers.register(_structure_guard_tick, first_interval=0.1)
    except Exception:
        _STRUCTURE_PENDING = False


@bpy.app.handlers.persistent
def _tev_structure_guard(*_args):
    if _BUILDING or _undo_active() or _REPAIRING or _LIFECYCLE_SUSPENDED:
        return
    for tree in _open_tev_trees():
        if any(_helper_parent_is_invalid(node) for node in tree.nodes):
            _request_structure_guard()
            return
        model = _tree_model(tree)
        if model is None:
            _request_structure_guard()
            return
        if _model_mismatch(tree, model):
            _request_structure_guard()
            return


@bpy.app.handlers.persistent
def _tev_structure_restored(*_args):
    """Re-check the generated structure once undo/redo restored the data."""
    _request_structure_guard()


def _tev_follow_msgbus(*_args):
    if _BUILDING or _undo_active() or _LIFECYCLE_SUSPENDED:
        return
    _request_follow()


def _subscribe_active_material_index():
    try:
        bpy.msgbus.subscribe_rna(
            key=(bpy.types.Object, "active_material_index"),
            owner=_MSGBUS_OWNER, args=(), notify=_tev_follow_msgbus)
    except Exception:
        pass


def _ensure_all_material_graphs():
    """Create the TEV editor graph for BMD materials that are missing one."""
    for material in list(bpy.data.materials):
        try:
            if not bc.is_bmd_material(material):
                continue
            if _existing_graph_tree(material) is not None:
                continue
            if bm.material_data(material) is None:
                continue
            build_tev_tree(material)
        except Exception:
            continue


@bpy.app.handlers.persistent
def _tev_follow_load(*_args):
    if _LIFECYCLE_SUSPENDED:
        return
    # MsgBus subscriptions are not saved in .blend files.
    _subscribe_active_material_index()
    _ensure_all_material_graphs()
    for group in list(bpy.data.node_groups):
        if (group.bl_idname == TREE_IDNAME
                and group.get("bmd_material")):
            _snapshot_structure(group)
            if group.get(_STAGE_MUTE_USED_PROP):
                try:
                    owner = str(group.get("bmd_material", "") or "")
                    bm._note_mute_preview_material(
                        bpy.data.materials.get(owner) if owner else None)
                except Exception:
                    pass
    _request_follow()


def _tev_editor_draw():
    """Catch UI-only changes (tree type, pin) that emit no RNA/depsgraph events."""
    try:
        space = getattr(bpy.context, "space_data", None)
        tree = getattr(space, "node_tree", None)
        tree_type = str(getattr(space, "tree_type", "") or "")
        is_tev = ((tree is not None and tree.bl_idname == TREE_IDNAME)
                  or (tree is None and tree_type == TREE_IDNAME))
        if not is_tev:
            return
        if (tree is not None and tree.bl_idname == TREE_IDNAME
                and any(_helper_parent_is_invalid(node)
                        for node in tree.nodes)):
            _request_structure_guard()
        area = getattr(bpy.context, "area", None)
        if area is None:
            return
        pinned = bool(getattr(space, "pin", False))
        key = _sync_key(area)
        if _SYNC_PINNED.get(key) != pinned:
            _SYNC_PINNED[key] = pinned
            if not pinned:
                _request_follow()
        empty = tree is None or not len(tree.nodes)
        if empty and not pinned:
            if key not in _EMPTY_REQUESTED:
                material = _active_material_from_context()
                if material is not None and bc.is_bmd_material(material):
                    _EMPTY_REQUESTED.add(key)
                    _request_follow()
        else:
            _EMPTY_REQUESTED.discard(key)
    except Exception:
        pass


def _frame_later(area_pointer):
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if (area.as_pointer() != area_pointer
                    or area.type != "NODE_EDITOR"):
                continue
            try:
                area.spaces.active.show_region_ui = False
            except Exception:
                pass
            region = next((item for item in area.regions
                           if item.type == "WINDOW"), None)
            if region is None:
                return None
            try:
                open_tree = area.spaces.active.node_tree
            except Exception:
                open_tree = None
            if open_tree is not None:
                relayout_editor_tree(open_tree)
            try:
                with bpy.context.temp_override(
                        area=area, region=region,
                        space_data=area.spaces.active,
                        window=window, screen=screen):
                    bpy.ops.node.view_all()
            except Exception:
                pass
            return None
    return None


def _open_editor(context, tree):
    area = _find_node_editor(context, tree)
    if area is None and getattr(context, "area", None) is not None:
        before = {item.as_pointer() for item in context.screen.areas}
        overrides = {"area": context.area}
        region = getattr(context, "region", None)
        if region is not None:
            overrides["region"] = region
        try:
            with context.temp_override(**overrides):
                bpy.ops.screen.area_split(
                    direction="HORIZONTAL", factor=0.5)
        except Exception:
            try:
                bpy.ops.screen.area_split(
                    direction="HORIZONTAL", factor=0.5)
            except Exception:
                pass
        new_areas = [item for item in context.screen.areas
                     if item.as_pointer() not in before]
        if new_areas:
            area = new_areas[0]
            area.type = "NODE_EDITOR"
    if area is None:
        try:
            bpy.ops.wm.window_new()
            window = bpy.context.window_manager.windows[-1]
            area = window.screen.areas[0]
            area.type = "NODE_EDITOR"
        except Exception:
            return False
    _assign_tree(area, tree)
    pointer = area.as_pointer()
    _frame_later(pointer)
    try:
        bpy.app.timers.register(
            lambda: _frame_later(pointer), first_interval=0.15)
    except Exception:
        pass
    return True


class BMD_OT_tev_graph(Operator):
    bl_idname = "bmd.tev_graph"
    bl_label = "TEV Stage Editor"
    bl_description = "Open a TEV stage node editor"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        tree = build_tev_tree(material)
        if tree is None:
            self.report({"WARNING"}, "This material has no MAT3 shader data")
            return {"CANCELLED"}
        if not _open_editor(context, tree):
            self.report(
                {"INFO"},
                f"TEV graph '{tree.name}' created; open a Node Editor "
                "and select BMD TEV Stage Editor to view it")
        else:
            self.report(
                {"INFO"},
                "TEV graph opened - press Home in the Node Editor to "
                "frame all stages")
        return {"FINISHED"}


class BMD_OT_tev_stage_bias(Operator):
    bl_idname = "bmd.tev_stage_set_bias"
    bl_label = "Set TEV Bias"
    bl_description = "Choose the bias mode for this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    bias: IntProperty(default=0, min=0, max=3)
    equal: BoolProperty(default=False)
    compare_mode: StringProperty(default="")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _tev_stage_node_material(node)
        if material is None:
            return {"CANCELLED"}
        stage = _int(getattr(node, "stage", 0))
        lane = str(getattr(node, "lane", "COLOR"))
        was_compare = (node.bl_idname == BMDTevLerp.bl_idname
                       and str(node.mode) == "COMPARE")
        target_compare = int(self.bias) == 3
        if not set_tev_stage_bias(material, stage, lane, self.bias,
                                     self.equal, self.compare_mode):
            return {"CANCELLED"}
        if was_compare != target_compare:
            # Switching Lerp/Compare changes sockets and the Bias node.
            rebuild_stage_bias(tree, stage, lane)
        elif target_compare:
            _set_math_props(
                node, equal="EQ" if self.equal else "GT",
                compare_mode=str(self.compare_mode or node.compare_mode
                                 or "R8"))
        elif node.bl_idname == BMDTevBias.bl_idname:
            # Bias value changes do not alter the graph.
            _set_math_props(node, bias=max(0, min(2, int(self.bias))))
        try:
            bm.flush_tev_stage_preview(material, stage)
            bm.mark_tev_undo_sync(material)
        except Exception:
            pass
        return {"FINISHED"}


class BMD_OT_tev_stage_operation(Operator):
    bl_idname = "bmd.tev_stage_set_operation"
    bl_label = "Set TEV Operation"
    bl_description = "Choose Add or Subtract for this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    value: StringProperty(default="ADD")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _tev_stage_node_material(node)
        if material is None:
            return {"CANCELLED"}
        stage = _int(getattr(node, "stage", 0))
        lane = str(getattr(node, "lane", "COLOR"))
        value = 1 if str(self.value) == "SUB" else 0
        if node.get("compare"):
            # Compare always adds D; the operation cannot be changed.
            return {"CANCELLED"}
        if not set_tev_stage_field(material, stage, lane, "Op", value):
            return {"CANCELLED"}
        # Only the operation value changes: update the node in place.
        _set_math_props(node, operation="SUB" if value else "ADD")
        node.label = _combine_node_label(lane, "SUB" if value else "ADD")
        try:
            bm.flush_tev_stage_preview(material, stage)
            bm.mark_tev_undo_sync(material)
        except Exception:
            pass
        return {"FINISHED"}


class BMD_OT_tev_stage_scale(Operator):
    bl_idname = "bmd.tev_stage_set_scale"
    bl_label = "Set TEV Scale"
    bl_description = "Choose the scale factor for this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    value: StringProperty(default="X1")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _tev_stage_node_material(node)
        if material is None:
            return {"CANCELLED"}
        value = str(self.value)
        scale = {"X1": 0, "X2": 1, "X4": 2, "XH": 3}.get(value)
        if scale is None:
            return {"CANCELLED"}
        if not set_tev_stage_field(
                material, _int(getattr(node, "stage", 0)),
                str(getattr(node, "lane", "COLOR")), "Scale", scale):
            return {"CANCELLED"}
        _set_math_props(node, scale=value)
        try:
            bm.flush_tev_stage_preview(material, _int(getattr(node, "stage", 0)))
            bm.mark_tev_undo_sync(material)
        except Exception:
            pass
        return {"FINISHED"}


class BMD_OT_tev_output_set_reg(Operator):
    bl_idname = "bmd.tev_output_set_reg"
    bl_label = "Set TEV Output Register"
    bl_description = "Choose where this TEV stage writes its color or alpha"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    value: StringProperty(default="0")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _tev_stage_node_material(node)
        if material is None:
            return {"CANCELLED"}
        try:
            value = int(self.value)
        except (TypeError, ValueError):
            return {"CANCELLED"}
        if not set_tev_stage_field(
                material, _int(getattr(node, "stage", 0)),
                str(getattr(node, "lane", "COLOR")), "Reg", value):
            return {"CANCELLED"}
        _set_math_props(node, reg=str(max(0, min(3, value))))
        try:
            _snapshot_structure(tree)
        except Exception:
            pass
        try:
            bm.flush_tev_stage_preview(material, _int(getattr(node, "stage", 0)))
            bm.mark_tev_undo_sync(material)
        except Exception:
            pass
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def _tex_slot_rows(node):
    material = bpy.data.materials.get(
        str(getattr(node, "material_name", "") or ""))
    owner = _material_owner(material) if material is not None else None
    if material is None or owner is None:
        return []
    from . import ui as ui_module
    rows = []
    for slot in ui_module._btp_available_slots(material, owner):
        _index, image = ui_module._btp_slot_texture(material, owner, slot)
        rows.append((slot, ui_module._btp_slot_label(material, owner, slot),
                     image))
    return rows


_MENU_TARGET = None


def _menu_node(context):
    global _MENU_TARGET
    node = getattr(context, "bmd_tev_helper", None)
    if node is None:
        node = getattr(context, "bmd_tev_input", None)
    if node is not None:
        _MENU_TARGET = node
    return _MENU_TARGET


def _menu_source_text(node, text, source):
    material = _material_for_node(node)
    if material is None:
        return text
    data = bm.material_data(material)
    if data is None:
        return text
    stage = _int(getattr(node, "stage", 0), 0)
    lane = str(getattr(node, "lane", "COLOR") or "COLOR")
    return f"{text}{_source_stage_suffix(data, stage, source, lane)}"


def _menu_source_op(layout, node, text, source, texmap=0,
                    konst_selector="", icon="NONE", image=None):
    text = _menu_source_text(node, text, source)
    icon_value = _preview_icon(image) if image is not None else 0
    current = str(getattr(node, "source", "")) == source
    if source in {"tex", "tex_alpha"}:
        current = current and int(getattr(node, "texmap", 0)) == texmap
    if source == "konst":
        current = (current and
                   str(getattr(node, "konst_selector", "")) == konst_selector)
    if icon_value:
        op = layout.operator("bmd.tev_input_set_source", text=text,
                             icon_value=icon_value, depress=current)
    else:
        op = layout.operator("bmd.tev_input_set_source", text=text,
                             icon=icon, depress=current)
    op.tree_name = node.id_data.name
    op.node_name = node.name
    op.source = source
    op.texmap = int(texmap)
    op.konst_selector = str(konst_selector)


def _apply_tev_input_source(tree, node, material, source, texmap,
                            konst_selector="", channel_id=None):
    """Write one input source choice and reconcile the editor graph."""
    if tree is None or node is None or material is None:
        return False
    source = str(source)
    texmap = max(0, min(7, int(texmap)))
    konst_selector = str(konst_selector)
    if channel_id is None:
        channel_id = _int(getattr(node, "channel_id", 4))
    old_source = str(getattr(node, "source", ""))
    old_type = node.bl_idname
    old_kind = (_konst_kind(_node_konst_selector(node))
                if old_source == "konst" else None)
    old_texmap = max(0, min(7, _int(getattr(node, "texmap", 0), 0)))
    old_konst_selector = str(getattr(node, "konst_selector", "") or "")
    stage_index = _int(getattr(node, "stage", 0), 0)
    linked_effect_names = set()
    if (old_source in {"tex", "tex_alpha"}
            and source not in {"tex", "tex_alpha"}):
        try:
            for link in tree.links:
                if (link.to_node == node
                        and link.to_socket.name == "Indirect Effect"
                        and link.from_node.bl_idname
                        == "BMDTevIndirectEffect"):
                    linked_effect_names.add(link.from_node.name)
        except Exception:
            linked_effect_names = set()
    old_attached_names = {
        item.name for item in _stage_matrix_nodes(tree, stage_index)
        if _matrix_node_is_attached(tree, item)}
    old_matrix_state = {
        item.name: (_int(getattr(item, "matrix_index", -1), -1),
                    _int(getattr(item, "stage", -1), -1))
        for item in _stage_matrix_nodes(tree, stage_index)}
    old_swap_state = {
        item.name: (
            _swap_node_index(item),
            _int(getattr(item, "stage", -1), -1),
            tuple(sorted((link.to_node.name, link.to_socket.name)
                         for link in item.outputs["Swap Table"].links)))
        for item in tree.nodes
        if item.bl_idname == "BMDTevSwapTable"}
    effective_texmap = (texmap if source in {"tex", "tex_alpha"}
                        else old_texmap)
    effective_konst = (konst_selector if source == "konst"
                       else old_konst_selector)
    if (old_source == source
            and old_type == _input_class_for_source(source).bl_idname
            and (source not in {"tex", "tex_alpha"}
                 or int(effective_texmap) == int(old_texmap))
            and (source != "konst"
                 or effective_konst == old_konst_selector)
            and (source not in {"raster", "raster_alpha"}
                 or int(channel_id) == _int(getattr(node, "channel_id", 4)))):
        # Re-picking the current source must not add a no-op undo step.
        return False
    if not set_tev_input(
            material, stage_index,
            str(getattr(node, "lane", "COLOR")),
            _int(getattr(node, "slot", 0)), source,
            texmap=effective_texmap, konst_selector=effective_konst,
            channel_id=_int(channel_id, 4)):
        return False
    node.source = source
    node.texmap = effective_texmap
    node.konst_selector = effective_konst
    node = _replace_input_node(node)
    _refresh_input(node)
    lost_effect = False
    if linked_effect_names:
        for effect in tree.nodes:
            if (effect.name not in linked_effect_names
                    or effect.bl_idname != "BMDTevIndirectEffect"):
                continue
            if not effect.outputs["Indirect Effect"].links:
                lost_effect = True
                break
        if lost_effect:
            try:
                _absorb_indirect_node_edits(tree, _tree_model(tree), material)
            except Exception:
                pass
    links_changed = False
    matrix_changed = False
    if old_source in {"tex", "tex_alpha"} or source in {"tex", "tex_alpha"}:
        matrix_changed = _update_matrix_nodes_for_texture(
            tree, material, stage_index, old_attached_names)
    new_matrix_state = {
        item.name: (_int(getattr(item, "matrix_index", -1), -1),
                    _int(getattr(item, "stage", -1), -1))
        for item in _stage_matrix_nodes(tree, stage_index)}
    if old_matrix_state != new_matrix_state:
        matrix_changed = True
    swap_changed = _sync_swap_nodes_for_stage(
        tree, material, stage_index)
    new_swap_state = {
        item.name: (
            _swap_node_index(item),
            _int(getattr(item, "stage", -1), -1),
            tuple(sorted((link.to_node.name, link.to_socket.name)
                         for link in item.outputs["Swap Table"].links)))
        for item in tree.nodes
        if item.bl_idname == "BMDTevSwapTable"}
    if old_swap_state != new_swap_state:
        swap_changed = True
    indirect_changed = _sync_indirect_nodes_for_stage(
        tree, material, stage_index)
    new_kind = (_konst_kind(_node_konst_selector(node))
                if str(getattr(node, "source", "")) == "konst" else None)
    if (node.bl_idname != old_type or old_source != source
            or old_kind != new_kind or links_changed
            or matrix_changed or swap_changed or indirect_changed):
        # Input heights come from _INPUT_HEIGHT_ESTIMATES, so one pass is
        # final and there is no deferred relayout jump after the draw.
        relayout_editor_tree(tree)
        _snapshot_structure(tree)
        if lost_effect:
            _clear_async_assignments_for_material(material)
    # Apply the queued preview edit before the operator returns: it belongs
    # to this undo step instead of running from a timer after Undo/Redo.
    try:
        bm.flush_tev_stage_preview(material, stage_index)
        bm.mark_tev_undo_sync(material)
    except Exception:
        pass
    _clear_async_assignments_for_material(material)
    try:
        bm._tag_redraw_all()
    except Exception:
        pass
    return True


class BMD_OT_tev_input_set_source(Operator):
    bl_idname = "bmd.tev_input_set_source"
    bl_label = "Set TEV Input Source"
    bl_description = "Choose the source for this TEV input"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    source: StringProperty()
    texmap: IntProperty(default=0)
    konst_selector: StringProperty(default="")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material_name = str(node.get("bmd_material", "") or
                            getattr(node, "material_name", ""))
        material = bpy.data.materials.get(material_name)
        if material is None:
            return {"CANCELLED"}
        if not _apply_tev_input_source(
                tree, node, material, self.source, self.texmap,
                self.konst_selector, _int(getattr(node, "channel_id", 4))):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_tev_input_add_texture(Operator):
    bl_idname = "bmd.tev_input_add_texture"
    bl_label = "Add TEV Input Texture"
    bl_description = (
        "Add a texture from the BMD texture list to this material and use it "
        "in this TEV input")
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(default="")
    texture: StringProperty(default="")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _material_owner(material))
        if owner is None:
            return {"CANCELLED"}
        try:
            texture_index = int(self.texture)
        except (TypeError, ValueError):
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(owner)
        if not (0 <= texture_index < len(coll)):
            return {"CANCELLED"}
        from . import ui as ui_module
        slot = ui_module._first_free_slot(material, owner)
        if slot is None:
            self.report({"ERROR"}, "All 8 material texture slots are used")
            return {"CANCELLED"}
        ui_module._set_material_texture(
            material, int(slot), coll[texture_index].image,
            texture_index, owner)
        lane = str(getattr(node, "lane", "COLOR"))
        source = "tex_alpha" if lane == "ALPHA" else "tex"
        if not _apply_tev_input_source(
                tree, node, material, source, int(slot), "",
                _int(getattr(node, "channel_id", 4))):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_tev_input_set_konst_channel(Operator):
    bl_idname = "bmd.tev_input_set_konst_channel"
    bl_label = "Set Konst Channel"
    bl_description = "Choose which K register component this input uses"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    channel: StringProperty(default="RGB")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _tev_stage_node_material(node)
        if material is None:
            return {"CANCELLED"}
        selector = _node_konst_selector(node)
        if selector is None or not (12 <= selector <= 31):
            return {"CANCELLED"}
        index = selector % 4
        channel = str(self.channel).upper()
        lane = str(getattr(node, "lane", "COLOR"))
        if channel == "RGB":
            if lane == "ALPHA":
                return {"CANCELLED"}
            new_selector = 12 + index
        elif channel in ("R", "G", "B", "A"):
            new_selector = 16 + "RGBA".index(channel) * 4 + index
        else:
            return {"CANCELLED"}
        if not set_tev_input(
                material, _int(getattr(node, "stage", 0)), lane,
                _int(getattr(node, "slot", 0)), "konst",
                konst_selector=_konst_text(new_selector)):
            return {"CANCELLED"}
        node.source = "konst"
        node.konst_selector = _konst_text(new_selector)
        _refresh_input(node)
        return {"FINISHED"}


class BMD_OT_tev_input_set_matrix(Operator):
    bl_idname = "bmd.tev_input_set_matrix"
    bl_label = "Set TEV Texture Matrix"
    bl_description = "Choose the texture matrix this texture samples with"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    matrix_index: IntProperty(default=-1, min=-1)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        matrix = None if self.matrix_index < 0 else int(self.matrix_index)
        if node.bl_idname == "BMDTevTextureMatrix":
            attached = _matrix_node_is_attached(tree, node)
            if attached:
                slot = _matrix_node_slot(material, node)
                if slot is None:
                    self.report({"WARNING"}, "Stage has no texture")
                    return {"CANCELLED"}
                if not bm.set_texture_matrix(material, int(slot), matrix):
                    self.report({"WARNING"},
                                "Texture is not sampled by a TEV stage")
                    return {"CANCELLED"}
            node.matrix_index = -1 if matrix is None else int(matrix)
            _refresh_helper_node(node)
        else:
            slot = _int(getattr(node, "texmap", 0), 0)
            if not bm.set_texture_matrix(material, int(slot), matrix):
                self.report({"WARNING"},
                            "Texture is not sampled by a TEV stage")
                return {"CANCELLED"}
        try:
            bm.sync_shader_parameters(
                material, force=True,
                only=lambda prop: prop.startswith("tex"))
        except Exception:
            pass
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_input_new_matrix(Operator):
    bl_idname = "bmd.tev_input_new_matrix"
    bl_label = "New Matrix"
    bl_description = "Create a new texture matrix and assign it here"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        attached = False
        if node.bl_idname == "BMDTevTextureMatrix":
            attached = _matrix_node_is_attached(tree, node)
            slot = _matrix_node_slot(material, node) if attached else None
            if attached and slot is None:
                self.report({"WARNING"}, "Stage has no texture")
                return {"CANCELLED"}
        else:
            slot = _int(getattr(node, "texmap", 0), 0)
        index = bm.add_texture_matrix(material)
        if index < 0:
            self.report({"WARNING"}, "No free matrix slot")
            return {"CANCELLED"}
        if node.bl_idname == "BMDTevTextureMatrix":
            node.matrix_index = int(index)
            if attached:
                if not bm.set_texture_matrix(material, int(slot), index):
                    self.report({"WARNING"},
                                "Texture is not sampled by a TEV stage")
                    return {"CANCELLED"}
            _refresh_helper_node(node)
        else:
            if not bm.set_texture_matrix(material, int(slot), index):
                self.report({"WARNING"},
                            "Texture is not sampled by a TEV stage")
                return {"CANCELLED"}
        try:
            bm.sync_shader_parameters(material, force=True,
                                      only=lambda prop: prop.startswith("tex"))
        except Exception:
            pass
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_MT_tev_input_matrix(Menu):
    bl_idname = "BMD_MT_tev_input_matrix"
    bl_label = "Texture Matrix"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            self.layout.label(text="Input node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        if node.bl_idname == "BMDTevTextureMatrix":
            current = _matrix_node_index(node)
        else:
            slot = _int(getattr(node, "texmap", 0), 0)
            current = bm.texture_matrix_index(material, slot)
        column = layout.column()
        op = column.operator("bmd.tev_input_set_matrix", text="None",
                             depress=current is None)
        op.tree_name = node.id_data.name
        op.node_name = node.name
        op.matrix_index = -1
        rows = bm.generator_matrix_parameters(material)
        if rows:
            layout.separator()
            for identifier, label in rows:
                column = layout.column()
                op = column.operator("bmd.tev_input_set_matrix", text=label,
                                     depress=(int(identifier) == current))
                op.tree_name = node.id_data.name
                op.node_name = node.name
                op.matrix_index = int(identifier)
        layout.separator()
        column = layout.column()
        op = column.operator("bmd.tev_input_new_matrix", text="New Matrix",
                             icon="ADD")
        op.tree_name = node.id_data.name
        op.node_name = node.name


class BMD_OT_tev_matrix_remove(Operator):
    bl_idname = "bmd.tev_matrix_remove"
    bl_label = "Remove Texture Matrix"
    bl_description = "Remove this matrix and switch its generators to None"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevTextureMatrix":
            return {"CANCELLED"}
        material = _material_for_node(node)
        index = _matrix_node_index(node)
        if material is None or index is None:
            return {"CANCELLED"}
        if not bm.remove_matrix_generator(material, int(index)):
            self.report({"WARNING"}, "Matrix could not be removed")
            return {"CANCELLED"}
        for item in tree.nodes:
            if (item.bl_idname == "BMDTevTextureMatrix"
                    and _matrix_node_index(item) == index):
                item.matrix_index = -1
                _refresh_helper_node(item)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_swap_table_add(Operator):
    bl_idname = "bmd.tev_swap_table_add"
    bl_label = "Add Swap Table"
    bl_description = "Create a swap table and select it on this node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != BMDTevSwapTable.bl_idname:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = bm.add_swap_table(material)
        if index < 0:
            self.report({"WARNING"}, "All 4 swap tables already exist")
            return {"CANCELLED"}
        node.table_index = int(index)
        for stage, sides in _swap_node_sides(tree, node).items():
            for side in sides:
                bm.set_stage_swap_table(material, int(stage), side, int(index))
        _refresh_helper_node(node)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_swap_table_set(Operator):
    bl_idname = "bmd.tev_swap_table_set"
    bl_label = "Set TEV Swap Table"
    bl_description = "Choose the swap table used by this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    table_index: IntProperty(default=0, min=0, max=3)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != BMDTevSwapTable.bl_idname:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        table_index = max(0, min(3, int(self.table_index)))
        node.table_index = table_index
        for stage, sides in _swap_node_sides(tree, node).items():
            for side in sides:
                bm.set_stage_swap_table(
                    material, int(stage), side, table_index)
        _refresh_helper_node(node)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_MT_tev_swap_table(Menu):
    bl_idname = "BMD_MT_tev_swap_table"
    bl_label = "Swap Table"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != BMDTevSwapTable.bl_idname:
            self.layout.label(text="Swap node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        current = _swap_node_index(node)
        rows = bm.swap_table_parameters(material)
        for index, label in rows:
            op = layout.operator(
                "bmd.tev_swap_table_set", text=label,
                depress=(current == index))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.table_index = int(index)
        if len(rows) < 4:
            layout.separator()
            add_op = layout.operator(
                "bmd.tev_swap_table_add", text="Add Swap Table", icon="ADD")
            add_op.tree_name = node.id_data.name
            add_op.node_name = node.name


def _indirect_map_effect_targets(tree, map_node):
    result = []
    if tree is None or map_node is None:
        return result
    for link in tree.links:
        try:
            if (link.from_node.name == map_node.name
                    and link.from_socket.name == "Ind Map"
                    and link.to_socket.name == "Ind Map"
                    and link.to_node.bl_idname == "BMDTevIndirectEffect"):
                result.append(link.to_node)
        except Exception:
            continue
    return result


def _indirect_matrix_effect_targets(tree, matrix_node):
    result = []
    if tree is None or matrix_node is None:
        return result
    for link in tree.links:
        try:
            if (link.from_node.name == matrix_node.name
                    and link.from_socket.name == "Ind Matrix"
                    and link.to_socket.name == "Ind Matrix"
                    and link.to_node.bl_idname == "BMDTevIndirectEffect"):
                result.append(link.to_node)
        except Exception:
            continue
    return result


def _indirect_default_mode_for_stage(material, stage, info=None):
    stage = _int(stage, -1)
    if stage < 0:
        return "OFFSET"
    if info is None:
        info = bm.indirect_default_info(material)
    entries = list(info.get("TevStages") or [])
    entry = (entries[stage] if stage < len(entries) else None) or {}
    return bc.indirect_matrix_mode(_int(entry.get("IndTexMtxId", 0), 0))


def _indirect_matrix_linked_modes(tree, node, material=None):
    """``(stage, current_mode, default_mode)`` rows for linked effects."""
    if material is None:
        material = _material_for_node(node)
    result = []
    if material is None or tree is None or node is None:
        return result
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return result
    info = bm.indirect_default_info(material)
    for effect in _indirect_matrix_effect_targets(tree, node):
        stage = _indirect_effect_node_stage(effect)
        if stage < 0 or stage >= len(bmd.indirect_tevs):
            continue
        item = bmd.indirect_tevs[stage]
        raw = _int(getattr(item, "matrix_id", 0), 0)
        if bc.indirect_matrix_is_active(raw):
            current = bc.indirect_matrix_mode(raw)
        else:
            current = bc.normalize_indirect_matrix_mode(
                getattr(item, "matrix_mode", "OFFSET"))
        default = _indirect_default_mode_for_stage(material, stage, info)
        result.append((stage, current, default))
    return result


def _indirect_matrix_node_mode_is_default(material, tree, node):
    if material is None or tree is None or node is None:
        return True
    linked = _indirect_matrix_linked_modes(tree, node, material)
    if not linked:
        return _indirect_matrix_node_mode(node) == "OFFSET"
    return all(current == default for _stage, current, default in linked)


def _reset_indirect_matrix_node(tree, material, node):
    """Reset the node's matrix table and the S/T mode of its effects."""
    if tree is None or material is None or node is None:
        return False
    index = _indirect_matrix_node_index(node)
    changed = False
    if (not bm.shader_parameter_is_default(
            material, "indirectMatrix", index)
            and bm.reset_indirect_matrix_parameter(material, index)):
        changed = True
    linked = _indirect_matrix_linked_modes(tree, node, material)
    if linked:
        bmd = bm._ensure_indirect_collections(material)
        mode_changed = False
        if bmd is not None:
            bm.begin_sync()
            try:
                for stage, current, default in linked:
                    if current == default:
                        continue
                    if stage >= len(bmd.indirect_tevs):
                        continue
                    item = bmd.indirect_tevs[stage]
                    raw = _int(getattr(item, "matrix_id", 0), 0)
                    if bc.indirect_matrix_is_active(raw):
                        slot = bc.indirect_matrix_slot(raw, 1)
                    else:
                        slot = max(1, min(
                            3, _int(item.matrix_choice, 1)))
                    if item.enabled:
                        item.matrix_mode = default
                        item.matrix_choice = str(slot)
                        item.matrix_id = str(
                            bc.indirect_matrix_id(default, slot))
                    else:
                        item.matrix_mode = default
                    mode_changed = True
            finally:
                bm.end_sync()
        if mode_changed:
            if not bm.write_indirect_props(material):
                return changed
            changed = True
            try:
                bm.update_indirect_preview(material)
            except Exception:
                pass
    elif _set_indirect_matrix_node_mode(node, "OFFSET"):
        changed = True
    for item in tree.nodes:
        if _is_stage_helper_node(item):
            _refresh_helper_node(item)
    _refresh_tev_inputs(tree)
    _snapshot_structure(tree)
    return changed


def _apply_indirect_map_to_effects(tree, material, map_node, map_index):
    effects = _indirect_map_effect_targets(tree, map_node)
    if material is None or not effects:
        return False
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None:
        return False
    map_index = max(0, min(3, int(map_index)))
    stage_rec = bmd.indirect_stages[map_index]
    changed = False
    bm.begin_sync()
    try:
        if not 0 <= _int(stage_rec.tex_map, 255) < 8:
            stage_rec.tex_map = "0"
            changed = True
        if not 0 <= _int(stage_rec.tex_coord, 255) < 8:
            stage_rec.tex_coord = "0"
            changed = True
        for effect in effects:
            stage = _indirect_effect_node_stage(effect)
            if stage < 0 or stage >= len(bmd.indirect_tevs):
                continue
            item = bmd.indirect_tevs[stage]
            if _int(item.indirect_stage, 0) != map_index:
                item.indirect_stage = str(map_index)
                changed = True
            if not item.enabled:
                raw = _int(item.matrix_id, 0)
                if bc.indirect_matrix_is_active(raw):
                    mode = bc.indirect_matrix_mode(raw)
                    choice = bc.indirect_matrix_slot(raw, 1)
                else:
                    mode = bc.normalize_indirect_matrix_mode(
                        getattr(item, "matrix_mode", "OFFSET"))
                    choice = max(1, min(3, _int(item.matrix_choice, 1)))
                item.matrix_mode = mode
                item.matrix_choice = str(choice)
                item.matrix_id = str(bc.indirect_matrix_id(mode, choice))
                item.enabled = True
                changed = True
    finally:
        bm.end_sync()
    if changed:
        if not bm.write_indirect_props(material):
            return False
        try:
            bm.update_indirect_preview(material)
        except Exception:
            pass
    return changed


def _apply_indirect_matrix_to_effects(tree, material, matrix_node,
                                      matrix_index):
    effects = _indirect_matrix_effect_targets(tree, matrix_node)
    if material is None or not effects:
        return False
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None:
        return False
    matrix_index = max(1, min(3, int(matrix_index)))
    mode = _indirect_matrix_node_mode(matrix_node)
    raw_id = bc.indirect_matrix_id(mode, matrix_index)
    changed = False
    bm.begin_sync()
    try:
        for effect in effects:
            stage = _indirect_effect_node_stage(effect)
            if stage < 0 or stage >= len(bmd.indirect_tevs):
                continue
            item = bmd.indirect_tevs[stage]
            if (not item.enabled
                    or _int(item.matrix_id, 0) != raw_id
                    or _int(item.matrix_choice, 0) != matrix_index
                    or bc.normalize_indirect_matrix_mode(
                        getattr(item, "matrix_mode", "OFFSET")) != mode):
                item.matrix_mode = mode
                item.matrix_choice = str(matrix_index)
                item.matrix_id = str(raw_id)
                item.enabled = True
                changed = True
    finally:
        bm.end_sync()
    if changed:
        if not bm.write_indirect_props(material):
            return False
        try:
            bm.update_indirect_preview(material)
        except Exception:
            pass
    return changed


def _apply_indirect_matrix_mode_to_effects(tree, material, matrix_node, mode):
    """Switch every effect fed by *matrix_node* to Offset, S or T mode."""
    effects = _indirect_matrix_effect_targets(tree, matrix_node)
    if material is None or not effects:
        return False
    bmd = bm._ensure_indirect_collections(material)
    if bmd is None:
        return False
    mode = bc.normalize_indirect_matrix_mode(mode)
    matrix_index = _indirect_matrix_node_index(matrix_node)
    raw_id = bc.indirect_matrix_id(mode, matrix_index)
    changed = False
    bm.begin_sync()
    try:
        for effect in effects:
            stage = _indirect_effect_node_stage(effect)
            if stage < 0 or stage >= len(bmd.indirect_tevs):
                continue
            item = bmd.indirect_tevs[stage]
            if (not item.enabled
                    or _int(item.matrix_id, 0) != raw_id
                    or _int(item.matrix_choice, 0) != matrix_index
                    or bc.normalize_indirect_matrix_mode(
                        getattr(item, "matrix_mode", "OFFSET")) != mode):
                item.matrix_mode = mode
                item.matrix_choice = str(matrix_index)
                item.matrix_id = str(raw_id)
                item.enabled = True
                changed = True
    finally:
        bm.end_sync()
    if changed:
        if not bm.write_indirect_props(material):
            return False
        try:
            bm.update_indirect_preview(material)
        except Exception:
            pass
    return changed


class BMD_OT_tev_indirect_map_set_texture(Operator):
    bl_idname = "bmd.tev_indirect_map_set_texture"
    bl_label = "Set Indirect Map Texture"
    bl_description = "Choose the material texture sampled by this indirect map"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    tex_map: IntProperty(default=0, min=0, max=255)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        if _material_for_node(node) is None:
            return {"CANCELLED"}
        index = int(self.tex_map)
        if index not in (0, 1, 2, 3, 4, 5, 6, 7, 255):
            return {"CANCELLED"}
        node.tex_map = str(index)
        _refresh_helper_node(node)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_map_set_texcoord(Operator):
    bl_idname = "bmd.tev_indirect_map_set_texcoord"
    bl_label = "Set Indirect Map Tex Coord"
    bl_description = "Choose the texcoord generator for this indirect map"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    tex_coord: IntProperty(default=0, min=0, max=255)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        if _material_for_node(node) is None:
            return {"CANCELLED"}
        index = int(self.tex_coord)
        if index not in (0, 1, 2, 3, 4, 5, 6, 7, 255):
            return {"CANCELLED"}
        node.tex_coord = str(index)
        _refresh_helper_node(node)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_map_add_texture(Operator):
    bl_idname = "bmd.tev_indirect_map_add_texture"
    bl_label = "Add Indirect Map Texture"
    bl_description = (
        "Add a texture from the BMD texture list to this material and use it "
        "in this indirect map")
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(default="")
    texture: StringProperty(default="")

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _material_owner(material))
        if owner is None:
            return {"CANCELLED"}
        try:
            texture_index = int(self.texture)
        except (TypeError, ValueError):
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(owner)
        if not (0 <= texture_index < len(coll)):
            return {"CANCELLED"}
        from . import ui as ui_module
        slot = ui_module._first_free_slot(material, owner)
        if slot is None:
            self.report({"ERROR"}, "All 8 material texture slots are used")
            return {"CANCELLED"}
        ui_module._set_material_texture(
            material, int(slot), coll[texture_index].image,
            texture_index, owner)
        node.tex_map = str(int(slot))
        _refresh_helper_node(node)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_MT_tev_indirect_map_texture(Menu):
    bl_idname = "BMD_MT_tev_indirect_map_texture"
    bl_label = "Indirect Map Texture"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            self.layout.label(text="Indirect Map node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        from . import ui as ui_module
        layout = self.layout
        owner = _material_owner(material)
        map_index = _indirect_map_node_index(node)
        stage_used = any(
            item.enabled and _int(item.indirect_stage, 0) == map_index
            for item in getattr(getattr(material, "bmd", None),
                                "indirect_tevs", ()))
        if not stage_used:
            op = layout.operator(
                "bmd.tev_indirect_map_set_texture", text="None", icon="X")
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.tex_map = 255
        slots = ui_module._btp_available_slots(material, owner)
        if not slots:
            layout.label(text="No material textures", icon="INFO")
            return
        layout.separator()
        current = _int(node.tex_map, 255)
        for candidate in slots:
            label = ui_module._btp_slot_label(material, owner, candidate)
            _index, image = ui_module._btp_slot_texture(
                material, owner, candidate)
            icon_value = _preview_icon(image) if image is not None else 0
            if icon_value:
                op = layout.operator(
                    "bmd.tev_indirect_map_set_texture", text=label,
                    icon_value=icon_value, depress=(current == int(candidate)))
            else:
                op = layout.operator(
                    "bmd.tev_indirect_map_set_texture", text=label,
                    icon="TEXTURE", depress=(current == int(candidate)))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.tex_map = int(candidate)


class BMD_MT_tev_indirect_map_add_texture(Menu):
    bl_idname = "BMD_MT_tev_indirect_map_add_texture"
    bl_label = "Add Texture"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            self.layout.label(text="Indirect Map node unavailable")
            return
        material = _material_for_node(node)
        owner = _material_owner(material) if material is not None else None
        if material is None or owner is None:
            self.layout.label(text="No material or BMD texture list")
            return
        from . import ui as ui_module
        items = ui_module._texture_items(owner)
        if not items:
            self.layout.label(text="No textures assigned in Textures")
            return
        for index, _texture_slot, image in items:
            label = ui_module._btp_texture_label(owner, index)
            icon_value = _preview_icon(image)
            if icon_value:
                op = self.layout.operator(
                    BMD_OT_tev_indirect_map_add_texture.bl_idname,
                    text=label, icon_value=icon_value)
            else:
                op = self.layout.operator(
                    BMD_OT_tev_indirect_map_add_texture.bl_idname,
                    text=label, icon="TEXTURE")
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.owner_name = owner.name
            op.texture = str(index)


class BMD_MT_tev_indirect_map_texcoord(Menu):
    bl_idname = "BMD_MT_tev_indirect_map_texcoord"
    bl_label = "Indirect Map Tex Coord"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            self.layout.label(text="Indirect Map node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        current = str(_int(node.tex_coord, 255))
        for identifier, label, _description in (
                bm.indirect_texcoord_items(material)):
            op = layout.operator(
                "bmd.tev_indirect_map_set_texcoord", text=label,
                depress=(str(identifier) == current))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.tex_coord = int(identifier)


class BMD_OT_indirect_toggle_bias(Operator):
    bl_idname = "bmd.indirect_toggle_bias"
    bl_label = "Toggle Indirect Bias"
    bl_description = "Shift the sampled offset before applying the matrix"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)
    mask: IntProperty(default=1, min=1, max=7)

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else getattr(context, "material", None))
        if material is None:
            obj = getattr(context, "active_object", None)
            material = getattr(obj, "active_material", None) if obj else None
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.tev_stage < len(bmd.indirect_tevs)):
            return {"CANCELLED"}
        item = bmd.indirect_tevs[self.tev_stage]
        try:
            current = int(item.bias)
        except (TypeError, ValueError):
            current = 0
        bm.begin_sync()
        try:
            item.bias = str((current ^ int(self.mask)) & 7)
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_tev_indirect_map_set(Operator):
    bl_idname = "bmd.tev_indirect_map_set"
    bl_label = "Set TEV Indirect Map"
    bl_description = "Choose the indirect map edited by this node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    map_index: IntProperty(default=0, min=0, max=3)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = max(0, min(3, int(self.map_index)))
        node.map_index = index
        _apply_indirect_map_to_effects(tree, material, node, index)
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_map_add(Operator):
    bl_idname = "bmd.tev_indirect_map_add"
    bl_label = "Add Indirect Map"
    bl_description = "Create an indirect map and select it on this node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = bm.add_indirect_map(material)
        if index < 0:
            self.report({"WARNING"}, "All 4 indirect maps already exist")
            return {"CANCELLED"}
        node.map_index = int(index)
        _apply_indirect_map_to_effects(tree, material, node, int(index))
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_map_remove(Operator):
    bl_idname = "bmd.tev_indirect_map_remove"
    bl_label = "Remove Indirect Map"
    bl_description = "Remove this indirect map and switch users to map 1"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = _indirect_map_node_index(node)
        if index <= 0 or not bm.remove_indirect_map(material, index):
            return {"CANCELLED"}
        for item in tree.nodes:
            if (item.bl_idname == "BMDTevIndirectMap"
                    and _indirect_map_node_index(item) == index):
                item.map_index = 0
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        try:
            bm.update_indirect_preview(material)
        except Exception:
            pass
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_matrix_reset(Operator):
    bl_idname = "bmd.tev_indirect_matrix_reset"
    bl_label = "Reset Indirect Matrix"
    bl_description = (
        "Reset this matrix's values and exponent and its S/T mode to the "
        "imported defaults")
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMatrix":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None or bm.material_data(material) is None:
            return {"CANCELLED"}
        if not _reset_indirect_matrix_node(tree, material, node):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_tev_indirect_matrix_set(Operator):
    bl_idname = "bmd.tev_indirect_matrix_set"
    bl_label = "Set TEV Indirect Matrix"
    bl_description = "Choose the indirect matrix edited by this node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    matrix_index: IntProperty(default=1, min=1, max=3)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMatrix":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = max(1, min(3, int(self.matrix_index)))
        node.matrix_index = index
        _apply_indirect_matrix_to_effects(tree, material, node, index)
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_matrix_add(Operator):
    bl_idname = "bmd.tev_indirect_matrix_add"
    bl_label = "Add Indirect Matrix"
    bl_description = "Create an indirect matrix and select it on this node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMatrix":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = bm.add_indirect_matrix(material)
        if index < 0:
            self.report({"WARNING"}, "All 3 indirect matrices already exist")
            return {"CANCELLED"}
        node.matrix_index = int(index)
        _apply_indirect_matrix_to_effects(tree, material, node, int(index))
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_OT_tev_indirect_matrix_remove(Operator):
    bl_idname = "bmd.tev_indirect_matrix_remove"
    bl_label = "Remove Indirect Matrix"
    bl_description = "Remove this indirect matrix and switch users to the first matrix"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None or node.bl_idname != "BMDTevIndirectMatrix":
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        index = _indirect_matrix_node_index(node)
        if index <= 1 or not bm.remove_indirect_matrix(material, index):
            return {"CANCELLED"}
        for item in tree.nodes:
            if (item.bl_idname == "BMDTevIndirectMatrix"
                    and _indirect_matrix_node_index(item) == index):
                item.matrix_index = 1
        for item in tree.nodes:
            if _is_stage_helper_node(item):
                _refresh_helper_node(item)
        try:
            bm.update_indirect_preview(material)
        except Exception:
            pass
        _refresh_tev_inputs(tree)
        _snapshot_structure(tree)
        return {"FINISHED"}


class BMD_MT_tev_indirect_map(Menu):
    bl_idname = "BMD_MT_tev_indirect_map"
    bl_label = "Indirect Map"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != "BMDTevIndirectMap":
            self.layout.label(text="Indirect Map node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        current = _indirect_map_node_index(node)
        rows = bm.indirect_map_parameters(material)
        from . import ui as ui_module
        owner = _material_owner(material)
        bmd = getattr(material, "bmd", None)
        for index, label in rows:
            icon_value = 0
            has_texture_slot = False
            try:
                stage = bmd.indirect_stages[int(index)]
                tex_map = int(stage.tex_map)
            except Exception:
                tex_map = 255
            if 0 <= tex_map < 8:
                has_texture_slot = True
                image = None
                if owner is not None:
                    try:
                        _texture_index, image = ui_module._btp_slot_texture(
                            material, owner, tex_map)
                    except Exception:
                        image = None
                if image is None:
                    try:
                        image = bm._material_slot_image(material, tex_map)
                    except Exception:
                        image = None
                if image is not None:
                    icon_value = _preview_icon(image)
            op_kwargs = {"text": label, "depress": (current == index)}
            if icon_value:
                op_kwargs["icon_value"] = icon_value
            elif has_texture_slot:
                op_kwargs["icon"] = "TEXTURE"
            op = layout.operator("bmd.tev_indirect_map_set", **op_kwargs)
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.map_index = int(index)
        if len(rows) < 4:
            layout.separator()
            add_op = layout.operator(
                "bmd.tev_indirect_map_add", text="Add Indirect Map",
                icon="ADD")
            add_op.tree_name = node.id_data.name
            add_op.node_name = node.name


class BMD_MT_tev_indirect_matrix(Menu):
    bl_idname = "BMD_MT_tev_indirect_matrix"
    bl_label = "Indirect Matrix"

    def draw(self, context):
        node = _menu_node(context)
        if node is None or node.bl_idname != "BMDTevIndirectMatrix":
            self.layout.label(text="Indirect Matrix node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        current = _indirect_matrix_node_index(node)
        rows = bm.indirect_matrix_parameters(material)
        for index, label in rows:
            op = layout.operator(
                "bmd.tev_indirect_matrix_set", text=label,
                depress=(current == index))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.matrix_index = int(index)
        if len(rows) < 3:
            layout.separator()
            add_op = layout.operator(
                "bmd.tev_indirect_matrix_add", text="Add Indirect Matrix",
                icon="ADD")
            add_op.tree_name = node.id_data.name
            add_op.node_name = node.name


class BMD_OT_tev_input_set_uv(Operator):
    bl_idname = "bmd.tev_input_set_uv"
    bl_label = "Set TEV Texture UV"
    bl_description = "Choose the texcoord source of this texture"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    source_kind: StringProperty(default="UV")
    uv_channel: IntProperty(default=0, min=0, max=7)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material = _material_for_node(node)
        if material is None:
            return {"CANCELLED"}
        if not bm.set_texture_slot_source(
                material, _int(getattr(node, "texmap", 0), 0),
                str(self.source_kind), int(self.uv_channel)):
            self.report({"WARNING"},
                        "Texture has no texcoord generator")
            return {"CANCELLED"}
        _refresh_tev_inputs(tree)
        return {"FINISHED"}


class BMD_MT_tev_input_uv(Menu):
    bl_idname = "BMD_MT_tev_input_uv"
    bl_label = "Texture UV"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            self.layout.label(text="Input node unavailable")
            return
        material = _material_for_node(node)
        if material is None:
            self.layout.label(text="Material unavailable")
            return
        layout = self.layout
        slot = _int(getattr(node, "texmap", 0), 0)
        current_kind, current_uv = bm.texture_slot_source_kind(material, slot)
        for channel in range(8):
            exists = bc.uv_channel_exists(material, channel)
            op = layout.operator(
                "bmd.tev_input_set_uv", text=f"UV{channel}",
                icon="UV" if exists else "NOT_FOUND",
                depress=(current_kind == "UV" and current_uv == channel))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.source_kind = "UV"
            op.uv_channel = channel
        layout.separator()
        for identifier, label, _description in bc.TEX_SOURCE_KIND_ITEMS:
            if identifier == "UV":
                continue
            op = layout.operator(
                "bmd.tev_input_set_uv", text=label, icon="UV_DATA",
                depress=(current_kind == identifier))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.source_kind = identifier
            op.uv_channel = 0


class BMD_OT_tev_input_set_raster_channel(Operator):
    bl_idname = "bmd.tev_input_set_raster_channel"
    bl_label = "Set Raster Channel"
    bl_description = "Choose the GX raster channel for this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    channel: IntProperty(default=4, min=0, max=255)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        material_name = str(node.get("bmd_material", "") or
                            getattr(node, "material_name", ""))
        material = bpy.data.materials.get(material_name)
        if material is None:
            return {"CANCELLED"}
        if not set_tev_raster_channel(material,
                                         _int(getattr(node, "stage", 0)),
                                         int(self.channel)):
            return {"CANCELLED"}
        _refresh_tev_inputs(tree)
        return {"FINISHED"}


class BMD_MT_tev_input_raster(Menu):
    bl_idname = "BMD_MT_tev_input_raster"
    bl_label = "Raster Channel"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            self.layout.label(text="Input node unavailable")
            return
        current = int(getattr(node, "channel_id", 4))
        for value, label in _RASTER_CHANNEL_ITEMS:
            op = self.layout.operator(
                "bmd.tev_input_set_raster_channel",
                text=label, icon="COLOR", depress=(value == current))
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.channel = value


class BMD_MT_tev_input_source(Menu):
    bl_idname = "BMD_MT_tev_input_source"
    bl_label = "Input Source"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            self.layout.label(text="Input node unavailable")
            return
        layout = self.layout
        lane = str(getattr(node, "lane", "COLOR"))

        rows = _tex_slot_rows(node)
        if rows:
            source = "tex_alpha" if lane == "ALPHA" else "tex"
            text = "Texture Alpha" if lane == "ALPHA" else "Texture"
            _menu_source_op(layout, node, text, source,
                            texmap=_int(getattr(node, "texmap", 0), 0),
                            icon="TEXTURE")
            layout.separator()

        if lane == "ALPHA":
            _menu_source_op(layout, node, "Raster Alpha",
                            "raster_alpha", icon="MATERIAL")
            layout.separator()
            for index in range(3):
                _menu_source_op(layout, node, f"C{index} Alpha",
                                f"c{index}", icon="COLOR")
            _menu_source_op(layout, node, "Prev Alpha", "prev_alpha",
                            icon="COLOR")
        else:
            _menu_source_op(layout, node, "Raster",
                            "raster", icon="MATERIAL")
            _menu_source_op(layout, node, "Raster Alpha",
                            "raster_alpha", icon="MATERIAL")
            layout.separator()
            for index in range(3):
                _menu_source_op(layout, node, f"C{index}", f"c{index}",
                                icon="COLOR")
            _menu_source_op(layout, node, "Prev", "prev", icon="COLOR")
            for index in range(3):
                _menu_source_op(layout, node, f"C{index} Alpha",
                                f"c{index}_alpha", icon="COLOR")
            _menu_source_op(layout, node, "Prev Alpha", "prev_alpha",
                            icon="COLOR")
        _menu_source_op(
            layout, node,
            "Konst Alpha" if lane == "ALPHA" else "Konst", "konst",
            konst_selector=str(getattr(node, "konst_selector", "")),
            icon="COLOR")

        layout.separator()
        if lane == "ALPHA":
            _menu_source_op(layout, node, "Zero", "zero", icon="NODE")
        else:
            _menu_source_op(layout, node, "Zero", "zero", icon="NODE")
            _menu_source_op(layout, node, "Half", "half", icon="NODE")
            _menu_source_op(layout, node, "One", "white", icon="NODE")


class BMD_MT_tev_input_colors(Menu):
    bl_idname = "BMD_MT_tev_input_colors"
    bl_label = "Colors"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            return
        layout = self.layout
        if str(getattr(node, "lane", "COLOR")) == "ALPHA":
            _menu_source_op(layout, node, "Material Color 0 Alpha (Raster)",
                            "raster_alpha", icon="MATERIAL")
            _menu_source_op(layout, node, "C0", "c0", icon="COLOR")
            _menu_source_op(layout, node, "C1", "c1", icon="COLOR")
            _menu_source_op(layout, node, "C2", "c2", icon="COLOR")
        else:
            _menu_source_op(layout, node, "Material Color 0 (Raster)",
                            "raster", icon="MATERIAL")
            _menu_source_op(layout, node, "Raster Alpha",
                            "raster_alpha", icon="MATERIAL")
            _menu_source_op(layout, node, "C0", "c0", icon="COLOR")
            _menu_source_op(layout, node, "C1", "c1", icon="COLOR")
            _menu_source_op(layout, node, "C2", "c2", icon="COLOR")
            layout.separator()
            _menu_source_op(layout, node, "C0 Alpha", "c0_alpha", icon="COLOR")
            _menu_source_op(layout, node, "C1 Alpha", "c1_alpha", icon="COLOR")
            _menu_source_op(layout, node, "C2 Alpha", "c2_alpha", icon="COLOR")
        layout.separator()
        _menu_source_op(layout, node, "Konst", "konst",
                        konst_selector=str(getattr(node, "konst_selector", "")),
                        icon="COLOR")


class BMD_MT_tev_input_konst(Menu):
    bl_idname = "BMD_MT_tev_input_konst"
    bl_label = "Konst"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            return
        layout = self.layout
        alpha = str(getattr(node, "lane", "COLOR")) == "ALPHA"
        channel = _konst_channel(_node_konst_selector(node))
        if channel == "RGB" and alpha:
            channel = None
        if channel is None:
            channel = "A" if alpha else "RGB"
        layout.label(text="K registers")
        for index in range(4):
            if channel == "RGB":
                konst_selector = f"k{index}"
            else:
                konst_selector = f"k{index}{channel.lower()}"
            _menu_source_op(layout, node, f"K{index}", "konst",
                            konst_selector=konst_selector, icon="COLOR")
        layout.separator()
        layout.label(text="GX constants")
        for selector in range(7, -1, -1):
            _menu_source_op(layout, node, _KONST_TEXTS[selector],
                            "konst", konst_selector=f"gx{selector}",
                            icon="COLOR")


class BMD_MT_tev_input_constants(Menu):
    bl_idname = "BMD_MT_tev_input_constants"
    bl_label = "Constant Values"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            return
        layout = self.layout
        _menu_source_op(layout, node, "Zero", "zero", icon="NODE")
        _menu_source_op(layout, node, "Half", "half", icon="NODE")
        _menu_source_op(layout, node, "One", "white", icon="NODE")


class BMD_MT_tev_input_previous(Menu):
    bl_idname = "BMD_MT_tev_input_previous"
    bl_label = "Previous"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            return
        layout = self.layout
        _menu_source_op(layout, node, "Prev", "prev", icon="COLOR")
        _menu_source_op(layout, node, "Prev Alpha", "prev_alpha",
                        icon="COLOR")


class BMD_MT_tev_input_textures(Menu):
    bl_idname = "BMD_MT_tev_input_textures"
    bl_label = "Textures"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            return
        rows = _tex_slot_rows(node)
        layout = self.layout
        if not rows:
            layout.label(text="No material textures", icon="INFO")
            return
        source = ("tex_alpha" if str(getattr(node, "lane", "COLOR")) == "ALPHA"
                  else "tex")
        for slot, label, image in rows:
            _menu_source_op(layout, node, label, source, texmap=slot,
                            image=image)


class BMD_MT_tev_input_add_texture(Menu):
    bl_idname = "BMD_MT_tev_input_add_texture"
    bl_label = "Add Texture"

    def draw(self, context):
        node = _menu_node(context)
        if node is None:
            self.layout.label(text="Input node unavailable")
            return
        material = _material_for_node(node)
        owner = _material_owner(material) if material is not None else None
        if material is None or owner is None:
            self.layout.label(text="No material or BMD texture list")
            return
        from . import ui as ui_module
        items = ui_module._texture_items(owner)
        if not items:
            self.layout.label(text="No textures assigned in Textures")
            return
        for index, _texture_slot, image in items:
            label = ui_module._btp_texture_label(owner, index)
            icon_value = _preview_icon(image)
            if icon_value:
                op = self.layout.operator(
                    BMD_OT_tev_input_add_texture.bl_idname, text=label,
                    icon_value=icon_value)
            else:
                op = self.layout.operator(
                    BMD_OT_tev_input_add_texture.bl_idname, text=label,
                    icon="TEXTURE")
            op.tree_name = node.id_data.name
            op.node_name = node.name
            op.owner_name = owner.name
            op.texture = str(index)


def _tev_raw_color_updated(self, context):
    if self.syncing:
        return
    self.syncing = True
    try:
        for channel in range(4):
            band = int(self.raw[channel]) // 256
            value = (band * 256
                     + int(round(max(0.0, min(1.0,
                                             float(self.preview[channel])))
                                * 255.0)))
            self.raw[channel] = max(-32768, min(32767, value))
    finally:
        self.syncing = False


def _tev_raw_values_updated(self, context):
    if self.syncing:
        return
    self.syncing = True
    try:
        self.preview = tuple((int(value) & 0xFF) / 255.0
                             for value in self.raw)
    finally:
        self.syncing = False


class BMD_OT_tev_input_edit_raw(Operator):
    bl_idname = "bmd.tev_input_edit_raw"
    bl_label = "Edit TEV Color Raw"
    bl_description = "Edit the raw MAT3 components of the C register used here"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN"})
    node_name: StringProperty(options={"HIDDEN"})
    raw: IntVectorProperty(
        name="Raw", size=4, min=-32768, max=32767,
        default=(0, 0, 0, 255), update=_tev_raw_values_updated)
    preview: FloatVectorProperty(
        name="Color", size=4, subtype="COLOR", min=0.0, max=1.0,
        default=(0.0, 0.0, 0.0, 1.0), update=_tev_raw_color_updated)
    syncing: BoolProperty(default=False, options={"HIDDEN"})

    def _node(self, context):
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        return tree, node

    def _target(self, node):
        return _tev_raw_color_target(node) if node is not None else None

    def invoke(self, context, _event):
        _tree, node = self._node(context)
        if node is None:
            return {"CANCELLED"}
        material_name = str(node.get("bmd_material", "") or
                            getattr(node, "material_name", ""))
        material = bpy.data.materials.get(material_name)
        target = self._target(node)
        if material is None or target is None:
            return {"CANCELLED"}
        kind, index = target
        values = bm.get_shader_color_raw(material, kind, index)
        self.syncing = True
        try:
            self.raw = tuple(max(-32768, min(32767,
                                             int(round(float(value)))))
                             for value in values)
            self.preview = tuple((int(value) & 0xFF) / 255.0
                                 for value in self.raw)
        finally:
            self.syncing = False
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        _tree, node = self._node(context)
        target = self._target(node)
        layout = self.layout
        if target is None:
            layout.label(text="TEV color register unavailable", icon="ERROR")
            return
        kind, index = target
        table = "K" if kind == "kColor" else "C"
        label = ("Prev" if kind == "tevColor" and index == 3
                 else f"{table}{index}")
        layout.label(text=f"{label} ? Raw", icon="OPTIONS")
        if kind == "tevColor":
            layout.label(text="C registers: signed s10, -1024..1023")
        else:
            layout.label(text="K registers: signed s16; GX color wraps to 8 bits")
        color_row = layout.row(align=True)
        split = color_row.split(factor=0.22)
        split.alignment = "RIGHT"
        split.label(text="Color")
        split.prop(self, "preview", text="")
        box = layout.box()
        for channel, channel_label in enumerate(("R", "G", "B", "A")):
            row = box.row(align=True)
            split = row.split(factor=0.22)
            split.alignment = "RIGHT"
            split.label(text=channel_label)
            split.prop(self, "raw", index=channel, text="")
        layout.label(text="Values outside s16 are clamped", icon="INFO")

    def execute(self, context):
        _tree, node = self._node(context)
        if node is None:
            return {"CANCELLED"}
        material_name = str(node.get("bmd_material", "") or
                            getattr(node, "material_name", ""))
        material = bpy.data.materials.get(material_name)
        target = self._target(node)
        if material is None or target is None:
            return {"CANCELLED"}
        kind, index = target
        bm.set_shader_color_raw(material, kind, index, self.raw)
        for group in bpy.data.node_groups:
            if group.bl_idname == TREE_IDNAME:
                _refresh_tev_inputs(group)
        return {"FINISHED"}


def _active_tev_tree_for_context(context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "node_tree", None) if space is not None else None
    if tree is not None and tree.bl_idname == TREE_IDNAME:
        return tree
    trees = _open_tev_trees()
    return trees[0] if trees else None


def _place_new_helper_node(context, tree, node):
    space = getattr(context, "space_data", None)
    location = None
    if space is not None:
        try:
            cursor = space.cursor_location
            if cursor is not None:
                location = (float(cursor[0]), float(cursor[1]))
        except Exception:
            location = None
    if location is None:
        active = getattr(context, "active_node", None)
        if active is not None:
            active_x, active_y = _absolute_location(active)
            location = (float(active_x) - 340.0, float(active_y))
        else:
            location = (-300.0, 0.0)
    node.location = location
    _mark_helper_position_fixed(node)
    for item in tree.nodes:
        try:
            item.select = False
        except Exception:
            pass
    try:
        node.select = True
        tree.nodes.active = node
    except Exception:
        pass
    _snapshot_structure(tree)


class BMD_OT_tev_add_texture_matrix(Operator):
    bl_idname = "bmd.tev_add_texture_matrix"
    bl_label = "Texture Matrix"
    bl_description = "Add a Texture Matrix node to the TEV Editor"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _active_tev_tree_for_context(context)
        if tree is None:
            return {"CANCELLED"}
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is None:
            return {"CANCELLED"}
        node = _new_matrix_node(tree, material, -1, None)
        _place_new_helper_node(context, tree, node)
        return {"FINISHED"}


class BMD_OT_tev_add_swap_table(Operator):
    bl_idname = "bmd.tev_add_swap_table"
    bl_label = "Swap Table"
    bl_description = "Add a Swap Table node to the TEV Editor"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _active_tev_tree_for_context(context)
        if tree is None:
            return {"CANCELLED"}
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is None:
            return {"CANCELLED"}
        node = _new_swap_table_node(tree, material, -1, 0)
        _place_new_helper_node(context, tree, node)
        return {"FINISHED"}


class BMD_OT_tev_add_indirect_effect(Operator):
    bl_idname = "bmd.tev_add_indirect_effect"
    bl_label = "Indirect Effect"
    bl_description = "Add an Indirect Effect node to the TEV Editor"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _active_tev_tree_for_context(context)
        if tree is None:
            return {"CANCELLED"}
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is None:
            return {"CANCELLED"}
        node = _new_indirect_effect_node(tree, material, -1)
        _place_new_helper_node(context, tree, node)
        return {"FINISHED"}


class BMD_OT_tev_add_indirect_map(Operator):
    bl_idname = "bmd.tev_add_indirect_map"
    bl_label = "Indirect Map"
    bl_description = "Add an Indirect Map node to the TEV Editor"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _active_tev_tree_for_context(context)
        if tree is None:
            return {"CANCELLED"}
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is None:
            return {"CANCELLED"}
        node = _new_indirect_map_node(tree, material, -1, 0)
        _place_new_helper_node(context, tree, node)
        return {"FINISHED"}


class BMD_OT_tev_add_indirect_matrix(Operator):
    bl_idname = "bmd.tev_add_indirect_matrix"
    bl_label = "Indirect Matrix"
    bl_description = "Add an Indirect Matrix node to the TEV Editor"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _active_tev_tree_for_context(context)
        if tree is None:
            return {"CANCELLED"}
        material = bpy.data.materials.get(
            str(tree.get("bmd_material", "") or ""))
        if material is None:
            return {"CANCELLED"}
        node = _new_indirect_matrix_node(tree, material, -1, 1)
        _place_new_helper_node(context, tree, node)
        return {"FINISHED"}


def _node_stage_for_menu(node):
    if node is None:
        return -1
    if getattr(node, "type", "") == "FRAME":
        return _int(node.get("bmd_tev_stage", -1), -1)
    return _int(getattr(node, "stage", -1), -1)


def _context_tev_tree_for_menu(context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "node_tree", None) if space is not None else None
    if tree is not None and getattr(tree, "bl_idname", "") == TREE_IDNAME:
        return tree
    node = getattr(context, "active_node", None)
    tree = getattr(node, "id_data", None) if node is not None else None
    if tree is not None and getattr(tree, "bl_idname", "") == TREE_IDNAME:
        return tree
    return None


def _context_stage_index_for_menu(context, tree=None, fallback_first=False):
    tree = tree or _context_tev_tree_for_menu(context)
    if tree is None:
        return -1
    selected_stages = set()
    selected_any = False
    selected_nonstage = False
    for item in tree.nodes:
        if not getattr(item, "select", False):
            continue
        selected_any = True
        stage = _node_stage_for_menu(item)
        if stage >= 0:
            selected_stages.add(stage)
        else:
            selected_nonstage = True
    node = getattr(context, "active_node", None)
    if (node is not None and getattr(node, "id_data", None) == tree
            and getattr(node, "select", False)):
        stage = _node_stage_for_menu(node)
        if stage >= 0 and not selected_nonstage:
            return stage
        if stage < 0:
            return -1
    if not selected_any or selected_nonstage:
        return -1
    if len(selected_stages) == 1:
        return next(iter(selected_stages))
    return -1


def _tev_tree_material(tree):
    if tree is None:
        return None
    owner = str(tree.get("bmd_material", "") or "")
    return bpy.data.materials.get(owner) if owner else None


def _tev_stage_order_count(material):
    if material is None:
        return 0
    try:
        from . import blender_mat as bm
        data = bm.material_data(material) or {}
        return len(bm._used_stages(data))
    except Exception:
        return 0


_STAGE_ORDER_MENU_CONTEXT = {}


def _remember_stage_order_menu(tree, material, stage):
    _STAGE_ORDER_MENU_CONTEXT.clear()
    _STAGE_ORDER_MENU_CONTEXT.update({
        "tree_name": tree.name if tree is not None else "",
        "material_name": material.name if material is not None else "",
        "stage": int(stage),
    })


def _resolve_stage_order_menu(context):
    state = _STAGE_ORDER_MENU_CONTEXT
    tree = bpy.data.node_groups.get(str(state.get("tree_name", "")))
    if tree is None or getattr(tree, "bl_idname", "") != TREE_IDNAME:
        tree = _context_tev_tree_for_menu(context)
    material = bpy.data.materials.get(str(state.get("material_name", "")))
    if material is None and tree is not None:
        material = _tev_tree_material(tree)
    stage = _context_stage_index_for_menu(context, tree,
                                         fallback_first=False)
    if stage < 0:
        stage = _int(state.get("stage", -1), -1)
    return tree, material, stage, _tev_stage_order_count(material)


def _draw_stage_move_operator(layout, stage, target, text, icon, idname):
    row = layout.row()
    row.enabled = target >= 0
    # Do not set operator properties here: Blender matches menu items to
    # keymap shortcuts by idname and unset properties, so Ctrl+Up/Down show up
    # next to these entries automatically.  Execution resolves the active
    # Stage from the editor context.
    return row.operator(idname, text=text, icon=icon)


def _draw_tev_stage_order_targets(layout, context):
    tree, material, stage, count = _resolve_stage_order_menu(context)
    if tree is None or material is None or count <= 0:
        layout.label(text="No TEV stages", icon="INFO")
        return
    if stage < 0:
        layout.label(text="Select a TEV Stage node", icon="INFO")
        return
    _draw_stage_move_operator(
        layout, stage, stage - 1 if stage > 0 else -1,
        "Move Stage Up", "TRIA_UP", "bmd.tev_stage_move_up")
    _draw_stage_move_operator(
        layout, stage, stage + 1 if stage < count - 1 else -1,
        "Move Stage Down", "TRIA_DOWN", "bmd.tev_stage_move_down")
    layout.separator()
    for index in range(count):
        op = layout.operator(
            "bmd.tev_stage_move",
            text=f"Stage {index}",
            icon="TRIA_UP" if index < stage else (
                "TRIA_DOWN" if index > stage else "RADIOBUT_ON"),
            depress=(index == stage))
        op.tree_name = tree.name
        op.stage = int(stage)
        op.target = int(index)


_STAGE_DATA_FORMAT = "bmd_tev_stage_data"
_STAGE_DATA_VERSION = 1
_LOCAL_STAGE_CLIPBOARD_TEXT = None


def _texture_slot_name(data, slot):
    try:
        slot = int(slot)
    except (TypeError, ValueError):
        return None
    names = (data or {}).get("texNames") or []
    if 0 <= slot < len(names):
        name = names[slot]
        if isinstance(name, str) and name:
            return name
    return None


def _remap_texture_slot(data, slot, source_name):
    try:
        slot = int(slot)
    except (TypeError, ValueError):
        return slot
    if not 0 <= slot < 8 or not source_name:
        return slot
    names = (data or {}).get("texNames") or []
    for index in range(min(8, len(names))):
        if names[index] == source_name:
            return index
    return slot


def _stage_copy_swap_indices(mode):
    if not isinstance(mode, (list, tuple)) or not mode:
        return []
    result = []
    for value in list(mode)[:2]:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= index < 4 and index not in result:
            result.append(index)
    return result


def _stage_copy_matrix_payload(data, coord_entry):
    if not isinstance(coord_entry, (list, tuple)) or len(coord_entry) < 3:
        return None
    post, slot = bm._tex_matrix_slot(coord_entry[2])
    if slot is None:
        return None
    slot = int(slot)
    index = slot + (bc.BTK_NORMAL_MATRIX_COUNT if post else 0)
    table = "postTexMtx" if post else "texMtx"
    entries = (data or {}).get(table) or []
    matrix = None
    if 0 <= slot < len(entries) and isinstance(entries[slot], dict):
        matrix = copy.deepcopy(entries[slot])
    return {"index": int(index), "table": table, "slot": slot,
            "matrix": matrix}


def _stage_copy_channel_flags(data, stage_index, stage):
    if not isinstance(stage, dict):
        return {}
    color_in = list(stage.get("colorIn") or [])
    alpha_in = list(stage.get("alphaIn") or [])
    if not (any(_int(value, -1) in (10, 11) for value in color_in)
            or any(_int(value, -1) == 5 for value in alpha_in)):
        return {}
    try:
        _cm, color_channel, _am, alpha_channel = (
            bm.raster_channel_sources(data, stage_index))
    except Exception:
        return {}
    entries = (data or {}).get("colorChan") or []
    flags = {}
    for channel in sorted({int(color_channel), int(alpha_channel)}):
        for lane in (0, 1):
            index = channel * 2 + lane
            if not (0 <= index < len(entries)):
                continue
            entry = entries[index]
            if not isinstance(entry, (list, tuple)):
                continue
            flags[str(index)] = [
                _int(entry[1], 0) if len(entry) > 1 else 0,
                _int(entry[5], 0) if len(entry) > 5 else 0,
            ]
    return flags


def _stage_copy_indirect_payload(data, stage_index):
    info = bm._indirect_info(data)
    stages = list(info.get("TevStages") or [])
    effect = None
    if 0 <= stage_index < len(stages) and isinstance(stages[stage_index], dict):
        effect = copy.deepcopy(stages[stage_index])
    if effect is None:
        effect = {"TevStage": 0, "IndTexFormat": 0, "IndTexBiasSel": 0,
                  "IndTexMtxId": 0, "IndTexWrapS": 0, "IndTexWrapT": 0,
                  "AddPrev": False, "UtcLod": False, "AlphaSel": 0}
    matrix_id = _int(effect.get("IndTexMtxId", 0), 0)
    map_index = _int(effect.get("TevStage", 0), 0)
    active = (bc.indirect_matrix_is_active(matrix_id)
              and 0 <= map_index < 4)
    payload = {
        "effect": effect,
        "active": active,
        "map_index": map_index,
        "matrix_id": matrix_id,
        "source_had_indirect": bool(data.get("indirect")),
    }
    if not active:
        return payload
    orders = list(info.get("TevOrders") or [])
    scales = list(info.get("Scales") or [])
    map_order = {"TexCoord": 255, "TexMap": 255}
    if 0 <= map_index < len(orders) and isinstance(orders[map_index], dict):
        map_order = copy.deepcopy(orders[map_index])
    map_scale = {"ScaleS": 0, "ScaleT": 0}
    if 0 <= map_index < len(scales) and isinstance(scales[map_index], dict):
        map_scale = copy.deepcopy(scales[map_index])
    map_slot = _int(map_order.get("TexMap", 255), 255)
    map_name = (_texture_slot_name(data, map_slot)
                if 0 <= map_slot < 8 else None)
    map_texcoord = _int(map_order.get("TexCoord", 255), 255)
    map_coord = None
    if 0 <= map_texcoord < 8:
        coords = (data or {}).get("texCoord") or []
        if map_texcoord < len(coords) and coords[map_texcoord] is not None:
            map_coord = copy.deepcopy(coords[map_texcoord])
    matrices = list(info.get("Matrices") or [])
    matrix_entry = None
    matrix_slot = bc.indirect_matrix_slot(matrix_id, 1)
    if 0 <= matrix_slot - 1 < len(matrices) and isinstance(
            matrices[matrix_slot - 1], dict):
        matrix_entry = copy.deepcopy(matrices[matrix_slot - 1])
    payload.update({
        "map_order": map_order,
        "map_scale": map_scale,
        "map_texcoord": (map_texcoord if 0 <= map_texcoord < 8 else None),
        "map_texture_name": map_name,
        "map_coord": map_coord,
        "map_matrix": _stage_copy_matrix_payload(data, map_coord),
        "matrix_entry": matrix_entry,
    })
    return payload


def _copy_tev_stage_payload(material, stage_index):
    data = bm.material_data(material)
    if data is None:
        return None
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return None
    count = min(_int(data.get("tevStageCount", 0), 0), 16)
    stages = data.get("tevStage") or []
    if not (0 <= stage_index < count and stage_index < len(stages)):
        return None
    stage = stages[stage_index]
    if not isinstance(stage, dict):
        return None
    order = None
    orders = data.get("tevOrder") or []
    if stage_index < len(orders):
        order = copy.deepcopy(orders[stage_index])
    order_list = list(order) if isinstance(order, (list, tuple)) else None
    texture_slot = None
    texture_name = None
    if order_list is not None and len(order_list) > 1:
        texture_slot = _int(order_list[1], -1)
        if 0 <= texture_slot < 8:
            texture_name = _texture_slot_name(data, texture_slot)
        else:
            texture_slot = None
    texcoord_index = None
    coord_entry = None
    if order_list and len(order_list) > 0:
        tc = _int(order_list[0], -1)
        if 0 <= tc < 8:
            coords = data.get("texCoord") or []
            if tc < len(coords) and coords[tc] is not None:
                texcoord_index = tc
                coord_entry = copy.deepcopy(coords[tc])
    matrix_payload = _stage_copy_matrix_payload(data, coord_entry)
    swap_mode = None
    modes = data.get("tevSwapMode") or []
    if stage_index < len(modes):
        swap_mode = copy.deepcopy(modes[stage_index])
    swap_indices = _stage_copy_swap_indices(swap_mode)
    swap_tables = {}
    tables = data.get("tevSwapTable") or []
    for index in swap_indices:
        value = None
        if index < len(tables):
            value = copy.deepcopy(tables[index])
        swap_tables[str(index)] = value
    return {
        "format": _STAGE_DATA_FORMAT,
        "version": _STAGE_DATA_VERSION,
        "stage": copy.deepcopy(stage),
        "order": order,
        "texture_slot": texture_slot,
        "texture_name": texture_name,
        "texcoord_index": texcoord_index,
        "coord_entry": coord_entry,
        "matrix": matrix_payload,
        "swap_mode": swap_mode,
        "swap_tables": swap_tables,
        "k_color_sel": _selector(data.get("kColorSel"), stage_index),
        "k_alpha_sel": _selector(data.get("kAlphaSel"), stage_index),
        "channel_flags": _stage_copy_channel_flags(
            data, stage_index, stage),
        "indirect": _stage_copy_indirect_payload(data, stage_index),
    }


def _parse_stage_clipboard_text(text):
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if (payload.get("format") != _STAGE_DATA_FORMAT
            or payload.get("version") != _STAGE_DATA_VERSION):
        return None
    if not isinstance(payload.get("stage"), dict):
        return None
    return payload


def _stage_clipboard_payload(context):
    global _LOCAL_STAGE_CLIPBOARD_TEXT
    try:
        text = context.window_manager.clipboard
    except Exception:
        text = ""
    payload = _parse_stage_clipboard_text(text)
    if payload is not None:
        return payload
    return _parse_stage_clipboard_text(_LOCAL_STAGE_CLIPBOARD_TEXT)


def _stage_matrices_used_excluding(data, stage_index):
    """Texture-matrix indices still used by other TEV stages of *data*."""
    used = set()
    if not data:
        return used

    def add_from_texcoord(texcoord):
        if not 0 <= texcoord < 8:
            return
        info = bm._texgen_info(data, texcoord)
        index = info.get("matrix_index")
        if index is None:
            return
        index = int(index)
        if info.get("matrix_post"):
            index += bc.BTK_NORMAL_MATRIX_COUNT
        if 0 <= index < bc.BTK_MATRIX_COUNT:
            used.add(index)

    orders = data.get("tevOrder") or []
    for index, stage in bm._used_stages(data):
        if index == stage_index:
            continue
        if bm._stage_uses_texture(stage):
            order = orders[index] if index < len(orders) else None
            if isinstance(order, (list, tuple)) and order:
                add_from_texcoord(_int(order[0], -1))
    info = bm._indirect_info(data)
    indirect_stages = list(info.get("TevStages") or [])
    indirect_orders = list(info.get("TevOrders") or [])
    for index, effect in enumerate(indirect_stages[:16]):
        if index == stage_index or not _indirect_effect_enabled(effect):
            continue
        map_slot = _int(effect.get("TevStage", 0), 0)
        if not 0 <= map_slot < len(indirect_orders):
            continue
        order = indirect_orders[map_slot]
        if isinstance(order, dict):
            add_from_texcoord(_int(order.get("TexCoord", 255), 255))
    return used


def _swap_tables_used_excluding(data, stage_index):
    used = set()
    modes = (data or {}).get("tevSwapMode") or []
    for index, _stage in bm._used_stages(data or {}):
        if index == stage_index or index >= len(modes):
            continue
        entry = modes[index]
        if not isinstance(entry, (list, tuple)) or not entry:
            continue
        for value in list(entry)[:2]:
            try:
                table = int(value)
            except (TypeError, ValueError):
                continue
            if 0 <= table < 4:
                used.add(table)
    return used


def _texcoord_stage_refs(data, exclude_stage=None):
    refs = set()
    orders = (data or {}).get("tevOrder") or []
    for index, _stage in bm._used_stages(data or {}):
        if exclude_stage is not None and index == exclude_stage:
            continue
        order = orders[index] if index < len(orders) else None
        if not isinstance(order, (list, tuple)) or not order:
            continue
        tc = _int(order[0], -1)
        if 0 <= tc < 8:
            refs.add(tc)
    return refs


def _indirect_effect_enabled(effect):
    return (isinstance(effect, dict)
            and bc.indirect_matrix_is_active(
                effect.get("IndTexMtxId", 0)))


def _texcoord_indirect_refs(info, exclude_stage=None,
                            exclude_map_slot=None):
    refs = set()
    stages = (info or {}).get("TevStages") or []
    orders = (info or {}).get("TevOrders") or []
    for index, effect in enumerate(stages[:16]):
        if exclude_stage is not None and index == exclude_stage:
            continue
        if not _indirect_effect_enabled(effect):
            continue
        slot = _int(effect.get("TevStage", 0), 0)
        if exclude_map_slot is not None and slot == exclude_map_slot:
            continue
        if not 0 <= slot < len(orders):
            continue
        order = orders[slot] if isinstance(orders[slot], dict) else {}
        tc = _int(order.get("TexCoord", 255), 255)
        if 0 <= tc < 8:
            refs.add(tc)
    return refs


def _assign_stage_coord_entry(data, old_tc, source_tc, source_entry,
                              other_refs):
    if not isinstance(source_entry, (list, tuple)) or not source_entry:
        return None
    coords = [copy.deepcopy(item) for item in (data.get("texCoord") or [])]
    while len(coords) < 8:
        coords.append(None)
    old_tc = _int(old_tc, -1)
    source_tc = _int(source_tc, -1)
    target_entry = copy.deepcopy(list(source_entry))
    refs = {int(item) for item in other_refs if 0 <= int(item) < 8}

    def matches(index):
        if not 0 <= index < len(coords):
            return False
        item = coords[index]
        return (isinstance(item, (list, tuple))
                and list(item) == target_entry)

    chosen = None
    if 0 <= old_tc < 8 and old_tc == source_tc and old_tc not in refs:
        chosen = old_tc
    elif 0 <= source_tc < 8 and matches(source_tc):
        chosen = source_tc
    elif 0 <= old_tc < 8 and matches(old_tc):
        chosen = old_tc
    elif (0 <= source_tc < 8 and source_tc not in refs
          and coords[source_tc] is None):
        chosen = source_tc
    elif 0 <= old_tc < 8 and old_tc not in refs:
        chosen = old_tc
    if chosen is None:
        for index in range(8):
            if index not in refs and coords[index] is None:
                chosen = index
                break
    if chosen is None:
        for index in range(8):
            if matches(index):
                chosen = index
                break
    if chosen is None:
        if 0 <= old_tc < 8:
            chosen = old_tc
        else:
            return None
    if not matches(chosen):
        coords[chosen] = target_entry
        data["texCoord"] = coords
        data["texGenCount"] = sum(1 for item in coords[:8] if item)
    return chosen


def _apply_stage_matrix_payload(data, payload, matrix_used_elsewhere, copied):
    if not isinstance(payload, dict):
        return False
    matrix = payload.get("matrix")
    if not isinstance(matrix, dict):
        return False
    table = str(payload.get("table", "texMtx"))
    if table not in ("texMtx", "postTexMtx"):
        return False
    index = _int(payload.get("index", -1), -1)
    slot = _int(payload.get("slot", -1), -1)
    count = (bc.BTK_POST_MATRIX_COUNT if table == "postTexMtx"
             else bc.BTK_NORMAL_MATRIX_COUNT)
    if index < 0 or slot < 0 or slot >= count:
        return False
    if index in matrix_used_elsewhere or index in copied:
        return False
    entries = data.get(table)
    if not isinstance(entries, list):
        entries = []
        data[table] = entries
    while len(entries) < count:
        entries.append(None)
    entries[slot] = copy.deepcopy(matrix)
    copied.add(index)
    return True


def _apply_stage_channel_flags(data, flags):
    if not isinstance(flags, dict) or not flags:
        return False
    entries = list((data or {}).get("colorChan") or [])
    changed = False
    for key, values in flags.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        if not 0 <= index < 4 or not isinstance(values, (list, tuple)):
            continue
        while len(entries) <= index:
            entries.append(None)
        entry = list(entries[index] or [])
        while len(entry) < 8:
            entry.append(255 if len(entry) >= 6 else 0)
        material_src = max(0, min(1, _int(
            values[0] if len(values) > 0 else 0, 0)))
        ambient_src = max(0, min(1, _int(
            values[1] if len(values) > 1 else 0, 0)))
        if entry[1] != material_src:
            entry[1] = material_src
            changed = True
        if entry[5] != ambient_src:
            entry[5] = ambient_src
            changed = True
        entries[index] = entry
    if changed:
        data["colorChan"] = entries
    return changed


def _ensure_indirect_lists(info):
    orders = list(info.get("TevOrders") or [])
    while len(orders) < 4:
        orders.append({"TexCoord": 255, "TexMap": 255})
    matrices = list(info.get("Matrices") or [])
    while len(matrices) < 3:
        matrices.append({"Matrix": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
                         "Exponent": 1})
    scales = list(info.get("Scales") or [])
    while len(scales) < 4:
        scales.append({"ScaleS": 0, "ScaleT": 0})
    stages = list(info.get("TevStages") or [])
    while len(stages) < 16:
        stages.append({"TevStage": 0, "IndTexFormat": 0, "IndTexBiasSel": 0,
                       "IndTexMtxId": 0, "IndTexWrapS": 0, "IndTexWrapT": 0,
                       "AddPrev": False, "UtcLod": False, "AlphaSel": 0})
    info["TevOrders"] = orders
    info["Matrices"] = matrices
    info["Scales"] = scales
    info["TevStages"] = stages
    return info


def _paste_stage_indirect_payload(data, info, stage_index, payload,
                                  matrix_used_elsewhere, copied_matrices):
    if not isinstance(payload, dict):
        return False, False
    info = _ensure_indirect_lists(copy.deepcopy(info))
    stages = info["TevStages"]
    orders = info["TevOrders"]
    scales = info["Scales"]
    matrices = info["Matrices"]
    other_maps = set()
    other_matrix_slots = set()
    for index, effect in enumerate(stages[:16]):
        if index == stage_index or not _indirect_effect_enabled(effect):
            continue
        slot = _int(effect.get("TevStage", 0), 0)
        if 0 <= slot < 4:
            other_maps.add(slot)
        matrix_id = _int(effect.get("IndTexMtxId", 0), 0)
        if bc.indirect_matrix_is_active(matrix_id):
            other_matrix_slots.add(bc.indirect_matrix_slot(matrix_id, 1))
    effect = payload.get("effect")
    if not isinstance(effect, dict):
        effect = {}
    stages[stage_index] = copy.deepcopy(effect)
    changed = True
    matrix_changed = False
    active = _indirect_effect_enabled(effect)
    if active and payload.get("active"):
        map_index = _int(effect.get("TevStage", 0), 0)
        matrix_id = _int(effect.get("IndTexMtxId", 0), 0)
        if 0 <= map_index < 4:
            if map_index not in other_maps:
                map_order = payload.get("map_order")
                if not isinstance(map_order, dict):
                    map_order = {"TexCoord": 255, "TexMap": 255}
                map_order = copy.deepcopy(map_order)
                tex_map = _int(map_order.get("TexMap", 255), 255)
                if 0 <= tex_map < 8:
                    map_order["TexMap"] = _remap_texture_slot(
                        data, tex_map, payload.get("map_texture_name"))
                map_tc = _int(map_order.get("TexCoord", 255), 255)
                map_coord = payload.get("map_coord")
                map_coord_idx = payload.get("map_texcoord")
                if (isinstance(map_coord, (list, tuple))
                        and 0 <= map_tc < 8
                        and map_coord_idx is not None):
                    old_tc = _int(
                        (orders[map_index] or {}).get("TexCoord", 255), 255)
                    refs = _texcoord_stage_refs(data, exclude_stage=None)
                    refs |= _texcoord_indirect_refs(
                        info, exclude_stage=stage_index,
                        exclude_map_slot=map_index)
                    chosen = _assign_stage_coord_entry(
                        data, old_tc, _int(map_coord_idx, map_tc), map_coord,
                        refs)
                    if chosen is not None:
                        map_order["TexCoord"] = int(chosen)
                        if _apply_stage_matrix_payload(
                                data, payload.get("map_matrix"),
                                matrix_used_elsewhere, copied_matrices):
                            matrix_changed = True
                orders[map_index] = map_order
                map_scale = payload.get("map_scale")
                if not isinstance(map_scale, dict):
                    map_scale = {"ScaleS": 0, "ScaleT": 0}
                scales[map_index] = copy.deepcopy(map_scale)
            if bc.indirect_matrix_is_active(matrix_id):
                matrix_slot = bc.indirect_matrix_slot(matrix_id, 1)
                if matrix_slot not in other_matrix_slots:
                    entry = payload.get("matrix_entry")
                    if isinstance(entry, dict):
                        matrices[matrix_slot - 1] = copy.deepcopy(entry)
    active_any = any(_indirect_effect_enabled(item)
                     for item in stages[:16])
    if active_any:
        info["HasLookup"] = True
        required = 1
        for effect_item in stages[:16]:
            if _indirect_effect_enabled(effect_item):
                required = max(
                    required,
                    _int(effect_item.get("TevStage", 0), 0) + 1)
        try:
            current_count = int(info.get("IndTexStageNum", 0) or 0)
        except (TypeError, ValueError):
            current_count = 0
        count = max(current_count, required, 1)
        info["IndTexStageNum"] = max(1, min(4, count))
        for slot in range(info["IndTexStageNum"]):
            order = orders[slot] if isinstance(orders[slot], dict) else {}
            texcoord = _int(order.get("TexCoord", 255), 255)
            if not (0 <= texcoord < 8 or texcoord == 255):
                texcoord = 255
            texmap = _int(order.get("TexMap", 255), 255)
            if not 0 <= texmap < 8:
                texmap = 0
            orders[slot] = {"TexCoord": texcoord, "TexMap": texmap}
            scale = scales[slot] if isinstance(scales[slot], dict) else {}
            scales[slot] = {
                "ScaleS": max(0, min(8, _int(scale.get("ScaleS", 0), 0))),
                "ScaleT": max(0, min(8, _int(scale.get("ScaleT", 0), 0))),
            }
    else:
        info["HasLookup"] = False
        info["IndTexStageNum"] = 0
    return info, (changed or matrix_changed)


def _paste_tev_stage_payload(material, stage_index, payload):
    original = bm.material_data(material)
    if original is None or not isinstance(payload, dict):
        return False
    if (payload.get("format") != _STAGE_DATA_FORMAT
            or payload.get("version") != _STAGE_DATA_VERSION):
        return False
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False
    count = min(_int(original.get("tevStageCount", 0), 0), 16)
    stages = original.get("tevStage") or []
    if not (0 <= stage_index < count and stage_index < len(stages)
            and isinstance(stages[stage_index], dict)):
        return False
    source_stage = payload.get("stage")
    if not isinstance(source_stage, dict):
        return False
    data = copy.deepcopy(original)
    # A matrix is copied unless another active target TEV stage uses it;
    # data owned only by the pasted stage (including an unused matrix entry)
    # may be replaced.
    matrix_used_elsewhere = _stage_matrices_used_excluding(
        original, stage_index)
    copied_matrices = set()
    # Target indirect info before edits, used for ownership checks.
    target_info = _ensure_indirect_lists(
        copy.deepcopy(bm._indirect_info(original)))
    used_swap_other = _swap_tables_used_excluding(original, stage_index)
    # Stage parameters: Input, Math, Output (colors stay on the target).
    new_stages = list(data.get("tevStage") or [])
    while len(new_stages) <= stage_index:
        new_stages.append(None)
    new_stages[stage_index] = copy.deepcopy(source_stage)
    data["tevStage"] = new_stages
    # Per-stage K selectors belong to Input, while K colours themselves stay.
    for key, value in (("kColorSel", payload.get("k_color_sel")),
                       ("kAlphaSel", payload.get("k_alpha_sel"))):
        selectors = list(data.get(key) or [])
        while len(selectors) <= stage_index:
            selectors.append(0)
        selectors[stage_index] = _int(value, 0)
        data[key] = selectors
    # Swap Mode and conditional Swap Table data.
    modes = list(data.get("tevSwapMode") or [])
    while len(modes) <= stage_index:
        modes.append(None)
    modes[stage_index] = copy.deepcopy(payload.get("swap_mode"))
    data["tevSwapMode"] = modes
    changed_swap_tables = set()
    swap_tables = payload.get("swap_tables")
    if isinstance(swap_tables, dict):
        tables = list(data.get("tevSwapTable") or [])
        for key, value in swap_tables.items():
            try:
                table_index = int(key)
            except (TypeError, ValueError):
                continue
            if not 0 <= table_index < 4:
                continue
            if table_index in used_swap_other:
                continue
            while len(tables) <= table_index:
                tables.append(None)
            if tables[table_index] != value:
                changed_swap_tables.add(table_index)
            tables[table_index] = copy.deepcopy(value)
        data["tevSwapTable"] = tables
    # Input Texture order, texture index and generator/matrix.
    orders = list(data.get("tevOrder") or [])
    while len(orders) <= stage_index:
        orders.append(None)
    old_order = orders[stage_index]
    old_tc = -1
    if isinstance(old_order, (list, tuple)) and old_order:
        old_tc = _int(old_order[0], -1)
    source_order = payload.get("order")
    new_order = copy.deepcopy(source_order)
    if isinstance(new_order, list):
        if len(new_order) > 1:
            source_slot = payload.get("texture_slot")
            if source_slot is None:
                source_slot = new_order[1]
            source_slot = _int(source_slot, -1)
            if 0 <= source_slot < 8:
                new_order[1] = _remap_texture_slot(
                    data, source_slot, payload.get("texture_name"))
        coord_entry = payload.get("coord_entry")
        source_tc = payload.get("texcoord_index")
        if (isinstance(coord_entry, (list, tuple))
                and source_tc is not None and len(new_order) > 0):
            refs = _texcoord_stage_refs(data, exclude_stage=stage_index)
            refs |= _texcoord_indirect_refs(
                target_info, exclude_stage=stage_index)
            chosen = _assign_stage_coord_entry(
                data, old_tc, _int(source_tc, -1), coord_entry, refs)
            if chosen is not None:
                new_order[0] = int(chosen)
                if _apply_stage_matrix_payload(
                        data, payload.get("matrix"), matrix_used_elsewhere,
                        copied_matrices):
                    pass
    orders[stage_index] = new_order
    data["tevOrder"] = orders
    _apply_stage_channel_flags(data, payload.get("channel_flags"))
    # Indirect Effect / Map / Matrix.
    indirect_changed = False
    if "indirect" in payload:
        new_info, _ind = _paste_stage_indirect_payload(
            data, target_info, stage_index, payload.get("indirect"),
            matrix_used_elsewhere, copied_matrices)
        active_any = any(_indirect_effect_enabled(item)
                         for item in (new_info.get("TevStages") or [])[:16])
        store_block = bool(active_any)
        if store_block:
            from .j3d import mat3_json
            new_raw = mat3_json._indirect_in(new_info, strict=False).hex()
            data["indirect"] = new_raw
        else:
            data["indirect"] = None
        indirect_changed = data.get("indirect") != original.get("indirect")
    return _write_pasted_stage(material, data, stage_index,
                               indirect_changed, changed_swap_tables)


def _stage_helper_involvement(tree, stage_index, node):
    """True when a helper node belongs to or feeds *stage_index*."""
    if _int(getattr(node, "stage", -1), -1) == stage_index:
        return True
    try:
        if node.bl_idname == "BMDTevTextureMatrix":
            return stage_index in _matrix_node_target_stages(tree, node)
        if node.bl_idname == "BMDTevSwapTable":
            return stage_index in _swap_node_sides(tree, node)
        if node.bl_idname == "BMDTevIndirectEffect":
            return stage_index in _indirect_effect_stages(tree, node)
        if node.bl_idname in ("BMDTevIndirectMap", "BMDTevIndirectMatrix"):
            for effect in tree.nodes:
                if effect.bl_idname != "BMDTevIndirectEffect":
                    continue
                if (_int(getattr(effect, "stage", -1), -1) != stage_index
                        and stage_index not in _indirect_effect_stages(
                            tree, effect)):
                    continue
                if node.bl_idname == "BMDTevIndirectMap":
                    source = _indirect_map_source_for_effect(tree, effect)
                else:
                    source = _indirect_matrix_source_for_effect(tree, effect)
                if source == node:
                    return True
    except Exception:
        pass
    return False


def _remove_stale_stage_helpers(tree, material, stage_index,
                                old_helper_names):
    """Drop old helpers that no longer feed the pasted stage."""
    if tree is None or not old_helper_names:
        return False
    removed = False
    nodes = [tree.nodes.get(name) for name in old_helper_names]
    # Remove a disconnected Indirect Effect first; its Map/Matrix then lose
    # their output links and can be pruned in the same pass.
    order = {"BMDTevIndirectEffect": 0}
    nodes = sorted(
        (node for node in nodes if node is not None),
        key=lambda node: order.get(node.bl_idname, 1))
    for node in nodes:
        try:
            if node.bl_idname == "BMDTevTextureMatrix":
                needed = _matrix_node_is_attached(tree, node)
            elif node.bl_idname == "BMDTevSwapTable":
                needed = any(socket.links for socket in node.outputs)
            elif node.bl_idname == "BMDTevIndirectEffect":
                needed = _indirect_effect_is_attached(tree, node)
            elif node.bl_idname in ("BMDTevIndirectMap", "BMDTevIndirectMatrix"):
                needed = any(socket.links for socket in node.outputs)
            else:
                needed = True
        except Exception:
            needed = True
        if needed:
            continue
        try:
            tree.nodes.remove(node)
            removed = True
        except Exception:
            pass
    return removed


def _refresh_tev_stage_from_data(tree, material, stage_index,
                                 old_attached_names=None):
    """Refresh one stage's TEV Editor nodes in place (no tree rebuild)."""
    if tree is None or material is None:
        return False
    data = bm.material_data(material)
    if data is None:
        return False
    stages = data.get("tevStage") or []
    if not (0 <= stage_index < len(stages)
            and isinstance(stages[stage_index], dict)):
        return False
    stage = stages[stage_index]
    orders = data.get("tevOrder") or []
    order = orders[stage_index] if stage_index < len(orders) else None
    texmap = _int(order[1], 0) if (order and len(order) > 1) else 0
    texmap = max(0, min(7, texmap)) if texmap != 0xFF else 0

    input_nodes = {}
    for node in tree.nodes:
        if not _is_input_node(node):
            continue
        if _int(getattr(node, "stage", -1), -1) != stage_index:
            continue
        key = (str(getattr(node, "lane", "")),
               _int(getattr(node, "slot", -1), -1))
        input_nodes[key] = node
    for lane, key, default, source_fn in (
            ("COLOR", "colorIn", 15, _color_arg_source),
            ("ALPHA", "alphaIn", 7, _alpha_arg_source)):
        args = list(stage.get(key) or [])
        args += [default] * (4 - len(args))
        for slot in range(4):
            node = input_nodes.get((lane, slot))
            if node is None:
                continue
            node.source = source_fn(args[slot])
            node.texmap = int(texmap)
            replacement = _replace_input_node(node)
            input_nodes[(lane, slot)] = replacement
            _refresh_input(replacement, force=True)

    existing_helper_ptrs = set()
    old_stage_helper_names = set()
    for item in tree.nodes:
        if _is_stage_helper_node(item):
            try:
                existing_helper_ptrs.add(item.as_pointer())
            except Exception:
                pass
            try:
                if _stage_helper_involvement(tree, stage_index, item):
                    old_stage_helper_names.add(item.name)
            except Exception:
                pass
    frame = _stage_frame_for_index(tree, stage_index)
    for lane in ("COLOR", "ALPHA"):
        if frame is None:
            break
        has_scale = any(
            node.parent == frame
            and node.bl_idname == BMDTevScale.bl_idname
            and _math_lane(node) == lane
            for node in tree.nodes)
        if not has_scale:
            continue
        try:
            rebuild_stage_bias(tree, int(stage_index), lane)
        except Exception:
            pass
    changed = False
    for node in list(tree.nodes):
        if _int(getattr(node, "stage", -1), -1) != stage_index:
            continue
        idname = str(getattr(node, "bl_idname", ""))
        lane = str(getattr(node, "lane", "COLOR") or "COLOR")
        prefix = "alpha" if lane == "ALPHA" else "color"
        if idname == "BMDTevScale":
            value = {0: "X1", 1: "X2", 2: "X4", 3: "XH"}.get(
                _int(stage.get(f"{prefix}Scale", 0), 0), "X1")
            if str(getattr(node, "scale", "")) != value:
                _set_math_props(node, scale=value)
                changed = True
        elif idname == "BMDTevClamp":
            value = bool(_int(stage.get(f"{prefix}Clamp", 0), 0))
            if bool(node.clamp) != value:
                _set_math_props(node, clamp=value)
                changed = True
        elif idname in {"BMDTevColorOut", "BMDTevAlphaOut"}:
            key = "colorReg" if idname == "BMDTevColorOut" else "alphaReg"
            value = str(max(0, min(3, _int(stage.get(key, 0), 0))))
            if str(getattr(node, "reg", "")) != value:
                _set_math_props(node, reg=value)
                changed = True
    try:
        changed = bool(_update_matrix_nodes_for_texture(
            tree, material, stage_index, old_attached_names or ())) or changed
    except Exception:
        pass
    try:
        changed = bool(_sync_swap_nodes_for_stage(
            tree, material, stage_index)) or changed
    except Exception:
        pass
    try:
        changed = bool(_sync_indirect_nodes_for_stage(
            tree, material, stage_index)) or changed
    except Exception:
        pass
    try:
        if _remove_stale_stage_helpers(
                tree, material, stage_index, old_stage_helper_names):
            changed = True
    except Exception:
        pass
    try:
        _refresh_tev_inputs(tree)
    except Exception:
        pass
    # Newly created helpers start at a default position and may already have
    # been marked fixed by an intermediate tree update.  Let the stage layout
    # place them beside the pasted stage before taking the final snapshot.
    for item in tree.nodes:
        if not _is_stage_helper_node(item):
            continue
        try:
            is_new = item.as_pointer() not in existing_helper_ptrs
        except Exception:
            is_new = False
        if not is_new:
            continue
        try:
            item[HELPER_FIXED_POS_PROP] = 0
        except Exception:
            pass
    try:
        relayout_editor_tree(tree)
    except Exception:
        pass
    try:
        _snapshot_structure(tree)
    except Exception:
        pass
    return True


def _write_pasted_stage(material, data, stage_index, indirect_changed,
                        changed_swap_tables=()):
    tree = _existing_graph_tree(material)
    old_attached_names = set()
    if tree is not None:
        try:
            old_attached_names = {
                item.name for item in _stage_matrix_nodes(tree, stage_index)
                if _matrix_node_is_attached(tree, item)
            }
        except Exception:
            old_attached_names = set()
    try:
        bm._write_shader_data(material, data)
    except Exception:
        return False
    for callback in (
            lambda: bm.sync_shader_parameters(material, force=True),
            lambda: bm.sync_color_channel_properties(material, data),
            lambda: bm.sync_indirect_properties(material, data)):
        try:
            callback()
        except Exception:
            pass
    if tree is not None:
        try:
            _refresh_tev_stage_from_data(tree, material, stage_index,
                                         old_attached_names)
        except Exception:
            pass
    try:
        # Same preview path as an Input edit: refill the target stage group
        # and refresh only its connected nodes.
        bm.update_tev_stage_preview(material, stage_index)
    except Exception:
        pass
    try:
        bm.mark_tev_undo_sync(material)
    except Exception:
        pass
    _clear_async_assignments_for_material(material)
    try:
        bm._tag_redraw_all()
    except Exception:
        pass
    return True


def _draw_tev_stage_copy_paste_items(layout, tree, material, stage, context):
    count = _tev_stage_order_count(material)
    stage_valid = bool(0 <= stage < count)
    copy_row = layout.row()
    copy_row.enabled = stage_valid
    copy_op = copy_row.operator("bmd.tev_stage_copy_data",
                                text="Copy TEV Stage Data", icon="COPYDOWN")
    copy_op.tree_name = tree.name if tree is not None else ""
    copy_op.material_name = material.name if material is not None else ""
    copy_op.stage = int(stage)
    paste_row = layout.row()
    paste_row.enabled = bool(stage_valid
                             and _stage_clipboard_payload(context) is not None)
    paste_op = paste_row.operator("bmd.tev_stage_paste_data",
                                  text="Paste TEV Stage Data", icon="PASTEDOWN")
    paste_op.tree_name = tree.name if tree is not None else ""
    paste_op.material_name = material.name if material is not None else ""
    paste_op.stage = int(stage)


def _draw_tev_stage_add_item(layout, tree, material):
    count = _tev_stage_order_count(material)
    add_row = layout.row()
    add_row.enabled = count < 16
    add_op = add_row.operator("bmd.tev_stage_add",
                              text="Add TEV Stage", icon="ADD")
    add_op.tree_name = tree.name if tree is not None else ""
    add_op.material_name = material.name if material is not None else ""
    return add_op


def _draw_tev_stage_header_items(layout, context, submenu_label):
    tree = _context_tev_tree_for_menu(context)
    material = _tev_tree_material(tree) if tree is not None else None
    if tree is None or material is None:
        layout.label(text="No TEV Editor graph", icon="INFO")
        return
    count = _tev_stage_order_count(material)
    stage = _context_stage_index_for_menu(context, tree,
                                         fallback_first=False)
    _remember_stage_order_menu(tree, material, stage)
    _draw_tev_stage_add_item(layout, tree, material)
    _draw_tev_stage_copy_paste_items(layout, tree, material, stage, context)
    layout.separator()
    layout.prop(tree, "show_stage_connections",
                text="Show Stage Connections")
    layout.separator()
    order_row = layout.row()
    order_row.enabled = bool(stage >= 0 and count > 0)
    order_row.menu("BMD_MT_tev_stage_order", text=submenu_label)


class BMD_MT_tev_stage_order(Menu):
    bl_idname = "BMD_MT_tev_stage_order"
    bl_label = "Stage Order"

    def draw(self, context):
        _draw_tev_stage_order_targets(self.layout, context)


class BMD_MT_tev_editor_header(Menu):
    bl_idname = "BMD_MT_tev_editor_header"
    bl_label = "TEV Editor"

    def draw(self, context):
        _draw_tev_stage_header_items(self.layout, context, "Stage Order")


class BMD_OT_tev_stage_add(Operator):
    bl_idname = "bmd.tev_stage_add"
    bl_label = "Add TEV Stage"
    bl_description = "Add a new TEV Stage at the end of the stage list"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    material_name: StringProperty(default="", options={"HIDDEN"})

    def execute(self, context):
        from . import blender_mat as bm

        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _context_tev_tree_for_menu(context)
        material = _tev_tree_material(tree) if tree is not None else None
        if material is None and self.material_name:
            material = bpy.data.materials.get(self.material_name)
        if material is None:
            return {"CANCELLED"}
        index = bm.add_tev_stage(material)
        if index < 0:
            return {"CANCELLED"}
        appended = False
        try:
            appended = append_tev_stage_frame(
                material, index, tree=tree) if tree is not None else False
        except Exception:
            appended = False
        if tree is not None and not appended:
            try:
                rebuild_material_graphs(material)
            except Exception:
                pass
        try:
            bm.rebuild_tev_preview(material)
        except Exception:
            pass
        try:
            bm.mark_tev_undo_sync(material)
        except Exception:
            pass
        _clear_async_assignments_for_material(material)
        try:
            bm._tag_redraw_all()
        except Exception:
            pass
        return {"FINISHED"}


def _perform_tev_stage_move(material, tree, source, target):
    from . import blender_mat as bm

    source = int(source)
    target = int(target)
    if source < 0 or target < 0 or source == target:
        return False
    if not bm.move_tev_stage(material, source, target):
        return False
    affected = range(min(source, target), max(source, target) + 1)
    try:
        reorder_tev_stage_frames(material, source, target, tree=tree)
    except Exception:
        pass
    try:
        bm.update_tev_stages_after_reorder(material, affected)
    except Exception:
        pass
    _clear_async_assignments_for_material(material)
    try:
        bm._tag_redraw_all()
    except Exception:
        pass
    return True


def _move_selected_tev_stage(context, delta, tree_name="", stage=-1):
    tree = (bpy.data.node_groups.get(tree_name) if tree_name else None)
    if tree is not None and tree.bl_idname != TREE_IDNAME:
        tree = None
    if tree is None:
        tree = _context_tev_tree_for_menu(context)
    if tree is None:
        return {"CANCELLED"}
    material = _tev_tree_material(tree)
    if material is None:
        return {"CANCELLED"}
    stage = _int(stage, -1)
    if stage < 0:
        stage = _context_stage_index_for_menu(context, tree,
                                             fallback_first=False)
    count = _tev_stage_order_count(material)
    target = stage + int(delta)
    if stage < 0 or target < 0 or target >= count:
        return {"CANCELLED"}
    if not _perform_tev_stage_move(material, tree, stage, target):
        return {"CANCELLED"}
    return {"FINISHED"}


def _resolve_stage_data_operator(context, tree_name, material_name,
                                 stage_value):
    tree = (bpy.data.node_groups.get(tree_name) if tree_name else None)
    if tree is not None and tree.bl_idname != TREE_IDNAME:
        tree = None
    if tree is None:
        tree = _context_tev_tree_for_menu(context)
    material = _tev_tree_material(tree) if tree is not None else None
    if material is None and material_name:
        material = bpy.data.materials.get(material_name)
    if tree is None and material is not None:
        tree = _existing_graph_tree(material)
    stage = _int(stage_value, -1)
    if stage < 0 and tree is not None:
        stage = _context_stage_index_for_menu(context, tree,
                                              fallback_first=False)
    return tree, material, stage


class BMD_OT_tev_stage_copy_data(Operator):
    bl_idname = "bmd.tev_stage_copy_data"
    bl_label = "Copy TEV Stage Data"
    bl_description = "Copy the selected TEV Stage parameters to the clipboard"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    material_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})

    def execute(self, context):
        _tree, material, stage = _resolve_stage_data_operator(
            context, self.tree_name, self.material_name, self.stage)
        if material is None or stage < 0:
            return {"CANCELLED"}
        payload = _copy_tev_stage_payload(material, stage)
        if payload is None:
            return {"CANCELLED"}
        global _LOCAL_STAGE_CLIPBOARD_TEXT
        text = json.dumps(payload, separators=(",", ":"))
        written = False
        try:
            context.window_manager.clipboard = text
            try:
                written = context.window_manager.clipboard == text
            except Exception:
                written = False
        except Exception:
            written = False
        _LOCAL_STAGE_CLIPBOARD_TEXT = None if written else text
        if not written:
            try:
                self.report({"WARNING"},
                            "Clipboard is unavailable; copied stage data "
                            "is kept for this Blender session")
            except Exception:
                pass
        return {"FINISHED"}


class BMD_OT_tev_stage_paste_data(Operator):
    bl_idname = "bmd.tev_stage_paste_data"
    bl_label = "Paste TEV Stage Data"
    bl_description = "Paste TEV Stage parameters from the clipboard"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    material_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})

    def execute(self, context):
        _tree, material, stage = _resolve_stage_data_operator(
            context, self.tree_name, self.material_name, self.stage)
        if material is None or stage < 0:
            return {"CANCELLED"}
        payload = _stage_clipboard_payload(context)
        if payload is None:
            return {"CANCELLED"}
        if not _paste_tev_stage_payload(material, stage, payload):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_tev_stage_move(Operator):
    bl_idname = "bmd.tev_stage_move"
    bl_label = "Move TEV Stage"
    bl_description = "Move this TEV Stage to another position"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    material_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})
    target: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})

    def execute(self, context):
        tree = (bpy.data.node_groups.get(self.tree_name)
                if self.tree_name else None)
        if tree is not None and tree.bl_idname != TREE_IDNAME:
            tree = None
        if tree is None:
            tree = _context_tev_tree_for_menu(context)
        material = _tev_tree_material(tree) if tree is not None else None
        if material is None and self.material_name:
            material = bpy.data.materials.get(self.material_name)
        if material is None:
            return {"CANCELLED"}
        source = (int(self.stage) if self.stage >= 0
                  else _context_stage_index_for_menu(context, tree))
        target = int(self.target)
        if source < 0 or target < 0:
            return {"CANCELLED"}
        if not _perform_tev_stage_move(material, tree, source, target):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_tev_stage_move_up(Operator):
    bl_idname = "bmd.tev_stage_move_up"
    bl_label = "Move TEV Stage Up"
    bl_description = "Move the selected TEV Stage up (Ctrl+Up)"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _context_tev_tree_for_menu(context) is not None

    def execute(self, context):
        return _move_selected_tev_stage(
            context, -1, getattr(self, "tree_name", ""),
            _int(getattr(self, "stage", -1), -1))


class BMD_OT_tev_stage_move_down(Operator):
    bl_idname = "bmd.tev_stage_move_down"
    bl_label = "Move TEV Stage Down"
    bl_description = "Move the selected TEV Stage down (Ctrl+Down)"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(default="", options={"HIDDEN"})
    stage: IntProperty(default=-1, min=-1, max=15, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _context_tev_tree_for_menu(context) is not None

    def execute(self, context):
        return _move_selected_tev_stage(
            context, 1, getattr(self, "tree_name", ""),
            _int(getattr(self, "stage", -1), -1))


def _draw_tev_stage_context_menu(self, context):
    tree = _context_tev_tree_for_menu(context)
    if tree is None:
        return
    material = _tev_tree_material(tree)
    if material is None:
        return
    stage = _context_stage_index_for_menu(context, tree,
                                         fallback_first=False)
    count = _tev_stage_order_count(material)
    layout = self.layout
    layout.separator()
    _draw_tev_stage_add_item(layout, tree, material)
    _draw_tev_stage_copy_paste_items(layout, tree, material, stage, context)
    layout.separator()
    layout.prop(tree, "show_stage_connections",
                text="Show Stage Connections")
    if stage < 0 or count < 2:
        return
    _remember_stage_order_menu(tree, material, stage)
    layout.separator()
    layout.menu("BMD_MT_tev_stage_order")


def _draw_tev_editor_header_menus(self, context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "node_tree", None) if space is not None else None
    tree_type = str(getattr(space, "tree_type", "") or "")
    if not ((tree is not None and getattr(tree, "bl_idname", "") == TREE_IDNAME)
            or tree_type == TREE_IDNAME):
        return
    self.layout.menu("BMD_MT_tev_editor_header")


def _draw_tev_add_menu(self, context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "node_tree", None) if space is not None else None
    tree_type = str(getattr(space, "tree_type", "") or "")
    if not ((tree is not None and tree.bl_idname == TREE_IDNAME)
            or tree_type == TREE_IDNAME):
        return
    layout = self.layout
    layout.separator()
    op = layout.operator(
        "bmd.tev_add_texture_matrix", text="Texture Matrix")
    op.tree_name = tree.name if tree is not None else ""
    swap_op = layout.operator(
        "bmd.tev_add_swap_table", text="Swap Table")
    swap_op.tree_name = tree.name if tree is not None else ""
    effect_op = layout.operator(
        "bmd.tev_add_indirect_effect", text="Indirect Effect")
    effect_op.tree_name = tree.name if tree is not None else ""
    map_op = layout.operator(
        "bmd.tev_add_indirect_map", text="Indirect Map")
    map_op.tree_name = tree.name if tree is not None else ""
    matrix_op = layout.operator(
        "bmd.tev_add_indirect_matrix", text="Indirect Matrix")
    matrix_op.tree_name = tree.name if tree is not None else ""


_ADD_MENU_INSTALLED = False
_TEV_KEYMAP_ITEMS = []


def _install_tev_keymaps():
    global _TEV_KEYMAP_ITEMS
    if _TEV_KEYMAP_ITEMS:
        return
    try:
        keyconfigs = bpy.context.window_manager.keyconfigs
        addon = keyconfigs.addon
        if addon is None:
            return
        keymap = addon.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    except Exception:
        return
    for idname, key_type in (
            ("bmd.tev_stage_move_up", "UP_ARROW"),
            ("bmd.tev_stage_move_down", "DOWN_ARROW")):
        try:
            item = keymap.keymap_items.new(
                idname, key_type, "PRESS", ctrl=True)
        except Exception:
            continue
        _TEV_KEYMAP_ITEMS.append((keymap, item))


def _uninstall_tev_keymaps():
    global _TEV_KEYMAP_ITEMS
    for keymap, item in _TEV_KEYMAP_ITEMS:
        try:
            keymap.keymap_items.remove(item)
        except Exception:
            pass
    _TEV_KEYMAP_ITEMS = []


def _install_add_menus():
    global _ADD_MENU_INSTALLED
    if _ADD_MENU_INSTALLED:
        return
    for menu_name, callback in (
            ("NODE_MT_add", _draw_tev_add_menu),
            ("NODE_MT_editor_menus", _draw_tev_editor_header_menus),
            ("NODE_MT_context_menu", _draw_tev_stage_context_menu)):
        menu = getattr(bpy.types, menu_name, None)
        if menu is None:
            continue
        try:
            menu.append(callback)
        except Exception:
            pass
    _ADD_MENU_INSTALLED = True


def _uninstall_add_menus():
    global _ADD_MENU_INSTALLED
    if not _ADD_MENU_INSTALLED:
        return
    for menu_name, callback in (
            ("NODE_MT_add", _draw_tev_add_menu),
            ("NODE_MT_editor_menus", _draw_tev_editor_header_menus),
            ("NODE_MT_context_menu", _draw_tev_stage_context_menu)):
        menu = getattr(bpy.types, menu_name, None)
        if menu is None:
            continue
        try:
            menu.remove(callback)
        except Exception:
            pass
    _ADD_MENU_INSTALLED = False


_CLASSES = (
    BMDTevTree,
    BMDTevInput,
    BMDTevInputRaster,
    BMDTevInputRegister,
    BMDTevInputKonst,
    BMDTevInputConstant,
    BMDTevInputPrevious,
    BMDTevInputTexture,
    BMDTevLerp,
    BMDTevCombine,
    BMDTevBias,
    BMDTevScale,
    BMDTevClamp,
    BMDTevColorOut,
    BMDTevAlphaOut,
    BMDTevTextureMatrix,
    BMDTevSwapTable,
    BMDTevIndirectEffect,
    BMDTevIndirectMap,
    BMDTevIndirectMatrix,
    BMD_OT_tev_graph,
    BMD_OT_tev_stage_bias,
    BMD_OT_tev_stage_operation,
    BMD_OT_tev_stage_scale,
    BMD_OT_tev_output_set_reg,
    BMD_OT_tev_input_set_source,
    BMD_OT_tev_input_add_texture,
    BMD_OT_tev_input_edit_raw,
    BMD_OT_tev_input_set_konst_channel,
    BMD_OT_tev_input_set_matrix,
    BMD_OT_tev_input_new_matrix,
    BMD_OT_tev_matrix_remove,
    BMD_OT_tev_add_texture_matrix,
    BMD_OT_tev_add_swap_table,
    BMD_OT_tev_add_indirect_effect,
    BMD_OT_tev_add_indirect_map,
    BMD_OT_tev_add_indirect_matrix,
    BMD_OT_tev_stage_add,
    BMD_OT_tev_stage_copy_data,
    BMD_OT_tev_stage_paste_data,
    BMD_OT_tev_stage_move,
    BMD_OT_tev_stage_move_up,
    BMD_OT_tev_stage_move_down,
    BMD_MT_tev_stage_order,
    BMD_MT_tev_editor_header,
    BMD_OT_tev_swap_table_add,
    BMD_OT_tev_swap_table_set,
    BMD_OT_tev_indirect_map_set,
    BMD_OT_tev_indirect_map_set_texture,
    BMD_OT_tev_indirect_map_add_texture,
    BMD_OT_tev_indirect_map_set_texcoord,
    BMD_OT_tev_indirect_map_add,
    BMD_OT_tev_indirect_map_remove,
    BMD_OT_tev_indirect_matrix_reset,
    BMD_OT_tev_indirect_matrix_set,
    BMD_OT_tev_indirect_matrix_add,
    BMD_OT_tev_indirect_matrix_remove,
    BMD_OT_indirect_toggle_bias,
    BMD_OT_tev_input_set_uv,
    BMD_OT_tev_input_set_raster_channel,
    BMD_MT_tev_input_source,
    BMD_MT_tev_input_uv,
    BMD_MT_tev_input_matrix,
    BMD_MT_tev_swap_table,
    BMD_MT_tev_indirect_map,
    BMD_MT_tev_indirect_map_texture,
    BMD_MT_tev_indirect_map_add_texture,
    BMD_MT_tev_indirect_map_texcoord,
    BMD_MT_tev_indirect_matrix,
    BMD_MT_tev_input_raster,
    BMD_MT_tev_input_colors,
    BMD_MT_tev_input_konst,
    BMD_MT_tev_input_constants,
    BMD_MT_tev_input_previous,
    BMD_MT_tev_input_textures,
    BMD_MT_tev_input_add_texture,
)


def register():
    global _DRAW_HANDLE, _LIFECYCLE_SUSPENDED
    # Registering the custom node classes can trigger BMDTevTree.update while
    # some node types are still undefined.  Keep the tree sync suspended until
    # all classes and handlers are back in place.
    _LIFECYCLE_SUSPENDED = True
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    handlers = bpy.app.handlers.depsgraph_update_post
    if _tev_follow_depsgraph not in handlers:
        handlers.append(_tev_follow_depsgraph)
    if _tev_structure_guard not in handlers:
        handlers.append(_tev_structure_guard)
    for undo_handlers in (bpy.app.handlers.undo_post,
                          bpy.app.handlers.redo_post):
        if _tev_structure_restored not in undo_handlers:
            undo_handlers.append(_tev_structure_restored)
    load_handlers = bpy.app.handlers.load_post
    if _tev_follow_load not in load_handlers:
        load_handlers.append(_tev_follow_load)
    _install_add_menus()
    _install_tev_keymaps()
    _subscribe_active_material_index()
    _start_helper_parent_watchdog()
    if _DRAW_HANDLE is None:
        try:
            _DRAW_HANDLE = bpy.types.SpaceNodeEditor.draw_handler_add(
                _tev_editor_draw, (), "WINDOW", "POST_VIEW")
        except Exception:
            _DRAW_HANDLE = None
    _LIFECYCLE_SUSPENDED = False


def unregister():
    global _DRAW_HANDLE, _HELPER_PARENT_WATCHDOG, _LIFECYCLE_SUSPENDED
    # Keep all tree update/repair callbacks from interpreting the custom nodes
    # Blender invalidates during class unregistration as user-deleted helpers.
    _LIFECYCLE_SUSPENDED = True
    _HELPER_PARENT_WATCHDOG = False
    for timer in (_helper_parent_watchdog, _structure_guard_tick,
                  _mute_trace_flush_timer):
        try:
            if bpy.app.timers.is_registered(timer):
                bpy.app.timers.unregister(timer)
        except Exception:
            pass
    _uninstall_add_menus()
    _uninstall_tev_keymaps()
    if _DRAW_HANDLE is not None:
        try:
            bpy.types.SpaceNodeEditor.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        except Exception:
            pass
        _DRAW_HANDLE = None
    try:
        bpy.msgbus.clear_by_owner(_MSGBUS_OWNER)
    except Exception:
        pass
    for handlers, callback in (
            (bpy.app.handlers.depsgraph_update_post, _tev_follow_depsgraph),
            (bpy.app.handlers.depsgraph_update_post, _tev_structure_guard),
            (bpy.app.handlers.load_post, _tev_follow_load),
            (bpy.app.handlers.undo_post, _tev_structure_restored),
            (bpy.app.handlers.redo_post, _tev_structure_restored)):
        try:
            if callback in handlers:
                handlers.remove(callback)
        except Exception:
            pass
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
