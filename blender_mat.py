"""Blender material node trees for J3D materials.

Both the BMD importer (TEV stage data) and the interactive material tools
(custom materials, Render Mode / Use Vertex Color) build the same node layout,
so the layout lives here once:

* Material Output at ``(1100, 0)`` and Principled BSDF at ``(800, 0)``;
* ``bmd_tex<N>`` image nodes left of the BSDF (``-320`` per slot);
* a UV Map node below the main texture, with the GX per-axis wrap chain;
* the vertex colour node at ``bsdf - (580, 240)`` with a multiply Mix at
  ``bsdf - (200, 0)``;
* the alpha chain just left of the BSDF (multiply at ``-380``, Greater Than at
  ``-200``).

Imported BMD materials get one ``BMD TEV <material> S<n>`` node group per TEV
stage, so the preview evaluates every combiner stage with its own selectors,
bias, scale and clamp.  Nodes that future animation tools can target carry a
``bmd_anim_role`` tag: ``btk`` (texture SRT Mapping), ``brk`` (TEV register and
konst colours), ``bpk`` (material colours) and the BTP texture swap on the
ordinary ``bmd_tex<N>`` nodes.  BTK nodes store the decoded 0-based matrix slot
in ``bmd_btk_matrix`` and a ``bmd_btk_post`` flag; the raw GX matrix ID is
internal to :func:`_texgen_info` and is never exposed to tools or the UI.

Nodes created by the interactive tools carry a ``bmd_node_role`` tag so a
Render Mode / Use Vertex Color change can rebuild exactly those nodes without
touching the imported TEV setup.
"""

from __future__ import annotations

import ast
import json
import math
import os
import struct
import copy
import hashlib

import bpy
from mathutils import Matrix

from . import blender_common as bc
from .j3d import material as mat3
from .j3d import mat3_json

ROLE_PROP = "bmd_node_role"


def _hide_node_options(node):
    """Enable Hide Node Options on one generated node at creation."""
    if node is None:
        return
    try:
        node.show_options = False
    except Exception:
        pass


def _hide_group_options(group):
    """Enable Hide Node Options on every node of a generated group."""
    if group is None:
        return
    for node in getattr(group, "nodes", ()):
        _hide_node_options(node)
ALPHA_REF_PROP = "bmd_alpha_compare_ref"
ROLE_VC = "vc"
ROLE_VC_MIX = "vc_mix"
ROLE_ALPHA_MUL = "alpha_mul"
ROLE_ALPHA_CUTOUT = "alpha_cutout"
ROLE_BLEND_ADD = "blend_add"
ROLE_BLEND_MULT = "blend_mult"
ROLE_BLEND_SUB = "blend_sub"
ROLE_BLEND_MIX = "blend_mix"
ROLE_UNLIT = "unlit"
ROLES = {ROLE_VC, ROLE_VC_MIX, ROLE_ALPHA_MUL, ROLE_ALPHA_CUTOUT,
         ROLE_BLEND_ADD, ROLE_BLEND_MULT, ROLE_BLEND_SUB, ROLE_BLEND_MIX,
         ROLE_UNLIT}

READY_MODES = {mat3.RENDER_OPAQUE, mat3.RENDER_CUTOUT,
               mat3.RENDER_TRANSLUCENT, mat3.RENDER_ADDITIVE,
               mat3.RENDER_SUBTRACT, mat3.RENDER_REPLACE}
# Preview-only blend kinds returned by blend_preview_kind().
PREVIEW_ADDITIVE = "additive"
PREVIEW_REPLACE = "replace"
PREVIEW_SUBTRACT = "subtract"
PREVIEW_BLEND = "blend"
PANEL_SYNC_PROP = "bmd_panel_synced"
PANEL_SYNC_BLEND = 1
PANEL_SYNC_ALPHA = 2
PANEL_SYNC_DEPTH = 4
PANEL_SYNC_DITHER = 8
PANEL_SYNC_FOG = 16
PANEL_SYNC_INDIRECT = 32
# The Tex Coord editor used to be an EnumProperty; scenes saved with that
# build store nothing for the new StringProperty, so they need one resync.
PANEL_SYNC_INDIRECT_TEXCOORD = 64
PANEL_SYNC_NBT = 128
PANEL_SYNC_COLOR_CHANNELS = 256
PANEL_SYNC_AMBIENT = 512
PANEL_SYNC_LIGHTS = 1024
WRAP_EXT = {0: "EXTEND", 1: "REPEAT", 2: "MIRROR"}

_SUPPRESS = 0


def begin_sync():
    global _SUPPRESS
    _SUPPRESS += 1


def end_sync():
    global _SUPPRESS
    if _SUPPRESS:
        _SUPPRESS -= 1


def sync_suppressed():
    return _SUPPRESS > 0


def _panel_synced(material, bit):
    """True when one Settings group already came from the MAT3 data."""
    if material is None:
        return False
    try:
        mask = int(material.get(PANEL_SYNC_PROP, 0) or 0)
    except (TypeError, ValueError):
        mask = 0
    return bool(mask & bit)


def _mark_panel_synced(material, bit):
    """Record one synced Settings group in the bitmask."""
    if material is None:
        return
    try:
        mask = int(material.get(PANEL_SYNC_PROP, 0) or 0)
    except (TypeError, ValueError):
        mask = 0
    material[PANEL_SYNC_PROP] = mask | bit


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def tree_of(material):
    if material is None:
        return None
    if material.node_tree is None:
        try:
            material.use_nodes = True
        except Exception:
            return None
    return material.node_tree


def _node(tree, node_type):
    return next((node for node in tree.nodes if node.type == node_type), None)


def _new_rgba_mix(tree):
    """Mix node in Color mode, with the standard preview height."""
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.height = 220.0
    return node


def _hide_unconnected_sockets(node):
    """Match the node editor's Hide Unconnected Sockets option."""
    for socket in node.inputs:
        if not socket.is_linked:
            try:
                socket.hide = True
            except Exception:
                pass
    for socket in node.outputs:
        if not socket.is_linked:
            try:
                socket.hide = True
            except Exception:
                pass


def _ensure_output(tree):
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (1100.0, 0.0)
    return output


def _layout_node(tree):
    """BSDF when present, otherwise the output node (for custom outputs)."""
    return _node(tree, "BSDF_PRINCIPLED") or _node(tree, "OUTPUT_MATERIAL")


# Node bounds used by the layout.  These are the sizes the node editor draws
# (``node.width``/``node.height`` are zero outside a redraw).
_NODE_WIDTHS = {
    "TEX_IMAGE": 240.0, "BSDF_PRINCIPLED": 240.0,
}
_NODE_HEIGHTS = {
    "VALUE": 60.0, "RGB": 160.0, "VERTEX_COLOR": 100.0,
    "TEX_IMAGE": 300.0, "NEW_GEOMETRY": 60.0, "MAPPING": 80.0,
    "SEPARATE_XYZ": 120.0, "COMBINE_XYZ": 120.0,
    "VECT_TRANSFORM": 140.0, "SEPARATE_COLOR": 120.0,
    "COMBINE_COLOR": 120.0, "MATH": 120.0, "INVERT": 80.0,
    "BSDF_PRINCIPLED": 540.0, "BSDF_TRANSPARENT": 80.0,
    "EMISSION": 100.0, "OUTPUT_MATERIAL": 160.0,
}
NODE_WIDTH = 140.0
NODE_HEIGHT = 140.0
# Horizontal gap between neighbouring nodes, vertical gap between rows.
H_GAP = 60.0
V_GAP = 40.0


def _node_extent(node):
    """Width/height of a node as the node editor draws it (the layout spec)."""
    width = _NODE_WIDTHS.get(node.type, NODE_WIDTH)
    height = _NODE_HEIGHTS.get(node.type, NODE_HEIGHT)
    if node.type == "TEX_IMAGE":
        # Blender may grow the node beyond 240 to fit its controls.  Use the
        # real drawn width when it is available so neighbours keep the gap.
        width = max(width, float(getattr(node, "width", 0.0) or 0.0))
    if node.type in ("GROUP_INPUT", "GROUP_OUTPUT"):
        # These grow with their sockets; the plain 140 default is too short
        # for a TEV group (9 sockets), which pushed the first branch row into
        # the input node.  Header plus one row per socket.
        sockets = max(len(node.inputs), len(node.outputs))
        height = max(height, 30.0 + 22.0 * sockets)
    if node.type == "GROUP":
        # A group node draws as tall as its interface needs.  Keep the
        # pin-count estimate as a lower bound and let the height Blender
        # reports grow it further.
        width = max(width, float(getattr(node, "width", 0.0) or 0.0))
        sockets = len(node.inputs) + len(node.outputs)
        pin_height = 20.0 * math.ceil((30.0 + 22.0 * sockets) / 20.0)
        real_height = float(getattr(node, "height", 0.0) or 0.0)
        height = max(pin_height, 20.0 * math.ceil(real_height / 20.0))
    if node.type == "VECT_MATH":
        # A vector math using a single input is the tall "one argument" shape.
        linked = sum(1 for socket in node.inputs if socket.is_linked)
        height = 200.0 if linked <= 1 else 120.0
    if node.type == "MIX" and getattr(node, "data_type", "") == "RGBA":
        height = 220.0
    return width, height


def _collapse_node(node, height):
    """Keep a helper node open and hide only its unconnected sockets."""
    if node is None:
        return
    try:
        node.hide = False
        node.height = float(height)
    except Exception:
        pass
    for socket in list(node.inputs) + list(node.outputs):
        try:
            socket.hide = not socket.is_linked
        except Exception:
            pass


def _is_tev_texture(node):
    """True when a texture feeds a TEV stage (directly or via its conversion).

    Indirect-map sources only feed swizzle/scale math before they are used as
    the UV input of another texture; they belong in that branch, not in the
    column that is reserved for the stage's own texture.
    """
    if (node.get(ANIM_PROP) == "indirect"
            or node.get("bmd_indirect_map_source")):
        return False
    for socket in node.outputs:
        for link in socket.links:
            target = link.to_node
            if target.get("bmd_anim_role") == "tev_stage":
                return True
            if target.name.startswith("bmd_texcol"):
                return True
    return False


def _feeds_texcol(node, consumer):
    """True when *node* is a "Texture to TEV" group feeding *consumer*."""
    if consumer is None or not node.name.startswith("bmd_texcol"):
        return False
    try:
        return any(link.to_node == consumer
                   for link in node.outputs["Color"].links)
    except Exception:
        return False


def _resolve_overlaps(nodes, margin=20.0):
    """Push non-stage nodes apart vertically until their bounds clear.

    ``location`` is the top-left corner of a node, so a node covers
    ``[x, x + width]`` by ``[y - height, y]``.  Comparing left edges as centres
    (as this used to) under- and over-estimated both axes: nodes in adjacent
    columns looked clear while their bodies were on top of each other, and
    stacked columns stayed overlapped by a few dozen pixels.
    """
    fixed = {node for node in nodes
             if node.get("bmd_anim_role") == "tev_stage"}
    for _ in range(32):
        moved = False
        for index, first in enumerate(nodes):
            for second in nodes[index + 1:]:
                first_w, first_h = _node_extent(first)
                second_w, second_h = _node_extent(second)
                # A "Texture to TEV" node is meant to sit right next to the
                # texture and the stage it feeds; keep it on that row instead of
                # pushing it away vertically.
                if (_feeds_texcol(first, second)
                        or _feeds_texcol(second, first)):
                    continue
                if (first.location.x + first_w + margin <= second.location.x
                        or second.location.x + second_w + margin
                        <= first.location.x):
                    continue
                if (first.location.y - first_h - margin >= second.location.y
                        or second.location.y - second_h - margin
                        >= first.location.y):
                    continue
                if first in fixed and second in fixed:
                    continue
                if first in fixed:
                    mover, other, mover_h, other_h = (second, first,
                                                      second_h, first_h)
                elif second in fixed:
                    mover, other, mover_h, other_h = (first, second,
                                                      first_h, second_h)
                elif first.location.y < second.location.y:
                    mover, other, mover_h, other_h = (first, second,
                                                      first_h, second_h)
                else:
                    mover, other, mover_h, other_h = (second, first,
                                                      second_h, first_h)
                if mover.location.y <= other.location.y:
                    target = other.location.y - other_h - margin
                    if mover.location.y > target:
                        mover.location.y = target
                        moved = True
                else:
                    target = other.location.y + mover_h + margin
                    if mover.location.y < target:
                        mover.location.y = target
                        moved = True
        if not moved:
            break


def _place_layer(layer, targets, heights, gap, stage_nodes):
    """Place one layout column near its target rows, then remove overlaps."""
    fixed = [node for node in layer if node in stage_nodes]
    rest = [node for node in layer if node not in stage_nodes]
    for node in fixed:
        node.location.y = 0.0

    if not fixed:
        previous = None
        for node in sorted(rest, key=lambda item: -targets[item]):
            if previous is None:
                node.location.y = targets[node]
            else:
                # ``location`` is the top-left corner: the next node starts
                # below the previous one's full body.
                limit = previous.location.y - heights[previous] - gap
                node.location.y = min(targets[node], limit)
            previous = node
        return

    stage_half = max(heights[node] for node in fixed) / 2.0
    above = sorted((node for node in rest if targets[node] >= 0.0),
                   key=lambda item: targets[item])
    below = sorted((node for node in rest if targets[node] < 0.0),
                   key=lambda item: -targets[item])

    previous = None
    for node in above:
        height = heights[node]
        floor = stage_half + gap + height / 2.0
        if previous is not None:
            floor = max(floor, previous.location.y + heights[previous] / 2.0
                        + gap + height / 2.0)
        node.location.y = max(targets[node], floor)
        previous = node

    previous = None
    for node in below:
        height = heights[node]
        ceiling = -(stage_half + gap + height / 2.0)
        if previous is not None:
            ceiling = min(ceiling,
                          previous.location.y - heights[previous] / 2.0
                          - gap - height / 2.0)
        node.location.y = min(targets[node], ceiling)
        previous = node


def _recovery_texture(tree, slot):
    """Image Texture a conversion group belongs to (slot or virtual copy)."""
    texture = tree.nodes.get(f"bmd_tex{slot}")
    if texture is not None:
        return texture
    try:
        index = int(slot)
    except (TypeError, ValueError):
        return None
    if index < 1000:
        return None
    for node in tree.nodes:
        if node.type != "TEX_IMAGE":
            continue
        sample_id = node.get(TEV_SAMPLE_ID_PROP)
        if sample_id is not None:
            try:
                if int(sample_id) == index:
                    return node
            except (TypeError, ValueError):
                pass
    # Dedicated indirect-map copies use a virtual slot (1000 + slot*16 + tc).
    map_slot, texcoord = divmod(index - 1000, 16)
    return tree.nodes.get(f"bmd_tex{map_slot}_indirect_{texcoord}")


def _place_texture_recovery(nodes, tree):
    """Put "Texture to TEV" on the row of the texture it converts."""
    for node in nodes:
        if not node.name.startswith("bmd_texcol"):
            continue
        slot = node.name[len("bmd_texcol"):]
        texture = _recovery_texture(tree, slot)
        if texture is not None:
            node.location.y = texture.location.y
            node.location.x = (texture.location.x
                               + _node_extent(texture)[0] + H_GAP)


# TEV stage row: nothing sits between the stages any more, so their origins
# are exactly this far apart (the drawn stage group is ~140 units wide).
STAGE_ROW_GAP = 200.0
# Vertical distance between two stage blocks (they must read as separate).
STAGE_BLOCK_GAP = 100.0
# Horizontal clearance between two nodes sharing a row.
ROW_GAP = H_GAP


def _row_conflicts(row, node, width):
    """True when *node* overlaps a horizontal range already in a row."""
    start = node.location.x
    end = start + width[node]
    return any(start < other_end + ROW_GAP and other_start < end + ROW_GAP
               for other_start, other_end in row)


def _place_stage_block_rows(block, top, outgoing, stage_set, width, height):
    """Place one block of branches as top-aligned rows, returns its bottom."""
    columns = {}
    for node in block:
        columns.setdefault(round(node.location.x), []).append(node)

    assigned = {}
    rows = []

    def desired(node):
        values = [assigned[target] for target in outgoing[node]
                  if target in assigned]
        if any(target in stage_set for target in outgoing[node]):
            values.append(0)
        return min(values) if values else None

    def add_row(node, row, check=True):
        if check:
            while row < len(rows) and _row_conflicts(rows[row], node, width):
                row += 1
        while row >= len(rows):
            rows.append([])
        rows[row].append((node.location.x,
                          node.location.x + width[node]))
        assigned[node] = row

    backbone = [node for node in block
                if node.name.startswith("bmd_texcol")
                or (node.type == "TEX_IMAGE" and _is_tev_texture(node))]
    for node in sorted(backbone, key=lambda item: -item.location.x):
        add_row(node, 0, check=False)

    for column_x in sorted(columns, reverse=True):
        column = [node for node in columns[column_x] if node not in assigned]
        if not column:
            continue
        column.sort(key=lambda item: (
            desired(item) is None,
            desired(item) if desired(item) is not None else 0,
            -item.location.y))
        for node in column:
            add_row(node, desired(node) or 0)

    rows_nodes = [[node for node in block if assigned[node] == index]
                  for index in range(len(rows))]

    def above(node):
        for previous in range(assigned[node]):
            for upper in rows_nodes[previous]:
                if (upper.location.x < node.location.x + width[node] + H_GAP
                        and node.location.x
                        < upper.location.x + width[upper] + H_GAP):
                    yield upper

    row_top = []
    for index, nodes in enumerate(rows_nodes):
        if index == 0:
            value = top
        else:
            limit = None
            for node in nodes:
                for upper in above(node):
                    candidate = upper.location.y - height[upper] - V_GAP
                    limit = candidate if limit is None else min(limit, candidate)
            if limit is None:
                limit = row_top[index - 1] - V_GAP
            value = min(limit, row_top[index - 1] - V_GAP)
        row_top.append(value)
        for node in nodes:
            node.location.y = value

        ordered = sorted(nodes, key=lambda item: item.location.x)
        groups = []
        for node in ordered:
            if (groups
                    and node.location.x
                    <= groups[-1][-1].location.x + width[groups[-1][-1]] + H_GAP):
                groups[-1].append(node)
            else:
                groups.append([node])
        for group in groups:
            if len(group) == len(nodes):
                continue
            own = None
            for node in group:
                for upper in above(node):
                    candidate = upper.location.y - height[upper] - V_GAP
                    own = candidate if own is None else min(own, candidate)
            if own is not None and own > value:
                for node in group:
                    node.location.y = own

    bottom = min(node.location.y - height[node] for node in block)
    return bottom


def _place_stage_block_columns(block, top, outgoing, stage_set, width, height):
    """Place an Indirect branch block in vertical graph layers."""
    columns = {}
    for node in block:
        edge = round(node.location.x + width[node], 3)
        columns.setdefault(edge, []).append(node)
    placed = {}

    for edge in sorted(columns, reverse=True):
        column = columns[edge]
        desired = {}
        for node in column:
            targets = [target for target in outgoing[node]
                       if target in placed]
            if any(target in stage_set for target in outgoing[node]):
                targets.append(None)
            if not targets:
                desired[node] = top
                continue
            values = [top if target is None else placed[target][0]
                      for target in targets]
            desired[node] = min(top, max(values))
        def backbone_rank(node):
            if (node.name.startswith("bmd_texcol")
                    or (node.type == "TEX_IMAGE" and _is_tev_texture(node))):
                return 0
            return 1

        column.sort(key=lambda item: (
            -desired[item], backbone_rank(item), item.name))
        occupied = []
        for node in column:
            y = desired[node]
            node_height = height[node]
            changed = True
            while changed:
                changed = False
                for upper_y, upper_height in occupied:
                    # Keep a vertical gap between nodes in one layer.
                    if (y <= upper_y - upper_height - V_GAP
                            or upper_y <= y - node_height - V_GAP):
                        continue
                    y = upper_y - upper_height - V_GAP
                    changed = True
            node.location.y = y
            placed[node] = (y, node_height)
            occupied.append((y, node_height))

    bottom = min(node.location.y - height[node] for node in block)
    return bottom


def _is_indirect_layout_node(node):
    return (node.get(ANIM_PROP) == "indirect"
            or node.get("bmd_indirect_map_source")
            or node.get("bmd_indirect_map_slot") is not None
            or node.get("bmd_indirect_slot") is not None
            or node.get("bmd_indirect_stage") is not None
            or node.name.startswith("bmd_indirect_"))


def _place_stage_block(block, top, outgoing, stage_set, width, height):
    """Place a stage branch block, using graph columns for Indirect."""
    if any(_is_indirect_layout_node(node) for node in block):
        return _place_stage_block_columns(
            block, top, outgoing, stage_set, width, height)
    return _place_stage_block_rows(
        block, top, outgoing, stage_set, width, height)


def _stage_layout_index(stage, fallback=0):
    try:
        return int(stage.get("bmd_tev_index", fallback))
    except (TypeError, ValueError):
        return int(fallback)


def _layout_stage_blocks(stage_nodes, stage_set, upstream, outgoing,
                         width, height):
    """Stack the branches of every TEV stage under one another.

    Inside a block every node is placed one node-width plus ``H_GAP`` to the
    left of the node it feeds, so a chain reads left-to-right with the same
    spacing everywhere.  The "Texture to TEV" conversion is a normal node in
    that chain, not extra space reserved inside the texture slot.
    """
    blocks = {}
    for node, (distance, index) in upstream.items():
        blocks.setdefault(index, []).append(node)

    # Every block is laid out against the same right edge (the first stage),
    # so the blocks line up instead of stepping to the right with their stage.
    base = stage_nodes[0].location.x

    # The first block starts on the stage row itself; the next one is counted
    # from the bottom of the previous block.  Blocks keep their real TEV Stage
    # index so muted/removed Stages never renumber the TEV frames.
    top = 0.0
    for position, stage in enumerate(stage_nodes):
        index = _stage_layout_index(stage, position)
        block = blocks.get(index)
        if not block:
            continue
        block_set = set(block)
        by_distance = {}
        for node in block:
            by_distance.setdefault(upstream[node][0], []).append(node)

        for distance in range(1, max(by_distance) + 1):
            for node in by_distance.get(distance, ()):
                consumers = [target.location.x for target in outgoing[node]
                             if target in block_set]
                if any(target in stage_set for target in outgoing[node]):
                    consumers.append(base)
                x = (min(consumers) - width[node] - H_GAP if consumers
                     else base - width[node] - H_GAP)
                node.location.x = x

        bottom = _place_stage_block(block, top, outgoing, stage_set,
                                    width, height)
        top = bottom - STAGE_BLOCK_GAP


def _layout_downstream_rows(nodes, order, incoming, outgoing, stage_set,
                            upstream, height):
    """Pack the stages and everything after them into columns below the row."""
    rest = [node for node in nodes if node not in upstream]
    columns = {}
    for node in rest:
        columns.setdefault(round(node.location.x), []).append(node)
    ordered = [columns[key] for key in sorted(columns)]
    for column in ordered:
        column.sort(key=lambda item: (-item.location.y, order[item]))

    targets = {node: 0.0 for node in rest}
    for _ in range(8):
        for column in ordered:
            column.sort(key=lambda item: (targets[item], order[item]))
            _place_layer(column, targets, height, V_GAP, stage_set)
        for node in rest:
            if node in stage_set:
                targets[node] = 0.0
                continue
            neighbours = [item for item in (outgoing[node] or incoming[node])
                          if item in targets]
            if neighbours:
                targets[node] = (sum(item.location.y for item in neighbours)
                                 / len(neighbours))


def _place_output_chain(nodes, order, incoming, outgoing, topological,
                        stage_set, upstream, width, height):
    """Place every node after the TEV stages to the right of the stage row.

    Only the output side is touched; the stage blocks themselves are left
    exactly where the import put them.
    """
    downstream = [node for node in topological
                  if node not in stage_set and node not in upstream]
    downstream_set = set(downstream)
    for node in downstream:
        node.location.x = 0.0
    # A constant blend factor (ZERO / INVDSTALPHA) detaches the source chain
    # from the TEV stages.  Start such roots after the stage row instead of
    # leaving them at x = 0.
    base_x = (max((node.location.x + width[node] for node in stage_set),
                  default=0.0) + H_GAP)
    for node in downstream:
        if not incoming[node]:
            node.location.x = base_x
    for node in topological:
        for target in outgoing[node]:
            if target not in downstream_set:
                continue
            needed = node.location.x + width[node] + H_GAP
            if node in stage_set or node not in downstream_set:
                # Even if a muted Stage lets the output chain consume an
                # earlier Stage, every node after the Stage row stays to the
                # right of the whole row (never between or above Stages).
                needed = max(needed, base_x)
            if target.location.x < needed:
                target.location.x = needed
    for node in downstream:
        if incoming[node]:
            continue
        targets = [target for target in outgoing[node]
                   if target in downstream_set]
        if targets:
            node.location.x = max(
                base_x,
                min(item.location.x for item in targets)
                - width[node] - H_GAP)

    _layout_downstream_rows(nodes, order, incoming, outgoing, stage_set,
                            upstream, height)
    # Additive/multiply previews put two shaders beside the Add node; keep
    # them stacked instead of overlapping each other.
    _resolve_overlaps([node for node in nodes if node not in upstream])


FRAME_PAD_X = 30.0
FRAME_PAD_TOP = 70.0


_BLOCK_FRAME_PROPS = ("bmd_tev_frame", "bmd_indirect_frame")


def _is_block_frame(node):
    return (node is not None and node.type == "FRAME"
            and any(node.get(prop) is not None
                    for prop in _BLOCK_FRAME_PROPS))


def _detach_tev_frames(tree):
    """Unparent the children of the TEV/Indirect frames, keeping positions."""
    mapping = {}
    for frame in [node for node in tree.nodes if _is_block_frame(node)]:
        mapping[frame] = [node for node in tree.nodes if node.parent == frame]
        for node in mapping[frame]:
            node.parent = None
    return mapping


def _reattach_tev_frames(mapping):
    for frame, nodes in mapping.items():
        for node in nodes:
            node.parent = frame


def _update_block_frames(tree, blocks, frame_prop, name_prefix,
                         label_prefix):
    """Wrap blocks in owned frames named/labeled from *frame_prop*."""
    frames = {}
    for node in list(tree.nodes):
        if node.type == "FRAME" and node.get(frame_prop) is not None:
            frames[int(node.get(frame_prop))] = node
    for frame in frames.values():
        for node in [child for child in tree.nodes if child.parent == frame]:
            node.parent = None

    for index, frame in list(frames.items()):
        if index not in blocks or not blocks[index]:
            tree.nodes.remove(frame)
            del frames[index]

    for index, nodes in blocks.items():
        if not nodes:
            continue
        frame = frames.get(index)
        if frame is None:
            frame = tree.nodes.new("NodeFrame")
            frame.name = f"{name_prefix}{index}"
            frame[frame_prop] = int(index)
            frame.label_size = 24
        frame.label = f"{label_prefix}{index}"
        left = min(node.location.x for node in nodes)
        top = max(node.location.y for node in nodes)
        # Park the frame above-left of the block first: parenting keeps the
        # node in place, so the frame must already sit where it belongs.
        frame.location = (left - FRAME_PAD_X, top + FRAME_PAD_TOP)
        for node in nodes:
            if node.parent is not frame:
                if node.parent is not None:
                    node.parent = None
                node.parent = frame


def _update_tev_frames(tree, upstream):
    """Wrap every TEV stage block in a frame labelled ``TEV<n>``."""
    blocks = {}
    for node, (_distance, index) in upstream.items():
        blocks.setdefault(index, []).append(node)
    _update_block_frames(tree, blocks, "bmd_tev_frame",
                         "bmd_tev_frame", "TEV")


def _update_indirect_frames(tree, blocks):
    """Wrap every shared Indirect stage block in an ``Indirect<n>`` frame."""
    _update_block_frames(tree, blocks, "bmd_indirect_frame",
                         "bmd_indirect_frame", "Indirect")


def _indirect_layout_blocks(tree, nodes):
    """Group Indirect-stage nodes into their own blocks/frames.

    The shared Indirect map texture, its UV/texMtx/texGen/Wrap chain and its
    colour conversion belong to the Indirect stage, not to whichever TEV
    Stage happens to be first downstream.  Keeping them in a separate block
    stops them jumping between TEV frames when a context split changes.
    """
    roots = {}
    for node in nodes:
        if node.type != "TEX_IMAGE":
            continue
        raw = node.get("bmd_indirect_stage_slot")
        if (raw is None
                and (node.get("bmd_indirect_map_source")
                     or node.get("bmd_indirect_map_slot") is not None)):
            raw = 0
        if raw is None:
            continue
        try:
            roots[node] = int(raw)
        except (TypeError, ValueError):
            roots[node] = 0
    if not roots:
        return {}, set()

    owner = {}
    for root, slot in roots.items():
        group = set()
        stack = [root]
        while stack:
            current = stack.pop()
            if current in group:
                continue
            group.add(current)
            for socket in current.inputs:
                for link in socket.links:
                    source = link.from_node
                    if source is None or source.type in {"FRAME", "TEX_IMAGE"}:
                        continue
                    if source.get(ANIM_PROP) == "tev_stage":
                        continue
                    if source.name.startswith(("bmd_it", "bmd_indirect_uv")):
                        continue
                    stack.append(source)
        color_output = root.outputs.get("Color")
        if color_output is not None:
            for link in color_output.links:
                target = link.to_node
                if target.name.startswith("bmd_texcol"):
                    group.add(target)
        for node in group:
            previous = owner.get(node)
            if previous is None or slot < previous:
                owner[node] = slot

    blocks = {}
    for node, slot in owner.items():
        blocks.setdefault(slot, []).append(node)
    return blocks, set(owner)


def _layout_with_stages(tree, nodes, order, incoming, outgoing, topological,
                        stage_nodes, stage_set, width, height):
    """TEV layout: one stage row on top, one input block per stage below it."""
    cursor = 0.0
    for stage in stage_nodes:
        stage.location.x = cursor
        stage.location.y = 0.0
        cursor += STAGE_ROW_GAP

    # Longest path to each stage decides both the column of a node and the
    # block it belongs to (the first stage it reaches).
    distances = {node: {} for node in nodes}
    for position, stage in enumerate(stage_nodes):
        stage_index = _stage_layout_index(stage, position)
        distances[stage][stage_index] = 0
    for node in reversed(topological):
        if node in stage_set:
            continue
        for target in outgoing[node]:
            for index, distance in distances[target].items():
                distances[node][index] = max(
                    distances[node].get(index, -1), distance + 1)

    indirect_blocks, indirect_nodes = _indirect_layout_blocks(tree, nodes)
    upstream = {}
    for node in nodes:
        if (node in stage_set or node in indirect_nodes
                or not distances[node]):
            continue
        index = min(distances[node],
                    key=lambda item: (distances[node][item], item))
        upstream[node] = (distances[node][index], index)

    output_upstream = dict(upstream)
    for node in indirect_nodes:
        output_upstream.setdefault(node, (0, -1))

    _place_output_chain(nodes, order, incoming, outgoing, topological,
                        stage_set, output_upstream, width, height)
    _layout_stage_blocks(stage_nodes, stage_set, upstream, outgoing,
                         width, height)

    base = stage_nodes[0].location.x
    stage_index_of = {
        node: _stage_layout_index(node, position)
        for position, node in enumerate(stage_nodes)}
    stage_number_to_index = {
        stage_index: stage_index for stage_index in stage_index_of.values()}
    placed_indirect = {}
    placed_indirect_ranges = []
    for slot in sorted(indirect_blocks):
        block = list(indirect_blocks[slot])
        if not block:
            continue
        block_set = set(block)
        # First TEV block that consumes this Indirect block.
        used = set()
        queue = list(block)
        visited = set(block)
        while queue:
            current = queue.pop()
            for target in outgoing[current]:
                if target in upstream:
                    used.add(upstream[target][1])
                elif target in stage_set:
                    used.add(stage_index_of.get(target, 0))
                elif target in block_set or target in indirect_nodes:
                    if target not in visited and target not in stage_set:
                        visited.add(target)
                        queue.append(target)
        for block_node in block:
            raw_users = block_node.get("bmd_indirect_tev_stages")
            if not raw_users:
                continue
            for part in str(raw_users).split(","):
                part = part.strip()
                if part.isdigit() and int(part) in stage_number_to_index:
                    used.add(stage_number_to_index[int(part)])
        connected = set(used) if used else {
            min(stage_index_of.values(), default=0)}
        target_index = min(connected)
        target_nodes = [node for node, (_d, index) in upstream.items()
                        if index == target_index]
        connected_bounds = []
        for block_index in sorted(connected):
            nodes_of_block = [node for node, (_d, index) in upstream.items()
                              if index == block_index]
            if not nodes_of_block:
                continue
            left = min(node.location.x for node in nodes_of_block)
            right = max(node.location.x + width[node]
                        for node in nodes_of_block)
            connected_bounds.append((right - left, left))
        if target_nodes:
            target_top = max(node.location.y for node in target_nodes)
        else:
            target_top = 0.0
        if connected_bounds:
            # Anchor the right edge of the Indirect block to the left edge of
            # the widest connected TEV Stage block.
            target_left = max(connected_bounds, key=lambda item: item[0])[1]
        else:
            target_left = base
        # Longest path inside this block before it leaves to a TEV node.
        out_dist = {}
        for node in reversed(topological):
            if node not in block_set:
                continue
            outs = outgoing[node]
            outside = any(target not in block_set for target in outs)
            inside = [out_dist[target] + 1 for target in outs
                      if target in block_set and target in out_dist]
            values = ([0] if outside else []) + inside
            out_dist[node] = max(values) if values else 0
        levels = {}
        for node, distance in out_dist.items():
            levels.setdefault(distance, []).append(node)
        placed = set()
        for distance in sorted(levels):
            for node in sorted(levels[distance], key=lambda item: order[item]):
                consumers = [target.location.x for target in outgoing[node]
                             if target not in block_set or target in placed]
                if consumers:
                    node.location.x = (min(consumers) - width[node] - H_GAP)
                else:
                    node.location.x = base - width[node] - H_GAP
                placed.add(node)
        bottom = _place_stage_block_columns(
            block, target_top, outgoing, stage_set, width, height)
        top = max(node.location.y for node in block)
        boundary = target_left
        for p_left, _p_right, p_top, p_bottom in placed_indirect_ranges:
            if (top > p_bottom - STAGE_BLOCK_GAP
                    and p_top > bottom - STAGE_BLOCK_GAP):
                boundary = min(boundary, p_left)
        max_right = max(node.location.x + width[node] for node in block)
        shift = (boundary - STAGE_BLOCK_GAP) - max_right
        for node in block:
            node.location.x += shift
        left = min(node.location.x for node in block)
        right = max(node.location.x + width[node] for node in block)
        placed_indirect_ranges.append((left, right, top, bottom))
        placed_indirect[slot] = block

    _place_texture_recovery(nodes, tree)

    # Keep the first TEV Stage as the anchor.  Adding nodes on the input side may
    # extend the graph to the left (negative X); output-side nodes extend to
    # the right.  Do not normalise to the leftmost node or every added branch
    # would move the stage row.
    anchor = stage_nodes[0].location.x
    if anchor:
        for node in nodes:
            node.location.x -= anchor

    _update_tev_frames(tree, upstream)
    _update_indirect_frames(tree, placed_indirect)


def _graph_data(tree):
    """Nodes, draw order and the two adjacency maps of a node tree."""
    nodes = [node for node in tree.nodes if node.type != "FRAME"]
    order = {node: index for index, node in enumerate(nodes)}
    incoming = {node: [] for node in nodes}
    outgoing = {node: [] for node in nodes}
    seen = set()
    for link in tree.links:
        first, second = link.from_node, link.to_node
        if first == second or (first, second) in seen:
            continue
        seen.add((first, second))
        outgoing[first].append(second)
        incoming[second].append(first)

    indegree = {node: len(incoming[node]) for node in nodes}
    queue = sorted((node for node in nodes if indegree[node] == 0),
                   key=lambda item: order[item])
    topological = []
    while queue:
        node = queue.pop(0)
        topological.append(node)
        for target in outgoing[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
        queue.sort(key=lambda item: order[item])
    for node in nodes:
        if node not in topological:
            topological.append(node)
    return nodes, order, incoming, outgoing, topological


def _layout_tail(tree):
    """Re-place the output chain after a Render Mode switch.

    The stage blocks are not touched; only the nodes downstream of the stages
    are packed again, so a rebuilt BSDF/linear/additive node stays in the chain
    instead of landing at an old default position far to the left.
    """
    frames = _detach_tev_frames(tree)
    nodes, order, incoming, outgoing, topological = _graph_data(tree)
    if not nodes:
        return
    stage_nodes = sorted(
        (node for node in nodes
         if node.get("bmd_anim_role") == "tev_stage"),
        key=lambda item: int(item.get("bmd_tev_index", 0)))
    if not stage_nodes:
        _reattach_tev_frames(frames)
        return
    stage_set = set(stage_nodes)
    upstream = _ancestors(stage_set, incoming)
    width = {node: _node_extent(node)[0] for node in nodes}
    height = {node: _node_extent(node)[1] for node in nodes}
    _place_output_chain(nodes, order, incoming, outgoing, topological,
                        stage_set, upstream, width, height)
    _reattach_tev_frames(frames)


def _ancestors(stage_set, incoming):
    """Every node that feeds a TEV stage (its block), stages excluded."""
    found = set()
    stack = list(stage_set)
    while stack:
        node = stack.pop()
        for source in incoming.get(node, ()):
            if source in stage_set or source in found:
                continue
            found.add(source)
            stack.append(source)
    return found


def _layout_group_tree(nodes, incoming, outgoing, topological, width, height):
    """One block for a node group: same rows and gaps as a stage block."""
    sink = next((node for node in nodes if node.type == "GROUP_OUTPUT"), None)
    if sink is None:
        endings = [node for node in nodes if not outgoing[node]]
        sink = endings[0] if endings else None
    if sink is None:
        return

    sink.location.x = 0.0
    sink.location.y = 0.0
    placed = {sink}
    for node in reversed(topological):
        if node == sink:
            continue
        consumers = [target.location.x for target in outgoing[node]
                     if target in placed]
        if consumers:
            node.location.x = min(consumers) - width[node] - H_GAP
        else:
            node.location.x = (min(item.location.x for item in placed)
                               - width[node] - H_GAP)
        placed.add(node)

    # Group Input and Output wrap the block from outside: Input sits one gap
    # left of it, Output one gap right of it, so the group reads as
    # input | block | output instead of Input being packed into the block.
    source = next((node for node in nodes if node.type == "GROUP_INPUT"), None)
    block = [node for node in nodes if node is not sink and node is not source]
    if block:
        _place_stage_block(block, 0.0, outgoing, {sink}, width, height)
        left = min(node.location.x for node in block)
    else:
        left = sink.location.x
    if source is not None:
        source.location.x = left - width[source] - H_GAP
        source.location.y = 0.0
        left = min(left, source.location.x)
    if left:
        for node in nodes:
            node.location.x -= left


def _layout_tree(tree):
    """Lay a node tree out left-to-right.

    A TEV material is one compact stage row with a block of input branches per
    stage below it; every other tree (a node group) is a single block built the
    same way.
    """
    _detach_tev_frames(tree)
    nodes, order, incoming, outgoing, topological = _graph_data(tree)
    if not nodes:
        return

    width = {node: _node_extent(node)[0] for node in nodes}
    height = {node: _node_extent(node)[1] for node in nodes}

    stage_nodes = sorted(
        (node for node in nodes
         if node.get("bmd_anim_role") == "tev_stage"),
        key=lambda item: int(item.get("bmd_tev_index", 0)))
    if stage_nodes:
        _layout_with_stages(tree, nodes, order, incoming, outgoing,
                            topological, stage_nodes, set(stage_nodes),
                            width, height)
    else:
        _layout_group_tree(nodes, incoming, outgoing, topological,
                           width, height)


def layout_material_tree(material):
    """Recompute every top-level node position for an imported material."""
    tree = getattr(material, "node_tree", None) if material is not None else None
    if tree is None:
        return
    _layout_tree(tree)


def _node_world_location(node):
    x, y = float(node.location.x), float(node.location.y)
    parent = getattr(node, "parent", None)
    while parent is not None:
        x += float(parent.location.x)
        y += float(parent.location.y)
        parent = getattr(parent, "parent", None)
    return x, y


def _set_node_world_location(node, x, y):
    lx, ly = float(x), float(y)
    parent = getattr(node, "parent", None)
    while parent is not None:
        lx -= float(parent.location.x)
        ly -= float(parent.location.y)
        parent = getattr(parent, "parent", None)
    node.location = (lx, ly)


def _snapshot_tree_positions(tree):
    snapshot = {}
    for node in tree.nodes:
        try:
            snapshot[node.as_pointer()] = (
                node.name, _node_world_location(node))
        except (ReferenceError, RuntimeError):
            continue
    return snapshot


def _is_texgen_layout_node_name(name):
    if name.startswith(("bmd_uv_tex", "bmd_btk_tex", "bmd_wrap_tex",
                        "bmd_indirect_uv")):
        return True
    return ("_texgen" in name and name.startswith(
        ("bmd_pos_", "bmd_normal_", "bmd_binormal_", "bmd_tangent_")))


def _place_new_nodes_in_columns(tree, new_nodes):
    """Place newly created UV/texgen nodes in free slots of existing columns."""
    new_nodes = [node for node in new_nodes if node.type != "FRAME"]
    if not new_nodes:
        return
    new_set = set(new_nodes)
    occupied = []
    existing = [node for node in tree.nodes
                if node not in new_set and node.type != "FRAME"]
    for node in existing:
        x, y = _node_world_location(node)
        width, height = _node_extent(node)
        occupied.append((x, y, width, height))
    links = list(tree.links)
    incoming = {node: [] for node in new_nodes}
    outgoing = {node: [] for node in new_nodes}
    for link in links:
        first, second = link.from_node, link.to_node
        if second in new_set and first.type != "FRAME":
            incoming[second].append(first)
        if first in new_set and second.type != "FRAME":
            outgoing[first].append(second)
    order = {node: index for index, node in
             enumerate(_graph_data(tree)[4])}
    for node in sorted(new_nodes, key=lambda item: order.get(item, 0),
                       reverse=True):
        width, height = _node_extent(node)
        consumers = [target for target in outgoing[node]
                     if target.type != "FRAME"]
        producers = [source for source in incoming[node]
                     if source not in new_set]
        if consumers:
            positions = [(target, *_node_world_location(target))
                         for target in consumers]
            desired_x = min(x for _t, x, _y in positions) - width - H_GAP
            desired_y = max(y for _t, _x, y in positions)
        elif producers:
            positions = [(source, *_node_world_location(source))
                         for source in producers]
            desired_x = max(x + _node_extent(source)[0]
                            for source, x, _y in positions) + H_GAP
            desired_y = max(y for _s, _x, y in positions)
        else:
            if existing:
                xs = [x + w for x, _y, w, _h in occupied]
                ys = [y for _x, y, _w, _h in occupied]
                desired_x = max(xs) + H_GAP
                desired_y = max(ys)
            else:
                desired_x = 0.0
                desired_y = 0.0
            positions = []
        x, y = desired_x, desired_y
        for _ in range(256):
            collision = None
            for ox, oy, ow, oh in occupied:
                if x >= ox + ow or ox >= x + width:
                    continue
                if y <= oy - oh or oy <= y - height:
                    continue
                collision = oy - oh
                break
            if collision is None:
                break
            y = collision - V_GAP
        anchor_frame = None
        for target, _x, _y in positions:
            parent = target.parent
            if parent is not None and parent.type == "FRAME":
                anchor_frame = parent
                break
        if anchor_frame is not None:
            if node.parent is not anchor_frame:
                if node.parent is not None:
                    node.parent = None
                node.location = (x, y)
                node.parent = anchor_frame
            else:
                _set_node_world_location(node, x, y)
        elif node.parent is not None:
            _set_node_world_location(node, x, y)
        else:
            node.location = (x, y)
        occupied.append((x, y, width, height))


def _restore_and_place_new_nodes(tree, snapshot):
    new_nodes = []
    for node in list(tree.nodes):
        try:
            pointer = node.as_pointer()
        except (ReferenceError, RuntimeError):
            continue
        entry = snapshot.get(pointer)
        if entry is None:
            new_nodes.append(node)
            continue
        _name, (x, y) = entry
        current = _node_world_location(node)
        if (abs(current[0] - x) > 1e-4
                or abs(current[1] - y) > 1e-4):
            _set_node_world_location(node, x, y)
    if new_nodes:
        _place_new_nodes_in_columns(tree, new_nodes)


def _link(tree, socket, source):
    if socket.is_linked:
        link = socket.links[0]
        if link.from_socket == source:
            return
        tree.links.remove(link)
    tree.links.new(source, socket)


def _unlink(tree, socket):
    for link in list(socket.links):
        tree.links.remove(link)


def _tex_slot(node):
    name = node.name
    if name.startswith("bmd_tex") and name[7:].isdigit():
        return int(name[7:])
    return None


def _texture_chain_slot(node):
    """Chain identity owned by one texture node.

    Canonical material-slot textures use their slot number, additional TEV
    contexts and Indirect-map copies use their own virtual chain slot stored
    on the node.  Every texture node must therefore own an independent
    UV/texMtx/texGen/Wrap chain.
    """
    if node is None:
        return None
    raw = node.get(TEV_CHAIN_SLOT_PROP)
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    slot = _tex_slot(node)
    return int(slot) if slot is not None else None


def _texture_for_chain(tree, chain_slot):
    """Texture node currently owning *chain_slot*, if any."""
    if tree is None or chain_slot is None:
        return None
    try:
        target = int(chain_slot)
    except (TypeError, ValueError):
        return None
    fallback = None
    for node in tree.nodes:
        if node.type != "TEX_IMAGE":
            continue
        chain = _texture_chain_slot(node)
        if chain == target:
            if node.get(TEV_CHAIN_SLOT_PROP) is not None:
                return node
            if fallback is None:
                fallback = node
    return fallback


def _chain_texcoord(tree, chain_slot):
    """Texcoord generator sampled by the texture owning *chain_slot*."""
    node = _texture_for_chain(tree, chain_slot)
    if node is None:
        return None
    raw = node.get(TEV_TEXCOORD_PROP)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _chain_info(tree, data, chain_slot, matrix_index=None):
    """Texgen info for one texture chain, including copied contexts."""
    texcoord = _chain_texcoord(tree, chain_slot)
    want_post = want_slot = None
    if matrix_index is not None:
        try:
            matrix_index = int(matrix_index)
        except (TypeError, ValueError):
            return None
        want_post = bc.btk_is_post(matrix_index)
        want_slot = bc.btk_matrix_slot(matrix_index)
    if texcoord is not None:
        info = _texgen_info(data, texcoord)
        if matrix_index is not None:
            if bool(info.get("matrix_post")) != want_post:
                return None
            if info.get("matrix_index") != want_slot:
                return None
        return info
    try:
        slot = int(chain_slot)
    except (TypeError, ValueError):
        return None
    if not 0 <= slot < 8:
        return None
    info = _slot_info(data, slot, matrix_index)
    if info is not None:
        return info
    # A canonical texture used only by an Indirect lookup has no TEV order.
    try:
        entries = _indirect_stages(data)
    except Exception:
        entries = []
    for entry in entries:
        if int(entry.get("texmap", -1)) != slot:
            continue
        info = _texgen_info(data, int(entry["texcoord"]))
        if matrix_index is not None:
            if bool(info.get("matrix_post")) != want_post:
                continue
            if info.get("matrix_index") != want_slot:
                continue
        return info
    return None


_CHAIN_NODE_PREFIXES = (
    "bmd_uv_tex", "bmd_btk_tex", "bmd_wrap_tex",
    "bmd_pos_texgen", "bmd_normal_texgen",
    "bmd_binormal_texgen", "bmd_tangent_texgen",
)


def _generated_chain_slot(name):
    """Chain id encoded in a generated UV/texMtx/texGen/Wrap node name."""
    for prefix in _CHAIN_NODE_PREFIXES:
        if name.startswith(prefix):
            rest = name[len(prefix):]
            if rest.isdigit():
                return int(rest)
            return None
    return None


def _texture_context_stage(node):
    """TEV stage index that identifies an additional sampling context."""
    if node is None:
        return None
    raw = node.get(TEV_CONTEXT_STAGE_PROP)
    if raw is None:
        sample = node.get(TEV_SAMPLE_ID_PROP)
        if sample is not None:
            try:
                value = int(sample)
            except (TypeError, ValueError):
                value = -1
            if 4000 <= value < 5000:
                raw = value % 128
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _texture_context_key(node):
    """Internal group key and the user-visible label for one context.

    The visible label stays the familiar ``Wrap tex<slot>`` regardless of
    how many context copies exist.  Uniqueness is carried by the node name
    (``bmd_wrap_tex<chain_slot>``) and the node properties, never by the
    displayed label.
    """
    slot = None
    for prop in (TEV_IMAGE_SLOT_PROP, "bmd_indirect_map_slot"):
        raw = node.get(prop)
        if raw is not None:
            try:
                slot = int(raw)
            except (TypeError, ValueError):
                slot = None
            if slot is not None:
                break
    if slot is None:
        slot = _tex_slot(node)
    if slot is None:
        base = node.name.replace(" ", "_")
        return f"tex{base}", f"Wrap tex{base}"
    label = f"Wrap tex{slot}"
    if node.get("bmd_indirect_map_slot") is not None:
        raw_tc = node.get(TEV_TEXCOORD_PROP)
        if raw_tc is not None:
            try:
                texcoord = int(raw_tc)
            except (TypeError, ValueError):
                texcoord = None
        else:
            texcoord = None
        if texcoord is not None:
            return f"tex{slot} Indirect UV{texcoord}", label
        return f"tex{slot} Indirect", label
    chain = _texture_chain_slot(node)
    is_extra_tev = (node.get(TEV_CONTEXT_PROP) is not None
                    and chain is not None and int(chain) != int(slot))
    if is_extra_tev:
        stage = _texture_context_stage(node)
        if stage is not None:
            return f"tex{slot} TEV{stage}", label
        return f"tex{slot} TEV", label
    return f"tex{slot}", label


def _active_texture_chain_slots(tree):
    active = set()
    if tree is None:
        return active
    for node in tree.nodes:
        if node.type != "TEX_IMAGE":
            continue
        chain = _texture_chain_slot(node)
        if chain is not None:
            active.add(int(chain))
    return active


def _uv_is_shared(node):
    """True when one UV Map node feeds more than one texture."""
    return sum(1 for link in node.outputs["UV"].links
               if link.to_node.type == "TEX_IMAGE") > 1


def node_sampler(node):
    """Sampler state cached on a texture node (None when not set yet)."""
    if node is None:
        return None
    wrap_s, wrap_t = node.get("bmd_wrap_s"), node.get("bmd_wrap_t")
    if wrap_s is None or wrap_t is None:
        return None
    return {"wrap_s": int(wrap_s), "wrap_t": int(wrap_t),
            "mag_filter": int(node.get("bmd_mag_filter", 1))}


def set_node_sampler(node, wrap_s, wrap_t, interpolation=None,
                     mag_filter=None):
    """Cache the slot's sampler on the node and apply Blender's equivalent."""
    node["bmd_wrap_s"] = int(wrap_s)
    node["bmd_wrap_t"] = int(wrap_t)
    if mag_filter is not None:
        node["bmd_mag_filter"] = int(mag_filter)
    if interpolation is not None:
        try:
            node.interpolation = interpolation
        except Exception:
            pass


def _material_slot_sampler(material, slot, data=None):
    """Current BMD texture-slot sampler for one material texture slot."""
    if material is None:
        return None
    try:
        slot = max(0, int(slot))
    except (TypeError, ValueError):
        return None
    owner = _material_preview_owner(material)
    if owner is None:
        return None
    try:
        textures = owner.bmd_texture_list
    except Exception:
        return None
    owner_index = None
    raw_map = material.get("bmd_texture_slots")
    if raw_map:
        try:
            mapping = json.loads(raw_map)
            if (isinstance(mapping, list) and slot < len(mapping)
                    and mapping[slot] is not None):
                owner_index = int(mapping[slot])
        except (TypeError, ValueError):
            owner_index = None
    if owner_index is None:
        if data is None:
            data = material_data(material)
        names = (data or {}).get("texNames") or []
        name = names[slot] if 0 <= slot < len(names) else None
        if name:
            for index, item in enumerate(textures):
                if str(getattr(item, "key", "") or
                       getattr(item, "name", "")) == str(name):
                    owner_index = index
                    break
    if (owner_index is not None
            and 0 <= owner_index < len(textures)):
        sampler = bc.slot_sampler(textures[owner_index])
        if sampler:
            return sampler
    image = _material_slot_image(material, slot)
    if image is not None:
        for item in textures:
            if _slot_image(item) == image:
                sampler = bc.slot_sampler(item)
                if sampler:
                    return sampler
    return None


def _node_slot_sampler(node):
    """Authoritative slot sampler for the texture node, if it has one."""
    if node is None:
        return None
    material = material_for_node(node)
    if material is None:
        return None
    slot = _tex_slot(node)
    if slot is None:
        for prop in (TEV_IMAGE_SLOT_PROP, "bmd_indirect_map_slot"):
            raw = node.get(prop)
            if raw is None:
                continue
            slot = _int_slot(raw)
            if slot is not None:
                break
    if slot is None:
        return None
    return _material_slot_sampler(material, slot)


def _wrap_modes(node):
    sampler = node_sampler(node)
    if sampler is None:
        sampler = _node_slot_sampler(node)
    if sampler is None:
        # Orphan/standalone textures (e.g. imported .bti) have no slot;
        # sampler_for_image checks every slot using the image before legacy.
        sampler = bc.sampler_for_image(node.image)
    if sampler is not None:
        return int(sampler.get("wrap_s", 1)), int(sampler.get("wrap_t", 1))
    return 1, 1


def _surface_dither_enabled(material):
    bmd = getattr(material, "bmd", None)
    return bool(bmd.dither) if bmd is not None else True


def _set_surface_method(material, mode):
    try:
        if mode == mat3.RENDER_TRANSLUCENT:
            method = ("DITHERED" if _surface_dither_enabled(material)
                      else "BLENDED")
        elif mode in (mat3.RENDER_ADDITIVE, PREVIEW_SUBTRACT):
            method = "BLENDED"
        else:
            method = "DITHERED"
        material.surface_render_method = method
    except Exception:
        pass


def _preview_uses_translucent_surface(material, data):
    """True when the current preview is the Dithered/Blended surface class."""
    kind = blend_preview_kind(material, data)
    if kind in (PREVIEW_REPLACE, PREVIEW_BLEND):
        return True
    if kind in (PREVIEW_ADDITIVE, PREVIEW_SUBTRACT):
        return False
    alpha_kind, _ = mat3.classify_alpha(data)
    if alpha_kind != mat3.RENDER_TRANSLUCENT:
        return False
    return not has_tev_graph(material) or mat3.blend_uses_alpha(data)


def apply_material_dither(material):
    """Switch one blended preview between Dithered and Blended."""
    if material is None:
        return
    data = material_data(material) or {}
    blend = _material_blend(material)
    if blend is not None:
        data = dict(data)
        data["blend"] = list(blend)
    if not _preview_uses_translucent_surface(material, data):
        return
    try:
        material.surface_render_method = (
            "DITHERED" if _surface_dither_enabled(material) else "BLENDED")
    except Exception:
        pass


def main_texture_node(material):
    """The lowest numbered ``bmd_tex<N>`` node of *material*."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return None
    nodes = [node for node in tree.nodes
             if node.type == "TEX_IMAGE" and _tex_slot(node) is not None]
    if not nodes:
        return None
    return min(nodes, key=_tex_slot)


def color_attribute_name(material, owner=None, channel=None):
    """Colour attribute used by the meshes of *material*.

    ``channel`` prefers ``Col0``/``Col1`` when that GX color channel is
    selected.  Returns an empty name when no mesh has a colour attribute: the
    Color Attribute node then shows an empty field instead of a missing layer.
    """
    preferred = f"Col{int(channel)}" if channel is not None else ""
    fallback = ""
    for mesh in bc.material_meshes(material, owner):
        attributes = getattr(mesh, "color_attributes", None)
        if attributes is None:
            continue
        for attribute in attributes:
            if attribute.domain not in {"CORNER", "POINT"}:
                continue
            if preferred and attribute.name == preferred:
                return attribute.name
            if not fallback:
                fallback = attribute.name
    return fallback


def material_for_node(node):
    """Material that owns the shader tree of *node*, if any."""
    tree = getattr(node, "id_data", None)
    if tree is None:
        return None
    owner = getattr(tree, "id_data", None)
    if isinstance(owner, bpy.types.Material):
        return owner
    for material in bpy.data.materials:
        if material.node_tree == tree:
            return material
    return None


def _mixed_wrap_extension(wrap_s, wrap_t):
    """Image Texture extension for mixed S/T wrap modes."""
    if wrap_s == 1 or wrap_t == 1:
        return "REPEAT"
    if wrap_s == 2 or wrap_t == 2:
        return "MIRROR"
    return "EXTEND"


def _set_wrap_math(node, mode, extension):
    """Configure one axis of the mixed-wrap coordinate group."""
    if mode == 1:
        # The sampler's REPEAT extension already wraps this axis.  Keep the
        # coordinate untouched so filtering and mip derivatives stay correct;
        # pre-fracturing it here was what produced seams at tile edges.
        node.operation = "ADD"
        node.inputs[1].default_value = 0.0
        node.use_clamp = False
    elif mode == 2 and extension != "MIRROR":
        node.operation = "PINGPONG"
        node.inputs[1].default_value = 1.0
        node.use_clamp = False
    else:
        # Clamp and mirror-with-MIRROR are identity here; the Clamp node
        # below handles the edge inset without rescaling the interior.
        node.operation = "ADD"
        node.inputs[1].default_value = 0.0
        node.use_clamp = False


def _set_wrap_clamp(group, axis, component, mode, extension, inset):
    """Clamp a wrapped axis to [inset, 1-inset] on both ends."""
    wrap_node = group.nodes.get(f"Wrap {axis}")
    combine = group.nodes.get("Combine UV")
    clamp_node = group.nodes.get(f"Clamp {axis}")
    if wrap_node is None or combine is None or clamp_node is None:
        return
    apply_clamp = mode == 0 or (mode == 2 and extension != "MIRROR")
    if apply_clamp:
        clamp_node.inputs["Min"].default_value = inset
        clamp_node.inputs["Max"].default_value = max(inset, 1.0 - inset)
        group.links.new(wrap_node.outputs[0], clamp_node.inputs["Value"])
        group.links.new(clamp_node.outputs[0], combine.inputs[component])
    else:
        # Repeat/mirror-sampler axes must keep their raw coordinate.
        group.links.new(wrap_node.outputs[0], combine.inputs[component])


def _ensure_wrap_group(material, slot, wrap_s, wrap_t, image=None,
                       name_key=None):
    """Group holding the per-axis GX wrap maths for one texture."""
    if material is None:
        return None
    if name_key is None:
        name_key = f"tex{slot}"
    name = f"BMD Wrap {material.name} {name_key}"
    group = bpy.data.node_groups.get(name)
    if group is None:
        group = bpy.data.node_groups.new(name, "ShaderNodeTree")
        group["bmd_wrap_owner"] = material.name
        try:
            group["bmd_wrap_slot"] = int(slot)
        except (TypeError, ValueError):
            group["bmd_wrap_slot"] = -1
        interface = getattr(group, "interface", None)
        if interface is not None:
            interface.new_socket("UV", in_out="INPUT",
                                 socket_type="NodeSocketVector")
            interface.new_socket("UV", in_out="OUTPUT",
                                 socket_type="NodeSocketVector")
        else:  # Blender < 4.0
            group.inputs.new("NodeSocketVector", "UV")
            group.outputs.new("NodeSocketVector", "UV")

        node_in = group.nodes.new("NodeGroupInput")
        node_out = group.nodes.new("NodeGroupOutput")
        separate = group.nodes.new("ShaderNodeSeparateXYZ")
        _hide_node_options(separate)
        separate.name = "Separate UV"
        combine = group.nodes.new("ShaderNodeCombineXYZ")
        combine.name = "Combine UV"
        group.links.new(node_in.outputs["UV"], separate.inputs["Vector"])
        for axis, component in (("S", "X"), ("T", "Y")):
            wrap_node = group.nodes.new("ShaderNodeMath")
            _hide_node_options(wrap_node)
            wrap_node.name = f"Wrap {axis}"
            clamp_node = group.nodes.new("ShaderNodeClamp")
            clamp_node.name = f"Clamp {axis}"
            group.links.new(separate.outputs[component], wrap_node.inputs[0])
            group.links.new(wrap_node.outputs[0], clamp_node.inputs["Value"])
            group.links.new(clamp_node.outputs[0], combine.inputs[component])
        combine.inputs["Z"].default_value = 0.0
        group.links.new(combine.outputs["Vector"], node_out.inputs["UV"])
        _layout_tree(group)
        _hide_group_options(group)
    else:
        # A group without the current Wrap/Clamp nodes is an old saved preview;
        # leave it untouched and let Rebuild Material replace it.
        if (group.nodes.get("Combine UV") is None
                or group.nodes.get("Separate UV") is None
                or any(group.nodes.get(f"Wrap {axis}") is None
                       for axis in ("S", "T"))
                or any(group.nodes.get(f"Clamp {axis}") is None
                       for axis in ("S", "T"))
                or any(node.name.startswith("Inset ")
                       for node in group.nodes)):
            return group

    extension = _mixed_wrap_extension(wrap_s, wrap_t)
    width = height = 0
    try:
        if image is not None:
            width, height = image.size
    except Exception:
        width = height = 0
    inset_s = 0.5 / width if width else 0.0005
    inset_t = 0.5 / height if height else 0.0005
    for axis, component, mode, inset in (
            ("S", "X", wrap_s, inset_s),
            ("T", "Y", wrap_t, inset_t)):
        node = group.nodes.get(f"Wrap {axis}")
        if node is not None:
            _set_wrap_math(node, mode, extension)
        _set_wrap_clamp(group, axis, component, mode, extension, inset)
    return group


def _current_texture_source(node, wrap_node=None):
    if node.inputs["Vector"].is_linked:
        link = node.inputs["Vector"].links[0]
        if link.from_node != wrap_node:
            return link.from_socket
    if wrap_node is not None and wrap_node.inputs["UV"].is_linked:
        return wrap_node.inputs["UV"].links[0].from_socket
    return None


def _abs_xy(node):
    """Node position in the editor, frames included."""
    x, y = node.location.x, node.location.y
    parent = node.parent
    while parent is not None:
        x += parent.location.x
        y += parent.location.y
        parent = parent.parent
    return x, y


def _upstream_chain(node):
    """Every node feeding *node*, itself included."""
    found = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in found:
            continue
        found.add(current)
        for socket in current.inputs:
            for link in socket.links:
                if link.from_node not in found:
                    stack.append(link.from_node)
    return found


def _uv_chain_entry(texture_node):
    """Leftmost node in the texture's Vector chain (before the texture)."""
    node = texture_node
    seen = set()
    while node is not None and node not in seen:
        seen.add(node)
        link = None
        for socket in node.inputs:
            if socket.name in {"Vector", "UV", "Color"} and socket.is_linked:
                link = socket.links[0]
                break
        if link is None:
            break
        previous = link.from_node
        if previous.type == "UVMAP":
            break
        node = previous
    return node


def _uv_entry_socket(node):
    """Input socket that should receive the UV node."""
    if node is None:
        return None
    for name in ("UV", "Vector"):
        socket = node.inputs.get(name)
        if socket is not None:
            return socket
    for socket in node.inputs:
        if socket.type == "VECTOR":
            return socket
    return None


def _place_uv_node(uv, texture_node):
    """Put a UV Map node left of the texture's current Vector chain."""
    consumer = _uv_chain_entry(texture_node) or texture_node
    frame = consumer.parent
    uv.parent = frame
    uv.location = (consumer.location.x - _node_extent(uv)[0] - H_GAP,
                   consumer.location.y)


def _align_wrap_chain(texture_node, wrap_node, source):
    """Shift the branch left of *source* so the node gaps stay ``H_GAP``."""
    if source is None or not hasattr(source, "node"):
        return
    producer = source.node
    width = _node_extent(producer)[0]
    edge = _abs_xy(wrap_node if wrap_node is not None else texture_node)[0]
    delta = edge - H_GAP - (_abs_xy(producer)[0] + width)
    if abs(delta) < 0.5:
        return
    for node in _upstream_chain(producer):
        node.location.x += delta


def apply_wrap_to_node(node, wrap_s, wrap_t, material=None):
    """Apply the GX per-axis wrap (0 clamp, 1 repeat, 2 mirror) to *node*."""
    tree = node.id_data
    if material is None:
        material = material_for_node(node)
    chain_slot = _texture_chain_slot(node)
    if chain_slot is not None:
        suffix = chain_slot
    else:
        suffix = node.name.replace(" ", "_")
    context_key, wrap_label = _texture_context_key(node)
    wrap_name = f"bmd_wrap_tex{suffix}"
    wrap_node = tree.nodes.get(wrap_name)
    if wrap_node is not None and wrap_node.type != "GROUP":
        tree.nodes.remove(wrap_node)
        wrap_node = None
    if wrap_node is not None:
        owner = wrap_node.get("bmd_wrap_for")
        if owner not in (None, node.name):
            # Never steal another texture's wrap node; fall back to the
            # per-texture name for unregistered/manual nodes.
            wrap_name = f"bmd_wrap_tex{node.name.replace(' ', '_')}"
            wrap_node = tree.nodes.get(wrap_name)
            if wrap_node is not None and wrap_node.type != "GROUP":
                tree.nodes.remove(wrap_node)
                wrap_node = None
            if (wrap_node is not None
                    and wrap_node.get("bmd_wrap_for") not in (None, node.name)):
                wrap_node = None
    source = _current_texture_source(node, wrap_node)

    if wrap_s == wrap_t:
        if source is None:
            uv = _uv_node(tree, material, 0, suffix)
            _place_uv_node(uv, node)
            source = uv.outputs["UV"]
        _link(tree, node.inputs["Vector"], source)
        if wrap_node is not None:
            old_group = wrap_node.node_tree
            tree.nodes.remove(wrap_node)
            if old_group is not None and old_group.users == 0:
                bpy.data.node_groups.remove(old_group)
        _align_wrap_chain(node, None, source)
        node.extension = WRAP_EXT.get(wrap_s, "REPEAT")
        return

    if source is None:
        uv = _uv_node(tree, material, 0, suffix)
        _place_uv_node(uv, node)
        source = uv.outputs["UV"]
    group = _ensure_wrap_group(material, suffix, wrap_s, wrap_t, node.image,
                               name_key=context_key)
    if group is None:
        return
    if wrap_node is None:
        wrap_node = tree.nodes.new("ShaderNodeGroup")
        wrap_node.name = wrap_name
        wrap_node.label = wrap_label
        _hide_node_options(wrap_node)
    if node.parent is not None and wrap_node.parent != node.parent:
        wrap_node.parent = node.parent
    # Same row as the texture, one wrap-width plus one gap to the left.
    wrap_node.location = (node.location.x - _node_extent(wrap_node)[0] - H_GAP,
                          node.location.y)
    wrap_node.node_tree = group
    wrap_node.label = wrap_label
    wrap_node["bmd_wrap_for"] = node.name
    wrap_node["bmd_wrap_slot"] = (int(chain_slot)
                                  if chain_slot is not None else -1)
    _link(tree, wrap_node.inputs["UV"], source)
    _link(tree, node.inputs["Vector"], wrap_node.outputs["UV"])
    _align_wrap_chain(node, wrap_node, source)
    # The sampler must keep REPEAT/MIRROR for the repeat/mirror axis; the
    # clamp axis is limited to the first/last texel centres by a Clamp node.
    node.extension = _mixed_wrap_extension(wrap_s, wrap_t)


def refresh_texture_wrap(node, material=None):
    """Re-apply the cached wrap modes after a texture node's image changes.

    The clamp margins are half a texel, so they depend on the new image size.
    """
    if node is None or getattr(node, "type", None) != "TEX_IMAGE":
        return
    if material is None:
        material = material_for_node(node)
    try:
        wrap_s, wrap_t = _wrap_modes(node)
    except Exception:
        return
    apply_wrap_to_node(node, wrap_s, wrap_t, material)


def texture_node_location(tree, slot):
    """Node position the BMD importer gives ``bmd_tex<N>``."""
    bsdf = next((node for node in tree.nodes
                 if node.type == "BSDF_PRINCIPLED"), None)
    x = bsdf.location.x if bsdf is not None else 800.0
    y = bsdf.location.y if bsdf is not None else 0.0

    return (x - 900.0, y - 320.0 * int(slot))


# ---------------------------------------------------------------------------
# building blocks shared by the importer and the interactive tools
# ---------------------------------------------------------------------------

def ensure_output_bsdf(tree):
    """Create the Material Output / Principled BSDF pair if missing.

    Imported materials already have a calculated layout; only custom/new
    materials get the fixed default positions.  A pair that is re-created after
    an Additive/Replace preview (which removes the BSDF) is placed next to the
    Material Output that is already in the tree, so switching the Render Mode
    back and forth keeps the nodes where they belong.
    """
    bsdf = _node(tree, "BSDF_PRINCIPLED")
    output = _node(tree, "OUTPUT_MATERIAL")
    material = material_for_node(bsdf or output)
    imported = bool(material is not None
                    and material.get("bmd_material"))
    created_bsdf = bsdf is None
    created_output = output is None
    if created_bsdf:
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    if created_output:
        output = tree.nodes.new("ShaderNodeOutputMaterial")
    if created_bsdf:
        home = output.get("bmd_bsdf_home")
        if home is not None and len(home) == 2:
            # The pair was split by an Additive/Replace preview: put the BSDF
            # back exactly where it was, so repeated switches never drift.
            bsdf.location = (home[0], home[1])
        elif not created_output:
            bsdf.location = (output.location.x - 300.0, output.location.y)
        else:
            bsdf.location = (800.0, 0.0)
    elif not imported:
        bsdf.location = (800.0, 0.0)

    if created_output:
        output.location = ((bsdf.location.x + 300.0, bsdf.location.y)
                           if not created_bsdf else (1100.0, 0.0))
    elif not imported:
        output.location = (1100.0, 0.0)

    if not output.inputs["Surface"].is_linked:
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    for socket, value in (("Roughness", 1.0), ("Specular IOR Level", 0.0),
                          ("Specular", 0.0)):
        if socket in bsdf.inputs:
            bsdf.inputs[socket].default_value = value

    return output, bsdf


def ensure_texture_node(material, slot, image=None, uv_index=None,
                        attach_uv=False, link_base=False, sampler=None):
    """Create/update the material's ``bmd_tex<N>`` node.

    *image* may be ``None``: the node is created empty so a texture assigned
    later fills it in.  With *attach_uv* the node gets a UV Map link and the
    GX per-axis wrap chain; otherwise the matching extension and interpolation
    are derived from the sampler wrap/filter values.
    *sampler* is the TEX1 entry's sampler state (wrap/filter); the node keeps
    its own copy so the image can be swapped without losing it.
    """
    tree = tree_of(material)
    if tree is None:
        return None
    slot = 0 if slot is None else max(0, int(slot))
    name = f"bmd_tex{slot}"

    node = tree.nodes.get(name)
    if node is not None and node.type != "TEX_IMAGE":
        tree.nodes.remove(node)
        node = None

    if node is None:
        node = tree.nodes.new("ShaderNodeTexImage")
        node.name = name
        node.location = texture_node_location(tree, slot)
    node.label = f"tex{slot}"
    try:
        node.width = 240.0
    except Exception:
        pass

    if image is not None and node.image != image:
        node.image = image
    if sampler is None:
        sampler = node_sampler(node)
    if sampler is None:
        sampler = _material_slot_sampler(material, slot)
    if sampler is None:
        sampler = bc.sampler_for_image(node.image)
    wrap_s = int(sampler["wrap_s"]) if sampler else 1
    wrap_t = int(sampler["wrap_t"]) if sampler else 1
    mag = int(sampler.get("mag_filter", 1)) if sampler else 1
    if node.image is not None:
        try:
            node.interpolation = bc.image_interpolation(mag)
        except Exception:
            pass

    if attach_uv:
        uv = tree.nodes.get(f"bmd_uv_tex{slot}")
        if uv is not None and uv.type != "UVMAP":
            tree.nodes.remove(uv)
            uv = None
        if uv is None:
            linked_uv = None
            if node.inputs["Vector"].is_linked:
                link = node.inputs["Vector"].links[0]
                if link.from_node.type == "UVMAP":
                    linked_uv = link.from_node
            if (linked_uv is not None and not _uv_is_shared(linked_uv)
                    and linked_uv.get("bmd_tex_slot") in (None, slot)):
                uv = linked_uv
                uv.name = f"bmd_uv_tex{slot}"
                uv["bmd_tex_slot"] = slot
            else:
                uv = tree.nodes.new("ShaderNodeUVMap")
                uv.name = f"bmd_uv_tex{slot}"
                uv["bmd_tex_slot"] = slot
                _place_uv_node(uv, node)
        uv["bmd_uv_index"] = int(uv_index or 0)
        uv.uv_map = bc.uv_layer_name(material, uv_index or 0)
        if not uv.outputs["UV"].is_linked:
            entry = _uv_chain_entry(node)
            socket = _uv_entry_socket(entry)
            if socket is not None and not socket.is_linked:
                tree.links.new(uv.outputs["UV"], socket)
            elif (entry is node and node.inputs["Vector"].is_linked
                  and node.inputs["Vector"].links[0].from_node.type == "UVMAP"
                  and node.inputs["Vector"].links[0].from_node is not uv):
                _link(tree, node.inputs["Vector"], uv.outputs["UV"])
        set_node_sampler(node, wrap_s, wrap_t, mag_filter=mag)
        apply_wrap_to_node(node, wrap_s, wrap_t, material)
    else:
        set_node_sampler(node, wrap_s, wrap_t, mag_filter=mag)
        node.extension = _mixed_wrap_extension(wrap_s, wrap_t)

    if link_base:
        bsdf = _node(tree, "BSDF_PRINCIPLED")
        if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
            tree.links.new(node.outputs["Color"],
                           bsdf.inputs["Base Color"])

    return node


def add_vertex_color(tree, bsdf, layer_name=""):
    """Reuse/create the vertex 5 node (tagged for later rebuilds)."""
    vc = next((node for node in tree.nodes
               if node.get(ROLE_PROP) == ROLE_VC), None)
    if vc is None:
        vc = tree.nodes.new("ShaderNodeVertexColor")
        vc[ROLE_PROP] = ROLE_VC
        vc.location = (bsdf.location.x - 580.0, bsdf.location.y - 240.0)
    vc.layer_name = layer_name
    return vc


def apply_color(tree, bsdf, color_source, vc=None):
    """Link Base Color, multiplying by the vertex colour when *vc* is given."""
    if vc is not None and color_source is not None:
        mix = _new_rgba_mix(tree)
        mix[ROLE_PROP] = ROLE_VC_MIX
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.location = (bsdf.location.x - 200.0, bsdf.location.y)
        tree.links.new(color_source, mix.inputs[6])
        tree.links.new(vc.outputs["Color"], mix.inputs[7])
        color_source = mix.outputs[2]
    elif vc is not None:
        color_source = vc.outputs["Color"]

    if color_source is not None:
        _link(tree, bsdf.inputs["Base Color"], color_source)
    else:
        _unlink(tree, bsdf.inputs["Base Color"])

    return color_source


def alpha_multiply(tree, bsdf, first, second):
    node = tree.nodes.new("ShaderNodeMath")
    _hide_node_options(node)
    node[ROLE_PROP] = ROLE_ALPHA_MUL
    node.operation = "MULTIPLY"
    node.location = (bsdf.location.x - 380.0, bsdf.location.y - 240.0)
    tree.links.new(first, node.inputs[0])
    tree.links.new(second, node.inputs[1])
    return node.outputs[0]


def _alpha_compare_socket(tree, alpha, comp, ref, base, role, name,
                          ref_index=None):
    """One GX compare as a 0/1 socket, or a bool when it is constant."""
    constant = mat3.alpha_compare_constant(comp, ref)
    if constant is not None:
        return constant

    # GX compares 8-bit alpha.  The half-step thresholds turn the strict
    # Blender Math nodes into the matching inclusive GX operator:
    #   GREATER / LEQUAL  -> (ref + 0.5) / 255
    #   GEQUAL / LESS     -> (ref - 0.5) / 255
    lower = (float(ref) - 0.5) / 255.0
    upper = (float(ref) + 0.5) / 255.0
    ref_node = None
    if comp == mat3.COMPARE_GREATER:
        node = _new_math(tree, "GREATER_THAN", alpha, upper, base)
        ref_node = node
    elif comp == mat3.COMPARE_GEQUAL:
        node = _new_math(tree, "GREATER_THAN", alpha, lower, base)
        ref_node = node
    elif comp == mat3.COMPARE_LESS:
        node = _new_math(tree, "LESS_THAN", alpha, lower, base)
        ref_node = node
    elif comp == mat3.COMPARE_LEQUAL:
        node = _new_math(tree, "LESS_THAN", alpha, upper, base)
        ref_node = node
    elif comp == mat3.COMPARE_EQUAL:
        node = _new_math(tree, "COMPARE", alpha, float(ref) / 255.0, base)
        node.inputs[2].default_value = 0.5 / 255.0
        ref_node = node
    elif comp == mat3.COMPARE_NEQUAL:
        equal = _new_math(tree, "COMPARE", alpha, float(ref) / 255.0, base)
        equal.inputs[2].default_value = 0.5 / 255.0
        equal[ROLE_PROP] = role
        ref_node = equal
        node = _new_math(tree, "SUBTRACT", 1.0, equal.outputs[0],
                         (base[0] + 80.0, base[1]))
    else:
        return True
    node.name = name
    node[ROLE_PROP] = role
    if ref_node is not None and ref_index is not None:
        ref_node[ALPHA_REF_PROP] = int(ref_index)
    return node.outputs[0]


def _alpha_not(tree, value, role, base, name):
    """Boolean NOT for a 0/1 socket or constant."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return 1.0 - float(value)
    node = _new_math(tree, "SUBTRACT", 1.0, value, base)
    node.name = name
    node[ROLE_PROP] = role
    return node.outputs[0]


def _alpha_combine(tree, a, b, op, base, role, name):
    """Combine two 0/1 comparison results with the GX alpha operation."""
    if op == mat3.ALPHA_OP_AND:
        if a is False or b is False:
            return False
        if a is True:
            return b
        if b is True:
            return a
        node = _new_math(tree, "MULTIPLY", a, b, base)
    elif op == mat3.ALPHA_OP_OR:
        if a is True or b is True:
            return True
        if a is False:
            return b
        if b is False:
            return a
        node = _new_math(tree, "MAXIMUM", a, b, base)
    elif op == mat3.ALPHA_OP_XOR:
        if isinstance(a, bool) and isinstance(b, bool):
            return a != b
        if a is True:
            return _alpha_not(tree, b, role, base, name + "_not")
        if b is True:
            return _alpha_not(tree, a, role, base, name + "_not")
        if a is False:
            return b
        if b is False:
            return a
        diff = _new_math(tree, "SUBTRACT", a, b,
                         (base[0] - 80.0, base[1]))
        diff.name = name + "_xor"
        diff[ROLE_PROP] = role
        node = _new_math(tree, "ABSOLUTE", diff.outputs[0], 0.0, base)
    elif op == mat3.ALPHA_OP_XNOR:
        if isinstance(a, bool) and isinstance(b, bool):
            return a == b
        if a is True:
            return b
        if b is True:
            return a
        if a is False:
            return _alpha_not(tree, b, role, base, name + "_not")
        if b is False:
            return _alpha_not(tree, a, role, base, name + "_not")
        node = _new_math(tree, "COMPARE", a, b, base)
        node.inputs[2].default_value = 0.5
    else:
        return True
    node.name = name
    node[ROLE_PROP] = role
    return node.outputs[0]


def _alpha_test_socket(tree, alpha, compare, base, role, name):
    """Build the full GX alpha compare as a 0/1 socket or a bool.

    ``compare`` is the tuple from :func:`j3d.material.alpha_compare`.
    Constant results are simplified so no Math nodes are added.
    """
    if alpha is None or compare is None:
        return True
    comp0, ref0, op, comp1, ref1 = compare
    first = _alpha_compare_socket(
        tree, alpha, comp0, ref0,
        (base[0] - 220.0, base[1] + 60.0), role, name + "_a", ref_index=0)
    second = _alpha_compare_socket(
        tree, alpha, comp1, ref1,
        (base[0] - 220.0, base[1] - 80.0), role, name + "_b", ref_index=1)
    result = _alpha_combine(
        tree, first, second, op,
        (base[0] - 60.0, base[1]), role, name)
    if isinstance(result, bool):
        return result
    node = getattr(result, "node", None)
    if node is not None:
        node.name = name
    return result


def alpha_cutout(tree, bsdf, source, compare, base=None):
    """Return the cutout alpha socket (or 0.0 when the compare always fails)."""
    if base is None:
        base = (bsdf.location.x - 320.0, bsdf.location.y - 240.0)
    result = _alpha_test_socket(tree, source, compare, base,
                                ROLE_ALPHA_CUTOUT, "bmd_alpha_cutout")
    if result is True:
        return source
    if result is False:
        return 0.0
    return result


def _alpha_compare_props(material):
    """Alpha compare currently shown in the panel."""
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    try:
        return (int(bmd.alpha_compare_0), int(bmd.alpha_ref),
                int(bmd.alpha_op), int(bmd.alpha_compare_1),
                int(bmd.alpha_ref2))
    except (TypeError, ValueError):
        return None


def _set_alpha_compare_props(material, compare):
    """Set the panel fields without triggering a preview refresh."""
    bmd = getattr(material, "bmd", None)
    if bmd is None or compare is None:
        return
    comp0, ref0, op, comp1, ref1 = compare
    begin_sync()
    try:
        bmd.alpha_compare_0 = str(int(comp0))
        bmd.alpha_ref = max(0, min(255, int(ref0)))
        bmd.alpha_op = str(int(op))
        bmd.alpha_compare_1 = str(int(comp1))
        bmd.alpha_ref2 = max(0, min(255, int(ref1)))
    finally:
        end_sync()


def sync_alpha_compare_properties(material, data=None):
    """Populate the Alpha Compare fields from MAT3 ``alphaComp``."""
    if data is None:
        data = material_data(material) or {}
    compare = mat3.alpha_compare(data) if data else None
    if compare is None:
        compare = (mat3.COMPARE_ALWAYS, 128, mat3.ALPHA_OP_AND,
                   mat3.COMPARE_ALWAYS, 0)
    _set_alpha_compare_props(material, compare)
    _mark_panel_synced(material, PANEL_SYNC_ALPHA)


def _material_alpha_compare(material):
    """Panel compare, migrating the fields on materials saved by older builds."""
    if not _panel_synced(material, PANEL_SYNC_ALPHA):
        sync_alpha_compare_properties(material)
    compare = _alpha_compare_props(material)
    if compare is not None:
        return compare
    return mat3.alpha_compare(material_data(material) or {})


def write_alpha_compare_props(material):
    """Write the panel Alpha Compare back into MAT3 ``alphaComp``."""
    if sync_suppressed():
        return False
    compare = _alpha_compare_props(material)
    data = material_data(material)
    if compare is None or not data:
        return False
    _shader_defaults(material, data)
    ac = list(data.get("alphaComp") or [0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF])
    while len(ac) < 8:
        ac.append(0xFF)
    ac[0], ac[1], ac[2], ac[3], ac[4] = compare
    data["alphaComp"] = ac
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_ALPHA)
    return True


def _alpha_ref_threshold(comp, ref):
    """Math operation and second-input value for one GX compare reference."""
    lower = (float(ref) - 0.5) / 255.0
    upper = (float(ref) + 0.5) / 255.0
    if comp == mat3.COMPARE_GREATER:
        return "GREATER_THAN", upper
    if comp == mat3.COMPARE_GEQUAL:
        return "GREATER_THAN", lower
    if comp == mat3.COMPARE_LESS:
        return "LESS_THAN", lower
    if comp == mat3.COMPARE_LEQUAL:
        return "LESS_THAN", upper
    if comp in (mat3.COMPARE_EQUAL, mat3.COMPARE_NEQUAL):
        return "COMPARE", float(ref) / 255.0
    return None, None


def update_alpha_compare_ref(material, index):
    """Update only the existing compare node's threshold for one reference.

    Returns True when the value was updated, or when the comparison is
    Always/Never (its reference is unused).  Returns False when a real
    comparison node is missing; the caller then rebuilds the preview.
    """
    compare = _alpha_compare_props(material)
    tree = getattr(material, "node_tree", None)
    if compare is None or tree is None:
        return False
    comp = compare[0] if index == 0 else compare[3]
    ref = compare[1] if index == 0 else compare[4]
    if comp in (mat3.COMPARE_ALWAYS, mat3.COMPARE_NEVER):
        return True
    operation, value = _alpha_ref_threshold(comp, ref)
    if operation is None:
        return False
    updated = False
    for node in tree.nodes:
        if (node.type != "MATH"
                or node.get(ALPHA_REF_PROP) != index
                or node.operation != operation
                or len(node.inputs) < 2):
            continue
        node.inputs[1].default_value = float(value)
        updated = True
    if updated:
        try:
            tree.update_tag()
        except Exception:
            pass
        return True
    return False


def _alpha_compare_for(material, mode, alpha_ref):
    """Alpha compare stored on the material (panel fields or MAT3 data)."""
    compare = _material_alpha_compare(material)
    if compare is None and mode in (mat3.RENDER_CUTOUT,
                                    mat3.RENDER_TRANSLUCENT):
        compare = mat3.render_mode_alpha_compare(mode, alpha_ref)
    return compare


def apply_alpha(material, tree, bsdf, sources, mode, alpha_ref=128,
                compare=None):
    """Build the alpha chain from *sources* for *mode* and link BSDF Alpha."""
    if mode == mat3.RENDER_OPAQUE or not sources:
        _unlink(tree, bsdf.inputs["Alpha"])
        _set_surface_method(material, mat3.RENDER_OPAQUE)
        return

    alpha = sources[0]
    for extra in sources[1:]:
        alpha = alpha_multiply(tree, bsdf, alpha, extra)
    if compare is None:
        compare = _alpha_compare_for(material, mode, alpha_ref)

    if mode == mat3.RENDER_CUTOUT:
        alpha = alpha_cutout(tree, bsdf, alpha, compare)
    elif mode == mat3.RENDER_TRANSLUCENT:
        # The game compares the final alpha even for a blended material and
        # discards the fragment before blending; without the test a clamped
        # transparent texel still tints the surface instead of hiding it.
        test = _alpha_test_socket(
            tree, alpha, compare,
            (bsdf.location.x - 320.0, bsdf.location.y - 240.0),
            ROLE_ALPHA_CUTOUT, "bmd_alpha_cutout")
        if test is False:
            alpha = 0.0
        elif test is not True:
            alpha = alpha_multiply(tree, bsdf, alpha, test)

    if isinstance(alpha, bool):
        alpha = 0.0 if not alpha else 1.0
    if isinstance(alpha, (int, float)):
        _unlink(tree, bsdf.inputs["Alpha"])
        bsdf.inputs["Alpha"].default_value = float(alpha)
    else:
        _link(tree, bsdf.inputs["Alpha"], alpha)
    _set_surface_method(material, mode)


def _link_bsdf_output(material, tree):
    output = _node(tree, "OUTPUT_MATERIAL")
    bsdf = _node(tree, "BSDF_PRINCIPLED")
    if output is None or bsdf is None:
        return
    if not output.inputs["Surface"].is_linked:
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])


def blend_preview_kind(material, data):
    """Which special output a material needs.

    Returns ``PREVIEW_ADDITIVE``, ``PREVIEW_REPLACE``, ``PREVIEW_SUBTRACT``,
    ``PREVIEW_BLEND`` or ``None``.  The classification always follows the
    current GX blend equation, so manual Blend edits and presets both work;
    Opaque / Cutout / standard Translucent keep the ordinary Principled path.

    ``PREVIEW_BLEND`` covers Translucent equations whose factors are not the
    standard ``SRCALPHA / INVSRCALPHA`` pair (premultiplied, per-channel,
    DSTALPHA, ...).  Those are built as ``src*srcFactor + dst*dstFactor``
    instead of a scalar Alpha.
    """
    kind = mat3.blend_kind(data)
    if kind == mat3.BLEND_KIND_SUBTRACT:
        return PREVIEW_SUBTRACT
    if kind == mat3.BLEND_KIND_ADDITIVE:
        return PREVIEW_ADDITIVE
    if kind == mat3.BLEND_KIND_REPLACE:
        return PREVIEW_REPLACE
    if kind == mat3.BLEND_KIND_TRANSLUCENT:
        _op, source, destination = mat3.blend_factors(data)
        if (source, destination) != (mat3.FACTOR_SRCALPHA,
                                     mat3.FACTOR_INVSRCALPHA):
            return PREVIEW_BLEND
    return None


def _additive_terms(tree, color, alpha, source, base=(1240.0, -240.0),
                    dst_alpha=None):
    """``(emission colour, strength)`` for ``src * srcFactor``.

    *source* is a normalised source-field factor.  The destination-colour
    factors (``DSTCOLOR`` / ``INVDSTCOLOR``) depend on the framebuffer and are
    handled by the blend output instead of this source helper.  ``SRCALPHA``
    and ``INVSRCALPHA`` scale the source by the source alpha.

    ``DSTALPHA``/``INVDSTALPHA`` need the framebuffer alpha, which a surface
    shader cannot read.  The preview approximates the destination alpha as
    opaque everywhere: DSTALPHA behaves as one and INVDSTALPHA as zero.  The
    helper nodes are placed relative to *base* (the Emission node), so the
    whole block travels with a Render Mode switch.
    """
    def at(dx, dy):
        return (base[0] + dx, base[1] + dy)

    if source == mat3.FACTOR_ONE:
        return color, 1.0
    if source == mat3.FACTOR_SRCALPHA:
        return color, alpha if alpha is not None else 1.0
    if source == mat3.FACTOR_INVSRCALPHA:
        if alpha is None:
            return color, 1.0
        inv = _new_math(tree, "SUBTRACT", 1.0, alpha, at(-240.0, -180.0))
        inv[ROLE_PROP] = ROLE_BLEND_ADD
        return color, inv.outputs[0]
    if source == mat3.FACTOR_ZERO:
        return (0.0, 0.0, 0.0), 1.0
    if source == mat3.FACTOR_DSTALPHA:
        return color, 1.0 if dst_alpha is None else dst_alpha
    if source == mat3.FACTOR_INVDSTALPHA:
        if dst_alpha is None:
            return (0.0, 0.0, 0.0), 1.0
        inv = _new_math(tree, "SUBTRACT", 1.0, dst_alpha, at(-240.0, -180.0))
        inv[ROLE_PROP] = ROLE_BLEND_ADD
        return color, inv.outputs[0]
    return color, 1.0


def _blend_origin(tree, output, anchor=None):
    """Where the Principled BSDF sits, so the blend block can be placed there.

    A Render Mode switch removes the BSDF before building the additive or
    replace output, so the caller passes its location along.  Without an anchor
    the BSDF (or, failing that, one column left of the Material Output) is used.
    """
    if anchor is not None:
        return anchor
    bsdf = _node(tree, "BSDF_PRINCIPLED")
    if bsdf is not None:
        return (bsdf.location.x, bsdf.location.y)
    return (output.location.x - 300.0, output.location.y)


def _build_additive_output(material, tree, color, alpha, data, anchor=None):
    """GX ``dst + src * srcFactor`` (``dstFactor = ONE``).

    The scene behind the surface stays visible and only the TEV colour scaled by
    the stored source factor is added.  The source factor is applied straight to
    the alpha (``SRCALPHA`` is by far the common case).  An alpha compare masks
    the Emission Strength, so failed texels add nothing like the GX pre-blend
    test.  ``DSTALPHA``/``INVDSTALPHA`` approximate the unavailable framebuffer
    alpha as opaque (one / zero), consistent with the other blend outputs.
    """
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.height = 100.0
    add = tree.nodes.new("ShaderNodeAddShader")
    for node in (transparent, emission, add):
        node[ROLE_PROP] = ROLE_BLEND_ADD
    # The Add Shader takes the Principled BSDF's place, one column to the right,
    # and the nodes feeding it keep their offset from it.
    origin = _blend_origin(tree, output, anchor)
    add.location = (origin[0] + 170.0, origin[1])
    transparent.location = (add.location.x - 200.0, add.location.y)
    emission.location = (add.location.x - 200.0, add.location.y - 120.0)

    _kind, source, _destination = mat3.blend_factors(data)
    # ZERO / INVDSTALPHA (opaque destination alpha approximation) add nothing,
    # so their alpha test would be dead code.
    if source in (mat3.FACTOR_ZERO, mat3.FACTOR_INVDSTALPHA):
        test = True
    else:
        test = _alpha_test_socket(
            tree, alpha, _material_alpha_compare(material),
            (emission.location.x - 200.0, emission.location.y),
            ROLE_BLEND_ADD, "bmd_additive_alpha_test")

    if test is False:
        # The compare rejects every fragment: only the transparent background
        # remains.  A black colour (instead of Strength = 0) keeps the
        # optional frontface-culling multiply harmless.
        emission.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        emission.inputs["Strength"].default_value = 1.0
    else:
        emission_color, strength = _additive_terms(
            tree, color, alpha, source,
            (emission.location.x, emission.location.y))
        if emission_color is not None:
            if hasattr(emission_color, "is_linked"):
                _link(tree, emission.inputs["Color"], emission_color)
            else:
                emission.inputs["Color"].default_value = _as_rgb(emission_color)

        strength_value = (None if hasattr(strength, "is_linked")
                          else float(strength))
        if test is True:
            test = None
        if test is None:
            if strength_value is None:
                _link(tree, emission.inputs["Strength"], strength)
            else:
                emission.inputs["Strength"].default_value = strength_value
        elif strength_value == 1.0:
            # The source factor is already one; the compare is the only mask.
            _link(tree, emission.inputs["Strength"], test)
        else:
            scale = tree.nodes.new("ShaderNodeMath")
            _hide_node_options(scale)
            scale.name = "bmd_additive_strength"
            scale.operation = "MULTIPLY"
            scale[ROLE_PROP] = ROLE_BLEND_ADD
            scale.location = (emission.location.x - 40.0, emission.location.y)
            if strength_value is None:
                _link(tree, scale.inputs[0], strength)
            else:
                scale.inputs[0].default_value = strength_value
            _link(tree, scale.inputs[1], test)
            _link(tree, emission.inputs["Strength"], scale.outputs[0])

    tree.links.new(transparent.outputs[0], add.inputs[0])
    tree.links.new(emission.outputs[0], add.inputs[1])
    _unlink(tree, output.inputs["Surface"])
    tree.links.new(add.outputs[0], output.inputs["Surface"])
    _set_surface_method(material, mat3.RENDER_ADDITIVE)
    return True


def _scale_color_socket(tree, color, scale, location):
    """Multiply a colour socket by a scalar socket (or constant)."""
    if scale is None:
        return color
    if isinstance(scale, (int, float)):
        return _vscale(tree, color, float(scale), location)
    node = tree.nodes.new("ShaderNodeVectorMath")
    _hide_node_options(node)
    node.operation = "SCALE"
    node[ROLE_PROP] = ROLE_BLEND_MULT
    node.location = location
    if hasattr(color, "is_linked"):
        # A socket output is not "linked" yet at this point even when it is
        # the TEV stage colour feeding the blend, so always connect it.
        _link(tree, node.inputs[0], color)
    else:
        node.inputs[0].default_value = _as_rgb(color)[:3]
    _link(tree, node.inputs["Scale"], scale)
    return node.outputs["Vector"]


def _build_replace_output(material, tree, color, data, alpha=None, anchor=None,
                          encoded=True):
    """Preview a GX blend with ``dstFactor = ZERO``: the framebuffer is replaced.

    The stage output becomes ``src * srcFactor`` (``SRCALPHA`` gives
    ``src * alpha``; destination-colour source factors use the multiply path).
    Without an alpha test the surface stays opaque; when a test is present a
    Transparent BSDF and one Mix
    Shader are added so failed texels discard the fragment (the background
    shows through) instead of drawing black.

    *encoded* is True for TEV colours (raw framebuffer values, converted to
    linear after the factor).  Previews without a TEV stage pass a linear
    texture colour and ``encoded=False`` so no extra sRGB conversion pair is
    added.
    """
    if color is None:
        return False
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    origin = _blend_origin(tree, output, anchor)
    _op, source, _destination = mat3.blend_factors(data)

    # Build the alpha compare before deciding the surface.  Even a black
    # source needs it: passing writes black while failing leaves the backdrop.
    test = _alpha_test_socket(
        tree, alpha, _material_alpha_compare(material),
        (origin[0] - 320.0, origin[1] - 240.0),
        ROLE_BLEND_MULT, "bmd_replace_alpha_test")

    if test is False:
        # Every fragment is discarded: a white Transparent BSDF leaves the
        # background untouched and no colour/factor nodes are needed.
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = ROLE_BLEND_MULT
        transparent.location = (origin[0] + 170.0, origin[1])
        transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True

    emission = tree.nodes.new("ShaderNodeEmission")
    emission.height = 100.0
    emission[ROLE_PROP] = ROLE_BLEND_MULT
    emission.location = (origin[0] + 170.0, origin[1])

    if source in (mat3.FACTOR_ZERO, mat3.FACTOR_INVDSTALPHA):
        # ZERO and the approximated INVDSTALPHA write black; no factor or
        # sRGB conversion node is needed for that.
        emission.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        strength = 1.0
    else:
        emission_color, strength = _additive_terms(
            tree, color, alpha, source,
            (emission.location.x - 200.0, emission.location.y))
        if (encoded and source in (mat3.FACTOR_SRCALPHA,
                                   mat3.FACTOR_INVSRCALPHA)):
            # GX applies SRCALPHA in the framebuffer's encoded space.  Fold it
            # into the raw colour before the sRGB conversion instead of using
            # Emission Strength, which would multiply the linear colour.
            emission_color = _scale_color_socket(
                tree, emission_color, strength,
                (emission.location.x - 120.0, emission.location.y))
            strength = 1.0
        if encoded:
            # The conversion goes between the factor nodes (or stage colour)
            # and the emission.  It is the same "TEV to linear" node the normal
            # preview uses, so switching back to Auto never leaves a second
            # copy behind.
            emission_color = _srgb_to_linear_node(
                tree, emission_color,
                location=(emission.location.x - 170.0, emission.location.y))
            tree.nodes["bmd_tev_linear"][ROLE_PROP] = ROLE_BLEND_MULT
        if hasattr(emission_color, "is_linked"):
            _link(tree, emission.inputs["Color"], emission_color)
        else:
            emission.inputs["Color"].default_value = _as_rgb(emission_color)

    strength_value = (None if hasattr(strength, "is_linked")
                      else float(strength))
    if test is True:
        if strength_value is None:
            _link(tree, emission.inputs["Strength"], strength)
        else:
            emission.inputs["Strength"].default_value = strength_value
    elif strength_value == 1.0:
        # The source factor is already one; the compare is the only mask.
        _link(tree, emission.inputs["Strength"], test)
    else:
        scale = tree.nodes.new("ShaderNodeMath")
        _hide_node_options(scale)
        scale.name = "bmd_replace_alpha_strength"
        scale.operation = "MULTIPLY"
        scale[ROLE_PROP] = ROLE_BLEND_MULT
        scale.location = (emission.location.x - 40.0, emission.location.y)
        if strength_value is None:
            _link(tree, scale.inputs[0], strength)
        else:
            scale.inputs[0].default_value = strength_value
        _link(tree, scale.inputs[1], test)
        _link(tree, emission.inputs["Strength"], scale.outputs[0])

    if test is True:
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(emission.outputs[0], output.inputs["Surface"])
    else:
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = ROLE_BLEND_MULT
        transparent.location = (origin[0] + 170.0, origin[1] - 160.0)
        mix = tree.nodes.new("ShaderNodeMixShader")
        mix.name = "bmd_replace_mix"
        mix[ROLE_PROP] = ROLE_BLEND_MULT
        mix.location = (origin[0] + 340.0, origin[1] - 80.0)
        _link(tree, mix.inputs[0], test)
        _link(tree, mix.inputs[1], transparent.outputs[0])
        _link(tree, mix.inputs[2], emission.outputs[0])
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(mix.outputs[0], output.inputs["Surface"])
    # GX draws this material with `zMode update = 0`, so it must not write depth:
    # the transparent surfaces that follow it in the material order (the pond
    # bottom) then blend over it, exactly like the game's water pass.
    _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
    return True


def _blend_scalar_factor(value):
    """A scalar blend factor.

    Color sockets accept a Float link directly and treat it as grayscale, so
    no Combine XYZ node is needed.
    """
    if value is None:
        return 1.0
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _blend_destination_tint(tree, color, alpha, factor, base):
    """Destination-field blend factor as a Transparent BSDF colour.

    The destination field's code 2/3 is source colour / inverse source colour;
    alpha factors and the approximate destination-alpha factors follow.

    Colour factors are encoded TEV values, so they are converted to linear
    after the factor is applied (the same order as the subtract preview).
    Alpha factors are coverage values and stay linear.
    """
    def at(dx, dy):
        return (base[0] + dx, base[1] + dy)

    if factor == mat3.FACTOR_ZERO or factor == mat3.FACTOR_INVDSTALPHA:
        return (0.0, 0.0, 0.0, 1.0)
    if factor == mat3.FACTOR_ONE or factor == mat3.FACTOR_DSTALPHA:
        return (1.0, 1.0, 1.0, 1.0)
    if factor in (mat3.FACTOR_SRCALPHA, mat3.FACTOR_INVSRCALPHA):
        if factor == mat3.FACTOR_SRCALPHA:
            value = alpha if alpha is not None else 1.0
        elif alpha is None:
            value = 0.0
        else:
            value = _new_math(tree, "SUBTRACT", 1.0, alpha, at(-240.0, -120.0))
            value[ROLE_PROP] = ROLE_BLEND_MIX
            value = value.outputs[0]
        return _blend_scalar_factor(value)

    if color is None:
        return (1.0, 1.0, 1.0, 1.0)
    if factor == mat3.FACTOR_SRCCOLOR:
        raw = color
    elif factor == mat3.FACTOR_INVSRCCOLOR:
        raw = _vsub(tree, (1.0, 1.0, 1.0, 1.0), color, at(-240.0, -180.0))
        node = getattr(raw, "node", None)
        if node is not None:
            node[ROLE_PROP] = ROLE_BLEND_MIX
    else:
        return (1.0, 1.0, 1.0, 1.0)

    linear = _srgb_to_linear_node(
        tree, raw, name="bmd_blend_dst_linear",
        location=(base[0] + 320.0, base[1]))
    node = getattr(linear, "node", None)
    if node is not None:
        node[ROLE_PROP] = ROLE_BLEND_MIX
    return linear


def _mark_blend_node(value, role=ROLE_BLEND_MIX):
    node = getattr(value, "node", None)
    if node is not None:
        node[ROLE_PROP] = role
    return value


def _blend_color_operand(tree, value, role, location):
    """Turn a colour/scalar socket or constant into a vector-math operand."""
    if hasattr(value, "is_linked"):
        if getattr(value, "type", "") == "VALUE":
            node = tree.nodes.new("ShaderNodeCombineXYZ")
            _hide_node_options(node)
            node[ROLE_PROP] = role
            node.location = location
            for index in range(3):
                _link(tree, node.inputs[index], value)
            return node.outputs["Vector"]
        return value
    return _as_rgb(value)


def _mix_alpha_tint(tree, filter_color, test, role, location):
    """Mix a backdrop tint with white through an alpha-test socket."""
    mix = _new_rgba_mix(tree)
    mix[ROLE_PROP] = role
    mix.blend_type = "MIX"
    mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    mix.location = location
    _put(tree, mix.inputs[7], filter_color)
    _link(tree, mix.inputs[0], test)
    return mix.outputs[2]


def _build_blend_dstcolor_output(material, tree, output, color, alpha, source,
                                 destination, origin):
    """Preview the destination-colour source factors of a GX blend.

    Hardware source-field code 2/3 is destination colour / inverse destination
    colour::

        DstClr:     src*dst + dst*dstF = dst * (src + dstF)
        InvDstClr:  src*(1-dst) + dst*dstF = src + dst*(dstF - src)

    DstClr is a pure Transparent BSDF tint (the water multiply filter).
    InvDstClr is an emission plus a tinted backdrop filter where its
    destination coefficient is non-negative (``dstF >= src``).  For negative
    coefficients a surface shader cannot subtract the backdrop; those cases
    fall back to a pure Transparent filter using ``src + dstF``, which matches
    the equation at a mid-grey destination and keeps the background visible.
    """
    role = ROLE_BLEND_MIX

    # DstClr + InvSrcClr: dst*(src + (1-src)) = dst (pure background).
    if (source == mat3.FACTOR_DSTCOLOR
            and destination == mat3.FACTOR_INVSRCCOLOR):
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = role
        transparent.location = (origin[0] + 340.0, origin[1])
        transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True

    test = _alpha_test_socket(
        tree, alpha, _material_alpha_compare(material),
        (origin[0] - 220.0, origin[1]), role, "bmd_blend_alpha_test")
    if test is False:
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = role
        transparent.location = (origin[0] + 340.0, origin[1])
        transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True
    if test is True:
        test = None

    def source_linear():
        linear = _srgb_to_linear_node(
            tree, color, location=(origin[0] - 220.0, origin[1]))
        _mark_blend_node(linear, role)
        return linear

    if source == mat3.FACTOR_DSTCOLOR:
        s_linear = source_linear()
        tint = _blend_destination_tint(
            tree, color, alpha, destination,
            (origin[0] - 220.0, origin[1] - 160.0))
        fd = _blend_color_operand(
            tree, tint, role, (origin[0] - 140.0, origin[1] - 160.0))
        filter_color = _vadd(
            tree, s_linear, fd, (origin[0] - 60.0, origin[1] - 80.0))
        _mark_blend_node(filter_color, role)
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = role
        transparent.location = (origin[0] + 340.0, origin[1])
        if test is None:
            _put(tree, transparent.inputs["Color"], filter_color)
        else:
            mix = _new_rgba_mix(tree)
            mix[ROLE_PROP] = role
            mix.blend_type = "MIX"
            mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
            mix.location = (origin[0] + 170.0, origin[1] - 80.0)
            _put(tree, mix.inputs[7], filter_color)
            _link(tree, mix.inputs[0], test)
            _link(tree, transparent.inputs["Color"], mix.outputs[2])
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True

    # InvDstClr: C = src + dst*(dstF - src).
    if destination in (mat3.FACTOR_ONE, mat3.FACTOR_DSTALPHA):
        # Non-negative screen equation: src + dst*(1 - src).
        s_linear = source_linear()
        raw_inv = _vsub(
            tree, (1.0, 1.0, 1.0, 1.0), color,
            (origin[0] - 220.0, origin[1] - 160.0))
        _mark_blend_node(raw_inv, role)
        inv_linear = _srgb_to_linear_node(
            tree, raw_inv, name="bmd_blend_inv_src_linear",
            location=(origin[0] - 100.0, origin[1] - 160.0))
        _mark_blend_node(inv_linear, role)
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.height = 100.0
        emission[ROLE_PROP] = role
        emission.location = (origin[0] + 340.0, origin[1])
        _link(tree, emission.inputs["Color"], s_linear)
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent[ROLE_PROP] = role
        transparent.location = (origin[0] + 340.0, origin[1] - 160.0)
        add = tree.nodes.new("ShaderNodeAddShader")
        add[ROLE_PROP] = role
        add.location = (origin[0] + 520.0, origin[1])
        if test is None:
            emission.inputs["Strength"].default_value = 1.0
            _put(tree, transparent.inputs["Color"], inv_linear)
        else:
            _link(tree, emission.inputs["Strength"], test)
            mix = _new_rgba_mix(tree)
            mix[ROLE_PROP] = role
            mix.blend_type = "MIX"
            mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
            mix.location = (origin[0] + 170.0, origin[1] - 160.0)
            _put(tree, mix.inputs[7], inv_linear)
            _link(tree, mix.inputs[0], test)
            _link(tree, transparent.inputs["Color"], mix.outputs[2])
        _link(tree, add.inputs[0], transparent.outputs[0])
        _link(tree, add.inputs[1], emission.outputs[0])
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(add.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True

    if destination == mat3.FACTOR_SRCCOLOR:
        # InvDstClr + SrcClr: src*(1-dst) + dst*src = src (opaque source).
        s_linear = source_linear()
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.height = 100.0
        emission[ROLE_PROP] = role
        emission.location = (origin[0] + 340.0, origin[1])
        _link(tree, emission.inputs["Color"], s_linear)
        emission.inputs["Strength"].default_value = 1.0
        if test is None:
            _unlink(tree, output.inputs["Surface"])
            tree.links.new(emission.outputs[0], output.inputs["Surface"])
        else:
            transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
            transparent[ROLE_PROP] = role
            transparent.location = (origin[0] + 340.0, origin[1] - 160.0)
            transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            mix = tree.nodes.new("ShaderNodeMixShader")
            mix.name = "bmd_blend_alpha_mix"
            mix[ROLE_PROP] = role
            mix.location = (origin[0] + 520.0, origin[1])
            _link(tree, mix.inputs[0], test)
            _link(tree, mix.inputs[1], transparent.outputs[0])
            _link(tree, mix.inputs[2], emission.outputs[0])
            _unlink(tree, output.inputs["Surface"])
            tree.links.new(mix.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
        return True

    # Negative/mixed destination coefficient: a surface shader cannot
    # subtract the framebuffer colour.  Use the transpose approximation
    #   dstF*src + dst*(1 - src)
    # which keeps the -src*dst term and changes the source coefficient -src
    # to 1-src (the inverse-source filter).  Both factors are non-negative and
    # the background remains visible.  When dstF is zero this is a pure
    # Transparent BSDF tinted by inverse source colour.
    raw_inv = _vsub(
        tree, (1.0, 1.0, 1.0, 1.0), color,
        (origin[0] - 220.0, origin[1] - 160.0))
    _mark_blend_node(raw_inv, role)
    inv_linear = _srgb_to_linear_node(
        tree, raw_inv, name="bmd_blend_inv_src_linear",
        location=(origin[0] - 100.0, origin[1] - 160.0))
    _mark_blend_node(inv_linear, role)

    emission = None
    if destination not in (mat3.FACTOR_ZERO, mat3.FACTOR_INVDSTALPHA):
        s_linear = source_linear()
        tint = _blend_destination_tint(
            tree, color, alpha, destination,
            (origin[0] - 220.0, origin[1] - 260.0))
        fd = _blend_color_operand(
            tree, tint, role, (origin[0] - 140.0, origin[1] - 260.0))
        emission_src = _vmul(
            tree, s_linear, fd, (origin[0] - 60.0, origin[1] - 260.0))
        if getattr(emission_src, "is_linked", None) is not None:
            _mark_blend_node(emission_src, role)
            emission = tree.nodes.new("ShaderNodeEmission")
            emission.height = 100.0
            emission[ROLE_PROP] = role
            emission.location = (origin[0] + 340.0, origin[1])
            _link(tree, emission.inputs["Color"], emission_src)

    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    transparent[ROLE_PROP] = role
    transparent.location = (origin[0] + 340.0, origin[1] - 160.0)
    if test is None:
        _put(tree, transparent.inputs["Color"], inv_linear)
        if emission is not None:
            emission.inputs["Strength"].default_value = 1.0
    else:
        _link(tree, transparent.inputs["Color"], _mix_alpha_tint(
            tree, inv_linear, test, role, (origin[0] + 170.0, origin[1] - 160.0)))
        if emission is not None:
            _link(tree, emission.inputs["Strength"], test)

    if emission is None:
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
    else:
        add = tree.nodes.new("ShaderNodeAddShader")
        add[ROLE_PROP] = role
        add.location = (origin[0] + 520.0, origin[1])
        _link(tree, add.inputs[0], transparent.outputs[0])
        _link(tree, add.inputs[1], emission.outputs[0])
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(add.outputs[0], output.inputs["Surface"])
    _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
    return True


def _build_blend_output(material, tree, color, alpha, data, anchor=None):
    """Universal GX blend preview: ``src*srcFactor + dst*dstFactor``.

    Source factors are decoded from the source field: code 2/3 is destination
    colour (handled by the multiply/filter branch), while SrcAlpha/InvSrcAlpha
    scale the unlit Emission.  Destination factors are decoded from the
    destination field: SrcColor/InvSrcColor and the alpha factors tint the
    Transparent BSDF (per-channel filter for the scene behind the surface).
    This covers premultiplied ``ONE/INVSRCALPHA`` and the other non-standard
    Translucent equations.

    The alpha test is the only visibility mask built here.  Frontface culling
    is added by :func:`sync_frontface_culling` only while it is enabled, so a
    normal preview has no Multiply-by-one or Combine XYZ nodes.
    """
    if color is None:
        return False
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    origin = _blend_origin(tree, output, anchor)
    _op, source, destination = mat3.blend_factors(data)
    if source in (mat3.FACTOR_DSTCOLOR, mat3.FACTOR_INVDSTCOLOR):
        return _build_blend_dstcolor_output(
            material, tree, output, color, alpha, source, destination, origin)

    emission = tree.nodes.new("ShaderNodeEmission")
    emission.height = 100.0
    emission[ROLE_PROP] = ROLE_BLEND_MIX
    emission.location = (origin[0] + 340.0, origin[1])
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    transparent[ROLE_PROP] = ROLE_BLEND_MIX
    transparent.location = (origin[0] + 340.0, origin[1] - 160.0)
    add = tree.nodes.new("ShaderNodeAddShader")
    add[ROLE_PROP] = ROLE_BLEND_MIX
    add.location = (origin[0] + 520.0, origin[1])

    test = _alpha_test_socket(
        tree, alpha, _material_alpha_compare(material),
        (origin[0] - 220.0, origin[1]),
        ROLE_BLEND_MIX, "bmd_blend_alpha_test")
    if test is False:
        # The compare rejects every fragment: the background stays untouched
        # and the source adds nothing.  A black colour (instead of Strength =
        # 0) keeps the optional frontface-culling multiply harmless.
        emission.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        emission.inputs["Strength"].default_value = 1.0
        transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    else:
        src_color, src_strength = _additive_terms(
            tree, color, alpha, source,
            (emission.location.x - 200.0, emission.location.y))
        linear_src = _srgb_to_linear_node(
            tree, src_color,
            location=(emission.location.x - 200.0, emission.location.y))
        node = getattr(linear_src, "node", None)
        if node is not None:
            node[ROLE_PROP] = ROLE_BLEND_MIX
        _link(tree, emission.inputs["Color"], linear_src)

        if test is True:
            test = None
        if test is None:
            if hasattr(src_strength, "is_linked"):
                _link(tree, emission.inputs["Strength"], src_strength)
            else:
                emission.inputs["Strength"].default_value = float(src_strength)
        elif (not hasattr(src_strength, "is_linked")
              and float(src_strength) == 1.0):
            _link(tree, emission.inputs["Strength"], test)
        else:
            strength = tree.nodes.new("ShaderNodeMath")
            _hide_node_options(strength)
            strength.operation = "MULTIPLY"
            strength[ROLE_PROP] = ROLE_BLEND_MIX
            strength.location = (origin[0] + 170.0, origin[1])
            if hasattr(src_strength, "is_linked"):
                _link(tree, strength.inputs[0], src_strength)
            else:
                strength.inputs[0].default_value = float(src_strength)
            _link(tree, strength.inputs[1], test)
            _link(tree, emission.inputs["Strength"], strength.outputs[0])

        tint = _blend_destination_tint(
            tree, color, alpha, destination,
            (origin[0] - 220.0, origin[1] - 160.0))
        if test is None:
            _put(tree, transparent.inputs["Color"], tint)
        else:
            mix = _new_rgba_mix(tree)
            mix[ROLE_PROP] = ROLE_BLEND_MIX
            mix.blend_type = "MIX"
            mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
            mix.location = (origin[0] + 170.0, origin[1] - 160.0)
            _put(tree, mix.inputs[7], tint)
            _link(tree, mix.inputs[0], test)
            _link(tree, transparent.inputs["Color"], mix.outputs[2])

    _link(tree, add.inputs[0], transparent.outputs[0])
    _link(tree, add.inputs[1], emission.outputs[0])
    _unlink(tree, output.inputs["Surface"])
    tree.links.new(add.outputs[0], output.inputs["Surface"])
    _set_surface_method(material, mat3.RENDER_TRANSLUCENT)
    return True


def _build_subtract_output(material, tree, color, alpha=None, anchor=None):
    """Approximate GX subtract with inverted transparency.

    GX computes ``dst*dstFactor - src*srcFactor`` (the Subtract preset uses
    One/One for ``dst - src``).  Blender only composites source-over, so an
    exact framebuffer subtract is impossible in a surface shader.  This
    approximation uses a Transparent BSDF tinted with ``1 - src``, which
    multiplies the background by the inverse source colour per channel:
    ``dst * (1 - src)``.  A black source leaves the background untouched and a
    white source removes it, matching subtract at both ends; midtones are
    attenuated less than the real ``dst - src`` on a dark background.

    *color* is the raw GX/TEV colour.  GX subtracts in the framebuffer's
    encoded space, so the inverse is taken there first and the result is then
    converted to linear for the Transparent BSDF.  Inverting after the
    conversion would subtract far too little in the midtones.

    A failing alpha compare uses a white transparent tint, which leaves the
    background untouched.  Frontface culling wraps the tint in one more Mix
    only while it is enabled (see :func:`_apply_frontface_to_subtract`).
    """
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    origin = _blend_origin(tree, output, anchor)
    test = _alpha_test_socket(
        tree, alpha, _material_alpha_compare(material),
        (origin[0] - 320.0, origin[1] - 240.0),
        ROLE_BLEND_SUB, "bmd_subtract_alpha_test")
    if test is False:
        # Every fragment is discarded: a white Transparent BSDF leaves the
        # background untouched and no Invert/sRGB nodes are needed.
        translucent = tree.nodes.new("ShaderNodeBsdfTransparent")
        translucent[ROLE_PROP] = ROLE_BLEND_SUB
        translucent.location = (origin[0] + 170.0, origin[1])
        translucent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(translucent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, PREVIEW_SUBTRACT)
        return True

    translucent = tree.nodes.new("ShaderNodeBsdfTransparent")
    translucent[ROLE_PROP] = ROLE_BLEND_SUB
    translucent.location = (origin[0] + 170.0, origin[1])

    invert = tree.nodes.new("ShaderNodeInvert")
    invert[ROLE_PROP] = ROLE_BLEND_SUB
    invert.height = 80.0
    invert.inputs["Fac"].default_value = 1.0
    invert.location = (origin[0], origin[1])
    if color is not None:
        _put(tree, invert.inputs["Color"], color)

    result = _srgb_to_linear_node(tree, invert.outputs["Color"])
    linear_node = getattr(result, "node", None)
    if linear_node is not None:
        linear_node[ROLE_PROP] = ROLE_BLEND_SUB
    _hide_unconnected_sockets(invert)
    if test is not True:
        mix = _new_rgba_mix(tree)
        mix.name = "bmd_subtract_alpha_test_mix"
        mix[ROLE_PROP] = ROLE_BLEND_SUB
        mix.blend_type = "MIX"
        mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
        mix.location = (origin[0] + 80.0, origin[1])
        _link(tree, mix.inputs[0], test)
        _link(tree, mix.inputs[7], result)
        result = mix.outputs[2]
    _link(tree, translucent.inputs["Color"], result)
    _unlink(tree, output.inputs["Surface"])
    tree.links.new(translucent.outputs[0], output.inputs["Surface"])
    _set_surface_method(material, PREVIEW_SUBTRACT)
    return True


# ---------------------------------------------------------------------------
# BMD import (TEV data)
# ---------------------------------------------------------------------------

ANIM_PROP = "bmd_anim_role"
ANIM_TEV_STAGE = "tev_stage"
ANIM_TEV_RAS = "ras"
ANIM_TEV_VC = "ras_vc"
ANIM_BTK = "btk"
ANIM_BRK = "brk"
ANIM_BPK = "bpk"


_KONST_VALUES = (1.0, 223.0 / 255.0, 191.0 / 255.0, 159.0 / 255.0,
                 128.0 / 255.0, 96.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0)
_SCALE_VALUES = {0: 1.0, 1: 2.0, 2: 4.0, 3: 0.5}
_BIAS_VALUES = {0: 0.0, 1: 0.5, 2: -0.5, 3: 0.0}
_KONST_CHANNELS = ("Red", "Green", "Blue")
_IDENTITY_TEXMTX = {"projection": 1, "type": 0, "center": [0.5, 0.5, 0.5],
                    "scale": [1.0, 1.0], "rotation": 0,
                    "translation": [0.0, 0.0],
                    "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                               0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]}


def _bmd_component(value, wrap=True):
    """One BMD TEV colour component (normalized by 255).

    The TEV registers are s16 in the file but GX holds them as signed 10-bit
    values (-1024..1023), which is what a D input reads directly.  An A/B/C
    input masks the register to its low 8 bits, so negative components and
    values above 255 wrap to their low byte (``-130`` is ``126``, ``300`` is
    ``44``).  ``wrap=False`` keeps the signed s10 value clamped to
    -1024..1023 (it may subtract from the result, or be > 1.0).
    """
    try:
        value = int(round(float(value)))
    except (TypeError, ValueError):
        return 0.0
    if wrap:
        value &= 0xFF
    else:
        value = max(-1024, min(1023, value))
    return value / 255.0


def _bmd_rgba(values, wrap=True):
    """Raw BMD colour values (0..1), as used by the TEV combiner."""
    values = list(values or []) + [255] * 4
    return tuple(_bmd_component(values[index], wrap) for index in range(4))


def _put(tree, socket, value):
    """Link *value* to *socket*, or use it as the socket's default."""
    if hasattr(value, "is_linked"):
        tree.links.new(value, socket)
        return
    if socket.type == "RGBA":
        if isinstance(value, (int, float)):
            value = (float(value), float(value), float(value), 1.0)
        elif isinstance(value, (list, tuple)):
            values = list(value) + [1.0] * (4 - len(value))
            value = tuple(values[:4])
    elif socket.type == "VECTOR":
        if isinstance(value, (int, float)):
            value = (float(value), float(value), float(value))
        elif isinstance(value, (list, tuple)):
            values = [float(item) for item in value[:3]]
            values += [0.0] * (3 - len(values))
            value = tuple(values[:3])
    elif socket.type == "VALUE" and isinstance(value, (list, tuple)):
        value = float(value[0]) if value else 0.0
    socket.default_value = value


def _new_vmath(tree, operation, first, second, location=(-600.0, 0.0)):
    node = tree.nodes.new("ShaderNodeVectorMath")
    _hide_node_options(node)
    node.operation = operation
    node.location = location
    for index, value in ((0, first), (1, second)):
        if isinstance(value, tuple):
            node.inputs[index].default_value = value[:3]
        else:
            tree.links.new(value, node.inputs[index])
    return node


def _new_math(tree, operation, first, second, location=(-400.0, 0.0),
              clamp=False):
    node = tree.nodes.new("ShaderNodeMath")
    _hide_node_options(node)
    node.operation = operation
    node.use_clamp = clamp
    node.location = location
    for index, value in ((0, first), (1, second)):
        if isinstance(value, (int, float)):
            node.inputs[index].default_value = float(value)
        else:
            tree.links.new(value, node.inputs[index])
    return node


def _is_const(value):
    return not hasattr(value, "is_linked")


def _as_rgb(value):
    if isinstance(value, (list, tuple)):
        values = list(value) + [1.0] * 4
    else:
        values = [value] * 3 + [1.0]
    return tuple(float(v) for v in values[:4])


def _is_zero(value):
    if isinstance(value, (list, tuple)):
        return all(abs(float(v)) < 1e-6 for v in value[:3])
    if isinstance(value, (int, float)):
        return abs(float(value)) < 1e-6
    return False


def _is_one(value):
    if isinstance(value, (list, tuple)):
        return all(abs(float(v) - 1.0) < 1e-6 for v in value[:3])
    if isinstance(value, (int, float)):
        return abs(float(value) - 1.0) < 1e-6
    return False


def _bounds(value):
    if isinstance(value, (list, tuple)):
        values = value[:3] if len(value) >= 3 else value
        return (min(float(v) for v in values),
                max(float(v) for v in values))
    if isinstance(value, (int, float)):
        return (float(value), float(value))
    return (0.0, 1.0)


def _mul_bounds(first, second):
    values = (first[0] * second[0], first[0] * second[1],
              first[1] * second[0], first[1] * second[1])
    return min(values), max(values)


def _vadd(tree, first, second, location):
    if _is_zero(first):
        return second
    if _is_zero(second):
        return first
    if _is_const(first) and _is_const(second):
        a, b = _as_rgb(first), _as_rgb(second)
        return tuple(a[index] + b[index] for index in range(4))
    return _new_vmath(
        tree, "ADD", _as_rgb(first) if _is_const(first) else first,
        _as_rgb(second) if _is_const(second) else second,
        location).outputs["Vector"]


def _vsub(tree, first, second, location):
    if _is_zero(second):
        return first
    if _is_const(first) and _is_const(second):
        a, b = _as_rgb(first), _as_rgb(second)
        return tuple(a[index] - b[index] for index in range(4))
    return _new_vmath(
        tree, "SUBTRACT", _as_rgb(first) if _is_const(first) else first,
        _as_rgb(second) if _is_const(second) else second,
        location).outputs["Vector"]


def _vmul(tree, first, second, location):
    if _is_zero(first) or _is_zero(second):
        return 0.0, 0.0, 0.0, 1.0
    if _is_one(first):
        return second
    if _is_one(second):
        return first
    if _is_const(first) and _is_const(second):
        a, b = _as_rgb(first), _as_rgb(second)
        return tuple(a[index] * b[index] for index in range(4))
    return _new_vmath(
        tree, "MULTIPLY", _as_rgb(first) if _is_const(first) else first,
        _as_rgb(second) if _is_const(second) else second,
        location).outputs["Vector"]


def _vscale(tree, value, scale, location):
    if scale == 1.0:
        return value
    if _is_const(value):
        a = _as_rgb(value)
        return tuple(a[index] * scale for index in range(4))
    return _new_vmath(tree, "MULTIPLY", value, (scale, scale, scale),
                      location).outputs["Vector"]


def _vclamp(tree, value, bounds, location):
    if bounds[0] < -1e-6:
        value = _new_vmath(tree, "MAXIMUM", value, (0.0, 0.0, 0.0),
                           location).outputs["Vector"]
    if bounds[1] > 1.0 + 1e-6:
        value = _new_vmath(tree, "MINIMUM", value, (1.0, 1.0, 1.0),
                           (location[0] + 100.0, location[1])).outputs["Vector"]
    return value


def _fadd(tree, first, second, location):
    if _is_zero(first):
        return second
    if _is_zero(second):
        return first
    if _is_const(first) and _is_const(second):
        return float(first) + float(second)
    return _new_math(
        tree, "ADD", first if not _is_const(first) else float(first),
        second if not _is_const(second) else float(second),
        location).outputs[0]


def _fsub(tree, first, second, location):
    if _is_zero(second):
        return first
    if _is_const(first) and _is_const(second):
        return float(first) - float(second)
    return _new_math(
        tree, "SUBTRACT", first if not _is_const(first) else float(first),
        second if not _is_const(second) else float(second),
        location).outputs[0]


def _fmul(tree, first, second, location):
    if _is_zero(first) or _is_zero(second):
        return 0.0
    if _is_one(first):
        return second
    if _is_one(second):
        return first
    if _is_const(first) and _is_const(second):
        return float(first) * float(second)
    return _new_math(
        tree, "MULTIPLY", first if not _is_const(first) else float(first),
        second if not _is_const(second) else float(second),
        location).outputs[0]


def _fscale(tree, value, scale, location):
    if scale == 1.0:
        return value
    if _is_const(value):
        return float(value) * scale
    return _new_math(tree, "MULTIPLY", value, scale,
                     location).outputs[0]


def _fclamp(tree, value, bounds, location):
    if bounds[0] >= -1e-6 and bounds[1] <= 1.0 + 1e-6:
        return value
    node = tree.nodes.new("ShaderNodeClamp")
    node.location = location
    node.inputs["Min"].default_value = 0.0
    node.inputs["Max"].default_value = 1.0
    if _is_const(value):
        node.inputs["Value"].default_value = float(value)
    else:
        tree.links.new(value, node.inputs["Value"])
    return node.outputs["Result"]


def _color_socket(tree, value, location):
    if not _is_const(value):
        return value
    node = tree.nodes.new("ShaderNodeRGB")
    node.location = location
    node.outputs[0].default_value = _as_rgb(value)
    return node.outputs[0]


def _alpha_socket(tree, value, location):
    if not _is_const(value):
        return value
    node = tree.nodes.new("ShaderNodeValue")
    node.location = location
    node.outputs[0].default_value = float(value)
    return node.outputs[0]


def _anim_rgb(tree, name, role, values, location, label, table=None,
              index=None, wrap=True):
    node = tree.nodes.get(name)
    if node is None or node.type != "RGB":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeRGB")
        node.name = name
        node[ANIM_PROP] = role
        node["bmd_anim_component"] = "rgb"
        if table is not None:
            node["bmd_anim_table"] = table
        if index is not None:
            node["bmd_anim_index"] = int(index)
        node.outputs[0].default_value = _bmd_rgba(values, wrap)
    node.label = label
    node.location = location
    return node


def _anim_signed_rgb(tree, name, role, values, location, label, table=None,
                     index=None):
    """Signed RGB D-input preview node (negative values must stay negative).

    ``ShaderNodeRGB`` clamps negative components to 0 and ``Combine Color``
    exposes colour fields that clamp negatives in the UI.  ``Combine XYZ``
    takes plain float X/Y/Z inputs (negative and > 1 allowed) and outputs a
    Vector that feeds the stage's Vector ``Color D`` socket directly.
    """
    node = tree.nodes.get(name)
    if node is None or node.bl_idname != "ShaderNodeCombineXYZ":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeCombineXYZ")
        node.name = name
        node[ANIM_PROP] = role
        node["bmd_anim_component"] = "rgb"
        if table is not None:
            node["bmd_anim_table"] = table
        if index is not None:
            node["bmd_anim_index"] = int(index)
    color = _bmd_rgba(values, wrap=False)
    node.inputs["X"].default_value = color[0]
    node.inputs["Y"].default_value = color[1]
    node.inputs["Z"].default_value = color[2]
    node.label = label
    node.location = location
    return node


def _anim_alpha(tree, name, role, values, location, label, table=None,
                index=None, wrap=True):
    node = tree.nodes.get(name)
    if node is None or node.type != "VALUE":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeValue")
        node.name = name
        node[ANIM_PROP] = role
        node["bmd_anim_component"] = "alpha"
        if table is not None:
            node["bmd_anim_table"] = table
        if index is not None:
            node["bmd_anim_index"] = int(index)
        node.outputs[0].default_value = _bmd_component(values[3], wrap)
    node.label = label
    node.location = location
    return node


def material_data(material):
    """The material's active TEV data, or ``None``.

    A shader preset imported into the material is stored next to the original
    MAT3 data; while it is active every consumer (preview, export) reads it.
    """
    raw = bc.active_material_json(material) if material is not None else None
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _used_stages(data):
    entries = data.get("tevStage") or []
    count = min(int(data.get("tevStageCount", 0) or 0), len(entries))
    return [(index, entries[index]) for index in range(count)
            if entries[index]]


def _move_stage_entry(values, source, target, fill=None):
    result = list(values or [])
    needed = max(int(source), int(target)) + 1
    while len(result) < needed:
        result.append(fill() if callable(fill) else fill)
    item = result.pop(int(source))
    result.insert(int(target), item)
    return result


_INDIRECT_TEV_FIELDS = (
    "enabled", "indirect_stage", "format", "bias", "matrix_id",
    "matrix_choice", "matrix_mode", "wrap_s", "wrap_t", "add_prev",
    "utc_lod", "alpha_sel",
)


def move_tev_stage(material, source, target):
    """Move one TEV stage (with its order/swap/indirect data) to *target*."""
    if material is None:
        return False
    data = material_data(material)
    if data is None:
        return False
    try:
        source = int(source)
        target = int(target)
    except (TypeError, ValueError):
        return False
    if source < 0 or target < 0 or source > 15 or target > 15:
        return False
    used = [index for index, _stage in _used_stages(data)]
    if source not in used or target not in used or source == target:
        return False
    if len(used) < 2:
        return False
    for key, fill in (("tevStage", None), ("tevOrder", None),
                      ("tevSwapMode", None)):
        data[key] = _move_stage_entry(
            data.get(key), source, target, fill)
    for key in ("kColorSel", "kAlphaSel"):
        if data.get(key) is not None:
            data[key] = _move_stage_entry(
                data.get(key), source, target, 0)
    had_indirect = bool(data.get("indirect"))
    bmd = _ensure_indirect_collections(material)
    active_indirect = False
    if bmd is not None:
        if had_indirect:
            sync_indirect_properties(material, data)
        items = list(bmd.indirect_tevs)
        if len(items) > max(source, target):
            states = [
                {field: getattr(item, field) for field in _INDIRECT_TEV_FIELDS}
                for item in items
            ]
            default = {field: getattr(items[0], field)
                       for field in _INDIRECT_TEV_FIELDS}
            default["enabled"] = False
            default["matrix_id"] = "0"
            default["matrix_choice"] = "1"
            default["matrix_mode"] = "OFFSET"
            states = _move_stage_entry(states, source, target, default)
            begin_sync()
            try:
                for item, state in zip(items, states):
                    for field, value in state.items():
                        setattr(item, field, value)
            finally:
                end_sync()
            active_indirect = any(bool(item.enabled) for item in items)
    _write_shader_data(material, data, sync_tev=False)
    if bmd is not None and (active_indirect or had_indirect):
        write_indirect_props(material, sync_tev=False)
    try:
        sync_shader_parameters(material, force=True)
    except Exception:
        pass
    return True


def _default_tev_stage():
    """Neutral TEV stage that passes the previous colour/alpha through."""
    return {
        "u0": 0xFF,
        "colorIn": [15, 15, 15, 0],
        "colorOp": 0, "colorBias": 0, "colorScale": 0,
        "colorClamp": 1, "colorReg": 0,
        "alphaIn": [7, 7, 7, 0],
        "alphaOp": 0, "alphaBias": 0, "alphaScale": 0,
        "alphaClamp": 1, "alphaReg": 0,
        "u19": 0xFF,
    }


def _default_indirect_tev_state(values):
    state = dict(values)
    state["enabled"] = False
    state["indirect_stage"] = "0"
    state["format"] = "0"
    state["bias"] = "0"
    state["matrix_id"] = "0"
    state["matrix_choice"] = "1"
    state["matrix_mode"] = "OFFSET"
    state["wrap_s"] = "0"
    state["wrap_t"] = "0"
    state["add_prev"] = False
    state["utc_lod"] = False
    state["alpha_sel"] = "0"
    return state


def _indirect_tev_states(material):
    bmd = _ensure_indirect_collections(material)
    if bmd is None:
        return None, []
    items = list(bmd.indirect_tevs)
    states = [{field: getattr(item, field) for field in _INDIRECT_TEV_FIELDS}
              for item in items]
    return bmd, states


def _set_indirect_tev_states(bmd, states):
    if bmd is None:
        return
    begin_sync()
    try:
        for item, state in zip(bmd.indirect_tevs, states):
            for field, value in state.items():
                setattr(item, field, value)
    finally:
        end_sync()


def add_tev_stage(material):
    """Append a default TEV stage at the end; return its index or -1."""
    if material is None:
        return -1
    data = material_data(material)
    if data is None:
        return -1
    used = _used_stages(data)
    index = (max(index for index, _stage in used) + 1) if used else 0
    if not 0 <= index < 16:
        return -1
    stages = list(data.get("tevStage") or [])
    while len(stages) <= index:
        stages.append(None)
    stages[index] = _default_tev_stage()
    data["tevStage"] = stages
    orders = list(data.get("tevOrder") or [])
    while len(orders) <= index:
        orders.append(None)
    orders[index] = [0xFF, 0xFF, 4, 0xFF]
    data["tevOrder"] = orders
    swap_modes = list(data.get("tevSwapMode") or [])
    while len(swap_modes) <= index:
        swap_modes.append(None)
    swap_modes[index] = [0, 0, 0xFF, 0xFF]
    data["tevSwapMode"] = swap_modes
    for key, value in (("kColorSel", 12), ("kAlphaSel", 28)):
        values = list(data.get(key) or [])
        while len(values) <= index:
            values.append(0)
        values[index] = int(value)
        data[key] = values
    try:
        count = int(data.get("tevStageCount", 0) or 0)
    except (TypeError, ValueError):
        count = 0
    data["tevStageCount"] = max(count, index + 1)
    had_indirect = bool(data.get("indirect"))
    bmd = _ensure_indirect_collections(material)
    active_indirect = False
    if bmd is not None:
        if had_indirect:
            sync_indirect_properties(material, data)
        bmd, states = _indirect_tev_states(material)
        if bmd is not None:
            while len(states) <= index:
                states.append(_default_indirect_tev_state(states[0]))
            states[index] = _default_indirect_tev_state(states[index])
            _set_indirect_tev_states(bmd, states)
            active_indirect = any(bool(state["enabled"]) for state in states)
    _write_shader_data(material, data, sync_tev=False)
    if bmd is not None and (had_indirect or active_indirect):
        write_indirect_props(material, sync_tev=False)
    try:
        sync_shader_parameters(material, force=True)
    except Exception:
        pass
    return index


def delete_tev_stage(material, index):
    """Remove one TEV stage and shift the following stages up."""
    if material is None:
        return False
    data = material_data(material)
    if data is None:
        return False
    try:
        index = int(index)
    except (TypeError, ValueError):
        return False
    used = _used_stages(data)
    if index < 0 or index >= 16 or len(used) <= 1:
        return False
    if not any(item_index == index for item_index, _stage in used):
        return False
    for key, fill in (("tevStage", None), ("tevOrder", None),
                      ("tevSwapMode", None)):
        values = list(data.get(key) or [])
        length = max(len(values), index + 1)
        if index < len(values):
            values.pop(index)
        while len(values) < length:
            values.append(fill)
        data[key] = values
    for key, fill in (("kColorSel", 0), ("kAlphaSel", 0)):
        values = list(data.get(key) or [])
        length = max(len(values), index + 1)
        if index < len(values):
            values.pop(index)
        while len(values) < length:
            values.append(fill)
        data[key] = values
    try:
        count = int(data.get("tevStageCount", 0) or 0)
    except (TypeError, ValueError):
        count = 0
    data["tevStageCount"] = max(0, count - 1)
    had_indirect = bool(data.get("indirect"))
    bmd = _ensure_indirect_collections(material)
    active_indirect = False
    if bmd is not None:
        if had_indirect:
            sync_indirect_properties(material, data)
        bmd, states = _indirect_tev_states(material)
        if bmd is not None:
            if 0 <= index < len(states):
                states.pop(index)
                states.append(_default_indirect_tev_state(states[0]))
            _set_indirect_tev_states(bmd, states)
            active_indirect = any(bool(state["enabled"]) for state in states)
    _write_shader_data(material, data, sync_tev=False)
    if bmd is not None and (had_indirect or active_indirect):
        write_indirect_props(material, sync_tev=False)
    try:
        sync_shader_parameters(material, force=True)
    except Exception:
        pass
    return True


def _stage_uses_texture(stage):
    """True when a TEV stage reads TEXC/TEXA from its TexMap."""
    if not stage:
        return False
    def values(key):
        for value in stage.get(key) or ():
            try:
                yield int(value)
            except (TypeError, ValueError):
                continue
    # Color inputs 8/9 are TEXC/TEXA; color 4 is C1, not a texture.
    # Alpha input 4 is TEXA.
    return (any(value in (8, 9) for value in values("colorIn"))
            or any(value == 4 for value in values("alphaIn")))


SHADER_DEFAULTS_PROP = "bmd_param_defaults"
TEXTURE_MATRIX_MAP_PROP = "bmd_tex_matrix_map"
SHADER_DEFAULT_KEYS = ("matColor", "tevColor", "kColor", "texMtx",
                       "postTexMtx", "texCoord", "tevSwapTable", "alphaComp",
                       "cull", "blend", "flags", "zMode", "zCompLoc", "dither",
                       "fog", "colorChanCount", "colorChan", "ambColor",
                       "light")
_SWAP_TABLE_PARTS = ("r", "g", "b", "a")
_SWAP_TABLE_IDENTITY = (0, 1, 2, 3)
_SHADER_SYNCING = False
_SHADER_SYNC_PENDING = set()
_INDIRECT_SYNC_PENDING = set()
_SHADING_UPDATE_PENDING = set()
_FRONTFACE_UPDATE_PENDING = set()
_TEV_STAGE_UPDATE_PENDING = set()
_TEV_STAGE_PREVIEW_PENDING = set()
_TEV_REWIRE_PENDING = set()
_TEV_REBUILD_PENDING = set()
# Materials whose TEV preview updates are deferred to a timer, mapped to the
# MAT3 signature their preview was last synchronised with.  Undo/redo restores
# MAT3 before that timer runs, so the preview has to be rebuilt from the
# restored data when the signature changes.
_TEV_UNDO_SYNC = {}
# Material property included in Blender's undo snapshot: the MAT3 data
# signature the generated preview nodes currently match.  After Undo/Redo the
# snapshot restores this together with the node tree, so a preview that is
# already up to date does not need to be rebuilt a second time.
PREVIEW_SIG_PROP = "bmd_tev_preview_sig"
# Same idea for deferred indirect-branch edits.
_INDIRECT_UNDO_SYNC = {}
# While a TEV tree's own update callback is running, material edits must not
# create shader nodes (their group sockets are not declared yet, and BMDTevTree
# cannot be modified re-entrantly).  Setters queue their preview part here and
# the structure-guard timer flushes it after the operator returns.
_PREVIEW_DEFERRED = False
_DEFERRED_PREVIEW_JOBS = []
_MUTE_PREVIEW_MATERIALS = set()


def _note_mute_preview_material(material):
    if material is not None:
        try:
            _MUTE_PREVIEW_MATERIALS.add(str(material.name))
        except Exception:
            pass


def _queue_preview_job(material, kind, *args):
    if material is None:
        return False
    if str(kind) == "mute":
        _note_mute_preview_material(material)
    job = (str(material.name), str(kind), tuple(args))
    if job not in _DEFERRED_PREVIEW_JOBS:
        _DEFERRED_PREVIEW_JOBS.append(job)
    return True


def _flush_editor_mute_traces():
    try:
        from . import tev_graph
        tev_graph.flush_mute_trace_refresh()
    except Exception:
        pass


def flush_deferred_previews(flush_editor=True):
    """Run preview node updates queued during a TEV tree update callback."""
    global _PREVIEW_DEFERRED
    if not _DEFERRED_PREVIEW_JOBS:
        _PREVIEW_DEFERRED = False
        if flush_editor:
            _flush_editor_mute_traces()
        return False
    jobs = list(_DEFERRED_PREVIEW_JOBS)
    _DEFERRED_PREVIEW_JOBS.clear()
    _PREVIEW_DEFERRED = False
    changed = False
    touched = {}
    for name, kind, args in jobs:
        material = bpy.data.materials.get(name)
        if material is None:
            continue
        try:
            if kind == "indirect":
                layout = bool(args[0]) if args else True
                if update_indirect_preview(material, layout=layout):
                    changed = True
                    touched[name] = material
            elif kind == "texmtx_attach":
                slot, matrix_index = args
                if _attach_texture_matrix_preview(material, int(slot),
                                                  matrix_index):
                    changed = True
                    touched[name] = material
            elif kind == "texcoord":
                texcoords, identity, slot = args
                data = material_data(material)
                tree = getattr(material, "node_tree", None)
                if data is not None and tree is not None:
                    _refresh_texcoord_consumers(
                        material, data, [int(item) for item in texcoords])
                    if identity:
                        _remove_stale_texgen_nodes(tree, int(slot))
                    layout_material_tree(material)
                    changed = True
                    touched[name] = material
            elif kind == "rewire":
                if rewire_tev_preview(material, layout=True):
                    changed = True
                    touched[name] = material
            elif kind == "mute":
                indices = (list(args[0])
                           if args and isinstance(args[0], (list, tuple, set))
                           else list(args))
                if update_tev_stages_after_mute(material, indices):
                    changed = True
                    touched[name] = material
        except Exception:
            pass
    for material in touched.values():
        _mark_preview_synced(material)
    if flush_editor:
        _flush_editor_mute_traces()
    return changed


def _shader_color_value(data, kind, index):
    """Engine-visible 0..1 preview of a MAT3 color."""
    values = _shader_color_values(data, kind, index)
    return tuple(_bmd_component(value, wrap=True) for value in values)


def _shader_matrix_value(data, index):
    entry = _shader_matrix_entry(data, index) or _IDENTITY_TEXMTX
    location, rotation, scale = _texmtx_srt(entry)
    # The panel property is a native Blender angle field (radians internally).
    return (float(location[0]), float(location[1]),
            float(rotation), float(scale[0]), float(scale[1]))


def _shader_matrix_center(data, index):
    """Constant texture-space pivot of one MAT3 matrix."""
    entry = _shader_matrix_entry(data, index) or _IDENTITY_TEXMTX
    center = list(entry.get("center") or [0.5, 0.5, 0.5])
    center += [0.5] * (3 - len(center))
    return tuple(float(value) for value in center[:3])


def _shader_param_value(params, path):
    if "." in path:
        group_name, attr = path.split(".", 1)
        group = getattr(params, group_name)
        value = getattr(group, attr)
    else:
        value = getattr(params, path)
    if isinstance(value, (bool, int, str)):
        return (value,)
    if isinstance(value, float):
        return (float(value),)
    return tuple(float(item) for item in value)


def _shader_param_assign(params, path, values):
    if "." in path:
        group_name, attr = path.split(".", 1)
        group = getattr(params, group_name)
        if attr == "rotation":
            group.rotation = float(values[0])
        elif attr in {"projection", "effect", "r", "g", "b", "a"}:
            setattr(group, attr, str(values[0]))
        elif attr == "maya":
            group.maya = bool(values[0])
        else:
            setattr(group, attr, values)
    else:
        setattr(params, path, values)


def _shader_parameter_updates(material):
    """Current panel values for every shader parameter property."""
    params = getattr(getattr(material, "bmd", None), "shader_params", None)
    if params is None:
        return None, None
    data = material_data(material)
    if not data:
        return None, None

    updates = {"mat_color": _shader_color_value(data, "matColor", 0),
               "mat_color_1": _shader_color_value(data, "matColor", 1)}
    for index in range(4):
        updates[f"c{index}"] = _shader_color_value(data, "tevColor", index)
        updates[f"k{index}"] = _shader_color_value(data, "kColor", index)
    for index in range(bc.BTK_MATRIX_COUNT):
        value = _shader_matrix_value(data, index)
        updates[f"tex{index}.location"] = (value[0], value[1])
        updates[f"tex{index}.rotation"] = (value[2],)
        updates[f"tex{index}.scale"] = (value[3], value[4])
        updates[f"tex{index}.center"] = _shader_matrix_center(data, index)
        entry = _shader_matrix_entry(data, index) or _IDENTITY_TEXMTX
        attributes = int(entry.get("type", 0) or 0)
        updates[f"tex{index}.projection"] = (
            str(int(entry.get("projection", 1) or 0)),)
        updates[f"tex{index}.effect"] = (str(attributes & 0x3F),)
        updates[f"tex{index}.maya"] = (bool(attributes & 0x80),)
        matrix = list(entry.get("matrix") or _IDENTITY_TEXMTX["matrix"])
        matrix += [0.0] * (16 - len(matrix))
        updates[f"tex{index}.matrix"] = tuple(float(v) for v in matrix[:16])
    for index in range(4):
        values = (_swap_table_values(_swap_table_entry(data, index))
                  or _SWAP_TABLE_IDENTITY)
        for part, value in zip(_SWAP_TABLE_PARTS, values):
            updates[f"swap{index}.{part}"] = (str(int(value)),)
    return params, updates


def _shader_parameter_differs(params, updates):
    for prop, values in updates.items():
        current = _shader_param_value(params, prop)
        if len(current) != len(values):
            return True
        if (prop.startswith("swap")
                and prop.endswith((".r", ".g", ".b", ".a"))):
            if str(current[0]) != str(values[0]):
                return True
            continue
        if prop.endswith(".projection") or prop.endswith(".effect"):
            if str(current[0]) != str(values[0]):
                return True
            continue
        if prop.endswith(".maya"):
            if bool(current[0]) != bool(values[0]):
                return True
            continue
        if prop.endswith(".rotation"):
            # Angle properties are stored in radians.
            tolerance = 1e-4
        else:
            tolerance = 0.01 if prop.startswith("tex") else (1.0 / 255.0)
        if any(abs(float(a) - float(b)) > tolerance
               for a, b in zip(current, values)):
            return True
    return False


def sync_shader_parameters(material, force=False, only=None):
    """Mirror the active MAT3 values into the panel properties.

    *only* optionally limits the sync to a subset of property paths, so a
    texture-matrix edit does not touch colour fields (and their preview nodes).
    """
    global _SHADER_SYNCING

    if _UNDO_BUSY:
        return False
    data = material_data(material)
    if data is not None and ensure_color_chan_count(data):
        _write_shader_data(material, data)
    params, updates = _shader_parameter_updates(material)
    if params is None:
        return False
    if only is not None:
        updates = {prop: values for prop, values in updates.items()
                   if only(prop)}
    if not force and not _shader_parameter_differs(params, updates):
        return False

    _SHADER_SYNCING = True
    try:
        for prop, values in updates.items():
            _shader_param_assign(params, prop, values)
    finally:
        _SHADER_SYNCING = False
    try:
        _SHADER_SYNC_PENDING.discard(material.as_pointer())
    except Exception:
        pass
    return True


def schedule_shader_parameter_sync(material):
    """Queue a property sync after the current draw has finished.

    Blender forbids writing ID data from a panel draw callback, so the values
    are refreshed from a short timer instead.
    """
    if material is None:
        return False
    params, updates = _shader_parameter_updates(material)
    if params is None or not _shader_parameter_differs(params, updates):
        return False
    try:
        key = material.as_pointer()
    except Exception:
        return False
    if key in _SHADER_SYNC_PENDING:
        return False
    _SHADER_SYNC_PENDING.add(key)
    name = material.name

    def run():
        _SHADER_SYNC_PENDING.discard(key)
        try:
            if _UNDO_BUSY:
                return None
            # Undo may have freed or replaced the material; never dereference
            # the struct captured in this timer's closure.
            target = bpy.data.materials.get(name)
            if target is None or target.as_pointer() != key:
                return None
            sync_shader_parameters(target, force=True)
            _tag_redraw_all()
        except Exception:
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.01)
    return True


def schedule_indirect_update(material):
    """Queue an Indirect write + preview refresh after the UI event.

    Editing a matrix coefficient or another Indirect field from a property
    update callback must not rebuild the node tree synchronously: Blender may
    still be drawing the panel or iterating the property, which can crash.
    """
    if material is None:
        return False
    mark_indirect_undo_sync(material)
    try:
        key = material.as_pointer()
    except Exception:
        return False
    if key in _INDIRECT_SYNC_PENDING:
        return False
    _INDIRECT_SYNC_PENDING.add(key)
    name = material.name

    def run():
        _INDIRECT_SYNC_PENDING.discard(key)
        try:
            if _UNDO_BUSY:
                return None
            target = bpy.data.materials.get(name)
            if target is None or target.as_pointer() != key:
                return None
            if write_indirect_props(target):
                if update_indirect_preview(target):
                    mark_indirect_undo_sync(
                        target, _material_data_signature(target))
            _tag_redraw_all()
        except Exception:
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.01)
    return True


def _schedule_material_job(pending, material, callback):
    """Run one material job after the current UI event has finished."""
    if material is None:
        return False
    try:
        key = material.as_pointer()
    except Exception:
        return False
    if key in pending:
        return False
    pending.add(key)
    name = material.name

    def run():
        pending.discard(key)
        try:
            if _UNDO_BUSY:
                return None
            target = bpy.data.materials.get(name)
            if target is None or target.as_pointer() != key:
                return None
            callback(target)
            _tag_redraw_all()
        except Exception:
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.01)
    return True


def schedule_shading_update(material):
    """Rewire the final alpha/shading path after the current property edit."""
    return _schedule_material_job(_SHADING_UPDATE_PENDING, material,
                                  sync_shading)


def schedule_frontface_update(material):
    """Update the front-face culling wrapper after the current edit."""
    return _schedule_material_job(_FRONTFACE_UPDATE_PENDING, material,
                                  sync_frontface_culling)


def _material_data_signature(material):
    """Stable hash of the material's active MAT3 data."""
    data = material_data(material)
    if data is None:
        return None
    try:
        blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _mark_preview_synced(material, signature=None):
    """Record that generated TEV nodes match this MAT3 signature.

    The property lives on the material, so Blender's undo snapshots restore it
    together with the generated node tree.
    """
    if material is None:
        return
    if signature is None:
        signature = _material_data_signature(material)
    if not signature:
        return
    try:
        if str(material.get(PREVIEW_SIG_PROP, "")) != signature:
            material[PREVIEW_SIG_PROP] = signature
    except Exception:
        pass


def _preview_matches_data(material, signature=None):
    if material is None:
        return False
    if signature is None:
        signature = _material_data_signature(material)
    if not signature:
        return False
    try:
        return str(material.get(PREVIEW_SIG_PROP, "")) == signature
    except Exception:
        return False


def mark_tev_undo_sync(material):
    """Remember the MAT3 state this material's TEV preview is following."""
    if material is None:
        return
    signature = _material_data_signature(material)
    if signature is None:
        return
    try:
        _TEV_UNDO_SYNC[material.name] = signature
    except Exception:
        pass


def mark_indirect_undo_sync(material, signature=None):
    """Remember that the indirect branch must follow undo/redo."""
    if material is None:
        return
    try:
        _INDIRECT_UNDO_SYNC[material.name] = signature
    except Exception:
        pass


def schedule_tev_stage_update(material, index):
    """Refill one TEV stage group after the current property edit."""
    if material is None:
        return False
    mark_tev_undo_sync(material)
    try:
        key = material.as_pointer()
    except Exception:
        return False
    pending = (key, int(index))
    if pending in _TEV_STAGE_UPDATE_PENDING:
        return False
    _TEV_STAGE_UPDATE_PENDING.add(pending)
    name = material.name
    stage_index = int(index)

    def run():
        if pending not in _TEV_STAGE_UPDATE_PENDING:
            return None
        _TEV_STAGE_UPDATE_PENDING.discard(pending)
        try:
            if _UNDO_BUSY:
                return None
            target = bpy.data.materials.get(name)
            if target is None or target.as_pointer() != key:
                return None
            update_tev_stage_group(target, stage_index)
            _mark_preview_synced(target)
            _tag_redraw_all()
        except Exception:
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.01)
    return True


def schedule_tev_stage_preview(material, index):
    """Refill one stage group and rewire the TEV inputs after the edit."""
    if material is None:
        return False
    mark_tev_undo_sync(material)
    try:
        key = material.as_pointer()
    except Exception:
        return False
    pending = (key, int(index))
    if pending in _TEV_STAGE_PREVIEW_PENDING:
        return False
    _TEV_STAGE_PREVIEW_PENDING.add(pending)
    name = material.name
    stage_index = int(index)

    def run():
        # A synchronous operator edit can flush this job before the timer runs.
        if pending not in _TEV_STAGE_PREVIEW_PENDING:
            return None
        _TEV_STAGE_PREVIEW_PENDING.discard(pending)
        try:
            if _UNDO_BUSY:
                return None
            target = bpy.data.materials.get(name)
            if target is None or target.as_pointer() != key:
                return None
            update_tev_stage_preview(target, stage_index)
            _tag_redraw_all()
        except Exception:
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.01)
    return True


def flush_tev_stage_preview(material, index):
    """Apply a queued stage preview edit now (inside an UNDO operator).

    Doing the preview update before the operator returns keeps the material
    node tree inside the same undo snapshot as MAT3 and the TEV Editor graph,
    and cancels the deferred timer so it cannot touch data after Undo/Redo.
    """
    if material is None:
        return False
    try:
        key = material.as_pointer()
        stage_index = int(index)
    except Exception:
        return False
    pending = (key, stage_index)
    _TEV_STAGE_PREVIEW_PENDING.discard(pending)
    _TEV_STAGE_UPDATE_PENDING.discard(pending)
    try:
        if _UNDO_BUSY:
            return False
        changed = update_tev_stage_preview(material, stage_index)
        _mark_preview_synced(material)
        _tag_redraw_all()
        return bool(changed)
    except Exception:
        return False


def schedule_tev_rewire(material):
    """Reconnect the existing TEV stages after a non-stage edit."""
    if material is None:
        return False
    mark_tev_undo_sync(material)
    return _schedule_material_job(_TEV_REWIRE_PENDING, material,
                                  rewire_tev_preview)


def schedule_tev_preview_rebuild(material):
    """Rebuild only the TEV chain after an input/raster/register edit."""
    if material is None:
        return False
    mark_tev_undo_sync(material)
    return _schedule_material_job(_TEV_REBUILD_PENDING, material,
                                  rebuild_tev_preview)


def _stored_shader_defaults(material):
    """Imported shader defaults without writing anything (safe in draw)."""
    raw = material.get(SHADER_DEFAULTS_PROP) if material is not None else None
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _shader_defaults(material, data):
    """Static values of the shader parameters, captured before the first edit.

    A snapshot saved by an older build may lack the keys added later (blend,
    cull, flags, zMode, zCompLoc).  Fill only those missing keys from *data*,
    which is still unedited when the writers call this helper.
    """
    raw = material.get(SHADER_DEFAULTS_PROP) if material is not None else None
    changed = not raw
    defaults = {}
    if raw:
        try:
            value = json.loads(raw)
        except Exception:
            value = None
        if isinstance(value, dict):
            defaults = value
    for key in SHADER_DEFAULT_KEYS:
        if key not in defaults and key in data:
            defaults[key] = copy.deepcopy(data.get(key))
            changed = True
    if material is not None and changed:
        try:
            material[SHADER_DEFAULTS_PROP] = json.dumps(
                defaults, separators=(",", ":"))
        except Exception:
            pass
    return defaults


def capture_shader_defaults(material):
    """Remember the imported shader values used by the reset buttons."""
    data = material_data(material)
    if data is None:
        return False
    if material.get(SHADER_DEFAULTS_PROP):
        material.pop(SHADER_DEFAULTS_PROP, None)
    material.pop(SWAP_TABLES_ADDED_PROP, None)
    material.pop(MATRIX_ADDED_PROP, None)
    material.pop(INDIRECT_MAPS_ADDED_PROP, None)
    material.pop(INDIRECT_MATRICES_ADDED_PROP, None)
    defaults = _shader_defaults(material, data)
    # Indirect has its own reset UI and is not part of the general panel
    # migration; capture it only when the material itself is created/imported.
    defaults["indirect"] = copy.deepcopy(data.get("indirect"))
    try:
        material[SHADER_DEFAULTS_PROP] = json.dumps(
            defaults, separators=(",", ":"))
    except Exception:
        pass
    sync_shader_parameters(material, force=True)
    return True


def ensure_indirect_defaults(material):
    """Add the imported indirect block to snapshots saved before it existed."""
    defaults = _stored_shader_defaults(material)
    if defaults is None or "indirect" in defaults:
        return
    data = material_data(material)
    if data is None:
        return
    defaults["indirect"] = data.get("indirect")
    try:
        material[SHADER_DEFAULTS_PROP] = json.dumps(
            defaults, separators=(",", ":"))
    except Exception:
        pass


def _shader_color_values(data, kind, index):
    if kind == "matColor":
        entries = data.get("matColor") or []
        raw = (entries[index] if 0 <= index < len(entries) and entries[index]
               else [255, 255, 255, 255])
    elif kind == "kColor":
        entries = data.get("kColor") or []
        raw = (entries[index] if 0 <= index < len(entries) and entries[index]
               else [255, 255, 255, 255])
    elif kind == "tevColor":
        entries = data.get("tevColor") or []
        raw = (entries[index] if 0 <= index < len(entries) and entries[index]
               else [0, 0, 0, 255])
    else:
        raw = [255, 255, 255, 255]
    values = list(raw)[:4]
    values += [255] * (4 - len(values))
    return values


def _signed_band(value):
    """256-wide signed C band: -256..-1 -> -1, 0..255 -> 0, etc."""
    try:
        return int(float(value) // 256.0)
    except (TypeError, ValueError):
        return 0


def write_shader_color_local(material, kind, index, value):
    """Store a colour-field edit inside the component's local raw band.

    The colour widget works in 0..1, but C/K registers can store signed s16
    values.  The widget maps 0..1 onto the current 256-wide C/K band instead of
    replacing the raw value with ``widget * 255``.  For example, band ``-1``
    maps 0.0/0.5/1.0 to -256/-128/-1, while band ``1`` maps 0.5 to 384.
    """
    # sync_shader_parameters() writes MAT3 values into the panel properties.
    # Their update callbacks must not write those values back into MAT3: a
    # stale callback value would undo a raw-band edit made in the meantime.
    if _SHADER_SYNCING:
        return
    data = material_data(material)
    if data is None:
        return
    old_values = _shader_color_values(data, kind, index)
    incoming = [float(component) for component in list(value)[:4]]
    while len(incoming) < 4:
        incoming.append(1.0)
    target = []
    for channel in range(4):
        try:
            new = max(0.0, min(1.0, float(incoming[channel])))
        except (TypeError, ValueError):
            new = 1.0
        target.append(int(round(new * 255.0)))

    values = []
    for channel in range(4):
        old = (float(old_values[channel])
               if channel < len(old_values) else 255.0)
        value = target[channel]
        if kind in {"tevColor", "kColor"}:
            value += _signed_band(old) * 256
        values.append(value)
    _shader_defaults(material, data)
    if kind == "matColor":
        values = [max(0, min(255, value)) for value in values]
        entries = data.setdefault("matColor", [])
        while len(entries) <= index:
            entries.append([255, 255, 255, 255])
    elif kind == "kColor":
        values = [max(-32768, min(32767, value)) for value in values]
        entries = data.setdefault("kColor", [])
        while len(entries) <= index:
            entries.append([255, 255, 255, 255])
    elif kind == "tevColor":
        values = [max(-32768, min(32767, value)) for value in values]
        entries = data.setdefault("tevColor", [])
        while len(entries) <= index:
            entries.append([0, 0, 0, 255])
    else:
        return
    entries[index] = values
    _write_shader_data(material, data, sync_tev=False)
    _update_shader_parameter_nodes(material, kind, index, data)
    try:
        from . import tev_graph
        tev_graph.sync_color(material, kind, index, data=data)
    except Exception:
        pass


def get_shader_color_raw(material, kind, index):
    """Unclamped stored TEV/Konst color components (signed s16)."""
    data = material_data(material) or {}
    return tuple(float(value)
                 for value in _shader_color_values(data, kind, index))


def set_shader_color_raw(material, kind, index, value):
    """Store exact raw TEV/Konst components without normalising them to 0..1."""
    data = material_data(material)
    if data is None:
        return
    _shader_defaults(material, data)
    values = [int(round(float(v))) for v in list(value)[:4]]
    values += [255] * (4 - len(values))
    index = max(0, min(3, int(index)))
    if kind == "kColor":
        values = [max(-32768, min(32767, v)) for v in values]
        entries = data.setdefault("kColor", [])
        while len(entries) <= index:
            entries.append([255, 255, 255, 255])
    elif kind == "tevColor":
        values = [max(-32768, min(32767, v)) for v in values]
        entries = data.setdefault("tevColor", [])
        while len(entries) <= index:
            entries.append([0, 0, 0, 255])
    else:
        return
    entries[index] = values
    _write_shader_data(material, data, sync_tev=False)
    _update_shader_parameter_nodes(material, kind, index, data)
    try:
        from . import tev_graph
        tev_graph.sync_color(material, kind, index, data=data)
    except Exception:
        pass
    sync_shader_parameters(material, force=True)


def _shader_matrix_table(index):
    """``(table name, slot)`` for a BTK track index (normal or post)."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        return None, None
    if 0 <= index < bc.BTK_NORMAL_MATRIX_COUNT:
        return "texMtx", index
    if bc.BTK_NORMAL_MATRIX_COUNT <= index < bc.BTK_MATRIX_COUNT:
        return "postTexMtx", index - bc.BTK_NORMAL_MATRIX_COUNT
    return None, None


def _shader_matrix_entry(data, index):
    table, slot = _shader_matrix_table(index)
    if table is None:
        return None
    entries = data.get(table) or []
    entry = entries[slot] if 0 <= slot < len(entries) else None
    return entry if isinstance(entry, dict) else None


def _shader_matrix_default(defaults, table, slot):
    """Captured matrix, or identity for a matrix created after the capture."""
    entries = (defaults or {}).get(table) or []
    if 0 <= slot < len(entries) and isinstance(entries[slot], dict):
        return entries[slot]
    return _IDENTITY_TEXMTX


def _swap_table_entry(data, index):
    """Raw ``[r, g, b, a]`` of one MAT3 swap table, or ``None``."""
    entries = (data or {}).get("tevSwapTable") or []
    index = int(index)
    if not (0 <= index < len(entries)):
        return None
    entry = entries[index]
    if not isinstance(entry, (list, tuple)):
        return None
    return list(entry)[:4]


def _swap_table_values(entry):
    """Validated ``(r, g, b, a)`` channels, or ``None`` when absent."""
    if entry is None:
        return None
    values = []
    for value in list(entry)[:4]:
        try:
            values.append(max(0, min(3, int(value))))
        except (TypeError, ValueError):
            values.append(0)
    values += [0] * (4 - len(values))
    return tuple(values)


def _swap_table_usage(data):
    """``{table index: {stage indices}}`` for the active TEV stages."""
    modes = (data or {}).get("tevSwapMode") or []
    usage = {}
    for stage_index, _stage in _used_stages(data or {}):
        if stage_index >= len(modes) or not modes[stage_index]:
            continue
        for selector in list(modes[stage_index])[:2]:
            try:
                table = int(selector)
            except (TypeError, ValueError):
                continue
            if 0 <= table < 4:
                usage.setdefault(table, set()).add(stage_index)
    return usage


SWAP_TABLES_ADDED_PROP = "bmd_swap_tables_added"


def _swap_tables_added(material):
    """Bitmask of swap table slots created from the Colors tab."""
    try:
        return int(material.get(SWAP_TABLES_ADDED_PROP, 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


def _swap_table_channels(data, index):
    """Channel map of one table, e.g. ``RGBA`` or ``BGRA``."""
    values = (_swap_table_values(_swap_table_entry(data, index))
              or _SWAP_TABLE_IDENTITY)
    return "".join("RGBA"[value] for value in values)


def _swap_table_label_from_data(data, index):
    return (f"Swap Table {int(index)} \u00b7 "
            f"{_swap_table_channels(data, index)}")


def swap_table_label(material, index):
    """Display label of one MAT3 swap table, e.g. ``Swap Table 1 · BGRA``."""
    data = material_data(material) or {}
    return _swap_table_label_from_data(data, index)


def swap_table_parameters(material):
    """``(index, label)`` rows for the Colors tab."""
    data = material_data(material)
    if not data:
        return []
    usage = _swap_table_usage(data)
    # Table 0 is mandatory: it is the fallback used when a Swap Table node is
    # disconnected and can never be removed, so keep it visible even when no
    # stage currently selects it.
    visible = {0}
    visible.update(usage)
    added = _swap_tables_added(material)
    visible.update(index for index in range(4) if added & (1 << index))
    return [(index, _swap_table_label_from_data(data, index))
            for index in sorted(visible)]


def _stage_swap_mode_values(data, stage_index):
    """``[rasSel, texSel, pad, pad]`` of one TEV stage's swap mode."""
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return None
    modes = (data or {}).get("tevSwapMode") or []
    entry = modes[stage_index] if 0 <= stage_index < len(modes) else None
    if not isinstance(entry, (list, tuple)) or not entry:
        entry = [0, 0, 0xFF, 0xFF]
    values = []
    for value in list(entry)[:4]:
        try:
            values.append(int(value))
        except (TypeError, ValueError):
            values.append(0xFF)
    values += [0xFF] * (4 - len(values))
    return values


def _swap_mode_side_index(side):
    text = str(side or "").upper()
    if text in {"RASTER", "RAS", "R"} or text.startswith("RAS"):
        return 0
    if text in {"TEXTURE", "TEX", "T"} or text.startswith("TEX"):
        return 1
    return None


def stage_swap_table_index(material, stage_index, side, data=None):
    """Swap table index selected for Raster (0) or Texture (1) on a stage."""
    if data is None:
        data = material_data(material)
    if data is None:
        return None
    side_index = _swap_mode_side_index(side)
    values = _stage_swap_mode_values(data, stage_index)
    if side_index is None or values is None:
        return None
    value = int(values[side_index])
    return value if 0 <= value < 4 else None


def set_stage_swap_table(material, stage_index, side, table_index):
    """Select the swap table used by Raster or Texture on one TEV stage."""
    data = material_data(material)
    if data is None:
        return False
    side_index = _swap_mode_side_index(side)
    if side_index is None:
        return False
    try:
        stage_index = int(stage_index)
        table_index = int(table_index)
    except (TypeError, ValueError):
        return False
    if stage_index < 0 or table_index not in range(4):
        return False
    _shader_defaults(material, data)
    modes = list(data.get("tevSwapMode") or [])
    while len(modes) <= stage_index:
        modes.append(None)
    values = _stage_swap_mode_values(data, stage_index) or [0, 0, 0xFF, 0xFF]
    if int(values[side_index]) == table_index:
        return True
    values[side_index] = table_index
    modes[stage_index] = values
    data["tevSwapMode"] = modes
    _write_shader_data(material, data)
    sync_shader_parameters(material, force=True,
                           only=lambda prop: prop.startswith("swap"))
    if _PREVIEW_DEFERRED:
        _queue_preview_job(material, "rewire")
    else:
        try:
            rewire_tev_preview(material, layout=True)
        except Exception:
            pass
    try:
        _tag_redraw_all()
    except Exception:
        pass
    return True


def add_swap_table(material):
    """Reveal the first unused swap table slot; returns its index or ``-1``."""
    data = material_data(material)
    if data is None:
        return -1
    visible = {index for index, _label in swap_table_parameters(material)}
    free = [index for index in range(4) if index not in visible]
    if not free:
        return -1
    index = free[0]
    material[SWAP_TABLES_ADDED_PROP] = (
        _swap_tables_added(material) | (1 << index))
    try:
        material.update_tag()
    except Exception:
        pass
    sync_shader_parameters(material, force=True)
    return index


def remove_swap_table(material, index):
    """Delete a swap table, switching its users back to table 0."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        return False
    if index <= 0 or index >= 4:
        return False
    data = material_data(material)
    if data is None:
        return False
    _shader_defaults(material, data)
    entries = data.setdefault("tevSwapTable", [])
    while len(entries) <= index:
        entries.append(None)
    changed = entries[index] is not None
    entries[index] = None
    # TEV stages that selected this table fall back to the mandatory table 0.
    modes = list(data.get("tevSwapMode") or [])
    for stage_index, entry in enumerate(modes):
        if not isinstance(entry, (list, tuple)) or not entry:
            continue
        values = list(entry)
        changed_entry = False
        for side in (0, 1):
            if side >= len(values):
                continue
            try:
                if int(values[side]) == index:
                    values[side] = 0
                    changed_entry = True
            except (TypeError, ValueError):
                continue
        if changed_entry:
            while len(values) < 4:
                values.append(0xFF)
            modes[stage_index] = values
            changed = True
    if modes:
        data["tevSwapMode"] = modes
    added = _swap_tables_added(material)
    if added & (1 << index):
        material[SWAP_TABLES_ADDED_PROP] = added & ~(1 << index)
        changed = True
    if not changed:
        return False
    _write_shader_data(material, data)
    sync_shader_parameters(material, force=True)
    try:
        _refresh_swap_table_preview(material, index)
    except Exception:
        pass
    return True


def write_swap_table_part(material, index, part, value):
    """Store one channel source of a MAT3 swap table."""
    if _SHADER_SYNCING or part not in _SWAP_TABLE_PARTS:
        return
    data = material_data(material)
    if data is None:
        return
    index = int(index)
    if not 0 <= index < 4:
        return
    _shader_defaults(material, data)
    entries = data.setdefault("tevSwapTable", [])
    while len(entries) <= index:
        entries.append(None)
    values = list(_swap_table_values(_swap_table_entry(data, index))
                  or _SWAP_TABLE_IDENTITY)
    try:
        channel = max(0, min(3, int(value)))
    except (TypeError, ValueError):
        channel = 0
    values[_SWAP_TABLE_PARTS.index(part)] = channel
    entries[index] = values
    _write_shader_data(material, data, sync_tev=False)
    try:
        _refresh_swap_table_preview(material, index)
    except Exception:
        pass
    try:
        from . import tev_graph
        tev_graph.sync_swap_table(material, index, data=data)
    except Exception:
        pass


def _matrix_has_data(data, index):
    return _shader_matrix_entry(data, index) is not None


_MATRIX_SOURCE_VALUES = {"POS": 0, "NORMAL": 1, "BINORMAL": 2, "TANGENT": 3}


MATRIX_ADDED_PROP = "bmd_matrix_added"


def _matrix_added(material):
    raw = material.get(MATRIX_ADDED_PROP) if material is not None else None
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        try:
            index = int(item)
        except (TypeError, ValueError):
            continue
        if index not in result:
            result.append(index)
    return result


def _write_matrix_added(material, values):
    try:
        material[MATRIX_ADDED_PROP] = json.dumps(
            sorted({int(value) for value in values}), separators=(",", ":"))
    except Exception:
        pass


def add_texture_matrix(material):
    """Add an empty identity texture matrix, without a texcoord generator.

    Returns the new texture-matrix index, or -1 when MAT3 has no free slot.
    """
    data = material_data(material)
    if data is None:
        return -1
    visible = {int(index)
               for index, _label in generator_matrix_parameters(material)}
    for table, count in (("texMtx", bc.BTK_NORMAL_MATRIX_COUNT),
                         ("postTexMtx", bc.BTK_POST_MATRIX_COUNT)):
        entries = data.get(table)
        if not isinstance(entries, list):
            entries = []
            data[table] = entries
        while len(entries) < count:
            entries.append(None)
        base = bc.BTK_NORMAL_MATRIX_COUNT if table == "postTexMtx" else 0
        for slot in range(count):
            index = slot + base
            entry = entries[slot]
            if isinstance(entry, dict):
                # MAT3 stores identity leftovers for unused slots; they are
                # not listed in generator_matrix_parameters and can be reused.
                if index in visible or not _matrix_is_identity(entry):
                    continue
            entries[slot] = copy.deepcopy(_IDENTITY_TEXMTX)
            added = _matrix_added(material)
            if index not in added:
                added.append(index)
                _write_matrix_added(material, added)
            _write_shader_data(material, data)
            sync_shader_parameters(material, force=True,
                                   only=lambda prop: prop.startswith("tex"))
            return index
    return -1


def _refresh_texcoord_consumers(material, data, texcoords):
    """Reattach every texture node whose generator link changed."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    wanted = {int(index) for index in texcoords}
    owner = _material_preview_owner(material)
    unit_scale = _material_unit_scale(material, owner)
    processed = set()
    # _attach_texgen() can prune UV/Mapping nodes, so never keep a node
    # reference across an iteration that may remove another node.
    for name in [node.name for node in tree.nodes]:
        node = tree.nodes.get(name)
        if node is None or node.type != "TEX_IMAGE":
            continue
        texcoord = node.get(TEV_TEXCOORD_PROP)
        if texcoord is None or int(texcoord) not in wanted:
            continue
        chain_slot = int(node.get(
            TEV_CHAIN_SLOT_PROP, node.get(TEV_IMAGE_SLOT_PROP, 0)))
        sample_id = int(node.get(TEV_SAMPLE_ID_PROP, chain_slot))
        offset = _current_indirect_offset(
            tree, chain_slot, sample_id, node=node)
        _attach_texgen(
            material, node, chain_slot, _texgen_info(data, int(texcoord)),
            offset=offset, unit_scale=unit_scale, indirect_slot=sample_id)
        processed.add(name)
    slot_texcoord = {}
    orders = data.get("tevOrder") or []
    for stage_index, stage in _used_stages(data):
        if not _stage_uses_texture(stage):
            continue
        if stage_index >= len(orders) or not orders[stage_index]:
            continue
        try:
            texcoord = int(orders[stage_index][0])
            slot = int(orders[stage_index][1])
        except (IndexError, TypeError, ValueError):
            continue
        if texcoord in wanted:
            slot_texcoord.setdefault(slot, texcoord)
    try:
        for entry in _indirect_stages(data):
            texcoord = int(entry.get("texcoord"))
            slot = int(entry.get("texmap"))
            if texcoord in wanted:
                slot_texcoord.setdefault(slot, texcoord)
    except (TypeError, ValueError, KeyError):
        pass
    for slot, texcoord in slot_texcoord.items():
        node = tree.nodes.get(f"bmd_tex{int(slot)}")
        if node is None or node.name in processed:
            continue
        offset = _current_indirect_offset(tree, int(slot))
        _attach_texgen(material, node, int(slot),
                       _texgen_info(data, texcoord), offset=offset,
                       unit_scale=unit_scale)


def get_shader_matrix(material, index):
    data = material_data(material) or {}
    entry = _shader_matrix_entry(data, index) or _IDENTITY_TEXMTX
    location, rotation, scale = _texmtx_srt(entry)
    return (float(location[0]), float(location[1]),
            float(rotation), float(scale[0]), float(scale[1]))


def write_shader_matrix(material, index, value, center=None):
    """Store a Mapping-node edit in the active MAT3 texture matrix.

    The rotation component is in radians, matching the panel's ANGLE property.
    *center* is the constant texture-space pivot; when omitted the existing
    MAT3 center is kept.
    """
    global _SHADER_SYNCING

    if _SHADER_SYNCING:
        return
    data = material_data(material)
    if data is None:
        return
    _shader_defaults(material, data)
    table, slot = _shader_matrix_table(index)
    if table is None:
        return
    entries = data.setdefault(table, [])
    while len(entries) <= slot:
        entries.append(None)
    entry = entries[slot]
    if not isinstance(entry, dict):
        entry = copy.deepcopy(_IDENTITY_TEXMTX)
        entries[slot] = entry

    values = list(value)[:5]
    values += [0.0] * (5 - len(values))
    location_x, location_y, rotation_rad, scale_x, scale_y = values
    if center is not None:
        new_center = [float(value) for value in list(center)[:3]]
        new_center += [0.5] * (3 - len(new_center))
        entry["center"] = new_center
    center = list(entry.get("center") or [0.5, 0.5, 0.5])
    center += [0.5] * (3 - len(center))
    ox = float(center[0])
    oy = 1.0 - float(center[1])
    sx = float(scale_x)
    sy = float(scale_y)
    # _texmtx_srt() returns the Mapping node rotation (the MAT3 rotation is
    # negated because the preview V-flip conjugates the matrix).
    mat_rotation = -float(rotation_rad)
    c, s = math.cos(mat_rotation), math.sin(mat_rotation)
    px = c * sx * ox + s * sy * oy
    py = -s * sx * ox + c * sy * oy
    tx = float(location_x) - ox + px
    ty = float(location_y) - oy + py

    entry["scale"] = [sx, sy]
    entry["rotation"] = int(round(mat_rotation * 32768.0 / math.pi))
    entry["translation"] = [tx, -ty]
    _write_shader_data(material, data, sync_tev=False)
    _update_shader_parameter_nodes(material, "texMtx", index, data)
    try:
        from . import tev_graph
        tev_graph.sync_texture_matrix(material, index, data=data)
    except Exception:
        pass


def write_shader_matrix_part(material, index, part, value):
    """Update one Location/Rotation/Scale/Center component of a matrix."""
    data = material_data(material)
    if data is None:
        return
    values = list(_shader_matrix_value(data, index))
    if part == "location":
        values[0] = float(value[0])
        values[1] = float(value[1])
    elif part == "rotation":
        values[2] = float(value)
    elif part == "scale":
        values[3] = float(value[0])
        values[4] = float(value[1])
    elif part == "center":
        write_shader_matrix(material, index, values, center=value)
        return
    elif part in {"projection", "effect", "maya", "matrix"}:
        table, slot = _shader_matrix_table(index)
        if table is None:
            return
        entries = data.setdefault(table, [])
        while len(entries) <= slot:
            entries.append(None)
        entry = entries[slot]
        if not isinstance(entry, dict):
            entry = copy.deepcopy(_IDENTITY_TEXMTX)
            entries[slot] = entry
        if part == "projection":
            entry["projection"] = int(value)
        elif part == "effect":
            current = int(entry.get("type", 0) or 0)
            effect = int(value) & 0x3F
            entry["type"] = (current & ~0x3F) | effect
            # The stored tex-matrix type is derived from the effect: projection
            # effects read three rows, ordinary UV/EnvMap effects only two.
            entry["projection"] = 0 if bc.tex_effect_used_rows(effect) == 3 else 1
        elif part == "maya":
            current = int(entry.get("type", 0) or 0)
            entry["type"] = (current & ~0x80) | (0x80 if value else 0)
        elif part == "matrix":
            matrix = [float(item) for item in list(value)[:16]]
            matrix += [0.0] * (16 - len(matrix))
            entry["matrix"] = matrix
        _write_shader_data(material, data, sync_tev=False)
        _update_shader_parameter_nodes(material, "texMtx", index, data)
        try:
            from . import tev_graph
            tev_graph.sync_texture_matrix(material, index, data=data)
        except Exception:
            pass
        return
    else:
        return
    write_shader_matrix(material, index, values)


COLOR_CHAN_AUTO_PROP = "bmd_color_chan_count_auto"


def _sync_color_chan_count(material, data):
    """Keep auto-raised colorChanCount tied to actual Raster channel usage."""
    if not isinstance(data, dict):
        return False
    try:
        count = int(data.get("colorChanCount", 1) or 1)
    except (TypeError, ValueError):
        count = 1
    required = 2 if _stage_uses_color_channel_1(data) else 1
    auto = bool(material.get(COLOR_CHAN_AUTO_PROP, False))
    changed = False
    if required == 2:
        if count < 2:
            data["colorChanCount"] = 2
            auto = True
            changed = True
    elif auto and count == 2:
        data["colorChanCount"] = 1
        auto = False
        changed = True
    if auto:
        material[COLOR_CHAN_AUTO_PROP] = 1
    elif COLOR_CHAN_AUTO_PROP in material:
        material.pop(COLOR_CHAN_AUTO_PROP, None)
    return changed


def _write_shader_data(material, data, sync_tev=True):
    _sync_color_chan_count(material, data)
    bmd = getattr(material, "bmd", None)
    if bmd is not None:
        try:
            count = int(data.get("colorChanCount", 1) or 1)
            if int(bmd.color_chan_count) != count:
                begin_sync()
                try:
                    bmd.color_chan_count = count
                finally:
                    end_sync()
        except (AttributeError, TypeError, ValueError):
            pass
    bc.set_active_mat3_json(material, json.dumps(data, separators=(",", ":")))
    try:
        material.update_tag()
    except Exception:
        pass
    if sync_tev:
        try:
            from . import tev_graph
            tev_graph.sync_material(material)
        except Exception:
            pass


def _material_preview_owner(material):
    active = getattr(bpy.context, "active_object", None)
    objects = ([active] if active is not None else [])
    objects.extend(obj for obj in bpy.data.objects if obj is not active)
    for obj in objects:
        if obj.type == "MESH":
            if not any(slot.material is material for slot in obj.material_slots):
                continue
            arm = bc.target_armature(obj)
            if arm is not None and bc.is_bmd_object(arm):
                return arm
            return obj
        if obj.type != "ARMATURE" or not bc.is_bmd_object(obj):
            continue
        for mesh in bc.owner_meshes(obj):
            if any(slot.material is material for slot in mesh.material_slots):
                return obj
    return None


def refresh_material_preview(material):
    """Rebuild generated preview nodes from the current material data."""
    if material is None:
        return False
    data = material_data(material)
    owner = _material_preview_owner(material)

    def finish(result):
        if result and owner is not None:
            try:
                from . import btp_preview
                btp_preview.refresh_owner_mapping(owner)
            except Exception:
                pass
        if result:
            try:
                from . import brk_preview
                brk_preview.refresh_material(material)
            except Exception:
                pass
            try:
                from . import bpk_preview
                bpk_preview.refresh_material(material)
            except Exception:
                pass
        return result
    if data is None or owner is None:
        return False
    images, samplers, _names = _owner_texture_maps(owner)
    try:
        build_import_nodes(material, data, images,
                           _material_scale(material, owner),
                           samplers=samplers)
    except Exception:
        return False
    try:
        from . import btp_preview
        btp_preview.update_material(material, bpy.context.scene.frame_current)
    except Exception:
        pass
    return finish(True)


def btk_srt_from_mapping(location, rotation, scale, center):
    """Recover GX texture-matrix center/SRT from Mapping node values.

    Returns ``(center, scale, rotation_gx, translation)``.
    """
    center = tuple(float(value) for value in
                   (center or (0.5, 0.5, 0.5)))[:3]
    ox = center[0]
    oy = 1.0 - center[1]
    sx, sy = float(scale[0]), float(scale[1])
    gx_rotation = -float(rotation)
    c, s = math.cos(gx_rotation), math.sin(gx_rotation)
    px = c * sx * ox + s * sy * oy
    py = -s * sx * ox + c * sy * oy
    tx = float(location[0]) - ox + px
    ty = oy - py - float(location[1])
    return (center, (sx, sy), gx_rotation * 32768.0 / math.pi, (tx, ty))


def apply_btk_values(material, index, values):
    """Apply ``(location, rotation, scale, center)`` to a matrix preview."""
    if material is None or material.node_tree is None:
        return
    location, rotation, scale, center = values
    data = material_data(material) or {}
    want_post = bc.btk_is_post(index)
    want_slot = bc.btk_matrix_slot(index)
    _center, gx_scale, gx_rotation, translation = btk_srt_from_mapping(
        location, rotation, scale, center)
    for node in material.node_tree.nodes:
        if node.get(ANIM_PROP) != ANIM_BTK:
            continue
        try:
            if bool(int(node.get("bmd_btk_post", 0) or 0)) != want_post:
                continue
            if int(node.get("bmd_btk_matrix", -1)) != int(want_slot):
                continue
            slot = int(node.get("bmd_btk_slot", -1))
        except (TypeError, ValueError):
            continue
        if node.type == "MAPPING":
            _set_mapping_values(node, (location, rotation, scale))
            continue
        info = _chain_info(material.node_tree, data, slot, index)
        if info is None:
            continue
        matrix = copy.deepcopy(info.get("matrix") or _IDENTITY_TEXMTX)
        matrix["center"] = list(center)
        matrix["scale"] = list(gx_scale)
        matrix["translation"] = list(translation)
        matrix["rotation"] = gx_rotation
        final = _texgen_matrix(matrix)
        if final is not None:
            _update_texgen_group(node.node_tree, final)
    # Identity matrices normally have no Mapping node; the first non-identity
    # edit creates one in place so the preview follows the animation.
    for slot, info in _matrix_slots(data, index):
        if info.get("source") in (0, 1, 2, 3):
            continue
        source = info.get("matrix")
        if source is None:
            continue
        matrix = copy.deepcopy(source)
        matrix["center"] = list(center)
        matrix["scale"] = list(gx_scale)
        matrix["translation"] = list(translation)
        matrix["rotation"] = gx_rotation
        if _matrix_is_identity(matrix):
            continue
        copy_info = dict(info)
        copy_info["matrix"] = matrix
        _ensure_btk_node(material, slot, copy_info)


def _update_shader_parameter_nodes(material, kind, index, data):
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return

    if kind == "texMtx":
        created = False
        want_post = bc.btk_is_post(index)
        want_slot = bc.btk_matrix_slot(index)
        for node in tree.nodes:
            role = node.get(ANIM_PROP)
            if role not in (ANIM_BTK, "indirect"):
                continue
            try:
                if bool(int(node.get("bmd_btk_post", 0) or 0)) != want_post:
                    continue
                node_index = int(node.get("bmd_btk_matrix", -1))
            except (TypeError, ValueError):
                continue
            if node_index != want_slot:
                continue
            try:
                slot = int(node.get("bmd_btk_slot", -1))
            except (TypeError, ValueError):
                continue
            info = _chain_info(tree, data, slot, index)
            if info is None:
                continue
            if node.type == "MAPPING":
                values = _mapping_values(info)
                if values is not None:
                    _set_mapping_values(node, values)
            else:
                # Texgen: the matrix lives inside the group.  Ensuring the
                # group rebuilds its internals only when the texgen signature
                # (source/gen_type/view) changed, then refreshes the rows.
                source = int(info.get("source", 0) or 0)
                kind_name = _TEXGEN_KINDS.get(source, "Pos")
                existing = (node.node_tree if node.type == "GROUP"
                            else None)
                group = _new_texgen_group(
                    material, slot, info, kind_name, info.get("matrix"),
                    existing=existing)
                if group is not None:
                    if node.node_tree != group:
                        node.node_tree = group
                    node.label = (f"{kind_name} texGen {_matrix_label(info)}")
                    _tag_btk(node, slot, info)
                    if role == "indirect":
                        # Keep the indirect branch ownership used by the
                        # preview cleanup and node pruning.
                        node[ANIM_PROP] = "indirect"
                else:
                    final = _texgen_matrix(info.get("matrix"))
                    _update_texgen_group(node.node_tree, final)
        # UV slots have an external Mapping.  Identity matrices have none;
        # editing one to a non-identity value creates it in place.  Handle
        # every sampling context, not only the canonical material slot.
        processed_chains = set()
        for tex_name in [item.name for item in tree.nodes]:
            texture = tree.nodes.get(tex_name)
            if texture is None or texture.type != "TEX_IMAGE":
                continue
            texcoord = texture.get(TEV_TEXCOORD_PROP)
            if texcoord is None:
                continue
            info = _texgen_info(data, int(texcoord))
            if (info.get("matrix_index") != want_slot
                    or bool(info.get("matrix_post")) != want_post):
                continue
            chain_slot = _texture_chain_slot(texture)
            if chain_slot is None:
                continue
            processed_chains.add(int(chain_slot))
            _node, made = _ensure_btk_node(
                material, int(chain_slot), info)
            created = created or made
        for slot, info in _matrix_slots(data, index):
            try:
                if int(slot) in processed_chains:
                    continue
            except (TypeError, ValueError):
                pass
            _node, made = _ensure_btk_node(material, slot, info)
            created = created or made
        if created:
            try:
                layout_material_tree(material)
            except Exception:
                pass
            # A new Mapping is taller than the row it joins: refresh the
            # editors so the TEV frame height and the blocks below it update.
            _tag_redraw_all()
        try:
            tree.update_tag()
        except Exception:
            pass
        return

    values = _shader_color_values(data, kind, index)

    for node in tree.nodes:
        role = node.get(ANIM_PROP)
        table = node.get("bmd_anim_table")
        component = node.get("bmd_anim_component")
        try:
            node_index = int(node.get("bmd_anim_index", -1))
        except (TypeError, ValueError):
            continue

        if kind == "matColor":
            if role != ANIM_BPK or table != "mat" or node_index != index:
                continue
            wrap = True
        elif kind == "tevColor":
            if role != ANIM_BRK or table != "c" or node_index != index:
                continue
            # C registers are wrapped to their low byte when read as A/B/C,
            # but the D input reads the signed register value directly.
            wrap = not str(node.name).endswith("_d")
        elif kind == "kColor":
            if role != ANIM_BRK or table != "k" or node_index != index:
                continue
            wrap = True
        else:
            continue

        if component == "rgb":
            color = _bmd_rgba(values, wrap)
            if node.bl_idname == "ShaderNodeCombineXYZ":
                node.inputs["X"].default_value = color[0]
                node.inputs["Y"].default_value = color[1]
                node.inputs["Z"].default_value = color[2]
            elif node.bl_idname == "ShaderNodeCombineColor":
                node.inputs["Red"].default_value = color[0]
                node.inputs["Green"].default_value = color[1]
                node.inputs["Blue"].default_value = color[2]
            else:
                node.outputs[0].default_value = color
        elif component == "alpha":
            node.outputs[0].default_value = _bmd_component(values[3], wrap)

    try:
        tree.update_tag()
    except Exception:
        pass


_RASTER_CHANNEL_SOURCES = {
    0: ("channel", 0, "channel", 0),  # GX_COLOR0 -> hardware Color0
    1: ("channel", 1, "channel", 1),  # GX_COLOR1 -> hardware Color1
    2: ("channel", 0, "channel", 0),  # GX_ALPHA0 -> hardware Color0
    3: ("channel", 1, "channel", 1),  # GX_ALPHA1 -> hardware Color1
    4: ("channel", 0, "channel", 0),  # GX_COLOR0A0 -> hardware Color0
    5: ("channel", 1, "channel", 1),  # GX_COLOR1A1 -> hardware Color1
    6: ("zero", 0, "zero", 0),        # GX_COLORZERO -> hardware Zero
    7: ("zero", 0, "zero", 0),        # GX_ALPHA_BUMP (preview: no bump)
    8: ("zero", 0, "zero", 0),        # GX_ALPHA_BUMPN (preview: no bump)
    0xFF: ("zero", 0, "zero", 0),     # GX_COLORNULL -> hardware Zero
}


def raster_channel_id(data, stage_index):
    """Raw ``TevOrder.ChannelId`` for one TEV stage."""
    orders = data.get("tevOrder") or []
    try:
        order = orders[int(stage_index)]
    except (IndexError, TypeError, ValueError):
        order = None
    if order and len(order) > 2:
        try:
            return int(order[2])
        except (TypeError, ValueError):
            return 4
    return 4


def raster_channel_sources(data, stage_index):
    """Return ``(color_mode, color_index, alpha_mode, alpha_index)``.

    ``mode`` is ``channel`` (read ``matColor[index]``), ``zero`` or ``one``.
    The GX API aliases GX_COLOR0/GX_ALPHA0/GX_COLOR0A0 to hardware Color0 and
    GX_COLOR1/GX_ALPHA1/GX_COLOR1A1 to hardware Color1: the raster is one RGBA
    value even when the lighting channels are configured separately.
    """
    orders = data.get("tevOrder") or []
    try:
        order = orders[int(stage_index)]
    except (IndexError, TypeError, ValueError):
        order = None
    channel_id = 4
    if order and len(order) > 2:
        try:
            channel_id = int(order[2])
        except (TypeError, ValueError):
            channel_id = 4
    return _RASTER_CHANNEL_SOURCES.get(channel_id,
                                       _RASTER_CHANNEL_SOURCES[4])


def _color_channel_entry(data, channel, alpha=False):
    channels = data.get("colorChan") or []
    index = int(channel) * 2 + (1 if alpha else 0)
    if 0 <= index < len(channels):
        return channels[index]
    return None


def _raster_used_channels(data):
    """(used colour channels, used alpha channels) for used TEV stages."""
    prev_color = set()
    prev_alpha = set()
    color_regs = [set(), set(), set()]
    alpha_regs = [set(), set(), set()]
    used_color = set()
    used_alpha = set()

    for stage_index, stage in _used_stages(data):
        color_mode, color_channel, alpha_mode, alpha_channel = (
            raster_channel_sources(data, stage_index))

        def _color_input(argument):
            if argument == 10:                  # RASC
                return {color_channel} if color_mode == "channel" else set()
            if argument == 11:                  # RASA
                return {alpha_channel} if alpha_mode == "channel" else set()
            if argument == 0:
                return set(prev_color)
            if argument == 1:
                return set(prev_alpha)
            if 2 <= argument <= 7:
                index = (argument - 2) // 2
                source = alpha_regs if argument & 1 else color_regs
                return set(source[index]) if index < 3 else set()
            return set()

        def _alpha_input(argument):
            if argument == 5:                   # RASA
                return {alpha_channel} if alpha_mode == "channel" else set()
            if argument == 0:
                return set(prev_alpha)
            if 1 <= argument <= 3:
                return set(alpha_regs[argument - 1])
            return set()

        color_in = [_clamped_int(value, -32768, 32767)
                    for value in (stage.get("colorIn") or [])]
        alpha_in = [_clamped_int(value, -32768, 32767)
                    for value in (stage.get("alphaIn") or [])]
        color_set = set()
        for value in color_in:
            color_set.update(_color_input(value))
        alpha_set = set()
        for value in alpha_in:
            alpha_set.update(_alpha_input(value))

        used_color.update(color_set)
        used_alpha.update(alpha_set)
        color_reg = _clamped_int(stage.get("colorReg", 0), -32768, 32767)
        alpha_reg = _clamped_int(stage.get("alphaReg", 0), -32768, 32767)
        if color_reg in (1, 2, 3):
            color_regs[color_reg - 1] = set(color_set)
        else:
            prev_color = set(color_set)
        if alpha_reg in (1, 2, 3):
            alpha_regs[alpha_reg - 1] = set(alpha_set)
        else:
            prev_alpha = set(alpha_set)
    return used_color, used_alpha


def _stage_uses_color_channel_1(data):
    used_color, used_alpha = _raster_used_channels(data)
    return 1 in used_color or 1 in used_alpha


def ensure_color_chan_count(data):
    """Raise ``colorChanCount`` when a TEV stage reads color channel 1."""
    if not isinstance(data, dict):
        return False
    try:
        count = int(data.get("colorChanCount", 1) or 1)
    except (TypeError, ValueError):
        count = 1
    required = 2 if _stage_uses_color_channel_1(data) else 1
    if required > count:
        data["colorChanCount"] = required
        return True
    return False


def _shader_usage(data):
    """Return (used material colours, used C, used K, used matrices)."""
    used_color, used_alpha = _raster_used_channels(data)

    def _mat_color_used(index):
        # The preview multiplies vertex colour by the material colour, and the
        # material register remains editable for the channel even when
        # Material Source is set to Vertex.
        return index in used_color or index in used_alpha

    used_mat_colors = {index for index in (0, 1) if _mat_color_used(index)}

    used_c = set()
    used_k = set()
    written_color = set()
    written_alpha = set()
    color_selectors = data.get("kColorSel") or []
    alpha_selectors = data.get("kAlphaSel") or []

    def _selector(values, stage_index):
        if stage_index >= len(values):
            return None
        try:
            return int(values[stage_index])
        except (TypeError, ValueError):
            return None

    def _k_index(selector, alpha_only=False):
        """K constant index read by a selector, or ``None``.

        Mirrors `_TevBuilder._konst_color` / `_konst_alpha`: only stages whose
        input actually selects KONST create a K node, and the alpha input does
        not use the 12..15 (K colour) range.
        """
        if 12 <= selector <= 15 and not alpha_only:
            return selector - 12
        if 16 <= selector <= 27:
            return (selector - 16) % 4
        if 28 <= selector <= 31:
            return selector - 28
        return None

    prev_color_written = False
    prev_alpha_written = False
    for stage_index, stage in _used_stages(data):
        color_in = []
        for value in stage.get("colorIn") or []:
            try:
                color_in.append(int(value))
            except (TypeError, ValueError):
                pass
        alpha_in = []
        for value in stage.get("alphaIn") or []:
            try:
                alpha_in.append(int(value))
            except (TypeError, ValueError):
                pass

        # A MAT3 RGB/Value node exists only when a stage reads the register
        # before any earlier stage overwrote it.  `_TevBuilder._register`
        # returns the writing stage's output socket once a register is
        # written, so a register that is only written has no editable node.
        # Prev is material slot 3 (value 0 in colorReg/alphaReg).
        for argument in color_in:
            if argument == 0:
                if not prev_color_written:
                    used_c.add(3)
            elif argument == 1:
                if not prev_alpha_written:
                    used_c.add(3)
            elif 2 <= argument <= 7:
                index = (argument - 2) // 2
                written = written_alpha if argument & 1 else written_color
                if index not in written:
                    used_c.add(index)
        for argument in alpha_in:
            if argument == 0:
                if not prev_alpha_written:
                    used_c.add(3)
            elif 1 <= argument <= 3:
                index = argument - 1
                if index not in written_alpha:
                    used_c.add(index)

        # K constants are read only where the stage selects KONST (14 in the
        # colour inputs, 6 in the alpha inputs).
        if 14 in color_in:
            selector = _selector(color_selectors, stage_index)
            index = None if selector is None else _k_index(selector)
            if index is not None:
                used_k.add(index)
        if 6 in alpha_in:
            selector = _selector(alpha_selectors, stage_index)
            index = None if selector is None else _k_index(selector, True)
            if index is not None:
                used_k.add(index)

        # The stage writes its destination after reading its inputs.
        try:
            color_reg = int(stage.get("colorReg", 0) or 0)
        except (TypeError, ValueError):
            color_reg = 0
        if color_reg in (1, 2, 3):
            written_color.add(color_reg - 1)
        else:
            prev_color_written = True
        try:
            alpha_reg = int(stage.get("alphaReg", 0) or 0)
        except (TypeError, ValueError):
            alpha_reg = 0
        if alpha_reg in (1, 2, 3):
            written_alpha.add(alpha_reg - 1)
        else:
            prev_alpha_written = True

    used_matrices = set()
    used_texcoords = set()
    orders = data.get("tevOrder") or []
    for stage_index, _stage in _used_stages(data):
        if stage_index < len(orders) and orders[stage_index]:
            used_texcoords.add(int(orders[stage_index][0]))
    try:
        for stage in _indirect_stages(data):
            used_texcoords.add(int(stage.get("texcoord")))
    except Exception:
        pass
    coords = data.get("texCoord") or []
    for texcoord in used_texcoords:
        if not (0 <= texcoord < len(coords)):
            continue
        entry = coords[texcoord]
        if not entry or len(entry) < 3:
            continue
        post, slot = _tex_matrix_slot(entry[2])
        if slot is not None:
            if post and 0 <= slot < bc.BTK_POST_MATRIX_COUNT:
                used_matrices.add(bc.BTK_NORMAL_MATRIX_COUNT + slot)
            elif not post and 0 <= slot < bc.BTK_NORMAL_MATRIX_COUNT:
                used_matrices.add(slot)

    return used_mat_colors, used_c, used_k, used_matrices


def shader_color_parameters(material):
    """All colour rows, with a flag telling whether the shader uses them."""
    data = material_data(material)
    if not data:
        return []

    used_mat_colors, used_c, used_k, _used_matrices = _shader_usage(data)
    used_color, used_alpha = _raster_used_channels(data)

    def _amb_color_used(index):
        color_entry = _color_channel_entry(data, index, False)
        alpha_entry = _color_channel_entry(data, index, True)
        color_source = (int(color_entry[5])
                        if color_entry and len(color_entry) > 5 else 0)
        alpha_source = (int(alpha_entry[5])
                        if alpha_entry and len(alpha_entry) > 5 else 0)
        return ((index in used_color and color_source == 0)
                or (index in used_alpha and alpha_source == 0))

    rows = [
        ("matColor", 0, "Mat. Color 0", "mat_color",
         0 in used_mat_colors),
        ("matColor", 1, "Mat. Color 1", "mat_color_1",
         1 in used_mat_colors),
    ]
    for index in range(2):
        rows.append(("ambColor", index, f"Ambient {index}",
                     f"ambient_{index}", _amb_color_used(index)))
    for index in range(4):
        # MAT3 tevColor has C0, C1, C2 and Prev (not a C3 register).
        label = f"C{index}" if index < 3 else "Prev"
        rows.append(("tevColor", index, label, f"c{index}",
                     index in used_c))
    for index in range(4):
        rows.append(("kColor", index, f"K{index}", f"k{index}",
                     index in used_k))
    return rows


def _matrix_display_index(index):
    index = int(index)
    if bc.btk_is_post(index):
        return index - bc.BTK_NORMAL_MATRIX_COUNT
    return index


def texture_matrix_label(data, index):
    """Display label for one texture matrix: ``Texture Matrix 1``."""
    prefix = "Post Texture Matrix" if bc.btk_is_post(index) else "Texture Matrix"
    return f"{prefix} {_matrix_display_index(index)}"


def texture_matrix_short_label(data, index):
    """Compact track label: ``Tex Mtx 1``."""
    prefix = "Post Mtx" if bc.btk_is_post(index) else "Tex Mtx"
    return f"{prefix} {_matrix_display_index(index)}"


def _texgen_kind_label(info):
    if not info:
        return ""
    source = info.get("source")
    if source in (0, 1, 2, 3):
        return _TEXGEN_KINDS.get(source, "Pos")
    return f"UV{int(info.get('uv_index') or 0)}"


def _data_matrix_indices(data):
    """Matrix slots whose MAT3 entry still carries a real transform."""
    indices = set()
    for table, base in (("texMtx", 0),
                        ("postTexMtx", bc.BTK_NORMAL_MATRIX_COUNT)):
        for slot, entry in enumerate((data or {}).get(table) or []):
            if isinstance(entry, dict) and not _matrix_is_identity(entry):
                indices.add(base + slot)
    return indices


def generator_matrix_parameters(material):
    """Texture matrices available to the panel.

    Generators describe the live links; a matrix whose texture was
    disconnected keeps its MAT3 data and stays listed so it can be
    reattached.  Identity leftovers are not listed because every material
    stores them for unused slots.
    """
    data = material_data(material)
    if not data:
        return []
    coords = data.get("texCoord") or []
    rows = {}
    for texcoord in range(min(8, len(coords))):
        if not coords[texcoord]:
            continue
        info = _texgen_info(data, texcoord)
        slot = info.get("matrix_index")
        if slot is None:
            continue
        index = int(slot)
        if info.get("matrix_post"):
            index += bc.BTK_NORMAL_MATRIX_COUNT
        rows.setdefault(index, None)
    for index in _data_matrix_indices(data):
        rows.setdefault(index, None)
    for index in _matrix_added(material):
        if _matrix_has_data(data, index):
            rows.setdefault(index, None)
    return [(index, texture_matrix_label(data, index))
            for index in sorted(rows)]


def _texture_generator_source(data, slot):
    """Source value (UV0..UV7 / Pos..Tangent) of a texture slot's texcoord."""
    orders = (data or {}).get("tevOrder") or []
    for stage_index, stage in _used_stages(data or {}):
        if not _stage_uses_texture(stage):
            continue
        if (stage_index < len(orders) and orders[stage_index]
                and int(orders[stage_index][1]) == int(slot)):
            info = _texgen_info(data, int(orders[stage_index][0]))
            source = info.get("source")
            if source is not None:
                return int(source)
    return 4


def _texture_matrix_map(material):
    """Preview-only matrix assignments for textures no TEV stage uses."""
    raw = material.get(TEXTURE_MATRIX_MAP_PROP) if material is not None else None
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_texture_matrix_map(material, mapping):
    try:
        material[TEXTURE_MATRIX_MAP_PROP] = json.dumps(
            mapping, separators=(",", ":"))
    except Exception:
        pass


def _attach_texture_matrix_preview(material, slot, matrix_index):
    """Apply a matrix to a texture node without needing a TEV stage order."""
    data = material_data(material)
    tree = getattr(material, "node_tree", None)
    if data is None or tree is None:
        return False
    if matrix_index is None:
        matrix_slot = None
        want_post = False
        source_value = 60
    else:
        table, matrix_slot = _shader_matrix_table(matrix_index)
        if table is None:
            return False
        want_post = table == "postTexMtx"
        source_value = (64 if want_post else 30) + 3 * matrix_slot
    node = tree.nodes.get(f"bmd_tex{int(slot)}")
    if node is None:
        node = ensure_texture_node(
            material, int(slot), _material_slot_image(material, int(slot)),
            attach_uv=False)
    if node is None:
        return False
    info = {
        "gen_type": 1,
        "source": 4,
        "uv_index": 0,
        "matrix_source": source_value,
        "matrix_index": matrix_slot,
        "matrix_post": want_post,
        "matrix": _tex_matrix(data, source_value),
    }
    _attach_texgen(material, node, int(slot), info,
                   _current_indirect_offset(tree, int(slot)),
                   _material_unit_scale(material))
    _mark_preview_synced(material)
    return True


def _apply_unused_texture_matrix_previews(material, data):
    """Reattach preview-only matrix assignments after a full rebuild."""
    mapping = _texture_matrix_map(material)
    if not mapping or data is None:
        return
    used_stages = {index for index, _stage in _used_stages(data)}
    used_slots = set()
    orders = data.get("tevOrder") or []
    for index, stage in _used_stages(data):
        if (not _stage_uses_texture(stage)
                or index >= len(orders) or not orders[index]):
            continue
        try:
            used_slots.add(int(orders[index][1]))
        except (IndexError, TypeError, ValueError):
            continue
    for entry in _indirect_stages(data):
        if int(entry.get("tev_stage", -1)) in used_stages:
            used_slots.add(int(entry.get("texmap", -1)))
    for key, value in mapping.items():
        try:
            slot = int(key)
        except (TypeError, ValueError):
            continue
        if slot in used_slots:
            continue
        _attach_texture_matrix_preview(
            material, slot, None if value is None else int(value))


def _indirect_slot_entries(data, slot):
    """Active Indirect stages that sample texture *slot*."""
    try:
        used = {index for index, _stage in _used_stages(data)}
        return [entry for entry in _indirect_stages(data)
                if int(entry.get("tev_stage", -1)) in used
                and int(entry.get("texmap", -1)) == int(slot)]
    except (TypeError, ValueError):
        return []


def texture_slot_texcoords(data, slot):
    """Texcoord generators read by TEV stages for one texture slot.

    Indirect stages own their IndTexOrder texcoord and are intentionally not
    included: the Textures tab only describes TEV-stage texture sampling.
    """
    result = []
    orders = (data or {}).get("tevOrder") or []
    for stage_index, stage in _used_stages(data or {}):
        if not _stage_uses_texture(stage):
            continue
        if (stage_index >= len(orders) or not orders[stage_index]
                or len(orders[stage_index]) < 2):
            continue
        try:
            if int(orders[stage_index][1]) != int(slot):
                continue
            texcoord = int(orders[stage_index][0])
        except (IndexError, TypeError, ValueError):
            continue
        if texcoord not in result:
            result.append(texcoord)
    return result


TEXTURE_TEXCOORD_MAP_PROP = "bmd_texture_texcoords"


def _texture_texcoord_map(material):
    raw = material.get(TEXTURE_TEXCOORD_MAP_PROP) if material is not None else None
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, item in value.items():
        try:
            result[str(int(key))] = int(item)
        except (TypeError, ValueError):
            continue
    return result


def _write_texture_texcoord_map(material, mapping):
    try:
        material[TEXTURE_TEXCOORD_MAP_PROP] = json.dumps(
            {str(int(key)): int(value) for key, value in mapping.items()},
            separators=(",", ":"))
    except Exception:
        pass


def remember_texture_texcoord(material, slot, texcoord):
    """Remember which generator belongs to a texture slot even when idle."""
    try:
        slot = int(slot)
        texcoord = int(texcoord)
    except (TypeError, ValueError):
        return
    if not 0 <= slot < 8 or not 0 <= texcoord < 8:
        return
    mapping = _texture_texcoord_map(material)
    if mapping.get(str(slot)) == texcoord:
        return
    mapping[str(slot)] = texcoord
    _write_texture_texcoord_map(material, mapping)


def _active_indirect_texcoords(data):
    """Texcoord entries referenced by active Indirect stages."""
    try:
        used = {index for index, _stage in _used_stages(data or {})}
        result = set()
        for entry in _indirect_stages(data or {}):
            if int(entry.get("tev_stage", -1)) not in used:
                continue
            try:
                texcoord = int(entry.get("texcoord"))
            except (TypeError, ValueError):
                continue
            if 0 <= texcoord < 8:
                result.add(texcoord)
        return result
    except (TypeError, ValueError, KeyError):
        return set()


def _slot_texcoords_for(material, data, slot):
    result = texture_slot_texcoords(data, slot)
    if result:
        return result
    mapped = _texture_texcoord_map(material).get(str(int(slot)))
    coords = (data or {}).get("texCoord") or []
    if mapped is None or not 0 <= mapped < len(coords) or not coords[mapped]:
        return []
    if mapped in _active_indirect_texcoords(data):
        # Never surface an Indirect stage's generator in the Textures tab.
        return []
    owners = _texcoord_owners(data or {}).get(mapped, set())
    if owners and owners != {int(slot)}:
        # The remembered generator was reassigned to another texture.
        return []
    return [mapped]


def texture_slot_texcoord(material, data, slot):
    """Texcoord generator owned by *slot*; creates an identity one if absent."""
    existing = _slot_texcoords_for(material, data, slot)
    if existing:
        remember_texture_texcoord(material, slot, existing[0])
        return int(existing[0])
    coords = list((data or {}).get("texCoord") or [])
    while len(coords) < 8:
        coords.append(None)
    free = next((index for index in range(8) if not coords[index]), -1)
    if free < 0:
        return -1
    source_value = 60
    mapping = _texture_matrix_map(material)
    value = mapping.get(str(int(slot)))
    if value is not None:
        table, matrix_slot = _shader_matrix_table(int(value))
        if table is not None:
            source_value = ((64 if table == "postTexMtx" else 30)
                            + 3 * int(matrix_slot))
    coords[free] = [1, 4, source_value, 0xFF]
    data["texCoord"] = coords
    data["texGenCount"] = sum(1 for entry in coords[:8] if entry)
    remember_texture_texcoord(material, slot, free)
    return free


def texture_slot_source_label(material, slot):
    """``UV0``/``Normal``/... for a texture's generator, or ``"UV0"``."""
    data = material_data(material)
    if data is None:
        return "UV0"
    for texcoord in _slot_texcoords_for(material, data, slot):
        info = _texgen_info(data, texcoord)
        if info.get("source") == 0:
            return "Position"
        kind = _texgen_kind_label(info)
        if kind:
            return kind
    return "UV0"


def texture_slot_source_kind(material, slot):
    """Return ``(kind, uv_channel)`` for a texture slot's texgen source."""
    data = material_data(material)
    if data is None:
        return "UV", 0
    coords = data.get("texCoord") or []
    for texcoord in _slot_texcoords_for(material, data, slot):
        if not 0 <= texcoord < len(coords) or not coords[texcoord]:
            continue
        entry = coords[texcoord]
        if len(entry) < 2:
            continue
        try:
            source = int(entry[1])
        except (TypeError, ValueError):
            continue
        if 4 <= source <= 11:
            return "UV", source - 4
        for identifier, value in _MATRIX_SOURCE_VALUES.items():
            if source == value:
                return identifier, 0
    return "UV", 0


def texture_slot_source_icon(material, slot, owner=None):
    """``UV``/``NOT_FOUND`` icon for a texture slot's current UV source."""
    kind, channel = texture_slot_source_kind(material, slot)
    if kind == "UV":
        if bc.uv_channel_exists(material, channel, owner):
            return "UV"
        return "NOT_FOUND"
    return "UV_DATA"


def set_texture_slot_source(material, slot, kind, uv):
    """Change the texgen source of one texture slot only."""
    data = material_data(material)
    if data is None:
        return False
    if kind == "UV":
        try:
            uv = max(0, min(7, int(uv)))
        except (TypeError, ValueError):
            uv = 0
        source = 4 + uv
    else:
        source = _MATRIX_SOURCE_VALUES.get(str(kind))
        if source is None:
            return False
    texcoords = _slot_texcoords_for(material, data, slot)
    created = False
    if not texcoords:
        index = texture_slot_texcoord(material, data, slot)
        if index < 0:
            return False
        texcoords = [int(index)]
        created = True
    else:
        remember_texture_texcoord(material, slot, texcoords[0])
    coords = list(data.get("texCoord") or [])
    changed = created
    for texcoord in texcoords:
        if not 0 <= texcoord < len(coords) or not coords[texcoord]:
            continue
        entry = coords[texcoord]
        if len(entry) < 2:
            continue
        if int(entry[1]) != source:
            entry[1] = source
            changed = True
    if not changed:
        return True
    data["texCoord"] = coords
    _write_shader_data(material, data)
    sync_shader_parameters(material, force=True,
                           only=lambda prop: prop.startswith("tex"))
    tree = getattr(material, "node_tree", None)
    has_frames = tree is not None and any(
        node.type == "FRAME" and node.get("bmd_tev_frame") is not None
        for node in tree.nodes)
    snapshot = _snapshot_tree_positions(tree) if has_frames else None
    _refresh_texcoord_consumers(material, data, texcoords)
    has_indirect = bool(_indirect_stages(data))
    if snapshot is not None:
        if has_indirect:
            update_indirect_preview(material, layout=False)
        _restore_and_place_new_nodes(tree, snapshot)
    elif has_indirect:
        update_indirect_preview(material)
    else:
        layout_material_tree(material)
    _mark_preview_synced(material)
    return True


def texture_matrix_index(material, slot):
    """Texture matrix currently used by a material texture slot, if any."""
    data = material_data(material)
    if not data:
        return None
    for texcoord in _slot_texcoords_for(material, data, slot):
        info = _texgen_info(data, int(texcoord))
        index = info.get("matrix_index")
        if index is None:
            return None
        index = int(index)
        if info.get("matrix_post"):
            index += bc.BTK_NORMAL_MATRIX_COUNT
        return index
    # A texture that no TEV stage uses can still have a preview matrix
    # assigned from the material panel.
    mapping = _texture_matrix_map(material)
    if str(int(slot)) in mapping:
        value = mapping[str(int(slot))]
        return None if value is None else int(value)
    return None


def set_texture_matrix(material, slot, matrix_index):
    """Make a texture slot read the selected texture matrix.

    ``matrix_index=None`` selects ``None``: an identity texture matrix, so the
    texture keeps its UV channel but no matrix transform is applied.
    """
    data = material_data(material)
    if data is None:
        return False
    identity = matrix_index is None
    if identity:
        matrix_slot = None
        want_post = False
        source_value = 60                      # GX_IDENTITY
    else:
        table, matrix_slot = _shader_matrix_table(matrix_index)
        if table is None:
            return False
        want_post = table == "postTexMtx"
        source_value = (64 if want_post else 30) + 3 * matrix_slot
    orders = data.get("tevOrder") or []
    stages = [stage_index for stage_index, stage in _used_stages(data)
              if _stage_uses_texture(stage)
              and (stage_index < len(orders) and orders[stage_index]
                   and int(orders[stage_index][1]) == int(slot))]
    indirect_entries = _indirect_slot_entries(data, slot)
    if not stages and indirect_entries:
        # Indirect stages own their IndTexOrder generator; the Textures tab
        # must not edit it.
        return False
    if not stages:
        # The texture is not sampled by any TEV stage.  Keep the
        # assignment for the preview and the panel instead of refusing it.
        mapping = _texture_matrix_map(material)
        mapping[str(int(slot))] = None if identity else int(matrix_index)
        _write_texture_matrix_map(material, mapping)
        if _PREVIEW_DEFERRED:
            _queue_preview_job(material, "texmtx_attach", int(slot),
                               None if identity else int(matrix_index))
        else:
            _attach_texture_matrix_preview(material, slot, matrix_index)
            _mark_preview_synced(material)
        return True
    mapping = _texture_matrix_map(material)
    key = str(int(slot))
    if key in mapping:
        # The slot is now driven by a real stage; the preview-only fallback
        # must not override what the stage stores.
        mapping.pop(key, None)
        _write_texture_matrix_map(material, mapping)
    coords = [entry for entry in (data.get("texCoord") or [])]
    while len(coords) < 8:
        coords.append(None)
    source = _texture_generator_source(data, slot)
    owners = _texcoord_owners(data)
    # A texture that already owns a generator only needs that generator's
    # matrix link changed.  Never create a second generator just to detach
    # the matrix (None) or to select another matrix.
    slot_texcoords = []
    for stage_index in stages:
        texcoord = int(orders[stage_index][0])
        if texcoord not in slot_texcoords:
            slot_texcoords.append(texcoord)
    own = [texcoord for texcoord in slot_texcoords
           if coords[texcoord] is not None
           and owners.get(texcoord, set()) <= {int(slot)}]
    candidates = []
    if not own:
        for texcoord in range(8):
            entry = coords[texcoord]
            if not entry or len(entry) < 3:
                continue
            if identity:
                if int(entry[2]) not in (60, 125):
                    continue
            else:
                info = _texgen_info(data, texcoord)
                if (info.get("matrix_index") != matrix_slot
                        or bool(info.get("matrix_post")) != want_post):
                    continue
            candidates.append(texcoord)
    chosen = own[0] if own else None
    if chosen is None:
        chosen = next(
            (texcoord for texcoord in candidates
             if int(coords[texcoord][1]) == source
             and owners.get(texcoord, set()) <= {int(slot)}), None)
    created = False
    if chosen is None:
        chosen = next((index for index in range(8) if not coords[index]), None)
        if chosen is None:
            return False
        coords[chosen] = [1, source, source_value, 0xFF]
        created = True
    remember_texture_texcoord(material, slot, chosen)
    changed = created
    entry = coords[chosen]
    if len(entry) < 3:
        entry += [0xFF] * (3 - len(entry))
    if int(entry[2]) != source_value:
        entry[2] = source_value
        changed = True
    for stage_index in stages:
        if int(orders[stage_index][0]) != chosen:
            orders[stage_index][0] = chosen
            changed = True
    if not changed:
        return True
    data["texCoord"] = coords
    data["texGenCount"] = sum(1 for entry in coords[:8] if entry)
    _write_shader_data(material, data)
    sync_shader_parameters(material, force=True,
                           only=lambda prop: prop.startswith("tex"))
    if _PREVIEW_DEFERRED:
        _queue_preview_job(material, "texcoord", [int(chosen)],
                           bool(identity), int(slot))
    else:
        tree = getattr(material, "node_tree", None)
        if tree is not None:
            # Refresh every sampling context using this generator, including
            # the independent Indirect-map copies.
            _refresh_texcoord_consumers(material, data, [chosen])
            if identity:
                _remove_stale_texgen_nodes(tree, int(slot))
        layout_material_tree(material)
        _mark_preview_synced(material)
    return True


def _texcoord_owners(data):
    """``{texcoord index: {texture slots}}`` for active TEV/Indirect links."""
    owners = {}
    orders = (data or {}).get("tevOrder") or []
    for stage_index, stage in _used_stages(data or {}):
        if (not _stage_uses_texture(stage)
                or stage_index >= len(orders) or not orders[stage_index]
                or len(orders[stage_index]) < 2):
            continue
        try:
            texcoord = int(orders[stage_index][0])
            slot = int(orders[stage_index][1])
        except (IndexError, TypeError, ValueError):
            continue
        owners.setdefault(texcoord, set()).add(slot)
    try:
        used = {index for index, _stage in _used_stages(data or {})}
        for entry in _indirect_stages(data):
            if int(entry.get("tev_stage", -1)) not in used:
                continue
            texcoord = int(entry.get("texcoord"))
            slot = int(entry.get("texmap"))
            owners.setdefault(texcoord, set()).add(slot)
    except (TypeError, ValueError, KeyError):
        pass
    return owners


def _matrix_generators(data, matrix_index):
    table, matrix_slot = _shader_matrix_table(matrix_index)
    if table is None:
        return []
    want_post = table == "postTexMtx"
    coords = (data or {}).get("texCoord") or []
    found = []
    for texcoord in range(min(8, len(coords))):
        if not coords[texcoord]:
            continue
        info = _texgen_info(data, texcoord)
        if (info.get("matrix_index") == matrix_slot
                and bool(info.get("matrix_post")) == want_post):
            found.append(texcoord)
    return found


def remove_matrix_generator(material, matrix_index):
    """Remove a matrix and switch its texcoord generators to None.

    Generators stay alive so the texture keeps its UV/source channel; only the
    matrix assignment becomes GX_IDENTITY.
    """
    data = material_data(material)
    if data is None:
        return False
    table, slot = _shader_matrix_table(matrix_index)
    if table is None:
        return False
    generators = _matrix_generators(data, matrix_index)
    coords = [entry for entry in (data.get("texCoord") or [])]
    while len(coords) < 8:
        coords.append(None)
    changed = False
    for texcoord in generators:
        entry = coords[texcoord]
        if not entry:
            continue
        row = list(entry)
        while len(row) < 3:
            row.append(0xFF)
        if int(row[2]) != 60:
            row[2] = 60                       # GX_IDENTITY
            coords[texcoord] = row
            changed = True
    entries = data.get(table)
    if not isinstance(entries, list):
        entries = []
        data[table] = entries
    while len(entries) <= slot:
        entries.append(None)
    if entries[slot] is not None:
        entries[slot] = None
        changed = True
    mapping = _texture_matrix_map(material)
    mapped_slots = []
    for key, value in list(mapping.items()):
        if value is None:
            continue
        try:
            if int(value) != int(matrix_index):
                continue
            mapped_slots.append(int(key))
        except (TypeError, ValueError):
            continue
        mapping.pop(key, None)
    if not changed and not mapped_slots:
        return False
    if mapped_slots:
        _write_texture_matrix_map(material, mapping)
    added = _matrix_added(material)
    if int(matrix_index) in added:
        added.remove(int(matrix_index))
        _write_matrix_added(material, added)
    data["texCoord"] = coords
    data["texGenCount"] = sum(1 for entry in coords[:8] if entry)
    _write_shader_data(material, data)
    sync_shader_parameters(material, force=True,
                           only=lambda prop: prop.startswith("tex"))
    for numeric_slot in mapped_slots:
        _attach_texture_matrix_preview(material, numeric_slot, None)
    if generators:
        try:
            _refresh_texcoord_consumers(material, data, generators)
            layout_material_tree(material)
        except Exception:
            pass
    return True


def _blend_props(material):
    """Blend equation shown in the panel."""
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    try:
        return (int(bmd.blend_mode), int(bmd.blend_src_factor),
                int(bmd.blend_dst_factor), int(bmd.blend_logic_op))
    except (TypeError, ValueError):
        return None


def _set_blend_props(material, blend):
    """Set the Blend group without triggering per-field preview rebuilds."""
    bmd = getattr(material, "bmd", None)
    if bmd is None or blend is None or len(blend) < 4:
        return
    begin_sync()
    try:
        bmd.blend_mode = str(max(0, min(5, int(blend[0]))))
        bmd.blend_src_factor = str(max(0, min(7, int(blend[1]))))
        bmd.blend_dst_factor = str(max(0, min(7, int(blend[2]))))
        bmd.blend_logic_op = str(max(0, min(14, int(blend[3]))))
    finally:
        end_sync()


def sync_blend_properties(material, data=None):
    """Populate the Blend group from MAT3 ``blend``."""
    if data is None:
        data = material_data(material) or {}
    blend = data.get("blend") if isinstance(data, dict) else None
    if not blend or len(blend) < 4:
        blend = [0, 1, 0, 3]
    _set_blend_props(material, blend)
    _mark_panel_synced(material, PANEL_SYNC_BLEND)


def _material_blend(material):
    """Blend group values, migrating old materials from their MAT3 data."""
    if not _panel_synced(material, PANEL_SYNC_BLEND):
        sync_blend_properties(material)
    blend = _blend_props(material)
    if blend is not None:
        return blend
    data = material_data(material) or {}
    blend = data.get("blend") or [0, 1, 0, 3]
    return tuple(int(v) for v in (list(blend) + [0, 1, 0, 3])[:4])


def write_blend_props(material):
    """Write the panel Blend group back into MAT3 ``blend``."""
    if sync_suppressed():
        return False
    blend = _blend_props(material)
    data = material_data(material)
    if blend is None or not data:
        return False
    _shader_defaults(material, data)
    data["blend"] = list(blend)
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_BLEND)
    return True


def _material_defaults(material):
    """Imported shader values used by the reset buttons."""
    if material is not None and material.get("bmd_simple"):
        # Removed simple-preview materials are plain custom materials.
        return {}
    defaults = _stored_shader_defaults(material)
    return defaults if isinstance(defaults, dict) else {}


def _property_data(material, data=None):
    """Data backing the material groups."""
    if data is not None:
        return data
    return material_data(material) or {}


def _normalized_depth(data):
    """(test, function, write, zCompLoc) from MAT3 zMode/zCompLoc."""
    z = list(data.get("zMode") or [1, 3, 1, 0xFF])
    while len(z) < 4:
        z.append(0xFF)
    try:
        test = bool(int(z[0]))
        function = max(0, min(7, int(z[1])))
        write = bool(int(z[2]))
        comp_loc = bool(int(data.get("zCompLoc", 1)))
    except (TypeError, ValueError):
        return (True, 3, True, True)
    return (test, function, write, comp_loc)


def _depth_props(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    try:
        return (bool(bmd.depth_test), int(bmd.depth_func),
                bool(bmd.depth_write), bool(bmd.z_comp_loc))
    except (TypeError, ValueError):
        return None


def _set_depth_props(material, value):
    bmd = getattr(material, "bmd", None)
    if bmd is None or value is None or len(value) < 4:
        return
    begin_sync()
    try:
        bmd.depth_test = bool(value[0])
        bmd.depth_func = str(max(0, min(7, int(value[1]))))
        bmd.depth_write = bool(value[2])
        bmd.z_comp_loc = bool(value[3])
    finally:
        end_sync()


def sync_depth_properties(material, data=None):
    """Populate the Depth fields from MAT3 zMode/zCompLoc."""
    data = _property_data(material, data)
    _set_depth_props(material, _normalized_depth(data))
    _mark_panel_synced(material, PANEL_SYNC_DEPTH)


def write_depth_props(material):
    """Write the Depth fields back into MAT3 zMode/zCompLoc."""
    if sync_suppressed():
        return False
    bmd = getattr(material, "bmd", None)
    data = material_data(material)
    value = _depth_props(material)
    if bmd is None or data is None or value is None:
        return False
    _shader_defaults(material, data)
    z = list(data.get("zMode") or [1, 3, 1, 0xFF])
    while len(z) < 4:
        z.append(0xFF)
    z[0] = 1 if value[0] else 0
    z[1] = max(0, min(7, int(value[1])))
    z[2] = 1 if value[2] else 0
    data["zMode"] = z
    data["zCompLoc"] = 1 if value[3] else 0
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_DEPTH)
    return True


def _default_depth(material):
    return _normalized_depth(_material_defaults(material))


def reset_depth(material):
    """Reset the Depth group to the imported zMode/zCompLoc values."""
    _set_depth_props(material, _default_depth(material))
    write_depth_props(material)
    return True


def _normalized_dither(data):
    try:
        return bool(int(data.get("dither", 1)))
    except (TypeError, ValueError):
        return True


def sync_dither_properties(material, data=None):
    """Populate the per-material Dither flag from MAT3 ``dither``."""
    value = _normalized_dither(_property_data(material, data))
    bmd = getattr(material, "bmd", None)
    if bmd is not None:
        begin_sync()
        try:
            bmd.dither = value
        finally:
            end_sync()
    _mark_panel_synced(material, PANEL_SYNC_DITHER)


def write_dither_props(material):
    """Write the Dither flag back into MAT3 ``dither``."""
    if sync_suppressed():
        return False
    bmd = getattr(material, "bmd", None)
    data = material_data(material)
    if bmd is None or data is None:
        return False
    _shader_defaults(material, data)
    data["dither"] = 1 if bmd.dither else 0
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_DITHER)
    return True


def _default_dither(material):
    return _normalized_dither(_material_defaults(material))


def reset_dither(material):
    """Reset Dither to the imported MAT3 value."""
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return False
    begin_sync()
    try:
        bmd.dither = _default_dither(material)
    finally:
        end_sync()
    write_dither_props(material)
    apply_material_dither(material)
    return True


def _normalized_nbt(data):
    """NBT scale as ``(enable, (x, y, z))`` with MAT3 defaults."""
    raw = data.get("nbtScale") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        raw = {}
    try:
        enable = bool(int(raw.get("enable", 0) or 0))
    except (TypeError, ValueError):
        enable = False
    scale = list(raw.get("scale") or [1.0, 1.0, 1.0])[:3]
    scale += [1.0] * (3 - len(scale))
    try:
        scale = tuple(float(value) for value in scale)
    except (TypeError, ValueError):
        scale = (1.0, 1.0, 1.0)
    return enable, scale


def _nbt_props(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    return bool(bmd.nbt_enable), tuple(float(v) for v in bmd.nbt_scale)


def _set_nbt_props(material, value):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    enable, scale = value
    begin_sync()
    try:
        bmd.nbt_enable = bool(enable)
        bmd.nbt_scale = tuple(float(v) for v in scale)
    finally:
        end_sync()


def sync_nbt_properties(material, data=None):
    """Populate the NBT Scale fields from MAT3 ``nbtScale``."""
    value = _normalized_nbt(_property_data(material, data))
    _set_nbt_props(material, value)
    _mark_panel_synced(material, PANEL_SYNC_NBT)


def write_nbt_props(material):
    """Write the NBT Scale fields back into MAT3 ``nbtScale``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    value = _nbt_props(material)
    if data is None or value is None:
        return False
    _shader_defaults(material, data)
    data["nbtScale"] = {
        "enable": 1 if value[0] else 0,
        "scale": [float(v) for v in value[1]],
    }
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_NBT)
    return True


def _default_nbt(material):
    return _normalized_nbt({"nbtScale": _material_defaults(material).get("nbtScale")})


def reset_nbt(material):
    """Reset NBT Scale to the imported MAT3 values."""
    _set_nbt_props(material, _default_nbt(material))
    write_nbt_props(material)
    return True


COLOR_CHANNEL_COUNT = 4
AMBIENT_COLOR_COUNT = 2


def _clamped_int(value, low, high, default=0):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _normalized_color_channels(data):
    """Four ``(enable, mat_src, lit_mask, diffuse, atten, amb_src)`` tuples."""
    channels = data.get("colorChan") if isinstance(data, dict) else None
    channels = list(channels or [])
    result = []
    for index in range(COLOR_CHANNEL_COUNT):
        entry = channels[index] if index < len(channels) else None
        values = [_clamped_int(value, -32768, 32767)
                  for value in (entry or [])[:8]]
        values += [0] * (8 - len(values))
        result.append((
            1 if values[0] else 0,
            _clamped_int(values[1], 0, 1),
            _clamped_int(values[2], 0, 255),
            _clamped_int(values[3], 0, 2),
            _clamped_int(values[4], 0, 2),
            _clamped_int(values[5], 0, 1),
        ))
    return result


def _set_color_channel_props(material, channels):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    begin_sync()
    try:
        for index, values in enumerate(channels[:COLOR_CHANNEL_COUNT]):
            enable, mat_src, lit_mask, diffuse, atten, amb_src = values
            setattr(bmd, f"color_chan_{index}_enable", bool(enable))
            setattr(bmd, f"color_chan_{index}_material_src", str(mat_src))
            setattr(bmd, f"color_chan_{index}_lights",
                    tuple(bool(int(lit_mask) & (1 << bit))
                          for bit in range(8)))
            setattr(bmd, f"color_chan_{index}_diffuse", str(diffuse))
            setattr(bmd, f"color_chan_{index}_attenuation", str(atten))
            setattr(bmd, f"color_chan_{index}_ambient_src", str(amb_src))
    finally:
        end_sync()


def _color_channel_props(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    result = []
    for index in range(COLOR_CHANNEL_COUNT):
        try:
            lights = tuple(getattr(bmd, f"color_chan_{index}_lights"))
            lit_mask = 0
            for bit, enabled in enumerate(lights[:8]):
                if enabled:
                    lit_mask |= 1 << bit
            result.append((
                1 if getattr(bmd, f"color_chan_{index}_enable") else 0,
                int(getattr(bmd, f"color_chan_{index}_material_src")),
                lit_mask,
                int(getattr(bmd, f"color_chan_{index}_diffuse")),
                int(getattr(bmd, f"color_chan_{index}_attenuation")),
                int(getattr(bmd, f"color_chan_{index}_ambient_src")),
            ))
        except (AttributeError, TypeError, ValueError):
            return None
    return result


def sync_color_channel_properties(material, data=None):
    """Populate the Color Channels group from MAT3 ``colorChan``."""
    data = _property_data(material, data)
    _set_color_channel_props(material, _normalized_color_channels(data))
    bmd = getattr(material, "bmd", None)
    if bmd is not None:
        begin_sync()
        try:
            bmd.color_chan_count = _clamped_int(
                (data or {}).get("colorChanCount", 1), 0, 2, 1)
        finally:
            end_sync()
    _mark_panel_synced(material, PANEL_SYNC_COLOR_CHANNELS)


def write_color_channel_props(material):
    """Write the Color Channels group back into MAT3 ``colorChan``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    channels = _color_channel_props(material)
    bmd = getattr(material, "bmd", None)
    if data is None or channels is None or bmd is None:
        return False
    _shader_defaults(material, data)
    entries = list(data.get("colorChan") or [])
    while len(entries) < COLOR_CHANNEL_COUNT:
        entries.append(None)
    for index, values in enumerate(channels):
        original = entries[index]
        entry = list(original or [])
        while len(entry) < 8:
            entry.append(0)
        if len(original or []) < 7:
            entry[6] = 255
        if len(original or []) < 8:
            entry[7] = 255
        entry[0:6] = list(values)
        entries[index] = entry
    data["colorChan"] = entries
    data["colorChanCount"] = int(bmd.color_chan_count)
    material.pop(COLOR_CHAN_AUTO_PROP, None)
    _write_shader_data(material, data, sync_tev=False)
    try:
        from . import tev_graph
        tev_graph.sync_raster(material, data=data)
    except Exception:
        pass
    _mark_panel_synced(material, PANEL_SYNC_COLOR_CHANNELS)
    return True


def _default_color_channels(material):
    return _normalized_color_channels(
        {"colorChan": _material_defaults(material).get("colorChan")})


def reset_color_channels(material):
    """Reset Color Channels to the imported MAT3 values."""
    _set_color_channel_props(material, _default_color_channels(material))
    write_color_channel_props(material)
    return True


def _normalized_ambient(data):
    """Two RGBA byte tuples from MAT3 ``ambColor``."""
    colors = data.get("ambColor") if isinstance(data, dict) else None
    colors = list(colors or [])
    result = []
    for index in range(AMBIENT_COLOR_COUNT):
        entry = colors[index] if index < len(colors) else None
        values = [_clamped_int(value, 0, 255)
                  for value in (entry or [])[:4]]
        values += [0] * (4 - len(values))
        result.append(tuple(values))
    return result


def _set_ambient_props(material, colors):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    begin_sync()
    try:
        for index, values in enumerate(colors[:AMBIENT_COLOR_COUNT]):
            setattr(bmd, f"ambient_{index}",
                    tuple(float(value) / 255.0 for value in values))
    finally:
        end_sync()


def _ambient_props(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    result = []
    for index in range(AMBIENT_COLOR_COUNT):
        try:
            values = tuple(getattr(bmd, f"ambient_{index}"))
        except (AttributeError, TypeError):
            return None
        result.append(tuple(
            _clamped_int(round(float(value) * 255.0), 0, 255)
            for value in values[:4]))
    return result


def sync_ambient_properties(material, data=None):
    """Populate the Ambient colors from MAT3 ``ambColor``."""
    data = _property_data(material, data)
    _set_ambient_props(material, _normalized_ambient(data))
    _mark_panel_synced(material, PANEL_SYNC_AMBIENT)


def write_ambient_props(material):
    """Write the Ambient colors back into MAT3 ``ambColor``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    colors = _ambient_props(material)
    if data is None or colors is None:
        return False
    _shader_defaults(material, data)
    data["ambColor"] = [list(values) for values in colors]
    _write_shader_data(material, data, sync_tev=False)
    try:
        from . import tev_graph
        tev_graph.sync_raster(material, data=data)
    except Exception:
        pass
    _mark_panel_synced(material, PANEL_SYNC_AMBIENT)
    return True


def _default_ambient(material):
    return _normalized_ambient(
        {"ambColor": _material_defaults(material).get("ambColor")})


def reset_ambient(material):
    """Reset Ambient to the imported MAT3 values."""
    _set_ambient_props(material, _default_ambient(material))
    write_ambient_props(material)
    return True


LIGHT_COUNT = 8


def _normalized_lights(data):
    """Eight ``(enabled, (r, g, b, a))`` tuples from MAT3 ``light``."""
    entries = data.get("light") if isinstance(data, dict) else None
    entries = list(entries or [])
    result = []
    for index in range(LIGHT_COUNT):
        entry = entries[index] if index < len(entries) else None
        if not entry:
            result.append((0, (255, 255, 255, 255)))
            continue
        try:
            raw = (bytes.fromhex(entry) if isinstance(entry, str)
                   else bytes(entry))
        except (TypeError, ValueError):
            result.append((0, (255, 255, 255, 255)))
            continue
        values = [max(0, min(255, int(value))) for value in raw[:4]]
        values += [255] * (4 - len(values))
        result.append((1, tuple(values[:4])))
    return result


def _set_light_props(material, lights):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    begin_sync()
    try:
        bmd.light_enabled = tuple(bool(enabled) for enabled, _ in lights)
        for index, (_enabled, color) in enumerate(lights[:LIGHT_COUNT]):
            setattr(bmd, f"light_{index}_color",
                    tuple(float(value) / 255.0 for value in color))
    finally:
        end_sync()


def _light_props(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    try:
        enabled = tuple(getattr(bmd, "light_enabled"))
    except (AttributeError, TypeError):
        return None
    result = []
    for index in range(LIGHT_COUNT):
        try:
            color = tuple(getattr(bmd, f"light_{index}_color"))
        except (AttributeError, TypeError):
            return None
        result.append((
            1 if index < len(enabled) and enabled[index] else 0,
            tuple(_clamped_int(round(float(value) * 255.0), 0, 255)
                  for value in color[:4])))
    return result


def sync_light_properties(material, data=None):
    """Populate the Light Colors panel from MAT3 ``light``."""
    data = _property_data(material, data)
    _set_light_props(material, _normalized_lights(data))
    _mark_panel_synced(material, PANEL_SYNC_LIGHTS)


def write_light_props(material):
    """Write the Light Colors panel back into MAT3 ``light``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    lights = _light_props(material)
    if data is None or lights is None:
        return False
    _shader_defaults(material, data)
    entries = list(data.get("light") or [])
    while len(entries) < LIGHT_COUNT:
        entries.append(None)
    for index, (enabled, color) in enumerate(lights):
        if not enabled:
            entries[index] = None
            continue
        existing = entries[index]
        if isinstance(existing, str):
            try:
                raw = bytearray(bytes.fromhex(existing))
            except ValueError:
                raw = bytearray()
            if len(raw) == 52:
                raw[0:4] = bytes(color)
                entries[index] = raw.hex()
                continue
        entries[index] = mat3.default_light(color)
    data["light"] = entries
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_LIGHTS)
    return True


def _default_lights(material):
    return _normalized_lights(
        {"light": _material_defaults(material).get("light")})


def reset_lights(material):
    """Reset Light Colors to the imported MAT3 values."""
    _set_light_props(material, _default_lights(material))
    write_light_props(material)
    return True


def _normalized_fog(data):
    """Full fog dictionary with the MAT3 defaults filled in."""
    base = mat3.default_fog()
    fog = data.get("fog") if isinstance(data, dict) else None
    if not isinstance(fog, dict):
        fog = {}

    def integer(key, low, high):
        try:
            value = int(fog.get(key, base.get(key, 0)))
        except (TypeError, ValueError):
            value = int(base.get(key, 0))
        return max(low, min(high, value))

    def number(key):
        try:
            return float(fog.get(key, base.get(key, 0.0)))
        except (TypeError, ValueError):
            return float(base.get(key, 0.0))

    color = list(fog.get("color") or base["color"])[:4]
    color += [255] * (4 - len(color))
    color = [max(0, min(255, int(round(value)))) for value in color]
    adjust = list(fog.get("adjTable") or base["adjTable"])[:10]
    adjust += [0] * (10 - len(adjust))
    adjust = [max(0, min(65535, int(round(value)))) for value in adjust]
    return {
        "type": integer("type", 0, 7),
        "enable": 1 if fog.get("enable", base["enable"]) else 0,
        "center": integer("center", 0, 65535),
        "startZ": number("startZ"),
        "endZ": number("endZ"),
        "nearZ": number("nearZ"),
        "farZ": number("farZ"),
        "color": color,
        "adjTable": adjust,
    }


def _fog_props(material):
    """Raw fog values currently shown by the panel."""
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    try:
        color = [max(0.0, min(1.0, float(value))) for value in bmd.fog_color][:4]
        color += [1.0] * (4 - len(color))
        adjust = [max(0.0, min(256.0, float(value)))
                  for value in bmd.fog_adjust][:10]
        adjust += [0.0] * (10 - len(adjust))
        return {
            "type": max(0, min(7, int(bmd.fog_type))),
            "enable": 1 if bmd.fog_enable else 0,
            "center": max(0, min(65535, int(bmd.fog_center))),
            "startZ": float(bmd.fog_start_z),
            "endZ": float(bmd.fog_end_z),
            "nearZ": float(bmd.fog_near_z),
            "farZ": float(bmd.fog_far_z),
            "color": [int(round(value * 255.0)) for value in color],
            "adjTable": [int(round(value * 256.0)) for value in adjust],
        }
    except (TypeError, ValueError):
        return None


def _set_fog_props(material, fog):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return
    fog = _normalized_fog({"fog": fog})
    begin_sync()
    try:
        bmd.fog_type = str(fog["type"])
        bmd.fog_enable = bool(fog["enable"])
        bmd.fog_center = fog["center"]
        bmd.fog_start_z = fog["startZ"]
        bmd.fog_end_z = fog["endZ"]
        bmd.fog_near_z = fog["nearZ"]
        bmd.fog_far_z = fog["farZ"]
        bmd.fog_color = tuple(value / 255.0 for value in fog["color"])
        bmd.fog_adjust = tuple(value / 256.0 for value in fog["adjTable"])
    finally:
        end_sync()


def sync_fog_properties(material, data=None):
    """Populate the Fog fields from MAT3 ``fog``."""
    data = _property_data(material, data)
    _set_fog_props(material, _normalized_fog(data))
    _mark_panel_synced(material, PANEL_SYNC_FOG)


def write_fog_props(material):
    """Write the Fog panel values back into MAT3 ``fog``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    fog = _fog_props(material)
    if data is None or fog is None:
        return False
    _shader_defaults(material, data)
    data["fog"] = fog
    _write_shader_data(material, data, sync_tev=False)
    _mark_panel_synced(material, PANEL_SYNC_FOG)
    return True


def _default_fog(material):
    return _normalized_fog({"fog": _material_defaults(material).get("fog")})


def _fog_equal(left, right):
    for key in ("type", "enable", "center", "color", "adjTable"):
        if left.get(key) != right.get(key):
            return False
    for key in ("startZ", "endZ", "nearZ", "farZ"):
        if abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0))) > 1e-6:
            return False
    return True


def reset_fog(material):
    """Reset Fog to the imported MAT3 values."""
    _set_fog_props(material, _default_fog(material))
    write_fog_props(material)
    return True


def _indirect_info(data):
    """Structured indirect block from MAT3 data, with defaults filled in."""
    raw = data.get("indirect") if isinstance(data, dict) else None
    block = None
    if raw:
        try:
            block = bytes.fromhex(raw)
        except (TypeError, ValueError):
            block = None
    if block is None:
        block = mat3.default_indirect()
    try:
        return mat3_json._indirect_out(block)
    except Exception:
        return mat3_json._indirect_out(mat3.default_indirect())


def _ensure_indirect_collections(material):
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return None
    for collection, count in ((bmd.indirect_stages, 4),
                              (bmd.indirect_matrices, 3),
                              (bmd.indirect_tevs, 16)):
        while len(collection) < count:
            collection.add()
        while len(collection) > count:
            collection.remove(len(collection) - 1)
    return bmd


def _set_indirect_props(material, info):
    bmd = _ensure_indirect_collections(material)
    if bmd is None:
        return
    orders = list(info.get("TevOrders") or [])
    matrices = list(info.get("Matrices") or [])
    scales = list(info.get("Scales") or [])
    stages = list(info.get("TevStages") or [])
    begin_sync()
    try:
        bmd.indirect_use = bool(info.get("HasLookup"))
        bmd.indirect_stage_count = max(
            0, min(4, int(info.get("IndTexStageNum", 0) or 0)))
        for index in range(4):
            item = bmd.indirect_stages[index]
            order = orders[index] if index < len(orders) else {}
            scale = scales[index] if index < len(scales) else {}
            texcoord = max(0, min(255, int(
                (order or {}).get("TexCoord", 0xFF))))
            texmap = max(0, min(255, int(
                (order or {}).get("TexMap", 0xFF))))
            item.tex_coord = str(texcoord) if texcoord < 8 else "255"
            item.tex_map = str(texmap) if texmap < 8 else "255"
            item.scale_s = str(max(0, min(8, int(
                (scale or {}).get("ScaleS", 0)))))
            item.scale_t = str(max(0, min(8, int(
                (scale or {}).get("ScaleT", 0)))))
        for index in range(3):
            item = bmd.indirect_matrices[index]
            matrix = matrices[index] if index < len(matrices) else {}
            rows = list((matrix or {}).get("Matrix") or [])
            flat = []
            for row in range(2):
                values = list(rows[row]) if row < len(rows) else []
                values = [float(value) for value in values][:3]
                values += [0.0] * (3 - len(values))
                flat.extend(values)
            item.matrix = tuple(flat)
            exponent = max(-16, min(
                15, int((matrix or {}).get("Exponent", 0) or 0)))
            item.exponent = exponent
            item.matrix_scale = str(exponent)
            item.matrix_preset = indirect_matrix_preset(flat)
        for index in range(16):
            item = bmd.indirect_tevs[index]
            stage = stages[index] if index < len(stages) else {}
            stage = stage or {}
            item.indirect_stage = str(max(0, min(3, int(
                stage.get("TevStage", 0) or 0))))
            item.format = str(max(0, min(3, int(
                stage.get("IndTexFormat", 0) or 0))))
            item.bias = str(max(0, min(7, int(
                stage.get("IndTexBiasSel", 0) or 0))))
            raw_matrix_id = max(0, min(15, int(
                stage.get("IndTexMtxId", 0) or 0)))
            active = bc.indirect_matrix_is_active(raw_matrix_id)
            item.enabled = active
            item.matrix_id = str(raw_matrix_id) if active else "0"
            item.matrix_choice = str(
                bc.indirect_matrix_slot(raw_matrix_id, 1))
            item.matrix_mode = bc.indirect_matrix_mode(raw_matrix_id)
            item.wrap_s = str(max(0, min(6, int(
                stage.get("IndTexWrapS", 0) or 0))))
            item.wrap_t = str(max(0, min(6, int(
                stage.get("IndTexWrapT", 0) or 0))))
            item.add_prev = bool(stage.get("AddPrev"))
            item.utc_lod = bool(stage.get("UtcLod"))
            item.alpha_sel = str(max(0, min(3, int(
                stage.get("AlphaSel", 0) or 0))))
    finally:
        end_sync()


def _collect_indirect(material):
    bmd = _ensure_indirect_collections(material)
    if bmd is None:
        return _indirect_info(None)
    orders = []
    scales = []
    for item in bmd.indirect_stages[:4]:
        orders.append({"TexCoord": int(item.tex_coord),
                       "TexMap": int(item.tex_map)})

        scales.append({"ScaleS": int(item.scale_s),
                       "ScaleT": int(item.scale_t)})
    matrices = []
    for item in bmd.indirect_matrices[:3]:
        values = [float(value) for value in item.matrix][:6]
        values += [0.0] * (6 - len(values))
        matrices.append({"Matrix": [values[0:3], values[3:6]],
                         "Exponent": int(item.exponent)})
    stages = []
    for item in bmd.indirect_tevs[:16]:
        raw_matrix_id = _indirect_int(item.matrix_id, 0)
        if not bc.indirect_matrix_is_active(raw_matrix_id):
            raw_matrix_id = bc.indirect_matrix_id(
                bc.normalize_indirect_matrix_mode(
                    getattr(item, "matrix_mode", "OFFSET")),
                _indirect_int(item.matrix_choice, 1))
        stages.append({
            "TevStage": int(item.indirect_stage),
            "IndTexFormat": int(item.format),
            "IndTexBiasSel": int(item.bias),
            "IndTexMtxId": raw_matrix_id if item.enabled else 0,
            "IndTexWrapS": int(item.wrap_s),
            "IndTexWrapT": int(item.wrap_t),
            "AddPrev": bool(item.add_prev),
            "UtcLod": bool(item.utc_lod),
            "AlphaSel": int(item.alpha_sel),
        })
    return {
        "HasLookup": bool(bmd.indirect_use),
        "IndTexStageNum": int(bmd.indirect_stage_count),
        "TevOrders": orders,
        "Matrices": matrices,
        "Scales": scales,
        "TevStages": stages,
    }


def _indirect_valid(info):
    """True when active indirect values are inside the GX index ranges."""
    try:
        count = int(info.get("IndTexStageNum", 0) or 0)
        if not 0 <= count <= 4:
            return False
        orders = list(info.get("TevOrders") or [])
        scales = list(info.get("Scales") or [])
        for slot in range(4):
            order = orders[slot] if slot < len(orders) else {}
            scale = scales[slot] if slot < len(scales) else {}
            if slot < count:
                coord = int((order or {}).get("TexCoord", 255))
                texmap = int((order or {}).get("TexMap", 255))
                if not ((0 <= coord < 8 or coord == 255)
                        and 0 <= texmap < 8):
                    return False
            if not 0 <= int((scale or {}).get("ScaleS", 0)) <= 8:
                return False
            if not 0 <= int((scale or {}).get("ScaleT", 0)) <= 8:
                return False
        for matrix in list(info.get("Matrices") or []):
            exponent = int((matrix or {}).get("Exponent", 0) or 0)
            if not -16 <= exponent <= 15:
                return False
        for stage in list(info.get("TevStages") or []):
            stage = stage or {}
            matrix_id = int(stage.get("IndTexMtxId", 0) or 0)
            if matrix_id and not bc.indirect_matrix_is_active(matrix_id):
                return False
            if not matrix_id:
                continue
            slot = int(stage.get("TevStage", 0) or 0)
            if not 0 <= slot < count:
                return False
            if not 0 <= int(stage.get("IndTexFormat", 0) or 0) <= 3:
                return False
            if not 0 <= int(stage.get("IndTexBiasSel", 0) or 0) <= 7:
                return False
            if not 0 <= int(stage.get("IndTexWrapS", 0) or 0) <= 6:
                return False
            if not 0 <= int(stage.get("IndTexWrapT", 0) or 0) <= 6:
                return False
            if not 0 <= int(stage.get("AlphaSel", 0) or 0) <= 3:
                return False
        return True
    except (TypeError, ValueError):
        return False


INDIRECT_TEXGEN_NAMES = {
    0: "Position", 1: "Normal", 2: "Binormal", 3: "Tangent",
}


def indirect_texcoord_label(data, index):
    """Human-readable texcoord generator name for the Indirect dropdowns."""
    coords = (data or {}).get("texCoord") or []
    try:
        entry = coords[index]
    except (IndexError, TypeError):
        entry = None
    if not entry:
        return f"TexCoord {index} (unused)"
    source = int(entry[1]) if len(entry) > 1 else 0
    if 4 <= source <= 11:
        return f"UV{source - 4}"
    return INDIRECT_TEXGEN_NAMES.get(int(entry[0]), f"TexCoord {index}")


def indirect_texcoord_items(material):
    """Existing matrix-backed texcoord generators for the Indirect stage."""
    data = material_data(material) or {}
    coords = data.get("texCoord") or []
    items = []
    for index in range(min(8, len(coords))):
        if not coords[index]:
            continue
        info = _texgen_info(data, index)
        kind = _texgen_kind_label(info)
        label = (f"TexGen {index} \u00b7 {kind}" if kind
                 else f"TexGen {index}")
        items.append((str(index), label,
                      f"Use MAT3 texcoord {index}"))
    items.append(("255", "None", "No texcoord"))
    return items


def _indirect_material_texture_name(material, slot):
    try:
        owner = _material_preview_owner(material)
        slots = bc.material_texture_slots(material, owner)
        index = (slots[int(slot)]
                 if 0 <= int(slot) < len(slots) else None)
        if index is not None and owner is not None:
            if 0 <= index < len(owner.bmd_texture_list):
                texture = owner.bmd_texture_list[index]
                name = (str(texture.name or "")
                        or bc.texture_slot_key(texture))
                if name:
                    return name
    except Exception:
        pass
    return ""


def indirect_stage_items(material):
    """Dropdown labels for the indirect stage slots."""
    bmd = getattr(material, "bmd", None)
    data = material_data(material) or {}
    items = []
    for index in range(4):
        parts = [f"Stage {index}"]
        try:
            stage = bmd.indirect_stages[index]
        except (AttributeError, IndexError):
            stage = None
        if stage is not None:
            try:
                tex_map = int(stage.tex_map)
            except (TypeError, ValueError):
                tex_map = 255
            if 0 <= tex_map < 8:
                name = _indirect_material_texture_name(material, tex_map)
                parts.append(name or f"Slot {tex_map}")
            try:
                tex_coord = int(stage.tex_coord)
            except (TypeError, ValueError):
                tex_coord = 255
            if tex_coord < 8:
                parts.append(indirect_texcoord_label(data, tex_coord))
        items.append((str(index), " · ".join(parts),
                      f"Indirect stage slot {index}"))
    return items


def indirect_matrix_choice_items(material):
    """Dropdown labels for the three indirect matrices."""
    bmd = getattr(material, "bmd", None)
    presets = {identifier: name for identifier, name, _description
               in bc.INDIRECT_MATRIX_PRESET_ITEMS}
    scales = {identifier: name for identifier, name, _description
              in bc.INDIRECT_MATRIX_SCALE_ITEMS}
    items = []
    for index in range(3):
        try:
            item = bmd.indirect_matrices[index]
        except (AttributeError, IndexError):
            item = None
        if item is None:
            items.append((str(index + 1), f"Matrix {index}",
                          f"Indirect matrix {index}"))
            continue
        preset = indirect_matrix_preset(item.matrix)
        preset_name = presets.get(preset, "Custom")
        scale_name = scales.get(
            str(int(item.exponent)), f"{item.matrix_scale}x")
        items.append((str(index + 1),
                      f"Matrix {index} · {preset_name} · {scale_name}",
                      f"Indirect matrix {index}"))
    return items


def indirect_default_info(material):
    """Imported indirect block used by the Reset buttons."""
    defaults = _stored_shader_defaults(material)
    return _indirect_info(defaults if defaults is not None else None)


INDIRECT_MATRIX_PRESETS = {
    "IDENTITY": (1.0, 0.0, 0.0, 1.0),
    "FLIP_S": (-1.0, 0.0, 0.0, 1.0),
    "FLIP_T": (1.0, 0.0, 0.0, -1.0),
    "ROTATE90": (0.0, -1.0, 1.0, 0.0),
    "ROTATE180": (-1.0, 0.0, 0.0, -1.0),
    "SWAP": (0.0, 1.0, 1.0, 0.0),
}


def indirect_matrix_preset(values):
    """Preset identifier matching the matrix shape, or Custom.

    The shape is scale-invariant so changing the matrix multiplier keeps the
    preset selected.
    """
    try:
        vals = [float(value) for value in values]
    except (TypeError, ValueError):
        return "CUSTOM"
    if len(vals) < 6:
        vals += [0.0] * (6 - len(vals))
    if abs(vals[2]) > 1e-5 or abs(vals[5]) > 1e-5:
        return "CUSTOM"
    shape = vals[0], vals[1], vals[3], vals[4]
    norm = max(abs(value) for value in shape)
    if norm < 1e-9:
        return "CUSTOM"
    shape = tuple(value / norm for value in shape)
    for name, target in INDIRECT_MATRIX_PRESETS.items():
        if all(abs(a - b) <= 1e-4 for a, b in zip(shape, target)):
            return name
    return "CUSTOM"


def _indirect_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _indirect_default_matrix(entry):
    rows = list((entry or {}).get("Matrix") or [])
    flat = []
    for row in range(2):
        values = list(rows[row]) if row < len(rows) else []
        values = [float(value) for value in values][:3]
        values += [0.0] * (3 - len(values))
        flat.extend(values)
    return flat


def indirect_effect_is_default(material, tev, info=None):
    tev = int(tev)
    if info is None:
        info = indirect_default_info(material)
    item = material.bmd.indirect_tevs[tev]
    entries = list(info.get("TevStages") or [])
    if not (0 <= tev < len(entries)):
        return not bool(item.enabled)
    stage = entries[tev] or {}
    matrix_id = max(0, min(15, _indirect_int(
        stage.get("IndTexMtxId"), 0)))
    active = bc.indirect_matrix_is_active(matrix_id)
    return (
        bool(item.enabled) == active
        and _indirect_int(item.matrix_id, 0) == (
            matrix_id if active else 0)
        and _indirect_int(item.matrix_choice, 1) == (
            bc.indirect_matrix_slot(matrix_id, 1))
        and bc.normalize_indirect_matrix_mode(
            getattr(item, "matrix_mode", "OFFSET")) == (
            bc.indirect_matrix_mode(matrix_id))
        and _indirect_int(item.indirect_stage, 0) == max(
            0, min(3, _indirect_int(stage.get("TevStage"), 0)))
        and _indirect_int(item.format, 0) == max(
            0, min(3, _indirect_int(stage.get("IndTexFormat"), 0)))
        and _indirect_int(item.bias, 0) == max(
            0, min(7, _indirect_int(stage.get("IndTexBiasSel"), 0)))
        and _indirect_int(item.wrap_s, 0) == max(
            0, min(6, _indirect_int(stage.get("IndTexWrapS"), 0)))
        and _indirect_int(item.wrap_t, 0) == max(
            0, min(6, _indirect_int(stage.get("IndTexWrapT"), 0)))
        and bool(item.add_prev) == bool(stage.get("AddPrev"))
        and bool(item.utc_lod) == bool(stage.get("UtcLod"))
        and _indirect_int(item.alpha_sel, 0) == max(
            0, min(3, _indirect_int(stage.get("AlphaSel"), 0)))
    )


def indirect_stage_default_values(material, slot, info=None):
    """(texcoord, texmap, scale_s, scale_t) as the import had them.

    A stage that is in use must keep valid texcoord/texture values; when the
    imported stage was unused (0xFF), the defaults fall back to slot 0 so a
    reset cannot leave the stage in an invalid state.
    """
    slot = int(slot)
    if info is None:
        info = indirect_default_info(material)
    orders = list(info.get("TevOrders") or [])
    scales = list(info.get("Scales") or [])
    order = (orders[slot] if 0 <= slot < len(orders) else {}) or {}
    scale = (scales[slot] if 0 <= slot < len(scales) else {}) or {}
    active_stages = [int(item.indirect_stage)
                     for item in material.bmd.indirect_tevs if item.enabled]
    required = max(active_stages) + 1 if active_stages else 0
    texcoord = max(0, min(255, _indirect_int(
        order.get("TexCoord"), 0xFF)))
    texmap = max(0, min(255, _indirect_int(order.get("TexMap"), 0xFF)))
    if slot < required:
        # Every stage below the active count must stay valid.
        if texcoord >= 8:
            texcoord = 0
        if texmap >= 8:
            texmap = 0
    return (
        texcoord,
        texmap,
        max(0, min(8, _indirect_int(scale.get("ScaleS"), 0))),
        max(0, min(8, _indirect_int(scale.get("ScaleT"), 0))),
    )


def indirect_stage_is_default(material, slot, info=None):
    slot = int(slot)
    item = material.bmd.indirect_stages[slot]
    texcoord, texmap, scale_s, scale_t = indirect_stage_default_values(
        material, slot, info)
    return (
        item.tex_coord == (str(texcoord) if texcoord < 8 else "255")
        and item.tex_map == (str(texmap) if texmap < 8 else "255")
        and _indirect_int(item.scale_s, 0) == scale_s
        and _indirect_int(item.scale_t, 0) == scale_t
    )


def indirect_matrix_is_default(material, matrix, info=None):
    matrix = int(matrix)
    if info is None:
        info = indirect_default_info(material)
    entries = list(info.get("Matrices") or [])
    entry = (entries[matrix - 1]
             if 0 <= matrix - 1 < len(entries) else {}) or {}
    item = material.bmd.indirect_matrices[matrix - 1]
    expected = _indirect_default_matrix(entry)
    current = [float(value) for value in item.matrix]
    return (
        _indirect_int(item.exponent, 0) == max(
            -16, min(15, _indirect_int(entry.get("Exponent"), 0)))
        and len(current) == 6
        and all(abs(a - b) <= 1e-5 for a, b in zip(current, expected))
    )




INDIRECT_MAPS_ADDED_PROP = "bmd_indirect_maps_added"
INDIRECT_MATRICES_ADDED_PROP = "bmd_indirect_matrices_added"


def _indirect_added_bits(material, prop):
    try:
        return int(material.get(prop, 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


def _indirect_used_maps(material):
    used = set()
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return used
    for item in getattr(bmd, "indirect_tevs", ()):
        if not item.enabled:
            continue
        try:
            used.add(max(0, min(3, int(item.indirect_stage))))
        except (TypeError, ValueError):
            continue
    return used


def _indirect_used_matrices(material):
    used = set()
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return used
    for item in getattr(bmd, "indirect_tevs", ()):
        if not item.enabled:
            continue
        raw = _indirect_int(getattr(item, "matrix_id", 0), 0)
        if bc.indirect_matrix_is_active(raw):
            choice = bc.indirect_matrix_slot(raw, 1)
        else:
            choice = _indirect_int(item.matrix_choice, 1)
            if choice not in (1, 2, 3):
                choice = 1
        used.add(choice)
    return used


def indirect_map_parameters(material):
    """``(map slot index, label)`` rows for the TEV Editor Map node."""
    if material is None:
        return []
    visible = {0}
    visible.update(_indirect_used_maps(material))
    added = _indirect_added_bits(material, INDIRECT_MAPS_ADDED_PROP)
    visible.update(index for index in range(4) if added & (1 << index))
    labels = {}
    for identifier, label, _description in indirect_stage_items(material):
        if label.startswith("Stage "):
            label = "Map " + label[len("Stage "):]
        labels[str(identifier)] = label
    return [(index, labels.get(str(index), f"Map {index}"))
            for index in sorted(visible)]


def indirect_matrix_parameters(material):
    """``(matrix id, label)`` rows for the TEV Editor Matrix node."""
    if material is None:
        return []
    visible = {1}
    visible.update(_indirect_used_matrices(material))
    added = _indirect_added_bits(material, INDIRECT_MATRICES_ADDED_PROP)
    visible.update(index for index in (2, 3)
                   if added & (1 << (index - 1)))
    labels = {str(identifier): label
              for identifier, label, _description
              in indirect_matrix_choice_items(material)}
    return [(index, labels.get(str(index), f"Matrix {max(0, index - 1)}"))
            for index in sorted(visible)]


def add_indirect_map(material):
    """Reveal the first unused indirect map slot; returns index or -1."""
    data = material_data(material)
    if data is None:
        return -1
    visible = {index for index, _label in indirect_map_parameters(material)}
    free = [index for index in range(4) if index not in visible]
    if not free:
        return -1
    index = free[0]
    material[INDIRECT_MAPS_ADDED_PROP] = (
        _indirect_added_bits(material, INDIRECT_MAPS_ADDED_PROP)
        | (1 << index))
    bmd = _ensure_indirect_collections(material)
    if bmd is not None:
        stage = bmd.indirect_stages[index]
        begin_sync()
        try:
            if not 0 <= int(stage.tex_map) < 8:
                stage.tex_map = "0"
            if not 0 <= int(stage.tex_coord) < 8:
                stage.tex_coord = "0"
            if not 0 <= int(stage.scale_s) <= 8:
                stage.scale_s = "0"
            if not 0 <= int(stage.scale_t) <= 8:
                stage.scale_t = "0"
        finally:
            end_sync()
        write_indirect_props(material)
    try:
        material.update_tag()
    except Exception:
        pass
    sync_shader_parameters(material, force=True)
    return index


def add_indirect_matrix(material):
    """Reveal the first unused indirect matrix slot; returns id or -1."""
    data = material_data(material)
    if data is None:
        return -1
    visible = {index for index, _label
               in indirect_matrix_parameters(material)}
    free = [index for index in (2, 3) if index not in visible]
    if not free:
        return -1
    index = free[0]
    material[INDIRECT_MATRICES_ADDED_PROP] = (
        _indirect_added_bits(material, INDIRECT_MATRICES_ADDED_PROP)
        | (1 << (index - 1)))
    try:
        material.update_tag()
    except Exception:
        pass
    sync_shader_parameters(material, force=True)
    return index


def remove_indirect_map(material, index):
    """Remove an added map and switch effects using it back to map 0."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        return False
    if index <= 0 or index >= 4:
        return False
    bmd = _ensure_indirect_collections(material)
    if bmd is None or material_data(material) is None:
        return False
    changed = False
    texcoord, texmap, scale_s, scale_t = indirect_stage_default_values(
        material, index)
    stage = bmd.indirect_stages[index]
    begin_sync()
    try:
        for item in bmd.indirect_tevs:
            if item.enabled and int(item.indirect_stage) == index:
                item.indirect_stage = "0"
                changed = True
        values = (
            str(texcoord) if texcoord < 8 else "255",
            str(texmap) if texmap < 8 else "255",
            str(max(0, min(8, scale_s))),
            str(max(0, min(8, scale_t))),
        )
        current = (str(stage.tex_coord), str(stage.tex_map),
                   str(stage.scale_s), str(stage.scale_t))
        if current != values:
            stage.tex_coord, stage.tex_map, stage.scale_s, stage.scale_t = (
                values)
            changed = True
    finally:
        end_sync()
    added = _indirect_added_bits(material, INDIRECT_MAPS_ADDED_PROP)
    if added & (1 << index):
        material[INDIRECT_MAPS_ADDED_PROP] = added & ~(1 << index)
        changed = True
    if not changed:
        return False
    return bool(write_indirect_props(material))


def remove_indirect_matrix(material, matrix_id):
    """Remove an added matrix and switch its effects back to matrix 1."""
    try:
        matrix_id = int(matrix_id)
    except (TypeError, ValueError):
        return False
    if matrix_id <= 1 or matrix_id > 3:
        return False
    bmd = _ensure_indirect_collections(material)
    if bmd is None or material_data(material) is None:
        return False
    changed = False
    info = indirect_default_info(material)
    entries = list(info.get("Matrices") or [])
    entry = (entries[matrix_id - 1]
             if 0 <= matrix_id - 1 < len(entries) else {}) or {}
    flat = _indirect_default_matrix(entry)
    exponent = max(-16, min(15, _indirect_int(entry.get("Exponent"), 0)))
    item_matrix = bmd.indirect_matrices[matrix_id - 1]
    begin_sync()
    try:
        for item in bmd.indirect_tevs:
            raw = _indirect_int(item.matrix_id, 0)
            active = bc.indirect_matrix_is_active(raw)
            mode = (bc.indirect_matrix_mode(raw) if active
                    else bc.normalize_indirect_matrix_mode(
                        getattr(item, "matrix_mode", "OFFSET")))
            choice = (bc.indirect_matrix_slot(raw, 1) if active
                      else _indirect_int(item.matrix_choice, 1))
            if choice not in (1, 2, 3):
                choice = 1
            if choice == matrix_id:
                if item.enabled and active:
                    item.matrix_id = str(
                        bc.indirect_matrix_id(mode, 1))
                item.matrix_choice = "1"
                item.matrix_mode = mode
                changed = True
        current = [float(value) for value in item_matrix.matrix]
        if (len(current) != 6
                or any(abs(a - b) > 1e-5 for a, b in zip(current, flat))
                or int(item_matrix.exponent) != exponent):
            item_matrix.matrix = tuple(flat)
            item_matrix.exponent = exponent
            item_matrix.matrix_scale = str(exponent)
            item_matrix.matrix_preset = indirect_matrix_preset(flat)
            changed = True
    finally:
        end_sync()
    added = _indirect_added_bits(material, INDIRECT_MATRICES_ADDED_PROP)
    bit = 1 << (matrix_id - 1)
    if added & bit:
        material[INDIRECT_MATRICES_ADDED_PROP] = added & ~bit
        changed = True
    if not changed:
        return False
    return bool(write_indirect_props(material))


def sync_indirect_properties(material, data=None):
    """Populate the Indirect editor from MAT3 ``indirect``."""
    data = _property_data(material, data)
    if data and material_data(material) is None:
        # Store the MAT3 data first: the Tex Coord enum lists the generators
        # that exist in this material, and its item order must not change
        # between filling the editor and the first redraw.
        _write_shader_data(material, data)
    info = _indirect_info(data)
    _set_indirect_props(material, info)
    _mark_panel_synced(material, PANEL_SYNC_INDIRECT)
    _mark_panel_synced(material, PANEL_SYNC_INDIRECT_TEXCOORD)


def write_indirect_props(material, sync_tev=True):
    """Write the Indirect editor back into MAT3 ``indirect``."""
    if sync_suppressed():
        return False
    data = material_data(material)
    if data is None:
        return False
    bmd = _ensure_indirect_collections(material)
    if bmd is None:
        return False
    active = [item for item in bmd.indirect_tevs if item.enabled]
    begin_sync()
    try:
        # The editor no longer exposes Use Indirect / Stages: they follow the
        # effects automatically.  One effect means at least one stage.
        bmd.indirect_use = bool(active)
        if active:
            required = max(int(item.indirect_stage) for item in active) + 1
            bmd.indirect_stage_count = max(1, min(4, required))
            # Every stage below the active count needs a texture pair; the
            # texcoord may stay at 0xFF ("None") so the stage no longer
            # samples a generator and its matrix becomes unused.
            for index in range(int(bmd.indirect_stage_count)):
                stage = bmd.indirect_stages[index]
                coord = int(stage.tex_coord)
                if coord != 255 and not 0 <= coord < 8:
                    stage.tex_coord = "0"
                if not 0 <= int(stage.tex_map) < 8:
                    stage.tex_map = "0"
        else:
            bmd.indirect_stage_count = 0
    finally:
        end_sync()
    if active:
        info = _collect_indirect(material)
        if not _indirect_valid(info):
            return False
        data["indirect"] = mat3_json._indirect_in(info, strict=False).hex()
    else:
        # An enabled block without stages or TEV mappings is not a valid
        # indirect setup; keep the MAT3 block disabled until it is configured.
        data["indirect"] = None
    _write_shader_data(material, data, sync_tev=sync_tev)
    _mark_panel_synced(material, PANEL_SYNC_INDIRECT)
    _mark_panel_synced(material, PANEL_SYNC_INDIRECT_TEXCOORD)
    return True


def apply_preset(material, mode):
    """Apply one explicit Blend preset to the material data."""
    if sync_suppressed() or not mode:
        return False
    bmd = getattr(material, "bmd", None)
    if bmd is None:
        return False
    raw_data = material_data(material)
    has_data = raw_data is not None
    data = raw_data if has_data else {}
    alpha_ref = bmd.alpha_ref
    # Opaque / Cutout / Translucent define the alpha behaviour, so they write
    # their canonical compare.  Additive / Subtract / Replace only change how
    # the colour reaches the framebuffer, so an existing alpha test is kept.
    stored_compare = None
    if mode in (mat3.RENDER_ADDITIVE, mat3.RENDER_SUBTRACT,
                mat3.RENDER_REPLACE):
        stored_compare = _material_alpha_compare(material)
    if (mode in (mat3.RENDER_CUTOUT, mat3.RENDER_TRANSLUCENT)
            and alpha_ref == 0
            and mat3.alpha_compare_always(_material_alpha_compare(material))):
        # An imported Always compare has no meaningful reference; use the
        # standard threshold so the Cutout/Translucent preset actually cuts.
        alpha_ref = 128
    try:
        mat3.apply_render_mode(data, mode, alpha_ref)
    except ValueError:
        return False
    if stored_compare is not None:
        ac = list(data.get("alphaComp") or [0, 0, 0, 0, 0])
        while len(ac) < 8:
            ac.append(0xFF)
        ac[0:5] = list(stored_compare)
        data["alphaComp"] = ac
    if has_data:
        _write_shader_data(material, data)
    sync_blend_properties(material, data)
    sync_alpha_compare_properties(material, data)
    sync_depth_properties(material, data)
    sync_dither_properties(material, data)
    sync_fog_properties(material, data)
    sync_indirect_properties(material, data)
    sync_shading(material)
    return True


def _blend_reset_value(material):
    """Blend equation the Blend reset would restore."""
    if getattr(material, "bmd", None) is None:
        return None
    blend = _material_defaults(material).get("blend")
    if not blend or len(blend) < 4:
        blend = [0, 1, 0, 3]
    return [int(value) for value in (list(blend) + [0, 1, 0, 3])[:4]]


def reset_blend(material):
    """Reset the Blend group to the imported or active preset equation."""
    blend = _blend_reset_value(material)
    if blend is None:
        return False
    _set_blend_props(material, blend)
    write_blend_props(material)
    sync_shading(material)
    return True


def prepare_shader_export(material, data=None):
    """Apply current Settings groups to shader export data."""
    if data is None:
        data = material_data(material)
    if data is None:
        return None
    blend = _material_blend(material)
    if blend is not None:
        data["blend"] = list(blend)
    compare = _alpha_compare_props(material)
    if compare is not None:
        ac = list(data.get("alphaComp") or [0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF])
        while len(ac) < 8:
            ac.append(0xFF)
        ac[0:5] = compare
        data["alphaComp"] = ac
    bmd = getattr(material, "bmd", None)
    back = bool(getattr(material, "use_backface_culling", False))
    front = bool(getattr(bmd, "frontface_culling", False)) if bmd is not None else False
    data["cull"] = (2 if back else 0) | (1 if front else 0)
    depth = _depth_props(material)
    if depth is not None:
        z = list(data.get("zMode") or [1, 3, 1, 0xFF])
        while len(z) < 4:
            z.append(0xFF)
        z[0] = 1 if depth[0] else 0
        z[1] = int(depth[1])
        z[2] = 1 if depth[2] else 0
        data["zMode"] = z
        data["zCompLoc"] = 1 if depth[3] else 0
    if bmd is not None:
        data["dither"] = 1 if bmd.dither else 0
    fog = _fog_props(material)
    if fog is not None:
        data["fog"] = fog
    return data


def _default_alpha_compare(material):
    """Imported alpha compare from the reset snapshot, or no test."""
    defaults = _material_defaults(material)
    ac = defaults.get("alphaComp")
    if not ac or len(ac) < 5:
        return (mat3.COMPARE_ALWAYS, 128, mat3.ALPHA_OP_AND,
                mat3.COMPARE_ALWAYS, 0)
    return (int(ac[0]), int(ac[1]), int(ac[2]), int(ac[3]), int(ac[4]))


def reset_alpha_compare(material):
    """Reset both Alpha Compare pairs and the Operation to the import value."""
    compare = _default_alpha_compare(material)
    _set_alpha_compare_props(material, compare)
    write_alpha_compare_props(material)
    sync_shading(material)
    return True


def _default_cull(material):
    """Culling byte the Culling reset would restore."""
    defaults = _material_defaults(material)
    cull = defaults.get("cull")
    try:
        return int(cull) if cull is not None else 2
    except (TypeError, ValueError):
        return 2


def _current_cull(material):
    bmd = getattr(material, "bmd", None)
    return ((2 if getattr(material, "use_backface_culling", False) else 0)
            | (1 if bmd is not None and bmd.frontface_culling else 0))


def reset_culling(material):
    """Reset Backface/Frontface Culling to the import value."""
    cull = _default_cull(material)
    begin_sync()
    try:
        material.use_backface_culling = bool(cull & 2)
        bmd = getattr(material, "bmd", None)
        if bmd is not None:
            bmd.frontface_culling = bool(cull & 1)
    finally:
        end_sync()
    # sync_frontface_culling also writes the cull byte back into the MAT3 data.
    sync_frontface_culling(material)
    return True


def shader_group_is_default(material, kind):
    """True when a Settings group already holds its reset values.

    Draw-safe: only reads the panel fields and the stored default snapshot.
    """
    if getattr(material, "bmd", None) is None:
        return False
    if kind == "blend":
        current = _blend_props(material)
        target = _blend_reset_value(material)
        return (current is not None and target is not None
                and list(current) == target)
    if kind == "alpha_compare":
        current = _alpha_compare_props(material)
        target = _default_alpha_compare(material)
        return current is not None and tuple(current) == tuple(target)
    if kind == "culling":
        return _current_cull(material) == _default_cull(material)
    if kind == "depth":
        current = _depth_props(material)
        return (current is not None
                and tuple(current) == tuple(_default_depth(material)))
    if kind == "dither":
        bmd = getattr(material, "bmd", None)
        return (bmd is not None
                and bool(bmd.dither) == _default_dither(material))
    if kind == "misc":
        # The Misc panel owns both Dither and the Culling toggles.
        return (shader_group_is_default(material, "dither")
                and shader_group_is_default(material, "culling"))
    if kind == "fog":
        current = _fog_props(material)
        return (current is not None
                and _fog_equal(current, _default_fog(material)))
    if kind == "nbt":
        current = _nbt_props(material)
        return (current is not None
                and current == _default_nbt(material))
    if kind == "color_channels":
        current = _color_channel_props(material)
        return (current is not None
                and list(current) == list(_default_color_channels(material)))
    if kind == "ambient":
        current = _ambient_props(material)
        return (current is not None
                and list(current) == list(_default_ambient(material)))
    if kind == "light_colors":
        current = _light_props(material)
        return (current is not None
                and list(current) == list(_default_lights(material)))
    return False


def reset_indirect_effect_parameter(material, index):
    """Reset one TEV indirect effect to the imported/default values."""
    if (material is None or getattr(material, "bmd", None) is None
            or material_data(material) is None):
        return False
    tev = int(index)
    bmd = _ensure_indirect_collections(material)
    if bmd is None or not (0 <= tev < len(bmd.indirect_tevs)):
        return False
    info = indirect_default_info(material)
    entries = list(info.get("TevStages") or [])
    item = bmd.indirect_tevs[tev]
    begin_sync()
    try:
        if not (0 <= tev < len(entries)):
            item.enabled = False
            item.matrix_id = "0"
            item.matrix_choice = "1"
            item.matrix_mode = "OFFSET"
        else:
            stage = entries[tev] or {}
            matrix_id = max(0, min(15, _indirect_int(
                stage.get("IndTexMtxId"), 0)))
            active = bc.indirect_matrix_is_active(matrix_id)
            item.matrix_id = str(matrix_id) if active else "0"
            item.matrix_choice = str(
                bc.indirect_matrix_slot(matrix_id, 1))
            item.matrix_mode = bc.indirect_matrix_mode(matrix_id)
            item.enabled = active
            item.indirect_stage = str(max(0, min(3, _indirect_int(
                stage.get("TevStage"), 0))))
            item.format = str(max(0, min(3, _indirect_int(
                stage.get("IndTexFormat"), 0))))
            item.bias = str(max(0, min(7, _indirect_int(
                stage.get("IndTexBiasSel"), 0))))
            item.wrap_s = str(max(0, min(6, _indirect_int(
                stage.get("IndTexWrapS"), 0))))
            item.wrap_t = str(max(0, min(6, _indirect_int(
                stage.get("IndTexWrapT"), 0))))
            item.add_prev = bool(stage.get("AddPrev"))
            item.utc_lod = bool(stage.get("UtcLod"))
            item.alpha_sel = str(max(0, min(3, _indirect_int(
                stage.get("AlphaSel"), 0))))
    finally:
        end_sync()
    if not write_indirect_props(material):
        return False
    try:
        update_indirect_preview(material)
    except Exception:
        pass
    return True


def reset_indirect_stage_parameter(material, index):
    """Reset one indirect stage/map to the imported/default values."""
    if (material is None or getattr(material, "bmd", None) is None
            or material_data(material) is None):
        return False
    slot = int(index)
    if not 0 <= slot < 4:
        return False
    bmd = _ensure_indirect_collections(material)
    if bmd is None or slot >= len(bmd.indirect_stages):
        return False
    texcoord, texmap, scale_s, scale_t = indirect_stage_default_values(
        material, slot)
    item = bmd.indirect_stages[slot]
    begin_sync()
    try:
        item.tex_coord = str(texcoord) if texcoord < 8 else "255"
        item.tex_map = str(texmap) if texmap < 8 else "255"
        item.scale_s = str(scale_s)
        item.scale_t = str(scale_t)
    finally:
        end_sync()
    if not write_indirect_props(material):
        return False
    try:
        update_indirect_preview(material)
    except Exception:
        pass
    return True


def reset_indirect_matrix_parameter(material, index):
    """Reset one indirect matrix to the imported/default values."""
    if (material is None or getattr(material, "bmd", None) is None
            or material_data(material) is None):
        return False
    matrix_index = int(index)
    if not 1 <= matrix_index <= 3:
        return False
    bmd = _ensure_indirect_collections(material)
    if bmd is None or matrix_index > len(bmd.indirect_matrices):
        return False
    info = indirect_default_info(material)
    entries = list(info.get("Matrices") or [])
    entry = (entries[matrix_index - 1]
             if 0 <= matrix_index - 1 < len(entries) else {}) or {}
    flat = _indirect_default_matrix(entry)
    item = bmd.indirect_matrices[matrix_index - 1]
    exponent = max(-16, min(15, _indirect_int(
        entry.get("Exponent"), 0)))
    begin_sync()
    try:
        item.matrix = tuple(flat)
        item.exponent = exponent
        item.matrix_scale = str(exponent)
        item.matrix_preset = indirect_matrix_preset(flat)
    finally:
        end_sync()
    if not write_indirect_props(material):
        return False
    try:
        update_indirect_preview(material)
    except Exception:
        pass
    return True


def reset_shader_parameter(material, kind, index):
    if kind in {"indirectEffect", "indirectTev", "indirect_tevs"}:
        return reset_indirect_effect_parameter(material, index)
    if kind in {"indirectStage", "indirectMap", "indirect_stages"}:
        return reset_indirect_stage_parameter(material, index)
    if kind in {"indirectMatrix", "indirect_matrices"}:
        return reset_indirect_matrix_parameter(material, index)
    if kind == "alpha_compare":
        return reset_alpha_compare(material)
    if kind == "culling":
        return reset_culling(material)
    if kind == "blend":
        return reset_blend(material)
    if kind == "depth":
        return reset_depth(material)
    if kind == "dither":
        return reset_dither(material)
    if kind == "misc":
        dither_ok = reset_dither(material)
        culling_ok = reset_culling(material)
        return bool(dither_ok and culling_ok)
    if kind == "fog":
        return reset_fog(material)
    if kind == "nbt":
        return reset_nbt(material)
    if kind == "color_channels":
        return reset_color_channels(material)
    if kind == "ambient":
        return reset_ambient(material)
    if kind == "light_colors":
        return reset_lights(material)
    data = material_data(material)
    if data is None:
        return False
    defaults = _shader_defaults(material, data)

    if kind == "texMtx":
        table, slot = _shader_matrix_table(index)
        if table is None:
            return False
        default = _shader_matrix_default(defaults, table, slot)
        current = data.setdefault(table, [])
        while len(current) <= slot:
            current.append(None)
        entry = current[slot]
        if not isinstance(entry, dict):
            current[slot] = copy.deepcopy(default)
        else:
            for key in ("center", "scale", "rotation", "translation",
                        "projection", "type", "matrix"):
                if key in default:
                    entry[key] = copy.deepcopy(default[key])
    elif kind == "swapTable":
        target = data.setdefault("tevSwapTable", [])
        while len(target) <= index:
            target.append(None)
        if defaults is not None and "tevSwapTable" in defaults:
            values = _swap_table_values(_swap_table_entry(defaults, index))
        else:
            values = _SWAP_TABLE_IDENTITY
        target[index] = list(values or _SWAP_TABLE_IDENTITY)
    elif kind == "matColor":
        entries = defaults.get("matColor") or []
        if not (0 <= index < len(entries)) or not entries[index]:
            return False
        target = data.setdefault("matColor", [])
        while len(target) <= index:
            target.append([255, 255, 255, 255])
        target[index] = copy.deepcopy(entries[index])
    elif kind == "kColor":
        entries = defaults.get("kColor") or []
        if not (0 <= index < len(entries)) or not entries[index]:
            return False
        target = data.setdefault("kColor", [])
        while len(target) <= index:
            target.append([255, 255, 255, 255])
        target[index] = copy.deepcopy(entries[index])
    elif kind == "tevColor":
        entries = defaults.get("tevColor") or []
        if not (0 <= index < len(entries)) or not entries[index]:
            return False
        target = data.setdefault("tevColor", [])
        while len(target) <= index:
            target.append([0, 0, 0, 255])
        target[index] = copy.deepcopy(entries[index])
    elif kind == "ambColor":
        entries = defaults.get("ambColor") or []
        if not (0 <= index < len(entries)) or not entries[index]:
            return False
        target = data.setdefault("ambColor", [])
        while len(target) <= index:
            target.append([255, 255, 255, 255])
        target[index] = copy.deepcopy(entries[index])
    else:
        return False

    _write_shader_data(material, data)
    _update_shader_parameter_nodes(material, kind, index, data)
    if kind == "ambColor":
        sync_ambient_properties(material, data)
    if kind == "swapTable":
        try:
            _refresh_swap_table_preview(material, index)
        except Exception:
            pass
    sync_shader_parameters(material, force=True)
    return True


def shader_parameter_is_default(material, kind, index, data=None,
                                defaults=None):
    """True when a colour/matrix still equals its imported value."""
    if kind in {"indirectEffect", "indirectTev", "indirect_tevs"}:
        try:
            return bool(indirect_effect_is_default(material, int(index)))
        except Exception:
            return True
    if kind in {"indirectStage", "indirectMap", "indirect_stages"}:
        try:
            return bool(indirect_stage_is_default(material, int(index)))
        except Exception:
            return True
    if kind in {"indirectMatrix", "indirect_matrices"}:
        try:
            return bool(indirect_matrix_is_default(material, int(index)))
        except Exception:
            return True
    if data is None:
        data = material_data(material)
    if defaults is None:
        defaults = _stored_shader_defaults(material)
    if data is None or defaults is None:
        return True

    index = int(index)
    if kind == "texMtx":
        table, slot = _shader_matrix_table(index)
        if table is None:
            return True
        entries = data.get(table) or []
        current = entries[slot] if 0 <= slot < len(entries) else None
        default = _shader_matrix_default(defaults, table, slot)
        if not isinstance(current, dict):
            return True
        for key in ("center", "scale", "rotation", "translation",
                    "projection", "type", "matrix"):
            if key not in default:
                continue
            left = current.get(key)
            right = default.get(key)
            if left is None or right is None:
                return False
            try:
                if isinstance(left, (int, float)):
                    left = [float(left)]
                else:
                    left = [float(value) for value in left]
                if isinstance(right, (int, float)):
                    right = [float(right)]
                else:
                    right = [float(value) for value in right]
            except (TypeError, ValueError):
                return False
            if len(left) != len(right):
                return False
            if any(abs(a - b) > 1e-5 for a, b in zip(left, right)):
                return False
        return True

    if kind == "swapTable":
        current = (_swap_table_values(_swap_table_entry(data, index))
                   or _SWAP_TABLE_IDENTITY)
        if defaults is not None and "tevSwapTable" in defaults:
            default = (_swap_table_values(_swap_table_entry(defaults, index))
                       or _SWAP_TABLE_IDENTITY)
        else:
            default = _SWAP_TABLE_IDENTITY
        return current == default

    if kind == "matColor":
        current = _shader_color_entry(data, "matColor", index)
        default = _shader_color_entry(defaults, "matColor", index)
    elif kind == "tevColor":
        current = _shader_color_entry(data, "tevColor", index)
        default = _shader_color_entry(defaults, "tevColor", index)
    elif kind == "kColor":
        current = _shader_color_entry(data, "kColor", index)
        default = _shader_color_entry(defaults, "kColor", index)
    elif kind == "ambColor":
        current = _shader_color_entry(data, "ambColor", index)
        default = _shader_color_entry(defaults, "ambColor", index)
    else:
        return True
    if current is None or default is None:
        return True
    try:
        return [int(value) for value in current[:4]] == [
            int(value) for value in default[:4]]
    except (TypeError, ValueError):
        return False


def _shader_color_entry(data, table, index):
    entries = data.get(table) or []
    if not (0 <= index < len(entries)):
        return None
    entry = entries[index]
    return list(entry)[:4] if entry else None


SHADER_CLIP_FORMAT = "bmd-shader-v1"


def color_clipboard_text(value, track_kind=None, track_values=None,
                         track_table=None, track_base=None):
    """Serialise one color for Shader Colors and material-track paste."""
    payload = {"bmd_shader": SHADER_CLIP_FORMAT, "kind": "color",
               "value": [float(component) for component in value]}
    if track_kind:
        payload["bmd"] = "material_track"
        payload["version"] = 1
        payload["track_kind"] = str(track_kind)
        if track_values is not None:
            payload["track_values"] = [float(component)
                                       for component in track_values]
        if track_table:
            payload["track_table"] = str(track_table)
        if track_base is not None:
            payload["track_base"] = [float(component)
                                     for component in track_base]
    return json.dumps(payload, separators=(",", ":"))


def color_clipboard_data(text):
    """Normalised 0..1 color from any Shader Colors / track copy, or None.

    Returns ``{"kind": "SHADER"|"BRK"|"BPK", "values": [...], "unit": [...],
    "table": ..., "base": ...}``.  ``values`` keeps the source representation
    (raw s16 for BRK) and ``unit`` is the 0..1 color used by shader fields.
    ``table`` is the source BRK register table (``"c"``/``"k"``) when the
    payload records it; ``base`` is the source MAT3 C register base used to
    preserve its local range on C -> C paste.
    """
    try:
        payload = json.loads(text or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    kind = None
    values = None
    unit = None
    table = None
    base = None
    if payload.get("bmd") == "material_track" and payload.get("version") == 1:
        kind = payload.get("track_kind") or payload.get("kind")
        table = payload.get("track_table")
        stored = payload.get("track_values")
        if stored is None:
            stored = payload.get("values")
        if kind not in {"BRK", "BPK"} or not isinstance(stored, list):
            return None
        try:
            values = [float(component) for component in stored]
        except (TypeError, ValueError):
            return None
        if len(values) != 4:
            return None
        stored_base = payload.get("track_base")
        if isinstance(stored_base, list):
            try:
                base = [float(component) for component in stored_base[:4]]
            except (TypeError, ValueError):
                base = None
            if base is not None and len(base) != 4:
                base = None
        display = payload.get("value")
        if isinstance(display, list):
            try:
                display = [float(component) for component in display[:4]]
            except (TypeError, ValueError):
                display = None
            if display is not None and len(display) == 4:
                unit = [max(0.0, min(1.0, component))
                        for component in display]
    elif (payload.get("bmd_shader") == SHADER_CLIP_FORMAT
            and payload.get("kind") == "color"):
        kind = "SHADER"
        try:
            values = [float(component)
                      for component in list(payload.get("value") or [])[:4]]
        except (TypeError, ValueError):
            return None
        if len(values) != 4:
            return None
        unit = [max(0.0, min(1.0, component)) for component in values]
    if kind is None or values is None:
        return None
    if unit is None:
        if kind == "BRK":
            unit = [_bmd_component(component, wrap=True)
                    for component in values]
        else:
            unit = [max(0.0, min(1.0, component)) for component in values]
    return {"kind": kind, "values": values, "unit": unit, "table": table,
            "base": base}


def color_clipboard_raw(data):
    """Raw 0..255 BRK components from :func:`color_clipboard_data`."""
    if data is None:
        return None
    if data["kind"] == "BRK":
        return tuple(max(-32768.0, min(32767.0, float(component)))
                     for component in data["values"])
    return tuple(max(0.0, min(255.0, float(component) * 255.0))
                 for component in data["unit"])


def color_clipboard_raw_for_table(data, table, material=None, index=0):
    """Raw components suitable for a C or K BRK register.

    A signed C value previews as a wrapped/damped GX colour (negative -> low
    byte, >255 -> white).  Pasting it into a K register must use that same
    colour instead of the signed integer, which K would clamp to 0 or 255.
    A C -> C paste keeps the raw value while both MAT3 bases are in the same
    256-wide signed band; crossing a band shifts the value by whole bands.
    When the source has no raw C value (Material Color, a K register or a
    shader colour), the displayed colour is mapped into the target register's
    MAT3 local band.
    """
    if data is None:
        return None
    table = "k" if str(table).lower().startswith("k") else "c"
    raw = color_clipboard_raw(data)
    if raw is None:
        return None
    if table == "k":
        if data.get("kind") == "BRK" and data.get("table") != "k":
            source = data.get("values") or raw
            return tuple(_bmd_component(value, wrap=True) * 255.0
                         for value in source)
        return tuple(max(0.0, min(255.0, float(component)))
                     for component in raw)
    if data.get("kind") == "BRK" and data.get("table") == "c":
        source_base = data.get("base")
        if material is None or source_base is None:
            return raw
        source_values = data.get("values") or raw
        base = _shader_color_values(material_data(material) or {},
                                    "tevColor", int(index))
        result = []
        for channel in range(4):
            source_band = int(float(source_base[channel]) // 256.0)
            target_band = int(float(base[channel]) // 256.0)
            value = float(source_values[channel])
            if source_band != target_band:
                value += (target_band - source_band) * 256.0
            result.append(max(-32768.0, min(32767.0, value)))
        return tuple(result)
    unit = data.get("unit")
    if material is None or unit is None:
        return raw
    base = _shader_color_values(material_data(material) or {},
                                "tevColor", int(index))
    base_display = tuple(_bmd_component(value, wrap=True) for value in base)
    return tuple(
        max(-32768.0, min(32767.0,
                          base[channel]
                          + (unit[channel] - base_display[channel]) * 255.0))
        for channel in range(4))


def color_clipboard_unit(data):
    """0..1 BPK components from :func:`color_clipboard_data`."""
    if data is None:
        return None
    return tuple(float(component) for component in data["unit"])


def matrix_clipboard_data(text):
    """Parsed texture-matrix payload, or ``None`` when incompatible."""
    try:
        payload = json.loads(text or "")
    except (TypeError, ValueError):
        return None
    if (not isinstance(payload, dict)
            or payload.get("bmd_shader") != SHADER_CLIP_FORMAT
            or payload.get("kind") != "matrix"):
        return None
    try:
        location = [float(value)
                    for value in list(payload.get("location") or [])[:2]]
        scale = [float(value)
                 for value in list(payload.get("scale") or [])[:2]]
        rotation = float(payload.get("rotation", 0.0))
        center = [float(value)
                  for value in list(payload.get("center") or [])[:3]]
        projection = payload.get("projection")
        effect = payload.get("effect")
        maya = payload.get("maya")
        matrix = [float(value)
                  for value in list(payload.get("matrix") or [])[:16]]
    except (TypeError, ValueError):
        return None
    if (len(location) != 2 or len(scale) != 2
            or len(center) not in (0, 3)
            or (matrix and len(matrix) != 16)
            or not all(math.isfinite(value)
                       for value in location + scale + center + matrix
                       + [rotation])):
        return None
    return {"location": location, "rotation": rotation, "scale": scale,
            "center": center or None,
            "projection": int(projection) if projection is not None else None,
            "effect": int(effect) if effect is not None else None,
            "maya": bool(maya) if maya is not None else None,
            "matrix": matrix or None}


def shader_clipboard_matches(kind, text):
    """True when clipboard *text* can be pasted into this field kind."""
    if kind == "texMtx":
        return matrix_clipboard_data(text) is not None
    return color_clipboard_data(text) is not None


def _shader_clipboard_group(material, index):
    params = getattr(getattr(material, "bmd", None), "shader_params", None)
    if params is None:
        return None
    return getattr(params, f"tex{int(index)}", None)


def _shader_clipboard_prop(material, kind, index):
    if kind == "ambColor":
        bmd = getattr(material, "bmd", None)
        if bmd is None:
            return None, None
        return bmd, f"ambient_{int(index)}"
    params = getattr(getattr(material, "bmd", None), "shader_params", None)
    if params is None:
        return None, None
    if kind == "matColor":
        return params, ("mat_color" if int(index) == 0 else "mat_color_1")
    if kind == "tevColor":
        return params, f"c{int(index)}"
    if kind == "kColor":
        return params, f"k{int(index)}"
    return None, None


def shader_value_text(material, kind, index):
    """Serialize one shader colour or texture matrix for the clipboard.

    Rotation is stored in degrees so the copied text stays readable; the
    property itself uses radians, like any Blender angle field.
    """
    if material is None:
        return ""
    if kind == "texMtx":
        group = _shader_clipboard_group(material, index)
        if group is None:
            return ""
        payload = {
            "bmd_shader": SHADER_CLIP_FORMAT,
            "kind": "matrix",
            "location": [float(group.location[0]), float(group.location[1])],
            "rotation": math.degrees(float(group.rotation)),
            "scale": [float(group.scale[0]), float(group.scale[1])],
            "center": [float(group.center[0]), float(group.center[1]),
                       float(group.center[2])],
            "projection": int(group.projection),
            "effect": int(group.effect),
            "maya": bool(group.maya),
            "matrix": [float(value) for value in group.matrix],
        }
    else:
        params, prop = _shader_clipboard_prop(material, kind, index)
        if params is None or prop is None:
            return ""
        return color_clipboard_text(
            [float(value) for value in getattr(params, prop)])
    return json.dumps(payload, separators=(",", ":"))


def apply_shader_value_text(material, kind, index, text):
    """Paste a colour or texture matrix copied with `shader_value_text`."""
    if material is None:
        return False

    if kind == "texMtx":
        data = matrix_clipboard_data(text)
        if data is None:
            return False
        location = data["location"]
        scale = data["scale"]
        rotation = data["rotation"]
        center = data.get("center")

        # Explicit pastes must always write, even if a scheduled parameter
        # sync happens to be running.  The individual part writers below do
        # not check the sync guard, so leaving it set could apply everything
        # except the Center/SRT written by write_shader_matrix().
        global _SHADER_SYNCING
        was_syncing = _SHADER_SYNCING
        _SHADER_SYNCING = False
        try:
            write_shader_matrix(
                material, index,
                (location[0], location[1], math.radians(rotation),
                 scale[0], scale[1]),
                center=center)
            if data.get("projection") is not None:
                write_shader_matrix_part(material, index, "projection",
                                         data["projection"])
            if data.get("effect") is not None:
                write_shader_matrix_part(material, index, "effect",
                                         data["effect"])
            if data.get("maya") is not None:
                write_shader_matrix_part(material, index, "maya",
                                         data["maya"])
            if data.get("matrix"):
                write_shader_matrix_part(material, index, "matrix",
                                         data["matrix"])
            # Keep the pivot as the final write: some part updates may have
            # rebuilt the node group from the previous MAT3 entry.
            if center is not None:
                write_shader_matrix_part(material, index, "center",
                                         tuple(center))
        finally:
            _SHADER_SYNCING = was_syncing
        sync_shader_parameters(material, force=True)
        return True

    data = color_clipboard_data(text)
    if data is None:
        return False
    params, prop = _shader_clipboard_prop(material, kind, index)
    if params is None or prop is None:
        return False
    setattr(params, prop, [max(0.0, min(1.0, value))
                           for value in data["unit"]])
    return True


# GX lighting darkens a lit raster below its unlit source colour.  The preview
# keeps the stored TEV Stage colour scales intact and dims the lit raster input
# before the stage formula instead: a stored x4 then contributes x1, x2 gives
# x0.5, x1 gives x0.25, matching the game's compensated brightness without
# dropping the scale from the preview completely.
LIT_RASTER_PREVIEW_SCALE = 0.25


def _raster_entry_lit(data, channel, alpha=False):
    entry = _color_channel_entry(data, channel, alpha)
    try:
        return bool(entry and len(entry) > 0 and int(entry[0]))
    except (TypeError, ValueError):
        return False


def _raster_argument_lit(data, stage_index, argument, lane="COLOR"):
    """True when one TEV Raster argument reads a lit GX colour channel."""
    try:
        argument = int(argument)
    except (TypeError, ValueError):
        return False
    color_mode, color_channel, alpha_mode, alpha_channel = (
        raster_channel_sources(data, stage_index))
    if str(lane).upper() == "ALPHA":
        if argument == 5 and alpha_mode == "channel":
            return _raster_entry_lit(data, alpha_channel, True)
        return False
    if argument == 10 and color_mode == "channel":
        return _raster_entry_lit(data, color_channel, False)
    if argument == 11 and alpha_mode == "channel":
        return _raster_entry_lit(data, alpha_channel, True)
    return False


def _raster_is_lit(data):
    """True when a used TEV stage reads Raster from a lit GX colour channel.

    The first byte of a colorChan entry is GX's lighting-enable flag and the
    stage's TevOrder ChannelId selects which hardware colour/alpha channel its
    Raster input reads.  Only an actually referenced Raster argument counts: a
    material whose lit channels never feed TEV is still unlit in the preview.
    """
    if not isinstance(data, dict):
        return False
    for stage_index, stage in _used_stages(data):
        if not isinstance(stage, dict):
            continue
        if any(_raster_argument_lit(data, stage_index, argument, "COLOR")
               for argument in (stage.get("colorIn") or [])):
            return True
        if any(_raster_argument_lit(data, stage_index, argument, "ALPHA")
               for argument in (stage.get("alphaIn") or [])):
            return True
    return False


def _raster_model(stages, data=None):
    """How the preview feeds lit Raster brightness into TEV stages.

    Returns ``(cancelled_stages, raster_scale)``.  Stored Color Scale values
    are never cancelled.  A material whose TEV Raster input reads a lit GX
    colour channel gets ``raster_scale`` 0.25, applied inside each TEV Stage
    group to the Raster argument itself.  Stored scales remain intact:
    x4 -> left 0.25 * right 4 = 1, x2 -> 0.5, x1 -> 0.25, x0.5 -> 0.125.
    Stages without a lit Raster input get no compensation.
    """
    if data is not None and _raster_is_lit(data):
        return set(), LIT_RASTER_PREVIEW_SCALE
    return set(), 1.0


def _tev_editor_tree(material):
    if material is None:
        return None
    name = str(material.get("bmd_tev_editor_tree", "") or "")
    tree = bpy.data.node_groups.get(name) if name else None
    if tree is None or str(getattr(tree, "bl_idname", "")) != "BMDTevTree":
        return None
    return tree


def _tev_stage_mute_map(material):
    """Muted branches per TEV Stage stored on TEV Editor Stage frames."""
    tree = _tev_editor_tree(material)
    result = {}
    if tree is None:
        return result
    for frame in tree.nodes:
        if frame.type != "FRAME":
            continue
        raw = frame.get("bmd_tev_stage")
        if raw is None:
            continue
        try:
            stage = int(raw)
        except (TypeError, ValueError):
            continue
        try:
            color_muted = bool(int(frame.get("bmd_mute_color", 0) or 0))
            alpha_muted = bool(int(frame.get("bmd_mute_alpha", 0) or 0))
        except (TypeError, ValueError):
            continue
        if color_muted or alpha_muted:
            result[stage] = (color_muted, alpha_muted)
    return result


def _tev_stage_mute_flags(material, stage_index):
    try:
        stage_index = int(stage_index)
    except (TypeError, ValueError):
        return False, False
    return _tev_stage_mute_map(material).get(stage_index, (False, False))


def _tev_mute_used(material):
    tree = _tev_editor_tree(material)
    return bool(tree is not None and tree.get("bmd_mute_used"))


def _tev_group_name(material, index):
    return f"BMD TEV {material.name} S{int(index)}"


def _new_tev_group(material, index):
    group = bpy.data.node_groups.new(
        _tev_group_name(material, index), "ShaderNodeTree")
    group["bmd_tev_owner"] = material.name
    interface = getattr(group, "interface", None)
    if interface is not None:
        for label in ("Color A", "Color B", "Color C"):
            interface.new_socket(label, in_out="INPUT",
                                 socket_type="NodeSocketColor")
        interface.new_socket("Color D", in_out="INPUT",
                             socket_type="NodeSocketVector")
        for label in ("Alpha A", "Alpha B", "Alpha C", "Alpha D"):
            interface.new_socket(label, in_out="INPUT",
                                 socket_type="NodeSocketFloat")
        interface.new_socket("Color", in_out="OUTPUT",
                             socket_type="NodeSocketColor")
        interface.new_socket("Alpha", in_out="OUTPUT",
                             socket_type="NodeSocketFloat")
    else:  # Blender < 4.0
        for label in ("Color A", "Color B", "Color C"):
            group.inputs.new("NodeSocketColor", label)
        group.inputs.new("NodeSocketVector", "Color D")
        for label in ("Alpha A", "Alpha B", "Alpha C", "Alpha D"):
            group.inputs.new("NodeSocketFloat", label)
        group.outputs.new("NodeSocketColor", "Color")
        group.outputs.new("NodeSocketFloat", "Alpha")
    return group


def _swap_table_is_identity_data(data, index):
    values = (_swap_table_values(_swap_table_entry(data, int(index)))
              or _SWAP_TABLE_IDENTITY)
    return tuple(values) == tuple(_SWAP_TABLE_IDENTITY)


def _find_swap_table_group(material, index):
    for group in bpy.data.node_groups:
        if (group.get("bmd_swap_group_owner") == material.name
                and _int_group(group.get("bmd_swap_group_index")) == int(index)):
            return group
    return None


def _int_group(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _fill_swap_table_group(group, index, data):
    """Fill one SwapTable group without replacing the group datablock."""
    group.nodes.clear()
    node_in = group.nodes.new("NodeGroupInput")
    node_in.location = (-420.0, 0.0)
    node_out = group.nodes.new("NodeGroupOutput")
    node_out.location = (420.0, 0.0)
    separate = group.nodes.new("ShaderNodeSeparateColor")
    _hide_node_options(separate)
    separate.name = "Source Channels"
    separate.location = (-200.0, 100.0)
    group.links.new(node_in.outputs["Color"], separate.inputs["Color"])

    values = (_swap_table_values(_swap_table_entry(data, int(index)))
              or _SWAP_TABLE_IDENTITY)
    channels = ("Red", "Green", "Blue")

    def source(channel):
        channel = max(0, min(3, int(channel)))
        if channel == 3:
            return node_in.outputs["Alpha"]
        return separate.outputs[channels[channel]]

    combine = group.nodes.new("ShaderNodeCombineColor")
    combine.name = "Swapped Color"
    combine.location = (100.0, 100.0)
    try:
        combine.mode = "RGB"
    except Exception:
        pass
    for name, channel in zip(("Red", "Green", "Blue"), values[:3]):
        group.links.new(source(channel), combine.inputs[name])
    group.links.new(combine.outputs[0], node_out.inputs["Color"])
    group.links.new(source(values[3]), node_out.inputs["Alpha"])
    _layout_tree(group)
    _hide_group_options(group)


def _build_swap_table_group(material, index, data=None):
    """Return the ``SwapTableN`` group, creating or refilling it in place."""
    data = data if data is not None else material_data(material)
    if data is None:
        return None
    index = max(0, min(3, int(index)))
    group = _find_swap_table_group(material, index)
    if group is None:
        group = bpy.data.node_groups.new(
            f"SwapTable{index}", "ShaderNodeTree")
        group["bmd_swap_group_owner"] = material.name
        group["bmd_swap_group_index"] = int(index)
        interface = getattr(group, "interface", None)
        if interface is not None:
            interface.new_socket("Color", in_out="INPUT",
                                 socket_type="NodeSocketColor")
            interface.new_socket("Alpha", in_out="INPUT",
                                 socket_type="NodeSocketFloat")
            interface.new_socket("Color", in_out="OUTPUT",
                                 socket_type="NodeSocketColor")
            interface.new_socket("Alpha", in_out="OUTPUT",
                                 socket_type="NodeSocketFloat")
        else:  # Blender < 4.0
            group.inputs.new("NodeSocketColor", "Color")
            group.inputs.new("NodeSocketFloat", "Alpha")
            group.outputs.new("NodeSocketColor", "Color")
            group.outputs.new("NodeSocketFloat", "Alpha")
    group["bmd_swap_group_owner"] = material.name
    group["bmd_swap_group_index"] = int(index)
    try:
        group.name = f"SwapTable{index}"
    except Exception:
        pass
    _fill_swap_table_group(group, index, data)
    return group


def update_swap_table_group(material, index):
    """Update channels inside the existing ``SwapTableN`` group."""
    group = _find_swap_table_group(material, index)
    data = material_data(material)
    if group is None or data is None:
        return False
    if _swap_table_is_identity_data(data, index):
        return False
    _fill_swap_table_group(group, int(index), data)
    return True


def _refresh_swap_table_preview(material, index):
    """Update one SwapTable group or rewire when it becomes identity."""
    data = material_data(material)
    if data is None:
        return False
    if _swap_table_is_identity_data(data, int(index)):
        return rewire_tev_preview(material, layout=True)
    if update_swap_table_group(material, int(index)):
        return True
    # First non-identity channel edit creates the external group node.
    return rewire_tev_preview(material, layout=True)


def _prune_swap_table_preview_nodes(material):
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    for node in list(tree.nodes):
        if node.get("bmd_swap_preview_stage") is None:
            continue
        if any(output.links for output in node.outputs):
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
    protected = _open_node_groups()
    for group in list(bpy.data.node_groups):
        if (group.get("bmd_swap_group_owner") == material.name
                and group.users == 0):
            try:
                if group.as_pointer() in protected:
                    continue
                bpy.data.node_groups.remove(group)
            except Exception:
                pass


def _const_color_arg(argument, stage_index, data):
    try:
        argument = int(argument)
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0, 1.0
    if argument == 15:
        return 0.0, 0.0, 0.0, 1.0
    if argument == 12:
        return 1.0, 1.0, 1.0, 1.0
    if argument == 13:
        return 0.5, 0.5, 0.5, 1.0
    if argument == 14:
        selector = _selection(data.get("kColorSel"), stage_index)
        if 0 <= selector <= 7:
            return _konst_value(selector)
        if 8 <= selector <= 11:
            return 0.0, 0.0, 0.0, 1.0
    return None


def _const_alpha_arg(argument, stage_index, data):
    try:
        argument = int(argument)
    except (TypeError, ValueError):
        return 0.0
    if argument == 7:
        return 0.0
    if argument == 6:
        selector = _selection(data.get("kAlphaSel"), stage_index)
        if 0 <= selector <= 7:
            return _konst_alpha_value(selector)
        if 8 <= selector <= 15:
            return 0.0
    return None


def _red_socket(tree, value, location):
    if _is_const(value):
        return _as_rgb(value)[0]
    node = tree.nodes.new("ShaderNodeSeparateColor")
    _hide_node_options(node)
    node.location = location
    tree.links.new(value, node.inputs["Color"])
    return node.outputs["Red"]


# GX compares 8-bit integer values.  The preview works in 0..1 floats, so
# "A = B" uses half of one 8-bit step as the rounding tolerance.
_COMPARE_EPSILON = 0.5 / 255.0


def _compare_math(tree, first, second, equal, location):
    if equal:
        node = _new_math(tree, "COMPARE", first, second, location)
        node.inputs[2].default_value = _COMPARE_EPSILON
        return node.outputs[0]
    return _new_math(tree, "GREATER_THAN", first, second, location).outputs[0]


def _dot_rgb(tree, value, weights, location):
    """Packed integer value GX uses for GR16 / BGR24 compares."""
    if _is_const(value):
        rgb = _as_rgb(value)
        return (rgb[0] * weights[0] + rgb[1] * weights[1]
                + rgb[2] * weights[2])
    node = tree.nodes.new("ShaderNodeVectorMath")
    _hide_node_options(node)
    node.operation = "DOT_PRODUCT"
    node.location = location
    if hasattr(value, "is_linked"):
        tree.links.new(value, node.inputs[0])
    else:
        node.inputs[0].default_value = _as_rgb(value)[:3]
    node.inputs[1].default_value = weights
    return node.outputs["Value"]


def _rgb_components(tree, value, location):
    if _is_const(value):
        rgb = _as_rgb(value)
        return rgb[0], rgb[1], rgb[2]
    node = tree.nodes.new("ShaderNodeSeparateColor")
    _hide_node_options(node)
    node.location = location
    tree.links.new(value, node.inputs["Color"])
    return node.outputs["Red"], node.outputs["Green"], node.outputs["Blue"]


def _compare_condition(tree, first, second, equal, location, mode=8):
    """GX compare mode: R8, GR16, BGR24 or A8 (RGB8 for the colour lane)."""
    try:
        mode = int(mode)
    except (TypeError, ValueError):
        mode = 8
    if mode in (10, 11):
        weights = (1.0, 256.0, 0.0)
        a = _dot_rgb(tree, first, weights, location)
        b = _dot_rgb(tree, second, weights, (location[0], location[1] - 140.0))
    elif mode in (12, 13):
        weights = (1.0, 256.0, 65536.0)
        a = _dot_rgb(tree, first, weights, location)
        b = _dot_rgb(tree, second, weights, (location[0], location[1] - 140.0))
    else:
        a = _red_socket(tree, first, location)
        b = _red_socket(tree, second, (location[0], location[1] - 140.0))
    return _compare_math(tree, a, b, equal, location)


def _rgb8_mask(tree, first, second, equal, location):
    """Per-channel RGB8 compare mask used by colour compare modes 14/15."""
    a_parts = _rgb_components(tree, first, location)
    b_parts = _rgb_components(tree, second, (location[0], location[1] - 140.0))
    combine = tree.nodes.new("ShaderNodeCombineXYZ")
    combine.location = (location[0] + 180.0, location[1])
    for offset, (axis, a_value, b_value) in enumerate(
            zip(("X", "Y", "Z"), a_parts, b_parts)):
        condition = _compare_math(
            tree, a_value, b_value, equal,
            (location[0], location[1] - 280.0 - 120.0 * offset))
        tree.links.new(condition, combine.inputs[axis])
    return combine.outputs["Vector"]


def _tev_color_compare(tree, values, stage):
    a, b, c, d = values
    # Compare ops are 8-15: even values are *_GT, odd values are *_EQ.
    mode = int(stage.get("colorOp", 0) or 0)
    equal = bool(mode & 1)
    if mode in (14, 15):
        # RGB8 compares every channel independently and selects C per channel.
        selected = _vmul(tree, c, _rgb8_mask(tree, a, b, equal,
                                             (-500.0, 120.0)), (-150.0, 0.0))
    else:
        condition = _compare_condition(tree, a, b, equal, (-500.0, 120.0),
                                       mode)
        mix = _new_rgba_mix(tree)
        mix.blend_type = "MIX"
        mix.label = "Compare C"
        mix.location = (-150.0, 0.0)
        tree.links.new(condition, mix.inputs[0])
        mix.inputs[6].default_value = (0.0, 0.0, 0.0, 1.0)
        if _is_const(c):
            mix.inputs[7].default_value = _as_rgb(c)
        else:
            tree.links.new(c, mix.inputs[7])
        selected = mix.outputs[2]

    result = _vadd(tree, d, selected, (-20.0, 0.0))
    if hasattr(result, "node") and result.node is not None:
        result.node.label = "D + compare"
    if int(stage.get("colorClamp", 0) or 0):
        d_b = _bounds(d)
        result = _vclamp(tree, result, (d_b[0], d_b[1] + 1.0),
                         (120.0, 0.0))
    return result


def _tev_alpha_compare(tree, values, stage, color_values=None):
    a, b, c, d = values
    mode = int(stage.get("alphaOp", 0) or 0)
    equal = bool(mode & 1)
    # GX alpha compare modes 8-13 compare the corresponding colour inputs;
    # A8 (14/15) compares the alpha operands themselves.
    if mode in (8, 9, 10, 11, 12, 13) and color_values is not None:
        condition = _compare_condition(tree, color_values[0], color_values[1],
                                       equal, (-500.0, -320.0), mode)
    else:
        condition = _compare_condition(tree, a, b, equal, (-500.0, -320.0),
                                       mode)

    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.blend_type = "MIX"
    mix.label = "Compare C"
    mix.location = (-150.0, -360.0)
    tree.links.new(condition, mix.inputs[0])
    mix.inputs[2].default_value = 0.0
    if _is_const(c):
        mix.inputs[3].default_value = float(c)
    else:
        tree.links.new(c, mix.inputs[3])

    result = _fadd(tree, d, mix.outputs[0], (-20.0, -360.0))
    if hasattr(result, "node") and result.node is not None:
        result.node.label = "D + compare"
    if int(stage.get("alphaClamp", 0) or 0):
        d_b = _bounds(d)
        result = _fclamp(tree, result, (d_b[0], d_b[1] + 1.0),
                         (120.0, -360.0))
    return result


def _put_vector(tree, socket, value):
    """Link or set a Vector socket from a colour/vector/scalar value."""
    if hasattr(value, "is_linked"):
        tree.links.new(value, socket)
        return
    if isinstance(value, (list, tuple)):
        values = [float(item) for item in value[:3]]
    else:
        values = [float(value)] * 3
    values += [0.0] * (3 - len(values))
    socket.default_value = tuple(values[:3])


def _lerp_vector(tree, a, b, c, location):
    """One Mix (Vector) node for ``a*(1-c) + b*c``."""
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = "VECTOR"
    node.blend_type = "MIX"
    try:
        node.factor_mode = "NON_UNIFORM"
    except Exception:
        pass
    node.label = "Lerp"
    node.location = location
    if getattr(node, "factor_mode", "UNIFORM") == "NON_UNIFORM":
        _put_vector(tree, node.inputs[1], c)
    else:  # Blender without a vector factor: use the first component.
        _put(tree, node.inputs[0], c)
    _put_vector(tree, node.inputs[4], a)
    _put_vector(tree, node.inputs[5], b)
    return node.outputs[1]


def _lerp_float(tree, a, b, c, location):
    """One Mix (Float) node for the alpha lerp."""
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = "FLOAT"
    node.blend_type = "MIX"
    node.label = "Lerp"
    node.location = location
    _put(tree, node.inputs[0], c)
    _put(tree, node.inputs[2], a)
    _put(tree, node.inputs[3], b)
    return node.outputs[0]


def _tev_color_expression(tree, values, stage, data, stage_index,
                          cancel_scale=False):
    a, b, c, d = values
    if int(stage.get("colorBias", 0) or 0) == 3:
        return _tev_color_compare(tree, values, stage)
    bias = _BIAS_VALUES.get(int(stage.get("colorBias", 0) or 0), 0.0)
    scale = _SCALE_VALUES.get(int(stage.get("colorScale", 0) or 0), 1.0)
    # Stored Color Scale stays intact; lit Raster brightness is reduced on the
    # Raster input inside the TEV Stage group instead.
    if cancel_scale:
        scale = 1.0
    clamp = bool(int(stage.get("colorClamp", 0) or 0))
    a_b, b_b, c_b, d_b = _bounds(a), _bounds(b), _bounds(c), _bounds(d)

    ac_b, bc_b = (0.0, 0.0), (0.0, 0.0)
    if not _is_zero(a):
        ac_b = _mul_bounds(a_b, (1.0 - c_b[1], 1.0 - c_b[0]))
    if not _is_zero(b) and not _is_zero(c):
        bc_b = _mul_bounds(b_b, c_b)

    if _is_zero(a) and _is_zero(b):
        lerp, lerp_b = (0.0, 0.0, 0.0, 1.0), (0.0, 0.0)
    else:
        lerp = _lerp_vector(tree, a, b, c, (-350.0, 120.0))
        lerp_b = (ac_b[0] + bc_b[0], ac_b[1] + bc_b[1])

    if bias:
        dbias = _vadd(tree, d, (bias, bias, bias, 1.0), (-300.0, -120.0))
        dbias_b = (d_b[0] + bias, d_b[1] + bias)
    else:
        dbias, dbias_b = d, d_b

    if int(stage.get("colorOp", 0) or 0) == 1:
        result = _vsub(tree, dbias, lerp, (-150.0, 0.0))
        result_b = (dbias_b[0] - lerp_b[1], dbias_b[1] - lerp_b[0])
    else:
        result = _vadd(tree, dbias, lerp, (-150.0, 0.0))
        result_b = (dbias_b[0] + lerp_b[0], dbias_b[1] + lerp_b[1])

    if scale != 1.0:
        result = _vscale(tree, result, scale, (-50.0, 0.0))
        result_b = (result_b[0] * scale, result_b[1] * scale)
    if clamp:
        result = _vclamp(tree, result, result_b, (50.0, 0.0))
    return result


def _tev_alpha_expression(tree, values, stage, data, stage_index,
                          color_values=None):
    a, b, c, d = values
    if int(stage.get("alphaBias", 0) or 0) == 3:
        return _tev_alpha_compare(tree, values, stage, color_values)
    bias = _BIAS_VALUES.get(int(stage.get("alphaBias", 0) or 0), 0.0)
    scale = _SCALE_VALUES.get(int(stage.get("alphaScale", 0) or 0), 1.0)
    clamp = bool(int(stage.get("alphaClamp", 0) or 0))
    a_b, b_b, c_b, d_b = _bounds(a), _bounds(b), _bounds(c), _bounds(d)

    ac_b, bc_b = (0.0, 0.0), (0.0, 0.0)
    if not _is_zero(a):
        ac_b = _mul_bounds(a_b, (1.0 - c_b[1], 1.0 - c_b[0]))
    if not _is_zero(b) and not _is_zero(c):
        bc_b = _mul_bounds(b_b, c_b)

    if _is_zero(a) and _is_zero(b):
        lerp, lerp_b = 0.0, (0.0, 0.0)
    else:
        lerp = _lerp_float(tree, a, b, c, (-350.0, -360.0))
        lerp_b = (ac_b[0] + bc_b[0], ac_b[1] + bc_b[1])

    if bias:
        dbias = _fadd(tree, d, bias, (-300.0, -520.0))
        dbias_b = (d_b[0] + bias, d_b[1] + bias)
    else:
        dbias, dbias_b = d, d_b

    if int(stage.get("alphaOp", 0) or 0) == 1:
        result = _fsub(tree, dbias, lerp, (-150.0, -420.0))
        result_b = (dbias_b[0] - lerp_b[1], dbias_b[1] - lerp_b[0])
    else:
        result = _fadd(tree, dbias, lerp, (-150.0, -420.0))
        result_b = (dbias_b[0] + lerp_b[0], dbias_b[1] + lerp_b[1])

    if scale != 1.0:
        result = _fscale(tree, result, scale, (-50.0, -420.0))
        result_b = (result_b[0] * scale, result_b[1] * scale)
    if clamp:
        result = _fclamp(tree, result, result_b, (100.0, -420.0))
    return result


def _raster_lighting_signature(stage, index, data, raster_scale,
                               cancel_scale=False):
    color_args = list(stage.get("colorIn") or [15, 15, 15, 15])[:4]
    flags = "".join(
        "1" if (raster_scale != 1.0
                and _raster_argument_lit(data, index, argument, "COLOR"))
        else "0" for argument in color_args)
    scale = int(stage.get("colorScale", 0) or 0)
    return (f"{'1' if cancel_scale else '0'}:"
            f"{float(raster_scale):.6g}:{scale}:{flags}")


def _scale_group_raster_color(group, value, factor):
    """Dim a lit Raster input inside the TEV Stage group itself."""
    node = group.nodes.new("ShaderNodeVectorMath")
    _hide_node_options(node)
    node.operation = "MULTIPLY"
    node.name = "Raster Lighting"
    node.label = "Raster Lighting"
    _link(group, node.inputs[0], value)
    node.inputs[1].default_value = (factor, factor, factor)
    return node.outputs["Vector"]


def _fill_tev_group(group, index, stage, data, cancel_scale=False,
                    raster_scale=1.0, mute_color=False, mute_alpha=False):
    """Fill (or refill) one TEV stage group, dropping muted branches."""
    group.nodes.clear()
    mute_color = bool(mute_color)
    mute_alpha = bool(mute_alpha)
    try:
        group["bmd_mute_color"] = 1 if mute_color else 0
        group["bmd_mute_alpha"] = 1 if mute_alpha else 0
    except Exception:
        pass
    group_in = group.nodes.new("NodeGroupInput")
    group_in.location = (-800.0, 0.0)
    group_out = group.nodes.new("NodeGroupOutput")
    group_out.location = (800.0, 0.0)

    color_args = list(stage.get("colorIn") or [15, 15, 15, 15])[:4]
    alpha_args = list(stage.get("alphaIn") or [7, 7, 7, 7])[:4]
    try:
        group["bmd_raster_lighting"] = _raster_lighting_signature(
            stage, index, data, raster_scale, cancel_scale)
    except Exception:
        pass
    try:
        alpha_bias = int(stage.get("alphaBias", 0) or 0)
    except (TypeError, ValueError):
        alpha_bias = 0
    try:
        alpha_op = int(stage.get("alphaOp", 0) or 0)
    except (TypeError, ValueError):
        alpha_op = 0
    alpha_needs_color = (not mute_alpha and alpha_bias == 3
                         and alpha_op in (8, 9, 10, 11, 12, 13))
    color_values = []
    if not mute_color or alpha_needs_color:
        for label, argument in zip("ABCD", color_args):
            value = _const_color_arg(argument, index, data)
            if value is None:
                value = group_in.outputs[f"Color {label}"]
                if (raster_scale != 1.0
                        and _raster_argument_lit(
                            data, index, argument, "COLOR")):
                    value = _scale_group_raster_color(
                        group, value, float(raster_scale))
            color_values.append(value)
    if not mute_color:
        color = _tev_color_expression(
            group, color_values, stage, data, index, cancel_scale)
        group.links.new(_color_socket(group, color, (150.0, 0.0)),
                        group_out.inputs["Color"])
    if not mute_alpha:
        alpha_values = []
        for label, argument in zip("ABCD", alpha_args):
            value = _const_alpha_arg(argument, index, data)
            alpha_values.append(
                group_in.outputs[f"Alpha {label}"]
                if value is None else value)
        alpha = _tev_alpha_expression(
            group, alpha_values, stage, data, index,
            color_values if color_values else None)
        group.links.new(_alpha_socket(group, alpha, (150.0, -300.0)),
                        group_out.inputs["Alpha"])
    _layout_tree(group)
    _hide_group_options(group)


def _build_tev_group(material, index, stage, data, cancel_scale=False,
                     raster_scale=1.0, mute_color=False, mute_alpha=False):
    """One node group implementing ``dest = (d + bias + lerp(a, b, c)) * scale``."""
    group = _new_tev_group(material, index)
    _fill_tev_group(group, index, stage, data, cancel_scale, raster_scale,
                    mute_color=mute_color, mute_alpha=mute_alpha)
    return group


def update_tev_stage_group(material, index):
    """Refill one existing TEV stage group, keeping its external links."""
    data = material_data(material)
    if data is None:
        return False
    stages = _used_stages(data)
    stage = dict(stages).get(int(index))
    tree = getattr(material, "node_tree", None)
    node = tree.nodes.get(f"bmd_tev_stage{int(index)}") if tree else None
    if (stage is None or node is None or node.type != "GROUP"
            or node.node_tree is None):
        return False
    cancel_scales, raster_scale = _raster_model(stages, data)
    mute_color, mute_alpha = _tev_stage_mute_flags(material, index)
    _fill_tev_group(node.node_tree, int(index), stage, data,
                    int(index) in cancel_scales,
                    raster_scale=raster_scale,
                    mute_color=mute_color, mute_alpha=mute_alpha)
    return True


def _prune_tev_chain_nodes(tree):
    """Remove generated TEV/raster nodes that no longer feed anything."""
    changed = True
    while changed:
        changed = False
        for node in list(tree.nodes):
            role = node.get(ANIM_PROP)
            bump = role == "indirect" and "_bump" in node.name
            generated = (role in (ANIM_TEV_RAS, ANIM_TEV_VC,
                                  ANIM_BRK, ANIM_BPK) or bump)
            if not generated and not node.name.startswith("bmd_texcol"):
                continue
            if any(output.links for output in node.outputs):
                continue
            try:
                tree.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                continue
            changed = True


def _prune_orphan_texgen_chains(material):
    """Drop generated UV/texMtx/texGen/Wrap nodes no texture owns anymore."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    active = _active_texture_chain_slots(tree)
    for name in [node.name for node in tree.nodes]:
        node = tree.nodes.get(name)
        if node is None:
            continue
        if node.type == "GROUP" and node.name.startswith("bmd_wrap_tex"):
            owner = node.get("bmd_wrap_for")
            target = (tree.nodes.get(str(owner))
                      if owner is not None else None)
            if target is None or target.type != "TEX_IMAGE":
                old_group = node.node_tree
                try:
                    tree.nodes.remove(node)
                except (ReferenceError, RuntimeError):
                    continue
                if (old_group is not None and old_group.users == 0
                        and old_group.get("bmd_wrap_owner") == material.name):
                    try:
                        bpy.data.node_groups.remove(old_group)
                    except Exception:
                        pass
                continue
            target_chain = _texture_chain_slot(target)
            if target_chain is None:
                continue
            chain = _generated_chain_slot(node.name)
            if chain != int(target_chain):
                expected = f"bmd_wrap_tex{int(target_chain)}"
                if tree.nodes.get(expected) is None:
                    try:
                        node.name = expected
                        chain = int(target_chain)
                    except Exception:
                        pass
            if chain is not None and chain not in active:
                old_group = node.node_tree
                try:
                    tree.nodes.remove(node)
                except (ReferenceError, RuntimeError):
                    continue
                if (old_group is not None and old_group.users == 0
                        and old_group.get("bmd_wrap_owner") == material.name):
                    try:
                        bpy.data.node_groups.remove(old_group)
                    except Exception:
                        pass
            continue
        chain = _generated_chain_slot(node.name)
        if chain is None or chain in active:
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
    # Orphaned Indirect add nodes lose their last output when their texture
    # context disappears; drop the now-dead offset branch as well.
    _prune_indirect_dead_nodes(tree)


def _prune_unused_texture_chains(material, data=None):
    """Drop dead texture nodes and their UV/texgen chains after rewiring."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    if data is None:
        data = material_data(material)
    if data is None:
        return
    stages = _used_stages(data)
    used_slots = set()
    orders = data.get("tevOrder") or []
    for index, stage in stages:
        if not _stage_uses_texture(stage):
            continue
        if index >= len(orders) or not orders[index] \
                or len(orders[index]) < 2:
            continue
        try:
            used_slots.add(int(orders[index][1]))
        except (TypeError, ValueError):
            continue
    used_stage_indexes = {index for index, _stage in stages}
    try:
        for entry in _indirect_preview_entries(data):
            if int(entry.get("tev_stage", -1)) in used_stage_indexes:
                used_slots.add(int(entry["texmap"]))
    except (TypeError, ValueError, KeyError):
        pass
    for key in _texture_matrix_map(material):
        try:
            used_slots.add(int(key))
        except (TypeError, ValueError):
            continue
    for slot in range(8):
        if slot in used_slots:
            continue
        node = tree.nodes.get(f"bmd_tex{slot}")
        if node is None or node.type != "TEX_IMAGE":
            continue
        if any(output.links for output in node.outputs):
            continue
        aux_names = (
            f"bmd_uv_tex{slot}", f"bmd_btk_tex{slot}",
            f"bmd_wrap_tex{slot}", f"bmd_texcol{slot}",
            f"bmd_pos_texgen{slot}", f"bmd_normal_texgen{slot}",
            f"bmd_binormal_texgen{slot}", f"bmd_tangent_texgen{slot}")
        if not any(tree.nodes.get(name) is not None for name in aux_names):
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
        _remove_stale_texgen_nodes(tree, slot)
        group = tree.nodes.get(_texcol_name(slot))
        if group is not None and not any(
                output.links for output in group.outputs):
            try:
                tree.nodes.remove(group)
            except (ReferenceError, RuntimeError):
                pass
    # A UV Map without outputs is always a leftover of a removed texture
    # chain; remove it even when it was created outside the slot naming.
    for node in list(tree.nodes):
        if node.type != "UVMAP":
            continue
        if any(output.links for output in node.outputs):
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            pass
    _prune_orphan_texgen_chains(material)


def _wire_stage_inputs(tree, builder, index, stage, node):
    """Link one existing stage node to *builder*'s resolved inputs."""
    mute_color, mute_alpha = builder.mute_flags(index)
    if mute_color:
        for label in ("Color A", "Color B", "Color C", "Color D"):
            _unlink(tree, node.inputs[label])
    else:
        for label, argument in zip(
                ("Color A", "Color B", "Color C", "Color D"),
                list(stage.get("colorIn") or [15, 15, 15, 15])):
            socket = node.inputs[label]
            _unlink(tree, socket)
            _put(tree, socket, builder.color(argument, index,
                                             raw=(label == "Color D")))
    if mute_alpha:
        for label in ("Alpha A", "Alpha B", "Alpha C", "Alpha D"):
            _unlink(tree, node.inputs[label])
    else:
        for label, argument in zip(
                ("Alpha A", "Alpha B", "Alpha C", "Alpha D"),
                list(stage.get("alphaIn") or [7, 7, 7, 7])):
            socket = node.inputs[label]
            _unlink(tree, socket)
            _put(tree, socket, builder.alpha(argument, index,
                                             raw=(label == "Alpha D")))

    if not mute_color:
        color = node.outputs["Color"]
        color_reg = int(stage.get("colorReg", 0) or 0)
        if color_reg in (1, 2, 3):
            builder.reg_color[color_reg - 1] = color
        else:
            builder.reg_color[3] = color
            builder.prev_color = color
        builder.last_color_reg = color_reg
    if not mute_alpha:
        alpha = node.outputs["Alpha"]
        alpha_reg = int(stage.get("alphaReg", 0) or 0)
        if alpha_reg in (1, 2, 3):
            builder.reg_alpha[alpha_reg - 1] = alpha
        else:
            builder.reg_alpha[3] = alpha
            builder.prev_alpha = alpha
        builder.last_alpha_reg = alpha_reg


def _ensure_tev_slot_texture(material, data, slot):
    """Create a texture node pruned earlier when its slot becomes sampled again."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return None
    slot = int(slot)
    node = tree.nodes.get(f"bmd_tex{slot}")
    if node is not None and node.type != "TEX_IMAGE":
        tree.nodes.remove(node)
        node = None
    if node is None:
        node = ensure_texture_node(
            material, slot, _material_slot_image(material, slot),
            attach_uv=False)
    if node is None:
        return None
    texcoord = None
    orders = data.get("tevOrder") or []
    for stage_index, stage in _used_stages(data):
        if not _stage_uses_texture(stage):
            continue
        if (stage_index < len(orders) and orders[stage_index]
                and len(orders[stage_index]) > 1):
            try:
                if int(orders[stage_index][1]) == slot:
                    texcoord = int(orders[stage_index][0])
                    break
            except (IndexError, TypeError, ValueError):
                continue
    if texcoord is None:
        try:
            for entry in _indirect_preview_entries(data):
                if int(entry.get("texmap", -1)) == slot:
                    texcoord = int(entry.get("texcoord"))
                    break
        except (TypeError, ValueError, KeyError):
            pass
    if texcoord is not None and 0 <= texcoord < 8:
        owner = _material_preview_owner(material)
        unit_scale = _material_unit_scale(material, owner)
        _attach_texgen(
            material, node, slot, _texgen_info(data, texcoord),
            offset=_current_indirect_offset(tree, slot),
            unit_scale=unit_scale)
    return node


def _used_tev_texture_slots(data, stages):
    """Texture slots sampled by active TEV stages or Indirect lookups."""
    used_slots = set()
    orders = data.get("tevOrder") or []
    for index, stage in stages:
        if not _stage_uses_texture(stage):
            continue
        if index >= len(orders) or not orders[index] or len(orders[index]) < 2:
            continue
        try:
            slot = int(orders[index][1])
        except (IndexError, TypeError, ValueError):
            continue
        if 0 <= slot < 8:
            used_slots.add(slot)
    try:
        for entry in _indirect_preview_entries(data):
            slot = int(entry.get("texmap", -1))
            if 0 <= slot < 8:
                used_slots.add(slot)
    except (TypeError, ValueError, KeyError):
        pass
    return used_slots


def _canonical_slot_nodes(tree):
    return {
        slot: tree.nodes.get(f"bmd_tex{slot}")
        for slot in range(8)
        if tree.nodes.get(f"bmd_tex{slot}") is not None
    }


def _reconcile_tev_texture_branch(material, data, stages, slot_nodes=None,
                                  unit_scale=None, apply_indirect=True):
    """Reconcile TEV sampling contexts and the Indirect lookup branch.

    TEV context nodes and Indirect map nodes are decided together: a slot
    sampled by a TEV stage belongs to that stage, while the Indirect lookup
    gets its own dedicated copy.  Keeping this in one pass prevents a stale
    preview (for example after undo/redo) from leaving one texture node wired
    to both branches.
    """
    tree = getattr(material, "node_tree", None)
    if tree is None or data is None:
        return {"stage_nodes": {}, "stage_contexts": {},
                "contexts": [], "slot_nodes": slot_nodes or {}}
    if slot_nodes is None:
        slot_nodes = _canonical_slot_nodes(tree)
    if unit_scale is None:
        unit_scale = _material_unit_scale(
            material, _material_preview_owner(material))
    context_result = _sync_tev_texture_contexts(
        material, data, stages, slot_nodes, unit_scale=unit_scale)
    for slot in sorted(_used_tev_texture_slots(data, stages)):
        node = slot_nodes.get(slot)
        if node is not None and node.name in tree.nodes:
            continue
        node = tree.nodes.get(f"bmd_tex{slot}")
        if node is not None and node.type == "TEX_IMAGE":
            slot_nodes[slot] = node
            continue
        node = _ensure_tev_slot_texture(material, data, slot)
        if node is not None:
            slot_nodes[slot] = node
    if apply_indirect:
        _apply_indirect_offsets(
            material, data, stages, slot_nodes, unit_scale,
            stage_nodes=context_result["stage_nodes"])
    _apply_unused_texture_matrix_previews(material, data)
    _prune_orphan_texgen_chains(material)
    return context_result


def _wire_tev_stages(material, data, stages, tree, stage_entries,
                     context_result, slot_nodes):
    anchor = _layout_node(tree)
    if anchor is None:
        return None
    _cancel_scales, raster_scale = _raster_model(stages, data)
    builder = _TevBuilder(material, data, anchor, slot_nodes, stages,
                          raster_scale=raster_scale,
                          stage_nodes=context_result["stage_nodes"])
    for index, stage, node in stage_entries:
        _wire_stage_inputs(tree, builder, index, stage, node)
    _prune_tev_chain_nodes(tree)
    _prune_swap_table_preview_nodes(material)
    _prune_unused_texture_chains(material, data)
    return builder


def _is_generated_preview_node(node):
    if node is None or node.type == "FRAME":
        return False
    name = str(getattr(node, "name", "") or "")
    return bool(name.startswith("bmd_")
                or node.get(ANIM_PROP) is not None
                or node.get(ROLE_PROP) is not None
                or node.get(ALPHA_REF_PROP) is not None)


def _prune_muted_preview_nodes(material):
    """Drop fully muted Stage nodes and preview nodes no longer feeding them."""
    tree = getattr(material, "node_tree", None) if material is not None else None
    if tree is None:
        return False
    mutes = _tev_stage_mute_map(material)
    removed = False
    protected_groups = _open_node_groups()
    # A Stage muted on both branches is ignored by the preview entirely.
    for index, (mute_color, mute_alpha) in list(mutes.items()):
        if not (mute_color and mute_alpha):
            continue
        node = tree.nodes.get(f"bmd_tev_stage{index}")
        if node is None:
            continue
        group = getattr(node, "node_tree", None) if node.type == "GROUP" else None
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
        removed = True
        if (group is not None and group.users == 0
                and group.get("bmd_tev_owner") == material.name):
            try:
                if group.as_pointer() not in protected_groups:
                    bpy.data.node_groups.remove(group)
            except Exception:
                pass
    # Backward reachability from active Stage groups and Material Output.
    roots = []
    for node in tree.nodes:
        if node.type == "OUTPUT_MATERIAL":
            roots.append(node)
        elif node.get(ANIM_PROP) == ANIM_TEV_STAGE:
            try:
                index = int(node.get("bmd_tev_index", 0))
            except (TypeError, ValueError):
                index = 0
            if mutes.get(index, (False, False)) != (True, True):
                roots.append(node)
    keep = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if node is None or node in keep:
            continue
        keep.add(node)
        for socket in node.inputs:
            for link in socket.links:
                stack.append(link.from_node)
    for node in list(tree.nodes):
        if node in keep or node.type == "FRAME":
            continue
        if node.type == "OUTPUT_MATERIAL":
            continue
        if not _is_generated_preview_node(node):
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
        removed = True
    # Remove frames left without children by the prune.
    for node in list(tree.nodes):
        if node.type != "FRAME":
            continue
        if (node.get("bmd_tev_frame") is None
                and node.get("bmd_indirect_frame") is None):
            continue
        if any(child.parent == node for child in tree.nodes):
            continue
        try:
            tree.nodes.remove(node)
        except (ReferenceError, RuntimeError):
            continue
        removed = True
    return removed


def _ensure_preview_stage_nodes(material, data, stages):
    """Recreate preview group nodes when a fully muted Stage is unmuted."""
    tree = getattr(material, "node_tree", None) if material is not None else None
    if tree is None or data is None or not stages:
        return False
    mutes = _tev_stage_mute_map(material)
    cancel_scales, raster_scale = _raster_model(stages, data)
    anchor = _layout_node(tree)
    changed = False
    for index, stage in stages:
        mute_color, mute_alpha = mutes.get(index, (False, False))
        if mute_color and mute_alpha:
            continue
        node = tree.nodes.get(f"bmd_tev_stage{index}")
        if (node is not None and node.type == "GROUP"
                and node.node_tree is not None):
            continue
        if node is not None:
            try:
                tree.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                pass
        _add_stage_node(
            tree, material, index, stage, anchor, data,
            index in cancel_scales, raster_scale,
            mute_color=mute_color, mute_alpha=mute_alpha)
        changed = True
    return changed


def _existing_stage_entries(tree, stages, material=None):
    entries = []
    mutes = _tev_stage_mute_map(material) if material is not None else {}
    for index, stage in stages:
        node = tree.nodes.get(f"bmd_tev_stage{index}")
        if node is None or node.type != "GROUP" or node.node_tree is None:
            if mutes.get(index, (False, False)) == (True, True):
                continue
            return None
        entries.append((index, stage, node))
    return entries


def _sync_tev_stage_lighting(material, data):
    """Refill TEV stage groups whose lit-Raster preview signature changed."""
    tree = getattr(material, "node_tree", None)
    if tree is None or data is None:
        return False
    stages = _used_stages(data)
    if not stages:
        return False
    cancel_scales, raster_scale = _raster_model(stages, data)
    changed = False
    for index, stage in stages:
        node = tree.nodes.get(f"bmd_tev_stage{index}")
        if node is None or node.type != "GROUP" or node.node_tree is None:
            continue
        expected = _raster_lighting_signature(
            stage, index, data, raster_scale, index in cancel_scales)
        try:
            current = node.node_tree.get("bmd_raster_lighting")
        except Exception:
            current = None
        if current == expected:
            continue
        if update_tev_stage_group(material, index):
            changed = True
    return changed


def _clear_tev_final_output_nodes(tree):
    for node in list(tree.nodes):
        if node is None:
            continue
        role = node.get(ROLE_PROP)
        if (role in (ROLE_BLEND_ADD, ROLE_BLEND_MULT, ROLE_BLEND_SUB,
                     ROLE_BLEND_MIX, ROLE_UNLIT, ROLE_ALPHA_MUL,
                     ROLE_ALPHA_CUTOUT)
                or node.get(ALPHA_REF_PROP) is not None
                or node.name == "bmd_tev_linear"):
            try:
                tree.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                pass


def _refresh_tev_preview_outputs(material, data, stages, builder):
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    anchor = _layout_node(tree)
    strip_frontface_culling(tree)
    _clear_tev_final_output_nodes(tree)
    final_color, final_alpha = builder.final_outputs()
    blend_kind = blend_preview_kind(material, data)
    special = blend_kind is not None
    bsdf = _node(tree, "BSDF_PRINCIPLED")
    _build_tev_final_output(
        material, tree, data, final_color, final_alpha,
        special, blend_kind, bsdf, anchor=anchor)
    sync_frontface_culling(material)
    return True


def rewire_tev_preview(material, layout=True):
    """Reconnect the existing TEV stages, reusing every external node.

    Stage groups are not touched; only their input sockets are rewired.  The
    builder creates a missing raster/register node when MAT3 needs one and
    reuses the node that is already there otherwise.
    """
    data = material_data(material)
    stages = _used_stages(data) if data is not None else []
    tree = getattr(material, "node_tree", None)
    if tree is None or not stages:
        return False
    anchor = _layout_node(tree)
    if anchor is None:
        return False
    stage_entries = _existing_stage_entries(tree, stages, material)
    if stage_entries is None:
        return False
    slot_nodes = _canonical_slot_nodes(tree)
    context_result = _reconcile_tev_texture_branch(
        material, data, stages, slot_nodes)
    builder = _wire_tev_stages(material, data, stages, tree, stage_entries,
                               context_result, slot_nodes)
    if builder is None:
        return False
    if _tev_mute_used(material):
        try:
            _refresh_tev_preview_outputs(material, data, stages, builder)
        except Exception:
            pass
    _sync_tev_stage_lighting(material, data)
    if blend_preview_kind(material, data) is None:
        try:
            sync_shading(material)
        except Exception:
            pass
    if _tev_mute_used(material):
        try:
            _prune_muted_preview_nodes(material)
        except Exception:
            pass
    if layout:
        layout_material_tree(material)
    _mark_preview_synced(material)
    return True


def update_tev_stage_preview(material, index):
    """Refill one stage group and rewire the TEV inputs around it."""
    if not update_tev_stage_group(material, index):
        return False
    if not rewire_tev_preview(material, layout=False):
        return False
    layout_material_tree(material)
    _mark_preview_synced(material)
    return True


def update_tev_stages_after_reorder(material, indices):
    """Refresh only the reordered TEV stage groups and their wiring."""
    if material is None:
        return False
    data = material_data(material)
    if data is None:
        return False
    tree = getattr(material, "node_tree", None)
    if tree is None or not _used_stages(data):
        return False
    changed = False
    for index in sorted({int(item) for item in indices}):
        if update_tev_stage_group(material, index):
            changed = True
    if rewire_tev_preview(material, layout=False):
        changed = True
    if changed:
        try:
            layout_material_tree(material)
        except Exception:
            pass
        _mark_preview_synced(material)
    return changed


def update_tev_stages_after_mute(material, indices):
    """Refill muted Stage groups and rewire the preview around them."""
    _note_mute_preview_material(material)
    data = material_data(material)
    stages = _used_stages(data) if data is not None else []
    if stages:
        try:
            _ensure_preview_stage_nodes(material, data, stages)
        except Exception:
            pass
    return update_tev_stages_after_reorder(material, indices)


def stage_mute_preview_matches(material):
    """True when each preview Stage group carries the editor mute state."""
    if material is None:
        return True
    data = material_data(material)
    stages = _used_stages(data) if data else []
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return True
    mutes = _tev_stage_mute_map(material)
    for index, _stage in stages:
        node = tree.nodes.get(f"bmd_tev_stage{index}")
        want_color, want_alpha = mutes.get(index, (False, False))
        if want_color and want_alpha:
            if node is not None:
                return False
            continue
        if node is None or node.type != "GROUP" or node.node_tree is None:
            return False
        group = node.node_tree
        try:
            raw_color = group.get("bmd_mute_color")
            got_color = (bool(int(raw_color or 0))
                         if raw_color is not None else False)
            raw_alpha = group.get("bmd_mute_alpha")
            got_alpha = (bool(int(raw_alpha or 0))
                         if raw_alpha is not None else False)
        except (TypeError, ValueError):
            got_color = got_alpha = False
        if got_color != bool(want_color) or got_alpha != bool(want_alpha):
            return False
    return True


def sync_stage_mute_preview(material):
    """Bring preview mute branches in sync (loads, Undo/Redo, late trees)."""
    if material is None:
        return False
    _note_mute_preview_material(material)
    if stage_mute_preview_matches(material):
        return False
    data = material_data(material)
    stages = _used_stages(data) if data is not None else []
    if not stages:
        return False
    return update_tev_stages_after_mute(
        material, [index for index, _stage in stages])


def sync_tev_preview_from_data(material, layout=False):
    """Make generated TEV nodes follow the stored MAT3 state.

    Used after undo/redo: the editor restores MAT3 before the deferred preview
    timer has run, so the groups and their input links have to be rebuilt from
    the restored data.  Positions are left alone unless *layout* is set.
    """
    data = material_data(material)
    stages = _used_stages(data) if data is not None else []
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    if not stages:
        return False
    mutes = _tev_stage_mute_map(material)
    expected = {f"bmd_tev_stage{index}" for index, _stage in stages
                if mutes.get(index, (False, False)) != (True, True)}
    actual = {node.name for node in tree.nodes
              if node.get(ANIM_PROP) == ANIM_TEV_STAGE}
    if expected != actual:
        changed = rebuild_tev_preview(material)
        if changed:
            _mark_preview_synced(material)
        return changed
    changed = False
    for index, _stage in stages:
        if update_tev_stage_group(material, index):
            changed = True
    if rewire_tev_preview(material, layout=layout):
        changed = True
    _mark_preview_synced(material)
    return changed


def _add_stage_node(tree, material, index, stage, anchor, data,
                    cancel_scale=False, raster_scale=1.0,
                    mute_color=False, mute_alpha=False):
    group = _build_tev_group(material, index, stage, data, cancel_scale,
                             raster_scale,
                             mute_color=mute_color, mute_alpha=mute_alpha)
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.name = f"bmd_tev_stage{index}"
    _hide_node_options(node)
    node.label = f"TEV stage {index}"
    node[ANIM_PROP] = ANIM_TEV_STAGE
    node["bmd_tev_index"] = int(index)
    node.location = (anchor.location.x - 740.0 + 180.0 * (index % 4),
                     anchor.location.y - 280.0 * (index // 4))
    return node


def _tex_matrix(data, index):
    try:
        index = int(index)
    except (TypeError, ValueError):
        return None
    if index in (0xFF, 0xFFFF):
        return None
    if 0 <= index < 10:
        table, slot = "texMtx", index
    elif 30 <= index < 60:
        table, slot = "texMtx", (index - 30) // 3
    elif index == 60 or index == 125:      # GX_IDENTITY / GX_DTTIDENTITY
        return _IDENTITY_TEXMTX
    elif 64 <= index < 122:                # GX_DTTMTX0..19
        table, slot = "postTexMtx", (index - 64) // 3
    else:
        return None
    entries = data.get(table) or []
    # An absent table means the game uses the identity matrix for that slot.
    return entries[slot] if 0 <= slot < len(entries) and entries[slot] \
        else _IDENTITY_TEXMTX


def _texgen_effect(matrix):
    """(TexEffect, Maya calc type) from a MAT3 texMtx entry."""
    attributes = int(matrix.get("type", 0) or 0)
    # J3DTexMtx::calcTexMtx() masks the effect with 0x3f and reads the Maya
    # flag from bit 0x80; bit 0x40 is not part of the effect selector.
    return attributes & 0x3F, bool(attributes & 0x80)


def _texgen_srt(matrix):
    """SRT part of a texMtx, in ``J3DGetTextureMtxOld`` layout.

    This is the exact J3D formula (translation in matrix column 3):

    * ``J3DGetTextureMtxOld`` / ``J3DGetTextureMtx`` use ``center``.
    * ``J3DGetTextureMtxMayaOld`` / ``J3DGetTextureMtxMaya`` do not; they
      use the Maya rotation convention and offset the translation by 0.5.

    The projection effects move the translation into column 2 afterwards,
    matching the ``*TextureMtx`` (non-Old) variants.
    """
    origin = matrix.get("center") or [0.5, 0.5, 0.5]
    scale = matrix.get("scale") or [1.0, 1.0]
    translation = matrix.get("translation") or [0.0, 0.0]
    rotation = float(matrix.get("rotation") or 0) * math.pi / 32768.0
    maya = bool(int(matrix.get("type", 0) or 0) & 0x80)
    m = Matrix.Identity(4)

    c, s = math.cos(rotation), math.sin(rotation)
    sx, sy = scale[0], scale[1]
    if not maya:
        ox, oy = origin[0], origin[1]
        tx, ty = translation[0], translation[1]
        m[0][0] = sx * c
        m[0][1] = -sx * s
        m[0][3] = -sx * c * ox + sx * s * oy + ox + tx
        m[1][0] = sy * s
        m[1][1] = sy * c
        m[1][3] = -sy * s * ox - sy * c * oy + oy + ty
    else:
        tx = translation[0] - 0.5
        ty = translation[1] - 0.5
        m[0][0] = sx * c
        m[0][1] = sy * s
        m[0][3] = tx * c - s * (ty + sy) + 0.5
        m[1][0] = -sx * s
        m[1][1] = sy * c
        m[1][3] = -tx * s - c * (ty + sy) + 0.5

    m[2][2] = 1.0
    m[3][3] = 1.0
    return m


_TEXGEN_ENV = Matrix(((0.5, 0.0, 0.5, 0.0),
                      (0.0, -0.5, 0.5, 0.0),
                      (0.0, 0.0, 1.0, 0.0),
                      (0.0, 0.0, 0.0, 1.0)))
_TEXGEN_ENV_OLD = Matrix(((0.5, 0.0, 0.0, 0.5),
                          (0.0, -0.5, 0.0, 0.5),
                          (0.0, 0.0, 1.0, 0.0),
                          (0.0, 0.0, 0.0, 1.0)))


def _texgen_matrix(matrix):
    """Final 4x4 texture matrix for a MAT3 texMtx entry.

    Mirrors ``J3DTexMtx::calcTexMtx`` in JSystem.  The model matrix is not
    included: the preview feeds world-space geometry through this matrix,
    and the imported object already carries the model transform.

    * ``_BASIC`` effects use the stored effect matrix directly.
    * ``ENVMAP``/``PROJMAP`` effects apply the NDC-to-UV bias matrix before
      the effect matrix (``qMtx``/``qMtx2`` in the engine).
    * Non-Old EnvMap/ProjMap effects use the column-2 SRT (``tex``); the
      ``*Old`` variants keep the column-3 layout.
    """
    if not matrix:
        return None
    raw = [float(value) for value in (matrix.get("matrix") or [])]
    if len(raw) < 16:
        return None
    projection = Matrix((raw[0:4], raw[4:8], raw[8:12], raw[12:16]))
    srt = _texgen_srt(matrix)
    effect, _maya = _texgen_effect(matrix)
    env = _TEXGEN_ENV
    env_old = _TEXGEN_ENV_OLD
    tex = srt.copy()
    tex[0][2] = tex[0][3]
    tex[1][2] = tex[1][3]
    tex[2][2] = 1.0
    tex[0][3] = 0.0
    tex[1][3] = 0.0
    tex[2][3] = 0.0

    if effect in (0, 1):                    # NONE / ENVMAP_BASIC
        return srt
    if effect in (2, 3, 4, 5):              # *_BASIC / EFFECT_4/5
        return srt @ projection
    # The env NDC to UV bias goes before the SRT, so a BTK translation of 1
    # is exactly one Repeated tile and loops stay seamless.
    if effect == 6:                         # ENVMAP_OLD
        return srt @ env_old
    if effect == 7:                         # ENVMAP
        return tex @ env
    if effect in (8, 9, 11):                # PROJMAP / VIEWPROJMAP / EFFECTMTX
        return tex @ env @ projection
    if effect == 10:                        # ENVMAP_OLD_EFFECTMTX
        return srt @ env_old @ projection
    return srt


def _tex_matrix_slot(source):
    """Decode a MAT3 ``TexMatrixSource`` into a 0-based matrix slot.

    MAT3 stores the GX texture-matrix ID (``30..59`` for texture matrices,
    ``64..121`` for post matrices) or the identity IDs ``60`` / ``125``.  The
    animation formats address matrices by their 0-based slot, so the raw value
    must never be written to a node tag or shown in the UI.
    """
    try:
        source = int(source)
    except (TypeError, ValueError):
        return None, None
    if 0 <= source < 10:
        return False, source
    if 30 <= source < 60:
        return False, (source - 30) // 3
    if 64 <= source < 122:
        return True, (source - 64) // 3
    return None, None


def _matrix_label(info):
    """Short label for a decoded texture matrix (``1`` or ``P1``)."""
    index = info.get("matrix_index")
    if index is None:
        return "I"
    return f"P{index}" if info.get("matrix_post") else str(index)


def _tag_btk(node, slot, info):
    """Tag a preview node with the decoded texture-matrix slot."""
    node[ANIM_PROP] = ANIM_BTK
    node["bmd_btk_slot"] = int(slot)
    index = info.get("matrix_index")
    if index is not None:
        node["bmd_btk_matrix"] = int(index)
        node["bmd_btk_post"] = 1 if info.get("matrix_post") else 0
    node["bmd_btk_uv"] = int(info.get("uv_index") or 0)
    return node


def _texgen_info(data, texcoord_index):
    coords = data.get("texCoord") or []
    try:
        entry = coords[int(texcoord_index)]
    except (IndexError, TypeError, ValueError):
        entry = None
    if entry:
        gen_type = int(entry[0])
        source = int(entry[1])
        uv_index = source - 4 if 4 <= source <= 11 else 0
        matrix_source = int(entry[2]) if len(entry) > 2 else None
    else:
        gen_type, source, uv_index, matrix_source = None, None, 0, None
    matrix_post, matrix_index = _tex_matrix_slot(matrix_source)
    return {"gen_type": gen_type, "source": source, "uv_index": uv_index,
            "matrix_source": matrix_source,
            "matrix_index": matrix_index,
            "matrix_post": matrix_post,
            "matrix": _tex_matrix(data, matrix_source)}


_TEXGEN_KINDS = {0: "Pos", 1: "Normal", 2: "Binormal", 3: "Tangent"}
# TexEffects whose input matrix is built from the view matrix.  Env maps use
# rot3x3(view * model) (GX drops the view translation, so the camera position
# does not matter); ViewProjmap uses the full view * model point transform.
_TEXGEN_VIEW_EFFECTS = (1, 6, 7)        # ENVMAP_BASIC / ENVMAP_OLD / ENVMAP
_TEXGEN_VIEW_POINT_EFFECTS = (3, 9)     # VIEWPROJMAP_BASIC / VIEWPROJMAP
# J3DModelData flag UsePostTexMtx (0x20) selects calcPostTexMtx() instead of
# calc().  In TP its loader enables that flag for BMDE/BMDV/BMWE/BMWR, plus
# BMDP and the BMD3 branch of BMDL; Wind Waker's JSystem has no PostTexMtx
# path at all.  BMDE/BMDV/BMWE also set the shape TexMtxLoadType 0x2000,
# which loads the shape normal matrix into GX_TEXMTX0 and makes the final
# texGen result identical to the ordinary calc() path for every effect.
# Only the PostTexMtx folders without 0x2000 differ in the preview:
# effects 1/6/7 have no view transform (the post matrix is SRT-only), while
# effects 5/10/11 receive inverse(view) instead of the model matrix.
_TEXGEN_POST_IDENTITY_FOLDERS = frozenset({"bmwr", "bmdp", "bmdl"})
_TEXGEN_POST_INVERSE_EFFECTS = (5, 10, 11)


def _preview_post_tex_mtx(material):
    """True for folders using PostTexMtx without shape TexMtxLoadType 0x2000."""
    owner = _material_preview_owner(material)
    if owner is None:
        return False
    try:
        folder = bc.bmd_folder_value(owner)
    except Exception:
        return False
    return str(folder).strip().casefold() in _TEXGEN_POST_IDENTITY_FOLDERS


def _texgen_view_mode(effect, post=False):
    """How the texgen source vector must be moved into view space."""
    if post:
        if effect in _TEXGEN_POST_INVERSE_EFFECTS:
            return "inverse_vector"
        if effect in _TEXGEN_VIEW_POINT_EFFECTS:
            return "point"
        return ""
    if effect in _TEXGEN_VIEW_POINT_EFFECTS:
        return "point"
    if effect in _TEXGEN_VIEW_EFFECTS:
        return "vector"
    return ""


def _reset_node_group(name, owner, signature, inputs, outputs, group=None):
    """Reuse a generated node group, rebuilding it when its inputs change.

    A group that is open in a Node Editor must not be freed, so stale contents
    are rebuilt in place rather than replacing the datablock.  *group* allows
    the caller to pass a current group already attached to the material node
    so a source/type change rebuilds it in place.
    """
    signature_text = repr(signature)
    if group is not None:
        if group.get("bmd_pos_texgen_owner") != owner:
            group = None
        elif group.get("bmd_group_signature") == signature_text:
            return group, False
    else:
        candidate = bpy.data.node_groups.get(name)
        if (candidate is not None
                and candidate.get("bmd_pos_texgen_owner") == owner
                and candidate.get("bmd_group_signature") == signature_text):
            return candidate, False
    if group is not None:
        # Rebuild the contents but keep the interface sockets: replacing them
        # recreates the group node's sockets and silently breaks its links in
        # the material tree (the "texgen node detaches" bug).
        group.nodes.clear()
    else:
        group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    group["bmd_pos_texgen_owner"] = owner
    group["bmd_group_signature"] = signature_text
    interface = getattr(group, "interface", None)
    if interface is not None:
        existing = {item.name for item in interface.items_tree
                    if getattr(item, "in_out", None) in {"INPUT", "OUTPUT"}}
        for label, socket_type in inputs:
            if label not in existing:
                interface.new_socket(label, in_out="INPUT",
                                     socket_type=socket_type)
        for label, socket_type in outputs:
            if label not in existing:
                interface.new_socket(label, in_out="OUTPUT",
                                     socket_type=socket_type)
    else:  # Blender < 4.0
        for label, socket_type in inputs:
            if label not in group.inputs:
                group.inputs.new(socket_type, label)
        for label, socket_type in outputs:
            if label not in group.outputs:
                group.outputs.new(socket_type, label)
    return group, True


def _texgen_group_signature(source, gen_type, view):
    return ("texgen", 2, int(source or 0), gen_type, view)


def _is_current_texgen_group(group):
    """True when *group* carries the current texgen signature format."""
    if group is None:
        return False
    raw = group.get("bmd_group_signature")
    if not raw:
        return False
    try:
        value = ast.literal_eval(str(raw))
    except (SyntaxError, ValueError):
        return False
    return (isinstance(value, tuple) and len(value) == 5
            and value[0] == "texgen" and value[1] == 2)


def _ensure_texgen_group_interface(group, source):
    """Position groups have Unit Scale; vector groups only expose UV."""
    if group is None:
        return
    needs_unit = int(source or 0) == 0
    interface = getattr(group, "interface", None)
    if interface is not None:
        names = {(item.in_out, item.name) for item in interface.items_tree
                 if getattr(item, "in_out", None) in {"INPUT", "OUTPUT"}}
        if needs_unit and ("INPUT", "Unit Scale") not in names:
            interface.new_socket("Unit Scale", in_out="INPUT",
                                 socket_type="NodeSocketFloat")
        if not needs_unit:
            for item in list(interface.items_tree):
                if (getattr(item, "in_out", None) == "INPUT"
                        and str(getattr(item, "name", "")) == "Unit Scale"):
                    try:
                        interface.remove(item)
                    except Exception:
                        pass
        if ("OUTPUT", "UV") not in names:
            interface.new_socket("UV", in_out="OUTPUT",
                                 socket_type="NodeSocketVector")
    else:
        if needs_unit and "Unit Scale" not in group.inputs:
            group.inputs.new("NodeSocketFloat", "Unit Scale")
        elif not needs_unit:
            socket = group.inputs.get("Unit Scale")
            if socket is not None:
                try:
                    group.inputs.remove(socket)
                except Exception:
                    pass
        if "UV" not in group.outputs:
            group.outputs.new("NodeSocketVector", "UV")


def _build_texgen_group_nodes(group, source, gen_type, view, final):
    """(Re)build the generated math inside *group*.

    *view* is ``""`` (world space), ``"vector"`` (camera rotation only),
    ``"point"`` (full world to camera transform) or ``"inverse_vector"``
    (inverse camera rotation used by PostTexMtx folders without shape
    TexMtxLoadType 0x2000 for effects 5/10/11).  The group interface is
    intentionally untouched: external links target its sockets, so recreating
    the interface would detach the group node.
    """
    group.nodes.clear()
    node_in = None
    if int(source or 0) == 0:
        node_in = group.nodes.new("NodeGroupInput")
        node_in.location = (-1100.0, 0.0)
    node_out = group.nodes.new("NodeGroupOutput")
    node_out.location = (900.0, 0.0)

    geometry = group.nodes.new("ShaderNodeNewGeometry")
    geometry.name = "Geometry"
    geometry.location = (-1000.0, 0.0)
    _collapse_node(geometry, 60.0)
    if source == 2:                          # binormal = normal x tangent
        cross = group.nodes.new("ShaderNodeVectorMath")
        _hide_node_options(cross)
        cross.operation = "CROSS_PRODUCT"
        cross.location = (-860.0, 0.0)
        group.links.new(geometry.outputs["Normal"], cross.inputs[0])
        group.links.new(geometry.outputs["Tangent"], cross.inputs[1])
        vector = cross.outputs["Vector"]
    else:
        output = {0: "Position", 1: "Normal", 3: "Tangent"}.get(source)
        if output is None:
            group.links.new(geometry.outputs["Position"],
                            node_out.inputs["UV"])
            _layout_tree(group)
            _hide_group_options(group)
            return
        vector = geometry.outputs[output]

    if view == "inverse_vector":
        # PostTexMtx effects 5/10/11 receive inverse(view) rotation in JSystem.
        # Convert the Blender world vector to J3D world axes (x, z, -y), apply
        # the Blender-camera-space Z flip, rotate by inverse camera rotation
        # through a CAMERA -> WORLD vector transform, then convert back to
        # J3D world axes.
        world_sep = group.nodes.new("ShaderNodeSeparateXYZ")
        _hide_node_options(world_sep)
        world_sep.location = (-1040.0, 0.0)
        group.links.new(vector, world_sep.inputs["Vector"])
        cam_in = group.nodes.new("ShaderNodeCombineXYZ")
        cam_in.location = (-880.0, 0.0)
        group.links.new(world_sep.outputs["X"], cam_in.inputs["X"])
        group.links.new(world_sep.outputs["Z"], cam_in.inputs["Y"])
        group.links.new(world_sep.outputs["Y"], cam_in.inputs["Z"])
        transform = group.nodes.new("ShaderNodeVectorTransform")
        transform.vector_type = "VECTOR"
        transform.convert_from = "CAMERA"
        transform.convert_to = "WORLD"
        transform.location = (-700.0, 0.0)
        group.links.new(cam_in.outputs["Vector"], transform.inputs["Vector"])
        vector = transform.outputs["Vector"]
    elif view:
        transform = group.nodes.new("ShaderNodeVectorTransform")
        transform.vector_type = "POINT" if view == "point" else "VECTOR"
        transform.convert_from = "WORLD"
        transform.convert_to = "CAMERA"
        transform.location = (-700.0, 0.0)
        group.links.new(vector, transform.inputs["Vector"])
        vector = transform.outputs["Vector"]

    separate = group.nodes.new("ShaderNodeSeparateXYZ")
    _hide_node_options(separate)
    separate.location = (-520.0, 0.0)
    group.links.new(vector, separate.inputs["Vector"])
    unit = (node_in.outputs["Unit Scale"] if node_in is not None else None)

    def scaled(channel, sign=1.0, y=0.0):
        value = separate.outputs[channel]
        if unit is not None:
            node = _new_math(group, "MULTIPLY", value, unit, (-340.0, y))
            value = node.outputs[0]
        if sign != 1.0:
            node = _new_math(group, "MULTIPLY", value, sign, (-200.0, y))
            value = node.outputs[0]
        return value

    combine_position = group.nodes.new("ShaderNodeCombineXYZ")
    combine_position.location = (-40.0, 0.0)
    group.links.new(scaled("X", y=120.0), combine_position.inputs["X"])
    if view in ("vector", "point"):
        group.links.new(scaled("Y"), combine_position.inputs["Y"])
        group.links.new(scaled("Z", -1.0, y=-120.0),
                        combine_position.inputs["Z"])
    else:
        group.links.new(scaled("Z"), combine_position.inputs["Y"])
        group.links.new(scaled("Y", -1.0, y=-120.0),
                        combine_position.inputs["Z"])
    position = combine_position.outputs["Vector"]

    def row(index):
        dot = _new_vmath(
            group, "DOT_PRODUCT", position, (0.0, 0.0, 0.0),
            (100.0, 100.0 - index * 160.0)).outputs["Value"]
        dot.node.name = f"bmd_texmtx_row{index}"
        add = _new_math(
            group, "ADD", dot, 0.0,
            (280.0, 100.0 - index * 160.0)).outputs[0]
        add.node.name = f"bmd_texmtx_row{index}_add"
        return add

    s = row(0)
    t = row(1)
    if gen_type == 0:                       # Matrix3x4: divide by Q
        q = row(2)
        u = _new_math(group, "DIVIDE", s, q,
                      (440.0, 100.0)).outputs[0]
        v = _new_math(group, "DIVIDE", t, q,
                      (440.0, -60.0)).outputs[0]
    else:                                   # Matrix2x4: no Q row needed
        u, v = s, t
    v = _new_math(group, "SUBTRACT", 1.0, v,
                  (580.0, -60.0)).outputs[0]
    combine = group.nodes.new("ShaderNodeCombineXYZ")
    combine.location = (700.0, 0.0)
    group.links.new(u, combine.inputs["X"])
    group.links.new(v, combine.inputs["Y"])
    combine.inputs["Z"].default_value = 0.0
    group.links.new(combine.outputs["Vector"], node_out.inputs["UV"])
    _layout_tree(group)
    _hide_group_options(group)


def _new_texgen_group(material, slot, info, kind, matrix, existing=None):
    """Group holding the texMtx SRT/projection and the Geometry source.

    The matrix stays inside the group.  Only the row-value nodes are rewritten
    when the matrix changes; the group itself and its links are never rebuilt
    for a value edit.
    """
    final = _texgen_matrix(matrix)
    if final is None:
        return None
    source = int(info.get("source", 0) or 0)
    gen_type = info.get("gen_type")
    effect = _texgen_effect(matrix)[0]
    view = _texgen_view_mode(
        effect, post=_preview_post_tex_mtx(material))
    signature = _texgen_group_signature(source, gen_type, view)
    inputs = ([("Unit Scale", "NodeSocketFloat")] if source == 0 else [])
    label = _matrix_label(info)
    name = (f"BMD {kind} texGen {label} {material.name} S{slot} "
            f"T{gen_type}")
    reuse = None
    if existing is not None:
        try:
            existing_owner = existing.get("bmd_pos_texgen_owner")
        except Exception:
            existing_owner = None
        if (existing_owner == material.name
                and _is_current_texgen_group(existing)):
            reuse = existing
    group, rebuilt = _reset_node_group(
        name, material.name, signature, inputs,
        [("UV", "NodeSocketVector")], group=reuse)
    _ensure_texgen_group_interface(group, source)
    if rebuilt:
        _build_texgen_group_nodes(group, source, gen_type, view, final)
        try:
            group.update_tag()
        except Exception:
            pass
    _update_texgen_group(group, final)
    return group


def _update_texgen_group(group, final, info=None):
    """Refresh only the row math nodes of an existing texgen group."""
    if group is None or final is None:
        return False
    if group.nodes.get("bmd_texmtx_row0") is None:
        return False
    changed = False
    for index in range(3):
        dot = group.nodes.get(f"bmd_texmtx_row{index}")
        if dot is not None and len(dot.inputs) > 1:
            value = (float(final[index][0]), float(final[index][1]),
                     float(final[index][2]))
            if tuple(dot.inputs[1].default_value) != value:
                dot.inputs[1].default_value = value
                changed = True
        add = group.nodes.get(f"bmd_texmtx_row{index}_add")
        if add is not None and len(add.inputs) > 1:
            value = float(final[index][3])
            if abs(float(add.inputs[1].default_value) - value) > 1e-7:
                add.inputs[1].default_value = value
                changed = True
    return changed


def _vector_texgen(material, tree, node, slot, info, unit_scale):
    """UV from position/normal/binormal/tangent through a texgen group."""
    source = int(info.get("source", 0) or 0)
    kind = _TEXGEN_KINDS.get(source, "Pos")
    matrix = info.get("matrix")
    prefix = "pos" if source == 0 else kind.lower()
    name = f"bmd_{prefix}_texgen{slot}"
    group_node = tree.nodes.get(name)
    existing = None
    if (group_node is not None and group_node.type == "GROUP"
            and group_node.node_tree is not None):
        existing = group_node.node_tree
    group = _new_texgen_group(material, slot, info, kind, matrix,
                              existing=existing)
    if group is None:
        return None
    group_node = tree.nodes.get(name)
    if (group_node is None or group_node.type != "GROUP"
            or group_node.node_tree != group):
        if group_node is not None:
            tree.nodes.remove(group_node)
        group_node = tree.nodes.new("ShaderNodeGroup")
        group_node.name = name
        group_node.node_tree = group
        _hide_node_options(group_node)
    group_node.label = f"{kind} texGen {_matrix_label(info)}"
    _tag_btk(group_node, slot, info)
    group_node.parent = node.parent
    group_node.location = (
        node.location.x - _node_extent(group_node)[0] - H_GAP,
        node.location.y)
    if source == 0:
        unit_socket = group_node.inputs.get("Unit Scale")
        if unit_socket is not None:
            unit_socket.default_value = float(unit_scale)
    return group_node.outputs["UV"]


def _linear_to_srgb_group():
    """Shared exact linear → sRGB conversion group for texture samples."""
    name = "BMD Linear to sRGB"
    group = bpy.data.node_groups.get(name)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    interface = getattr(group, "interface", None)
    if interface is not None:
        interface.new_socket("Color", in_out="INPUT",
                             socket_type="NodeSocketColor")
        interface.new_socket("Color", in_out="OUTPUT",
                             socket_type="NodeSocketColor")
    else:  # Blender < 4.0
        group.inputs.new("NodeSocketColor", "Color")
        group.outputs.new("NodeSocketColor", "Color")

    node_in = group.nodes.new("NodeGroupInput")
    node_in.location = (-800.0, 0.0)
    node_out = group.nodes.new("NodeGroupOutput")
    node_out.location = (800.0, 0.0)
    separate = group.nodes.new("ShaderNodeSeparateColor")
    _hide_node_options(separate)
    separate.location = (-600.0, 0.0)
    group.links.new(node_in.outputs["Color"], separate.inputs["Color"])

    channels = []
    for index, channel in enumerate(("Red", "Green", "Blue")):
        c = separate.outputs[channel]
        y = 120.0 - index * 220.0
        low = _new_math(group, "MULTIPLY", c, 12.92,
                        (-420.0, y)).outputs[0]
        power = _new_math(group, "POWER", c, 1.0 / 2.4,
                          (-420.0, y - 60.0)).outputs[0]
        high = _new_math(group, "MULTIPLY", power, 1.055,
                         (-260.0, y - 60.0)).outputs[0]
        high = _new_math(group, "SUBTRACT", high, 0.055,
                         (-120.0, y - 60.0)).outputs[0]
        mask = _new_math(group, "GREATER_THAN", c, 0.0031308,
                         (-260.0, y + 60.0)).outputs[0]
        mix = group.nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        mix.blend_type = "MIX"
        mix.location = (60.0, y)
        group.links.new(mask, mix.inputs[0])
        group.links.new(low, mix.inputs[2])
        group.links.new(high, mix.inputs[3])
        channels.append(mix.outputs[0])

    combine = group.nodes.new("ShaderNodeCombineColor")
    combine.location = (300.0, 0.0)
    for channel, value in zip(("Red", "Green", "Blue"), channels):
        group.links.new(value, combine.inputs[channel])
    group.links.new(combine.outputs["Color"], node_out.inputs["Color"])
    _layout_tree(group)
    _hide_group_options(group)
    return group


def _srgb_to_linear_group():
    """Shared exact sRGB → linear conversion group after TEV."""
    name = "BMD sRGB to Linear"
    group = bpy.data.node_groups.get(name)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    interface = getattr(group, "interface", None)
    if interface is not None:
        interface.new_socket("Color", in_out="INPUT",
                             socket_type="NodeSocketColor")
        interface.new_socket("Color", in_out="OUTPUT",
                             socket_type="NodeSocketColor")
    else:  # Blender < 4.0
        group.inputs.new("NodeSocketColor", "Color")
        group.outputs.new("NodeSocketColor", "Color")

    node_in = group.nodes.new("NodeGroupInput")
    node_in.location = (-800.0, 0.0)
    node_out = group.nodes.new("NodeGroupOutput")
    node_out.location = (800.0, 0.0)
    separate = group.nodes.new("ShaderNodeSeparateColor")
    _hide_node_options(separate)
    separate.location = (-600.0, 0.0)
    group.links.new(node_in.outputs["Color"], separate.inputs["Color"])

    channels = []
    for index, channel in enumerate(("Red", "Green", "Blue")):
        c = separate.outputs[channel]
        y = 120.0 - index * 240.0
        low = _new_math(group, "DIVIDE", c, 12.92,
                        (-420.0, y)).outputs[0]
        shifted = _new_math(group, "ADD", c, 0.055,
                            (-420.0, y - 60.0)).outputs[0]
        high = _new_math(group, "DIVIDE", shifted, 1.055,
                         (-260.0, y - 60.0)).outputs[0]
        high = _new_math(group, "POWER", high, 2.4,
                         (-120.0, y - 60.0)).outputs[0]
        mask = _new_math(group, "GREATER_THAN", c, 0.04045,
                         (-260.0, y + 60.0)).outputs[0]
        mix = group.nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        mix.blend_type = "MIX"
        mix.location = (60.0, y)
        group.links.new(mask, mix.inputs[0])
        group.links.new(low, mix.inputs[2])
        group.links.new(high, mix.inputs[3])
        channels.append(mix.outputs[0])

    combine = group.nodes.new("ShaderNodeCombineColor")
    combine.location = (300.0, 0.0)
    for channel, value in zip(("Red", "Green", "Blue"), channels):
        group.links.new(value, combine.inputs[channel])
    group.links.new(combine.outputs["Color"], node_out.inputs["Color"])
    _layout_tree(group)
    _hide_group_options(group)
    return group


def _srgb_to_linear_node(tree, color, name="bmd_tev_linear", location=None):
    node = tree.nodes.get(name)
    created = node is None or node.type != "GROUP"
    if created:
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeGroup")
        node.node_tree = _srgb_to_linear_group()
        _hide_node_options(node)
        node.name = name
        node.label = "sRGB → Linear"
    if created or location is not None:
        # A Render Mode switch can build this node after the import layout ran;
        # keep it in the chain (left of the BSDF, or right of the stage it
        # reads) instead of dropping it at the old default position.  Blend
        # previews pass a fallback location because their constant factors
        # (ZERO / INVDSTALPHA) have no source node at all.
        target = tree.nodes.get("Principled BSDF")
        if target is not None:
            node.location = (target.location.x - _node_extent(node)[0] - H_GAP,
                             target.location.y)
        elif hasattr(color, "node") and color.node is not None:
            source = color.node
            node.location = (source.location.x
                             + _node_extent(source)[0] + H_GAP,
                             source.location.y)
        elif location is not None:
            node.location = location
        elif created:
            node.location = (0.0, 0.0)
    if color is None:
        node.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    elif hasattr(color, "is_linked"):
        _link(tree, node.inputs["Color"], color)
    else:
        node.inputs["Color"].default_value = _as_rgb(color)
    return node.outputs["Color"]


# A texture node and its "Texture to TEV" conversion are placed as ordinary
# neighbours: node width plus one horizontal gap.
_RECOVERY_UPDATING = False
_RECOVERY_SIGNATURE = {}
_UV_LAYER_STATE = {}
_UNDO_BUSY = False
_UNDO_CLEANUP_RUNNING = False
_TRANSFER_PROMPTS = set()
_TRANSFER_PENDING = None
_TRANSFER_TIMER = False
_TRANSFER_QUEUE = []
_ASSIGNMENT_CACHE = {}
_ASSIGNMENT_CACHE_READY = False
_UNDO_RESTORED = False
_UNDO_CLEANUP_TIMER = False


def _texcol_name(slot):
    return f"bmd_texcol{int(slot)}"


def _ensure_texture_recovery(tree, texture_node, slot):
    """Create/return the "Texture to TEV" group of one texture node."""
    name = _texcol_name(slot)
    group_node = tree.nodes.get(name)
    frame = texture_node.parent
    if group_node is None:
        group_node = tree.nodes.new("ShaderNodeGroup")
        group_node.node_tree = _linear_to_srgb_group()
        _hide_node_options(group_node)
        group_node.name = name
        group_node.label = "Linear → sRGB"
        if frame is not None:
            group_node.parent = frame
        group_node.location = (
            texture_node.location.x + _node_extent(texture_node)[0] + H_GAP,
            texture_node.location.y)
    _link(tree, group_node.inputs["Color"], texture_node.outputs["Color"])
    return group_node


def _retarget_texture_links(tree, texture_node, group_node):
    """Feed whatever consumed the raw texture colour from the group instead."""
    for link in list(texture_node.outputs["Color"].links):
        if link.to_node == group_node:
            continue
        socket = link.to_socket
        tree.links.remove(link)
        tree.links.new(group_node.outputs["Color"], socket)


def _drop_texture_recovery(tree, group_node, texture_node):
    """Remove the group and hand its consumers the raw texture colour back."""
    for link in list(group_node.outputs["Color"].links):
        socket = link.to_socket
        tree.links.remove(link)
        if texture_node is not None:
            tree.links.new(texture_node.outputs["Color"], socket)
    for link in list(group_node.inputs["Color"].links):
        tree.links.remove(link)
    tree.nodes.remove(group_node)


def _texture_color(tree, texture_node, slot):
    """Raw TEV colour for a texture node (undo Blender's sRGB sampling).

    Data textures (the I4/I8 intensity masks, imported as Non-Color) are
    already sampled raw, so they go straight into the TEV.  An empty slot has
    no format yet: the conversion is added when a colour texture arrives.
    """
    image = getattr(texture_node, "image", None)
    if image is None:
        return texture_node.outputs["Color"]
    try:
        if image.colorspace_settings.name != "sRGB":
            return texture_node.outputs["Color"]
    except Exception:
        pass
    return _ensure_texture_recovery(tree, texture_node, slot).outputs["Color"]


def _image_key_map():
    """{TEX1 key: image} including every key that shares an image's pixels."""
    mapping = {}
    for image in bpy.data.images:
        key = bc.texture_key(image)
        if key:
            mapping.setdefault(key, image)
        raw = image.get("bmd_keys")
        if not raw:
            continue
        try:
            keys = json.loads(raw)
        except Exception:
            continue
        for name in keys:
            name = str(name)
            if name:
                mapping.setdefault(name, image)
    return mapping


def _native_slot_image(keys, key_images, slot):
    """Image assigned to the material's own texture slot (never a preview swap)."""
    key = keys[slot] if 0 <= slot < len(keys) else None
    return key_images.get(key) if key else None


def _image_needs_recovery(image):
    if image is None:
        return False
    try:
        return image.colorspace_settings.name == "sRGB"
    except Exception:
        return False


def refresh_texture_recovery(material, slot=None):
    """Keep "Texture to TEV" in step with the material's own texture slots.

    The conversion follows the texture assigned to the material (its MAT3
    ``texNames``), not whatever image a ``bmd_tex<N>`` node currently shows: a
    BTP preview frame or a manual node swap must not create or drop the node.
    Colour (sRGB) images need the conversion, the I4/I8/IA4/IA8 data formats do
    not, and an empty slot needs nothing at all.  Consumers of the raw texture
    colour are moved onto the group (or back) so the TEV always sees the value
    the game would sample.
    """
    global _RECOVERY_UPDATING
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return
    keys = bc.material_texture_keys(material)
    key_images = _image_key_map() if keys else {}
    changed = False
    _RECOVERY_UPDATING = True
    try:
        for index in (range(8) if slot is None else [int(slot)]):
            texture = tree.nodes.get(f"bmd_tex{index}")
            group = tree.nodes.get(_texcol_name(index))
            if texture is None:
                if group is not None:
                    _drop_texture_recovery(tree, group, None)
                    changed = True
                continue
            # Keep copied indirect-map textures on the same image/sampler as
            # the material slot they mirror.
            for map_node in list(tree.nodes):
                if (map_node.type != "TEX_IMAGE"
                        or map_node.get("bmd_indirect_map_slot") != index):
                    continue
                if map_node.image != texture.image:
                    map_node.image = texture.image
                try:
                    map_node.extension = texture.extension
                except Exception:
                    pass
                try:
                    map_node.interpolation = texture.interpolation
                except Exception:
                    pass
                sampler = node_sampler(texture)
                if sampler:
                    set_node_sampler(
                        map_node, sampler["wrap_s"], sampler["wrap_t"],
                        mag_filter=sampler.get("mag_filter", 1))
            image = _native_slot_image(keys, key_images, index)
            consumers = [link for link in texture.outputs["Color"].links
                         if link.to_node is not group]
            if _image_needs_recovery(image):
                if group is None and not consumers:
                    continue        # nothing samples the colour yet
                was_missing = group is None
                group = _ensure_texture_recovery(tree, texture, index)
                _retarget_texture_links(tree, texture, group)
                changed = changed or was_missing
            elif group is not None:
                _drop_texture_recovery(tree, group, texture)
                changed = True
            for context_node in list(tree.nodes):
                if (context_node.type != "TEX_IMAGE"
                        or context_node == texture):
                    continue
                context_slot = context_node.get(TEV_IMAGE_SLOT_PROP)
                if context_slot is None or int(context_slot) != index:
                    continue
                _copy_texture_node_settings(texture, context_node)
                color_slot = int(context_node.get(TEV_COLOR_SLOT_PROP, index))
                context_group = tree.nodes.get(_texcol_name(color_slot))
                context_consumers = [
                    link for link in context_node.outputs["Color"].links
                    if link.to_node is not context_group]
                if _image_needs_recovery(image):
                    if context_group is None and not context_consumers:
                        continue
                    was_missing = context_group is None
                    context_group = _ensure_texture_recovery(
                        tree, context_node, color_slot)
                    _retarget_texture_links(
                        tree, context_node, context_group)
                    changed = changed or was_missing
                elif context_group is not None:
                    _drop_texture_recovery(
                        tree, context_group, context_node)
                    changed = True
    finally:
        _RECOVERY_UPDATING = False
    if changed:
        layout_material_tree(material)
    refresh_uv_map_nodes(material)


def _uvmap_channel_index(node, material):
    raw = node.get("bmd_uv_index")
    if raw is not None:
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            pass
    name = str(getattr(node, "uv_map", "") or "")
    if name.startswith("UV") and name[2:].isdigit():
        return int(name[2:])
    try:
        names = bc.uv_layer_names(material)
        if name in names:
            return names.index(name)
    except Exception:
        pass
    return 0


def refresh_uv_map_nodes(material, owner=None):
    """Keep ShaderNodeUVMap references on an existing mesh UV channel."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    changed = False
    for node in list(tree.nodes):
        if node.type != "UVMAP":
            continue
        index = _uvmap_channel_index(node, material)
        if node.get("bmd_uv_index") != index:
            node["bmd_uv_index"] = int(index)
        target = bc.uv_layer_name(material, index, owner)
        if node.uv_map != target:
            node.uv_map = target
            changed = True
    if changed:
        try:
            tree.update_tag()
        except Exception:
            pass
        _tag_redraw_all()
    return changed


def _uv_layers_signature(material):
    state = []
    for mesh in bc.material_meshes(material):
        try:
            state.append((
                mesh.as_pointer(),
                tuple(layer.name for layer in mesh.uv_layers)))
        except Exception:
            pass
    return tuple(state)


def refresh_all_uv_map_nodes(force=False):
    """Track mesh UV layer add/remove/rename for every material preview."""
    changed = False
    names = set()
    for material in list(bpy.data.materials):
        name = material.name
        names.add(name)
        tree = getattr(material, "node_tree", None)
        if tree is None:
            _UV_LAYER_STATE.pop(name, None)
            continue
        if not any(node.type == "UVMAP" for node in tree.nodes):
            _UV_LAYER_STATE.pop(name, None)
            continue
        signature = _uv_layers_signature(material)
        if not force and _UV_LAYER_STATE.get(name) == signature:
            continue
        _UV_LAYER_STATE[name] = signature
        if refresh_uv_map_nodes(material):
            changed = True
    for stale in list(_UV_LAYER_STATE):
        if stale not in names:
            _UV_LAYER_STATE.pop(stale, None)
    return changed


def _uv_layer_watch_tick():
    if _UNDO_BUSY:
        return 0.25
    try:
        refresh_all_uv_map_nodes()
    except Exception:
        pass
    return 0.25


def _recovery_signature(material, key_images=None):
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return None
    keys = bc.material_texture_keys(material)
    if key_images is None:
        key_images = _image_key_map() if keys else {}
    entries = []
    for index in range(8):
        node = tree.nodes.get(f"bmd_tex{index}")
        if node is None:
            entries.append(None)
            continue
        image = _native_slot_image(keys, key_images, index)
        colorspace = ""
        if image is not None:
            try:
                colorspace = image.colorspace_settings.name or ""
            except Exception:
                colorspace = ""
        entries.append((
            keys[index] if index < len(keys) and keys[index] else "",
            colorspace,
            tree.nodes.get(_texcol_name(index)) is not None))
    return tuple(entries), _uv_layers_signature(material)


_GROUP_OWNER_PROPS = ("bmd_tev_owner", "bmd_wrap_owner",
                      "bmd_pos_texgen_owner")


def _group_owner(group):
    """Material name a generated node group was built for, if any."""
    if group is None:
        return None
    for prop in _GROUP_OWNER_PROPS:
        owner = group.get(prop)
        if owner:
            return str(owner)
    return None


def _set_group_owner(group, name):
    for prop in _GROUP_OWNER_PROPS:
        if prop in group:
            group[prop] = name


def _group_copy_name(group, material):
    owner = _group_owner(group) or ""
    name = group.name
    if owner and owner in name:
        name = name.replace(owner, material.name, 1)
    if name == group.name:
        name = f"{name} [{material.name}]"
    return name


def _ensure_material_group(group, material, cache):
    """A copy of *group* that belongs to *material* alone (cached)."""
    if group in cache:
        return cache[group]
    owner = _group_owner(group)
    if owner is None:
        # Stateless conversion helpers are identical for every material.
        cache[group] = group
        return group
    if owner == material.name:
        cache[group] = group
        return group
    copy = group.copy()
    copy.use_fake_user = True
    copy.name = _group_copy_name(group, material)
    _set_group_owner(copy, material.name)
    cache[group] = copy
    for node in copy.nodes:
        if node.type == "GROUP" and node.node_tree is not None:
            node.node_tree = _ensure_material_group(
                node.node_tree, material, cache)
    return copy


def isolate_material_groups(material):
    """Give a copied material its own generated TEV/wrap/texgen groups.

    Blender copies the material node tree but keeps its group datablocks
    shared.  A copy would therefore share the TEV stages and other generated
    groups with the original, and a shader import on either material could
    change both.  Reassign every group owned by another material to a copy
    owned by this one.  Stateless helpers (sRGB <-> Linear) stay shared.
    """
    tree = getattr(material, "node_tree", None) if material is not None else None
    if tree is None:
        return False
    cache = {}
    changed = False
    for node in tree.nodes:
        if node.type != "GROUP" or node.node_tree is None:
            continue
        owner = _group_owner(node.node_tree)
        if owner is None or owner == material.name:
            continue
        node.node_tree = _ensure_material_group(
            node.node_tree, material, cache)
        changed = True
    return changed


def _track_material_rename(material):
    """Return ``(first_seen, previous_name)`` for the datablock name."""
    current = str(material.name)
    last = material.get(bc.MATERIAL_LAST_NAME_PROP)
    if not last:
        material[bc.MATERIAL_LAST_NAME_PROP] = current
        return True, None
    if str(last) == current:
        return False, None
    material[bc.MATERIAL_LAST_NAME_PROP] = current
    material["bmd_name"] = current
    return False, str(last)


def _owned_groups_shared(material):
    """True when a generated group is also referenced by another material."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    counts = {}
    for node in tree.nodes:
        if node.type != "GROUP" or node.node_tree is None:
            continue
        group = node.node_tree
        if _group_owner(group) is None:
            continue
        counts[group] = counts.get(group, 0) + 1
    return any(group.users > count for group, count in counts.items())


def _retag_material_groups(material, old_name):
    """A renamed material keeps its unique groups; only move the owner tag."""
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return

    def retag(group):
        if _group_owner(group) == old_name:
            _set_group_owner(group, material.name)
        for node in group.nodes:
            if node.type == "GROUP" and node.node_tree is not None:
                retag(node.node_tree)

    for node in tree.nodes:
        if node.type == "GROUP" and node.node_tree is not None:
            retag(node.node_tree)


def _is_material_animation_target(material):
    """BMD material that can own texture slots and material animation."""
    if material is None or material.library is not None:
        return False
    return bool(bc.is_bmd_material(material))


def _is_material_copy(material, old_name):
    """True when *material* looks like a copy of the datablock *old_name*."""
    if not old_name:
        return False
    original = bpy.data.materials.get(old_name)
    if original is not None and original is not material:
        return True
    return _owned_groups_shared(material)


def ensure_material_isolation():
    """Keep material copies independent from each other.

    The datablock name recorded by the importer is copied with the material, so
    a name change means a copy or a manual rename.  A copy still references the
    original's shared generated groups; those are rebuilt as unique copies.  A
    rename of an already isolated material only moves its owner tags.

    Texture Index tracks belong to the original.  A copied material loses its
    track fields and action assignment; the shared action and its keys stay on
    the original.
    """
    materials = [material for material in bpy.data.materials
                 if _is_material_animation_target(material)]
    changed = False
    for material in materials:
        first_seen, old_name = _track_material_rename(material)
        if first_seen:
            continue
        if old_name is None:
            continue
        if _is_material_copy(material, old_name):
            from . import bpk_preview, btp_preview
            if (bpk_preview.has_animation(material)
                    or btp_preview.has_animation(material)):
                bpk_preview.strip_animation(material)
                btp_preview.strip_animation(material)
                changed = True
        if _owned_groups_shared(material):
            isolate_material_groups(material)
            changed = True
        else:
            _retag_material_groups(material, old_name)
            changed = True
    return changed


def _mesh_bmd_owner(obj):
    arm = bc.target_armature(obj)
    if arm is not None:
        return arm
    if "bmd_textures" in obj or len(obj.bmd_texture_list):
        return obj
    return None


def _bmd_owner_objects():
    owners = []
    seen = set()
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            owner = _mesh_bmd_owner(obj)
        elif obj.type == "ARMATURE" and (
                "bmd_textures" in obj or len(obj.bmd_texture_list)):
            owner = obj
        else:
            continue
        if owner is not None and owner not in seen:
            seen.add(owner)
            owners.append(owner)
    return owners


def texture_transfer_candidates(owner, material):
    """Missing textures of *material* that another model still has."""
    if owner is None or material is None:
        return []
    native = bc.material_texture_keys(material)
    if not any(native):
        return []
    try:
        target_slots = owner.bmd_texture_list
    except Exception:
        target_slots = ()

    filled = set()
    for slot in target_slots:
        if slot.image is not None:
            filled.update(bc._texture_slot_match_names(slot))

    source = {}
    for other in _bmd_owner_objects():
        if other is owner:
            continue
        try:
            slots = other.bmd_texture_list
        except Exception:
            continue
        for index, slot in enumerate(slots):
            image = slot.image
            if image is None:
                continue
            info = {
                "source_owner": other.name,
                "source_index": index,
                "image": image.name,
                "key": bc.texture_slot_key(slot) or bc.texture_key(image),
                "name": slot.name or bc.clean_texture_name(image),
                "sampler": bc.slot_sampler(slot),
            }
            for name in bc._texture_slot_match_names(slot):
                source.setdefault(name, info)

    tree = getattr(material, "node_tree", None)
    if tree is not None:
        for node in tree.nodes:
            image = getattr(node, "image", None)
            if node.type != "TEX_IMAGE" or image is None:
                continue
            names = {
                bc.clean_texture_name(image),
                bc.strip_blender_suffix(bc.texture_key(image)),
            }
            info = {
                "source_owner": "",
                "source_index": -1,
                "image": image.name,
                "key": bc.texture_key(image),
                "name": bc.clean_texture_name(image),
                "sampler": bc.sampler_for_image(image),
            }
            for name in names:
                if name:
                    source.setdefault(bc.strip_blender_suffix(name), info)

    out = []
    for key in native[:8]:
        if not key:
            continue
        name = bc.strip_blender_suffix(str(key))
        if name in filled:
            continue
        info = source.get(name)
        if info is None:
            continue
        out.append(dict(info, key=str(key), label=info.get("name") or name))
    return out


def _schedule_texture_transfer(owner, material, candidates):
    """Queue the missing-texture dialog outside the depsgraph handler."""
    global _TRANSFER_PENDING, _TRANSFER_TIMER
    if _UNDO_BUSY or not candidates or owner is None or material is None:
        return
    signature = (owner.name, material.name,
                 tuple(sorted(item["label"] for item in candidates)))
    if signature in _TRANSFER_PROMPTS:
        return
    if getattr(bpy.context, "window", None) is None:
        return
    _TRANSFER_PROMPTS.add(signature)
    entry = {"owner": owner.name, "material": material.name,
             "candidates": candidates}
    if _TRANSFER_PENDING is not None or _TRANSFER_TIMER:
        _TRANSFER_QUEUE.append(entry)
        return
    _TRANSFER_PENDING = entry
    _TRANSFER_TIMER = True
    bpy.app.timers.register(_open_texture_transfer_dialog,
                            first_interval=0.15)


def prompt_next_transfer():
    """Show the next queued missing-texture dialog, if any."""
    global _TRANSFER_PENDING, _TRANSFER_TIMER
    if _TRANSFER_PENDING is not None or _TRANSFER_TIMER:
        return
    while _TRANSFER_QUEUE:
        entry = _TRANSFER_QUEUE.pop(0)
        if getattr(bpy.context, "window", None) is None:
            return
        _TRANSFER_PENDING = entry
        _TRANSFER_TIMER = True
        bpy.app.timers.register(_open_texture_transfer_dialog,
                                first_interval=0.15)
        return


def _open_texture_transfer_dialog():
    global _TRANSFER_PENDING, _TRANSFER_TIMER
    _TRANSFER_TIMER = False
    pending = _TRANSFER_PENDING
    if pending is None or _UNDO_BUSY:
        _TRANSFER_PENDING = None
        return None
    if getattr(bpy.context, "window", None) is None:
        _TRANSFER_PENDING = None
        return None
    try:
        bpy.ops.bmd.material_transfer_textures("INVOKE_DEFAULT")
    except Exception:
        _TRANSFER_PENDING = None
        prompt_next_transfer()
    return None


def take_texture_transfer_pending():
    global _TRANSFER_PENDING
    pending = _TRANSFER_PENDING
    _TRANSFER_PENDING = None
    return pending


def _set_slot_sampler(slot, sampler):
    if not sampler:
        return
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


def apply_texture_transfer(owner_name, material_name, items):
    """Copy the chosen source textures into the target model's slots."""
    owner = bpy.data.objects.get(owner_name)
    material = bpy.data.materials.get(material_name)
    if owner is None or material is None:
        return 0
    bc.ensure_material_texture_slots(owner, material)
    try:
        textures = bc.ensure_texture_list(owner)
    except Exception:
        return 0

    by_name = {}
    for index, slot in enumerate(textures):
        for name in bc._texture_slot_match_names(slot):
            previous = by_name.get(name)
            if (previous is None
                    or (textures[previous].image is None
                        and slot.image is not None)):
                by_name[name] = index

    applied = 0
    for item in items:
        name = bc.strip_blender_suffix(str(item.get("label") or item.get("key") or ""))
        image = bpy.data.images.get(str(item.get("image") or ""))
        if image is None:
            source_owner = bpy.data.objects.get(str(item.get("source_owner") or ""))
            index = int(item.get("source_index", -1))
            if (source_owner is not None and 0 <= index
                    < len(source_owner.bmd_texture_list)):
                image = source_owner.bmd_texture_list[index].image
        if image is None:
            continue

        target = by_name.get(name)
        if target is None:
            slot = textures.add()
            slot.name = name
            target = len(textures) - 1
            by_name[name] = target
        slot = textures[target]
        slot.image = image
        slot.key = str(item.get("key") or bc.texture_key(image))
        slot.name = str(item.get("name") or bc.clean_texture_name(image))
        _set_slot_sampler(slot, item.get("sampler"))
        slot.auto_created = False
        applied += 1

    if applied:
        bc.retarget_material_texture_slots(owner, material)
        try:
            bc.sync_texture_legacy(owner)
        except Exception:
            pass
    return applied


def ensure_owner_material_copies(owner, materials=None):
    """Give *owner* its own copy of BMD materials shared with another model.

    A texture-order or animation change belongs to one model.  Copying the
    shared material for that model keeps the other models (which were not
    edited) on the original material.  *materials* optionally limits the
    operation to specific source materials.
    """
    if owner is None:
        return 0
    only = set(materials) if materials is not None else None
    material_owners = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        obj_owner = _mesh_bmd_owner(obj)
        if obj_owner is None:
            continue
        for slot in obj.material_slots:
            material = slot.material
            if material is None or not _is_material_animation_target(material):
                continue
            material_owners.setdefault(material, set()).add(obj_owner)

    copies = {}
    for mesh in bc.owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None or not _is_material_animation_target(material):
                continue
            if only is not None and material not in only:
                continue
            if len(material_owners.get(material, ())) <= 1:
                continue
            target = copies.get(material)
            if target is None:
                target = _make_assignment_copy(material, owner)
                copies[material] = target
            slot.material = target
            bc.retarget_material_texture_slots(owner, target)
    return len(copies)


def _active_bmd_owner():
    try:
        active = bpy.context.view_layer.objects.active
    except Exception:
        active = None
    candidates = [active]
    try:
        candidates.extend(list(bpy.context.selected_objects or ()))
    except Exception:
        pass
    for obj in candidates:
        if obj is None:
            continue
        if obj.type == "MESH":
            owner = _mesh_bmd_owner(obj)
            if owner is not None:
                return owner
        elif obj.type == "ARMATURE" and (
                "bmd_textures" in obj or len(obj.bmd_texture_list)):
            return obj
    return None


def _forget_transfer_prompt(owner, candidates):
    """A new assignment attempt may ask again after an earlier cancel."""
    labels = tuple(sorted(item["label"] for item in candidates))
    for signature in list(_TRANSFER_PROMPTS):
        if signature[0] == owner.name and signature[2] == labels:
            _TRANSFER_PROMPTS.discard(signature)
    _TRANSFER_QUEUE[:] = [
        entry for entry in _TRANSFER_QUEUE
        if not (entry.get("owner") == owner.name
                and tuple(sorted(item["label"]
                                 for item in entry.get("candidates", ()))) == labels)
    ]


def _animation_home_owner(material, material_entries, active_owner):
    """Owner that should keep the original material animation."""
    owners = []
    for _obj, _index, _slot, _material, owner in material_entries:
        if owner not in owners:
            owners.append(owner)

    active_new = False
    if _ASSIGNMENT_CACHE_READY:
        for obj, index, _slot, _material, owner in material_entries:
            if owner != active_owner:
                continue
            if _ASSIGNMENT_CACHE.get((obj.as_pointer(), index)) != material.as_pointer():
                active_new = True
                break

    try:
        from . import anim_registry
    except Exception:
        anim_registry = None

    homes = []
    if anim_registry is not None:
        for owner in owners:
            registry = anim_registry.registry_for(owner)
            if registry is None:
                continue
            for entry in registry.animations:
                for track in entry.tracks:
                    if (track.format in anim_registry.MATERIAL_FORMATS
                            and track.target == material.name
                            and anim_registry._track_has_keys(track)):
                        homes.append(owner)
                        break
                if owner in homes:
                    break

    # A material just assigned to the active model must not keep the tracks
    # there; the other model is the original.
    if active_new:
        homes = [owner for owner in homes if owner != active_owner] or homes
    if homes:
        return homes[0]
    if active_new:
        others = [owner for owner in owners if owner != active_owner]
        if others:
            return others[0]
    if active_owner in owners:
        return active_owner
    return owners[0]


def _make_assignment_copy(material, owner):
    """Create the per-model copy used for an assignment."""
    from . import bpk_preview, brk_preview, btk_preview, btp_preview

    target = material.copy()
    target.use_fake_user = True
    target["bmd_name"] = str(target.name)
    target[bc.MATERIAL_LAST_NAME_PROP] = str(target.name)
    target[bc.MATERIAL_COPY_OF_PROP] = str(material.name)
    bpk_preview.strip_animation(target)
    btp_preview.strip_animation(target)
    brk_preview.strip_animation(target)
    btk_preview.strip_animation(target)
    isolate_material_groups(target)
    bc.retarget_material_texture_slots(owner, target)
    return target


def _isolate_animated_materials(entries, active_owner):
    """Split an animated material between models, keeping tracks on the home.

    Meshes that share one armature are one owner, so they may keep the same
    material.  Every other owner gets a copy without animation.
    """
    from . import bpk_preview, btp_preview, brk_preview

    by_material = {}
    for entry in entries:
        by_material.setdefault(entry[3], []).append(entry)

    changed = False
    for material, material_entries in by_material.items():
        if not (btp_preview.has_animation(material)
                or bpk_preview.has_animation(material)
                or brk_preview.has_animation(material)):
            continue
        owners = {entry[4] for entry in material_entries}
        if len(owners) <= 1:
            continue
        home = _animation_home_owner(material, material_entries, active_owner)
        copies = {}
        for _obj, _index, slot, _material, owner in material_entries:
            if owner == home:
                if bc.retarget_material_texture_slots(owner, material):
                    changed = True
                continue
            target = copies.get(owner)
            if target is None:
                target = _make_assignment_copy(material, owner)
                copies[owner] = target
                changed = True
            if slot.material != target:
                slot.material = target
                changed = True
            if bc.retarget_material_texture_slots(owner, target):
                changed = True
    return changed


def _material_owner(material):
    """BMD owner that currently uses *material*."""
    if material is None:
        return None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if any(slot.material is material for slot in obj.material_slots):
            return _mesh_bmd_owner(obj)
    return None


def _copy_source_material(material):
    name = material.get(bc.MATERIAL_COPY_OF_PROP)
    if name:
        original = bpy.data.materials.get(str(name))
        if original is not None and original is not material:
            return original
    base = bc.strip_blender_suffix(material.name)
    for candidate in bpy.data.materials:
        if candidate is material:
            continue
        if bc.strip_blender_suffix(candidate.name) == base:
            return candidate
    return None


def _copies_equivalent(owner, material, original):
    """True when *material* can be replaced by *original* on *owner*."""
    if not bc.material_slots_match_owner(owner, original):
        return False
    if bc.material_texture_slots(material) != bc.material_texture_slots(original):
        return False
    if bc.active_material_json(material) != bc.active_material_json(original):
        return False
    if material.use_backface_culling != original.use_backface_culling:
        return False
    try:
        if _material_alpha_compare(material) != _material_alpha_compare(original):
            return False
        if _material_blend(material) != _material_blend(original):
            return False
        if _depth_props(material) != _depth_props(original):
            return False
        if bool(material.bmd.dither) != bool(original.bmd.dither):
            return False
    except Exception:
        pass

    source_owner = _material_owner(original)
    source_slots = bc.material_texture_slots(original)
    for slot_index, target_index in enumerate(
            bc.material_texture_slots(material)):
        if target_index is None:
            continue
        if not (0 <= target_index < len(owner.bmd_texture_list)):
            return False
        target_slot = owner.bmd_texture_list[target_index]
        if source_owner is not None:
            source_index = source_slots[slot_index]
            if source_index is None or not (
                    0 <= source_index < len(source_owner.bmd_texture_list)):
                return False
            source_slot = source_owner.bmd_texture_list[source_index]
            if bc.texture_slot_key(source_slot) != bc.texture_slot_key(
                    target_slot):
                return False
            if source_slot.image is not None and target_slot.image is None:
                return False
    return True


def _other_material_owner(material, owner):
    """A BMD owner other than *owner* that uses *material*."""
    if material is None:
        return None
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        if not any(slot.material is material for slot in obj.material_slots):
            continue
        candidate = _mesh_bmd_owner(obj)
        if candidate is not None and candidate is not owner:
            return candidate
    return None


def _animation_keeps_copy(owner, material, original):
    from . import bpk_preview, btp_preview, brk_preview
    # A copy the user animated must not be thrown away.
    if (btp_preview.has_animation(material)
            or bpk_preview.has_animation(material)
            or brk_preview.has_animation(material)):
        return True
    if not (btp_preview.has_animation(original)
            or bpk_preview.has_animation(original)
            or brk_preview.has_animation(original)):
        return False
    # Animation belongs to the original model; another model keeps its copy.
    return _other_material_owner(original, owner) is not None


def _clear_material_context(material):
    """Drop UI references to a material that is about to be removed."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                for attr in ("pin_id", "id"):
                    try:
                        if getattr(space, attr, None) is material:
                            setattr(space, attr, None)
                    except Exception:
                        pass
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass


def restore_redundant_material_copy(owner_name, material_name):
    """Replace a transferred assignment copy with the original material.

    When the target model now has the same texture indices and no animation
    conflict, the copy is no longer needed.  Returns True when the original
    was restored.
    """
    owner = bpy.data.objects.get(owner_name)
    material = bpy.data.materials.get(material_name)
    if owner is None or material is None:
        return False
    original = _copy_source_material(material)
    if original is None or original is material:
        return False
    if _animation_keeps_copy(owner, material, original):
        return False
    if not _copies_equivalent(owner, material, original):
        return False

    replaced = False
    for mesh in bc.owner_meshes(owner):
        for slot in mesh.material_slots:
            if slot.material is material:
                slot.material = original
                replaced = True
    if not replaced:
        return False

    still_used = any(
        obj.type == "MESH" and any(slot.material is material
                                   for slot in obj.material_slots)
        for obj in bpy.data.objects)
    if not still_used:
        _clear_material_context(material)
        # Deleting the datablock from this operator is not reliable: Blender
        # can crash in its icon-preview job, and Undo may not restore the
        # removed material.
        material.use_fake_user = False
        material["bmd_unused_copy"] = 1
    return True


def ensure_foreign_material_slots():
    """Retarget BMD materials assigned to a different model.

    A material keeps one texture-slot table.  When it is assigned to another
    BMD model, its old indices select unrelated textures there.  Empty named
    slots are added for the material's missing textures and its slots are
    pointed at the new owner.  If the same material is still used by another
    model, this slot gets an independent copy so neither model is changed.

    Animated materials are split between models: the model that owns the
    animation keeps the original, and every other model gets a copy without
    tracks.  Meshes under one armature are one model, so they may keep sharing
    the material when its textures fit that armature.
    """
    global _ASSIGNMENT_CACHE_READY, _UNDO_RESTORED
    suppress_prompts = _UNDO_RESTORED
    _UNDO_RESTORED = False
    entries = []
    owners = {}
    owner_objects = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        owner = _mesh_bmd_owner(obj)
        if owner is None:
            continue
        owner_objects.add(owner)
        for index, slot in enumerate(obj.material_slots):
            material = slot.material
            if material is None or not _is_material_animation_target(material):
                continue
            entries.append((obj, index, slot, material, owner))
            owners.setdefault(material, set()).add(owner)

    active_owner = _active_bmd_owner()
    all_owners = set(owner_objects)
    if active_owner is None and len(all_owners) == 1:
        active_owner = next(iter(all_owners))

    # Split animated materials across models before texture retargeting.
    known_materials = {entry[3] for entry in entries}
    changed = _isolate_animated_materials(entries, active_owner)
    entries = [(obj, index, slot, slot.material, owner)
               for obj, index, slot, _material, owner in entries
               if slot.material is not None]
    owners = {}
    for _obj, _index, _slot, material, owner in entries:
        owners.setdefault(material, set()).add(owner)
    new_materials = {material for material in
                     {entry[3] for entry in entries} - known_materials}

    current_assignments = {}
    prompt_candidates = {}
    for obj, index, slot, material, owner in entries:
        slot_key = (obj.as_pointer(), index)
        if owner != active_owner:
            continue
        was_new = _ASSIGNMENT_CACHE.get(slot_key) != material.as_pointer()
        if not _ASSIGNMENT_CACHE_READY or not was_new:
            continue
        if suppress_prompts:
            continue
        candidates = texture_transfer_candidates(owner, material)
        if candidates:
            _forget_transfer_prompt(owner, candidates)
            prompt_candidates[(owner, material)] = candidates

    from . import bpk_preview, btp_preview, brk_preview
    animated_cache = {}
    copies = {}
    for _obj, _index, slot, material, owner in entries:
        if owner != active_owner:
            continue
        shared = len(owners.get(material, ())) > 1
        animated = animated_cache.get(material)
        if animated is None:
            animated = (btp_preview.has_animation(material)
                        or bpk_preview.has_animation(material)
                        or brk_preview.has_animation(material))
            animated_cache[material] = animated
        matched = bc.material_slots_match_owner(owner, material)
        if matched and not (animated and shared):
            continue
        target = material
        if shared:
            key = (material, owner)
            target = copies.get(key)
            if target is None:
                target = _make_assignment_copy(material, owner)
                copies[key] = target
                owners.setdefault(target, set()).add(owner)
                new_materials.add(target)
                changed = True
            if slot.material != target:
                slot.material = target
                changed = True
        if bc.retarget_material_texture_slots(owner, target):
            changed = True

    # Newly created copies with empty slots must offer the transfer dialog
    # even when the assignment cache already contains the slot.
    if not suppress_prompts:
        for _obj, _index, _slot, material, owner in entries:
            if owner != active_owner or material not in new_materials:
                continue
            if (owner, material) in prompt_candidates:
                continue
            candidates = texture_transfer_candidates(owner, material)
            if candidates:
                source_name = material.get(bc.MATERIAL_COPY_OF_PROP)
                source = (bpy.data.materials.get(str(source_name))
                          if source_name else None)
                if source is not None and (owner, source) in prompt_candidates:
                    continue
                _forget_transfer_prompt(owner, candidates)
                prompt_candidates[(owner, material)] = candidates

    for _obj, _index, slot, _material, _owner in entries:
        if slot.material is not None:
            current_assignments[(_obj.as_pointer(), _index)] = slot.material.as_pointer()

    for owner, material in prompt_candidates:
        final = material
        for _obj, _index, slot, original, entry_owner in entries:
            if entry_owner == owner and original == material:
                final = slot.material or material
                break
        _schedule_texture_transfer(owner, final,
                                   prompt_candidates[(owner, material)])

    _ASSIGNMENT_CACHE.clear()
    _ASSIGNMENT_CACHE.update(current_assignments)
    _ASSIGNMENT_CACHE_READY = True

    if not suppress_prompts:
        for owner in owner_objects:
            bc.prune_auto_texture_slots(owner)
    return changed


@bpy.app.handlers.persistent
def _flush_deferred_previews_handler(scene=None, depsgraph=None):
    """Flush preview jobs as soon as the triggering dependency graph update ends.

    TEV tree link edits queue material preview work inside BMDTevTree.update,
    which runs during depsgraph evaluation before the operator records its
    undo step.  Flushing here (outside the tree update callback) places the
    updated preview and its signature inside that undo snapshot, so Undo/Redo
    restores matching nodes instead of showing a stale preview and rebuilding
    it a second time from the cleanup timer.
    """
    if _UNDO_BUSY or _UNDO_CLEANUP_RUNNING:
        return
    if not _DEFERRED_PREVIEW_JOBS:
        return
    try:
        flush_deferred_previews(flush_editor=False)
    except Exception:
        pass


@bpy.app.handlers.persistent
def _texture_recovery_handler(scene=None, depsgraph=None):
    """Follow slot assignments; preview image swaps are ignored."""
    if _RECOVERY_UPDATING or _UNDO_BUSY:
        return
    # During playback the only node changes come from the preview handlers, and
    # texture slots cannot be edited.  Scanning every material each played
    # frame is the biggest per-frame cost of the texture recovery.
    if bc.animation_playing():
        return
    ensure_material_isolation()
    ensure_foreign_material_slots()
    key_images = None
    for material in bpy.data.materials:
        if not bc.is_bmd_material(material):
            continue
        if key_images is None:
            key_images = _image_key_map()
        signature = _recovery_signature(material, key_images)
        if signature is None:
            continue
        if _RECOVERY_SIGNATURE.get(material.name) == signature:
            continue
        _RECOVERY_SIGNATURE[material.name] = signature
        refresh_texture_recovery(material)
        refresh_uv_map_nodes(material)


def _fill_assignment_cache():
    global _ASSIGNMENT_CACHE_READY
    _ASSIGNMENT_CACHE.clear()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        for index, slot in enumerate(obj.material_slots):
            if slot.material is not None:
                _ASSIGNMENT_CACHE[(obj.as_pointer(), index)] = (
                    slot.material.as_pointer())
    _ASSIGNMENT_CACHE_READY = True


@bpy.app.handlers.persistent
def _purge_unused_material_copies(*_args):
    """Drop assignment copies left unused by a previous session."""
    for material in list(bpy.data.materials):
        if not material.get("bmd_unused_copy"):
            continue
        used = any(
            obj.type == "MESH" and any(slot.material is material
                                       for slot in obj.material_slots)
            for obj in bpy.data.objects)
        if used:
            continue
        try:
            bpy.data.materials.remove(material)
        except Exception:
            pass


@bpy.app.handlers.persistent
def _reset_transfer_cache(*_args):
    global _ASSIGNMENT_CACHE_READY, _TRANSFER_PENDING, _TRANSFER_TIMER
    global _UNDO_RESTORED, _PREVIEW_DEFERRED, _UNDO_CLEANUP_RUNNING
    _cancel_undo_cleanup()
    _DEFERRED_PREVIEW_JOBS.clear()
    _PREVIEW_DEFERRED = False
    _UNDO_CLEANUP_RUNNING = False
    _fill_assignment_cache()
    _TRANSFER_PROMPTS.clear()
    _TRANSFER_PENDING = None
    _TRANSFER_TIMER = False
    _TRANSFER_QUEUE.clear()
    _UNDO_RESTORED = False
    _SHADER_SYNC_PENDING.clear()
    _INDIRECT_SYNC_PENDING.clear()
    _SHADING_UPDATE_PENDING.clear()
    _FRONTFACE_UPDATE_PENDING.clear()
    _TEV_STAGE_UPDATE_PENDING.clear()
    _TEV_STAGE_PREVIEW_PENDING.clear()
    _TEV_REWIRE_PENDING.clear()
    _TEV_REBUILD_PENDING.clear()
    _TEV_UNDO_SYNC.clear()
    _INDIRECT_UNDO_SYNC.clear()
    _UV_LAYER_STATE.clear()
    try:
        refresh_all_uv_map_nodes(force=True)
    except Exception:
        pass


@bpy.app.handlers.persistent
def _undo_busy_pre(*_args):
    global _UNDO_BUSY, _ASSIGNMENT_CACHE_READY, _TRANSFER_PENDING, _TRANSFER_TIMER
    _cancel_undo_cleanup()
    _UNDO_BUSY = True
    # Undo restores the scene; never open a texture-transfer dialog from the
    # restored state.  Treat the next update as a fresh scan only.
    _TRANSFER_PENDING = None
    _TRANSFER_TIMER = False
    _TRANSFER_QUEUE.clear()
    _TRANSFER_PROMPTS.clear()
    _ASSIGNMENT_CACHE.clear()
    _ASSIGNMENT_CACHE_READY = False
    _SHADER_SYNC_PENDING.clear()
    _INDIRECT_SYNC_PENDING.clear()
    _SHADING_UPDATE_PENDING.clear()
    _FRONTFACE_UPDATE_PENDING.clear()
    _TEV_STAGE_UPDATE_PENDING.clear()
    _TEV_STAGE_PREVIEW_PENDING.clear()
    _TEV_REWIRE_PENDING.clear()
    _TEV_REBUILD_PENDING.clear()
    _DEFERRED_PREVIEW_JOBS.clear()
    global _PREVIEW_DEFERRED
    _PREVIEW_DEFERRED = False


def _cancel_undo_cleanup():
    global _UNDO_CLEANUP_TIMER
    try:
        if bpy.app.timers.is_registered(_run_undo_cleanup):
            bpy.app.timers.unregister(_run_undo_cleanup)
    except Exception:
        pass
    _UNDO_CLEANUP_TIMER = False


def _tag_redraw_all():
    """Refresh every editor after undo/redo changed material slots."""
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
    except Exception:
        pass


def _mark_unused_assignment_copies():
    """Mark copies that no mesh slot uses anymore."""
    used = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material is not None:
                used.add(slot.material)
    for material in bpy.data.materials:
        if not material.get(bc.MATERIAL_COPY_OF_PROP):
            continue
        if material in used:
            continue
        material["bmd_unused_copy"] = 1


def _tev_undo_material_names():
    """Materials whose preview must follow the restored undo state."""
    names = set(_TEV_UNDO_SYNC)
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != "NODE_EDITOR":
                    continue
                space = area.spaces.active
                for attr in ("node_tree", "edit_tree"):
                    tree = getattr(space, attr, None)
                    if (tree is None
                            or getattr(tree, "bl_idname", "") != "BMDTevTree"):
                        continue
                    for node in tree.nodes:
                        owner = str(node.get("bmd_material", "")
                                    or getattr(node, "material_name", ""))
                        if owner:
                            names.add(owner)
    except Exception:
        pass
    return names


def _sync_tev_previews_after_undo():
    """Rebuild generated TEV nodes from the restored MAT3 data.

    The deferred preview timer runs after Blender has recorded the undo step,
    so undo/redo restores MAT3 while the generated nodes stay in the previous
    state.  Refilling the groups and reconnecting their inputs here makes the
    preview match whichever side of the undo/redo was just restored.
    """
    for name in _tev_undo_material_names():
        material = bpy.data.materials.get(name)
        if material is None:
            _TEV_UNDO_SYNC.pop(name, None)
            continue
        current = _material_data_signature(material)
        if current is None or _TEV_UNDO_SYNC.get(name) == current:
            continue
        if _preview_matches_data(material, current):
            # The undo snapshot already restored matching preview nodes
            # (the edit updated them synchronously before the snapshot).
            _TEV_UNDO_SYNC[name] = current
            continue
        try:
            if sync_tev_preview_from_data(material, layout=True):
                _TEV_UNDO_SYNC[name] = current
        except Exception:
            pass


def _sync_indirect_previews_after_undo():
    """Rebuild the indirect branch from the restored editor state.

    The MAT3 write is deferred together with the preview, so redo restores the
    Indirect panel fields before they have been written back.  Writing them
    first puts MAT3 on the same side of the undo/redo as the panel.
    """
    for name in list(_INDIRECT_UNDO_SYNC):
        material = bpy.data.materials.get(name)
        if material is None:
            _INDIRECT_UNDO_SYNC.pop(name, None)
            continue
        current = _material_data_signature(material)
        if current is not None and _INDIRECT_UNDO_SYNC.get(name) == current:
            continue
        try:
            write_indirect_props(material)
        except Exception:
            pass
        current = _material_data_signature(material)
        if current is None:
            continue
        if _INDIRECT_UNDO_SYNC.get(name) == current:
            continue
        try:
            if update_indirect_preview(material, layout=True):
                _INDIRECT_UNDO_SYNC[name] = current
        except Exception:
            pass


def _run_undo_cleanup():
    """Finish undo/redo after the step is fully restored.

    Running data changes directly from ``undo_post`` crashed Blender, so the
    recovery handler, slot prune and redraw happen from this timer.
    """
    global _UNDO_BUSY, _UNDO_CLEANUP_RUNNING, _UNDO_CLEANUP_TIMER, _UNDO_RESTORED
    _UNDO_CLEANUP_TIMER = False
    _UNDO_CLEANUP_RUNNING = True
    try:
        _fill_assignment_cache()
        _UNDO_BUSY = False
        # Consume the undo-recovery flag here, with the restored scene, instead
        # of leaving it for the user's next material assignment.
        try:
            _texture_recovery_handler()
        except Exception:
            pass
        _UNDO_RESTORED = False
        # view_layer.update() is deferred until after the restoration passes.
        try:
            _sync_indirect_previews_after_undo()
        except Exception:
            pass
        try:
            from . import tev_graph as _tev_graph
            _tev_graph.reconcile_all_matrix_nodes(undo=True)
        except Exception:
            pass
        try:
            _sync_tev_previews_after_undo()
        except Exception:
            pass
        # The restored materials are retargeted now, so auto-created slots that
        # are not named by any material can be removed immediately.
        for owner in bpy.data.objects:
            if owner.type in {"ARMATURE", "MESH"}:
                try:
                    bc.prune_auto_texture_slots(owner)
                except Exception:
                    pass
        _mark_unused_assignment_copies()
    finally:
        _UNDO_CLEANUP_RUNNING = False
        _UNDO_BUSY = False
        _UNDO_RESTORED = False
        _tag_redraw_all()
    return None


@bpy.app.handlers.persistent
def _undo_cleanup_auto_slots(*_args):
    """Drop empty assignment slots that no material uses after undo/redo."""
    global _UNDO_RESTORED, _UNDO_CLEANUP_TIMER
    _UNDO_RESTORED = True
    if _UNDO_CLEANUP_TIMER:
        return
    _UNDO_CLEANUP_TIMER = True
    try:
        bpy.app.timers.register(_run_undo_cleanup, first_interval=0.2)
    except Exception:
        _UNDO_CLEANUP_TIMER = False
        global _UNDO_BUSY
        _UNDO_BUSY = False


def _migrate_material_defaults(material):
    """Add reset values missing from snapshots saved by older builds."""
    data = material_data(material)
    if data is None:
        return False
    _shader_defaults(material, data)
    return True


def sync_material_property_groups():
    """Populate the Blend/Alpha Compare groups on materials saved before them."""
    for material in bpy.data.materials:
        try:
            if not bc.is_bmd_material(material):
                continue
            if not _panel_synced(material, PANEL_SYNC_BLEND):
                sync_blend_properties(material)
            if not _panel_synced(material, PANEL_SYNC_ALPHA):
                sync_alpha_compare_properties(material)
            if not _panel_synced(material, PANEL_SYNC_DEPTH):
                sync_depth_properties(material)
            if not _panel_synced(material, PANEL_SYNC_DITHER):
                sync_dither_properties(material)
            if not _panel_synced(material, PANEL_SYNC_FOG):
                sync_fog_properties(material)
            if not _panel_synced(material, PANEL_SYNC_NBT):
                sync_nbt_properties(material)
            if not _panel_synced(material, PANEL_SYNC_COLOR_CHANNELS):
                sync_color_channel_properties(material)
            if not _panel_synced(material, PANEL_SYNC_AMBIENT):
                sync_ambient_properties(material)
            if not _panel_synced(material, PANEL_SYNC_LIGHTS):
                sync_light_properties(material)
            if (not _panel_synced(material, PANEL_SYNC_INDIRECT)
                    or not _panel_synced(
                        material, PANEL_SYNC_INDIRECT_TEXCOORD)):
                # Scenes saved with the old Tex Coord EnumProperty (or before
                # the Indirect tab existed) have no editor state; build it
                # from MAT3 once.
                sync_indirect_properties(material)
                ensure_indirect_defaults(material)
            else:
                data = material_data(material)
                if (data is not None
                        and not _indirect_valid(_indirect_info(data))):
                    sync_indirect_properties(material)
                    ensure_indirect_defaults(material)
                    if not refresh_material_preview(material):
                        update_indirect_preview(material)
            _migrate_material_defaults(material)
            apply_material_dither(material)
        except Exception:
            pass


@bpy.app.handlers.persistent
def _sync_material_property_groups(*_args):
    sync_material_property_groups()


def install_texture_recovery():
    handlers = bpy.app.handlers.depsgraph_update_post
    if _texture_recovery_handler not in handlers:
        handlers.append(_texture_recovery_handler)
    if _flush_deferred_previews_handler not in handlers:
        handlers.append(_flush_deferred_previews_handler)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre not in handlers:
            handlers.append(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_cleanup_auto_slots not in handlers:
            handlers.append(_undo_cleanup_auto_slots)
    if _reset_transfer_cache not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_reset_transfer_cache)
    if _purge_unused_material_copies not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_purge_unused_material_copies)
    if _sync_material_property_groups not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_sync_material_property_groups)
    # Enabling the add-on while Blender is still loading a file exposes
    # ``bpy.data`` as ``_RestrictData``.  The registered load_post handlers
    # perform these scans once the data is available.
    try:
        bpy.data.materials
        bpy.data.objects
    except AttributeError:
        pass
    else:
        sync_material_property_groups()
        _reset_transfer_cache()
    _RECOVERY_SIGNATURE.clear()
    try:
        if not bpy.app.timers.is_registered(_uv_layer_watch_tick):
            bpy.app.timers.register(_uv_layer_watch_tick,
                                    first_interval=0.25, persistent=True)
    except Exception:
        pass


def uninstall_texture_recovery():
    _SHADER_SYNC_PENDING.clear()
    _INDIRECT_SYNC_PENDING.clear()
    _SHADING_UPDATE_PENDING.clear()
    _FRONTFACE_UPDATE_PENDING.clear()
    _TEV_STAGE_UPDATE_PENDING.clear()
    _TEV_STAGE_PREVIEW_PENDING.clear()
    _TEV_REWIRE_PENDING.clear()
    _TEV_REBUILD_PENDING.clear()
    _TEV_UNDO_SYNC.clear()
    _INDIRECT_UNDO_SYNC.clear()
    handlers = bpy.app.handlers.depsgraph_update_post
    if _texture_recovery_handler in handlers:
        handlers.remove(_texture_recovery_handler)
    if _flush_deferred_previews_handler in handlers:
        handlers.remove(_flush_deferred_previews_handler)
    for handlers in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if _undo_busy_pre in handlers:
            handlers.remove(_undo_busy_pre)
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_cleanup_auto_slots in handlers:
            handlers.remove(_undo_cleanup_auto_slots)
    if _reset_transfer_cache in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reset_transfer_cache)
    if _purge_unused_material_copies in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_purge_unused_material_copies)
    if _sync_material_property_groups in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_sync_material_property_groups)
    _cancel_undo_cleanup()
    _RECOVERY_SIGNATURE.clear()
    _UV_LAYER_STATE.clear()
    try:
        if bpy.app.timers.is_registered(_uv_layer_watch_tick):
            bpy.app.timers.unregister(_uv_layer_watch_tick)
    except Exception:
        pass


def _indirect_exponent(value):
    """Sign-extend the 5-bit indirect matrix exponent stored in a byte."""
    value = int(value) & 0x1F
    return value - 32 if value >= 16 else value


def _indirect_stages(data):
    """Active indirect texture stages from the material's IND block.

    The block keeps one indirect entry per TEV stage (16 of them) and an
    entry is only active when it names an indirect matrix in offset (1-3),
    S-scale (5-7) or T-scale (9-11) mode.  The entry itself stores a small
    indirect-stage slot, the texture format, the bias and the raw matrix id;
    the texcoord/texture pair used for the lookup lives in
    ``indTexOrder[slot]``.
    """
    raw = data.get("indirect")
    if not raw:
        return []
    try:
        blob = bytes.fromhex(raw)
    except (TypeError, ValueError):
        return []
    if len(blob) < 0x138 or not blob[0]:
        return []
    stage_count = max(0, min(4, int(blob[1])))
    if not stage_count:
        return []
    orders = [(blob[4 + 4 * i], blob[5 + 4 * i]) for i in range(4)]
    scales = [(blob[0x68 + 4 * i], blob[0x69 + 4 * i]) for i in range(4)]
    matrices = []
    for index in range(3):
        offset = 0x14 + 28 * index
        matrices.append((struct.unpack_from(">6f", blob, offset),
                         _indirect_exponent(blob[offset + 24])))

    stages = []
    for tev_stage in range(16):
        offset = 0x78 + 12 * tev_stage
        if offset + 4 > len(blob):
            break
        slot, tex_format, bias, matrix = blob[offset:offset + 4]
        if not bc.indirect_matrix_is_active(matrix) or slot >= stage_count:
            continue
        matrix_slot = bc.indirect_matrix_slot(matrix, 1)
        matrix_mode = bc.indirect_matrix_mode(matrix)
        texcoord, texmap = orders[slot]
        if texcoord == 0xFF or texmap == 0xFF:
            continue
        values, exponent = matrices[matrix_slot - 1]
        stages.append({
            "tev_stage": tev_stage,
            "stage_slot": int(slot),
            "format": int(tex_format),
            "bias": int(bias),
            "matrix": int(matrix_slot),
            "matrix_id": int(matrix),
            "matrix_mode": matrix_mode,
            "texcoord": int(texcoord),
            "texmap": int(texmap),
            "scale_s": int(scales[slot][0]),
            "scale_t": int(scales[slot][1]),
            "wrap_s": int(blob[offset + 4]),
            "wrap_t": int(blob[offset + 5]),
            "add_prev": bool(blob[offset + 6]),
            "utc_lod": bool(blob[offset + 7]),
            "alpha_sel": int(blob[offset + 8]),
            "ind_matrix": tuple(float(value) for value in values),
            "exponent": int(exponent),
        })
    return stages


def _indirect_preview_entries(data):
    """Active indirect entries that can feed a texture-sampling TEV stage."""
    try:
        stages = dict(_used_stages(data or {}))
    except Exception:
        return []
    orders = (data or {}).get("tevOrder") or []
    result = []
    for entry in _indirect_stages(data or {}):
        if not _indirect_entry_active(entry):
            continue
        try:
            tev_stage = int(entry.get("tev_stage", -1))
            slot = int(entry.get("texmap", -1))
            texcoord = int(entry.get("texcoord", -1))
        except (TypeError, ValueError):
            continue
        if not (0 <= slot < 8 and 0 <= texcoord < 8):
            continue
        stage = stages.get(tev_stage)
        if stage is None or not _stage_uses_texture(stage):
            continue
        if (tev_stage >= len(orders) or not orders[tev_stage]
                or len(orders[tev_stage]) < 2):
            continue
        try:
            order_texcoord = int(orders[tev_stage][0])
            order_slot = int(orders[tev_stage][1])
        except (TypeError, ValueError):
            continue
        if not (0 <= order_texcoord < 8 and 0 <= order_slot < 8):
            continue
        result.append(entry)
    return result


_INDIRECT_CHAIN_TYPES = {"MATH", "VECT_MATH", "SEPARATE_COLOR", "COMBXYZ",
                         "VALUE", "GROUP"}
_INDIRECT_TEXGEN_KEY = "bmd_indirect_texgen_key"


def _indirect_texgen_key(info, texcoord):
    """Identity of the texgen chain already attached to a map texture."""
    index = info.get("matrix_index")
    return repr((
        int(info.get("source", 0) or 0),
        int(info.get("uv_index", 0) or 0),
        info.get("gen_type"),
        -1 if index is None else int(index),
        bool(info.get("matrix_post")),
        int(texcoord),
    ))


def _remove_indirect_stage_chain(tree, stage_id):
    """Remove only the offset math chain belonging to one TEV stage."""
    stage_id = int(stage_id)
    roots = []
    for node in tree.nodes:
        if node.type != "COMBXYZ" or node.get(ANIM_PROP) != "indirect":
            continue
        try:
            if int(node.get("bmd_indirect_stage", -1)) == stage_id:
                roots.append(node.name)
        except (TypeError, ValueError):
            continue
    removed = False
    for name in roots:
        root = tree.nodes.get(name)
        if root is None:
            continue
        branch = {}
        queue = [root]
        while queue:
            node = queue.pop()
            marker = node.as_pointer()
            if marker in branch:
                continue
            branch[marker] = node
            for socket in node.inputs:
                for link in socket.links:
                    source = link.from_node
                    if source.get(ANIM_PROP) != "indirect":
                        continue
                    try:
                        if int(source.get("bmd_indirect_stage", -1)) != stage_id:
                            continue
                    except (TypeError, ValueError):
                        continue
                    if source.type not in _INDIRECT_CHAIN_TYPES:
                        continue
                    queue.append(source)
        for node in branch.values():
            try:
                tree.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                pass
        removed = True
    return removed


def _group_indirect_offsets(desired, offsets):
    """Group offsets by target sampling context, honoring Add Previous.

    Each indirect stage either starts a fresh offset chain or adds to the
    chain of its target context.  ``Add Previous`` is the bit that decides
    which one happens.  Older callers use the texture slot as target key.
    """
    by_target = {}
    ordered = sorted(
        desired,
        key=lambda item: (int(item["info"].get("stage_slot", 0)),
                          int(item["stage"])))
    for entry in ordered:
        offset = offsets.get(entry["stage"])
        if offset is None:
            continue
        target = entry.get("target_key", entry.get("target_slot"))
        if entry["info"].get("add_prev") and by_target.get(target):
            by_target[target].append(offset)
        else:
            by_target[target] = [offset]
    return by_target


def _combine_indirect_offsets(tree, slot, offsets, location):
    """Add the offsets of several TEV stages that share one texture slot.

    The combination nodes keep stable names, so adding a stage only touches
    the newly required Vector Math node instead of rebuilding the branch.
    """
    if len(offsets) == 1:
        return offsets[0]
    slot = int(slot)
    accumulated = offsets[0]
    for index, offset in enumerate(offsets[1:]):
        name = (f"bmd_indirect_combine{slot}" if index == 0
                else f"bmd_indirect_combine{slot}_{index}")
        node = tree.nodes.get(name)
        if node is None or node.type != "VECT_MATH" or node.operation != "ADD":
            if node is not None:
                tree.nodes.remove(node)
            node = tree.nodes.new("ShaderNodeVectorMath")
            _hide_node_options(node)
            node.operation = "ADD"
            node.name = name
        node.location = location
        node[ANIM_PROP] = "indirect"
        node["bmd_indirect_slot"] = slot
        for socket, value in ((node.inputs[0], accumulated),
                              (node.inputs[1], offset)):
            current = (socket.links[0].from_socket
                       if socket.is_linked else None)
            if current == value:
                continue
            for link in list(socket.links):
                tree.links.remove(link)
            tree.links.new(value, socket)
        accumulated = node.outputs["Vector"]
    return accumulated


def _texture_has_indirect_feed(node):
    socket = node.inputs.get("Vector") if node is not None else None
    if socket is None or not socket.is_linked:
        return False
    return socket.links[0].from_node.name.startswith("bmd_indirect_uv")


def _indirect_matrix_group_name(material, matrix_index):
    owner = material.name if material is not None else "Material"
    return f"BMD indMtx {max(0, int(matrix_index) - 1)} {owner}"


def _build_indirect_matrix_group_nodes(group):
    """Create the stable internal math of one ``indMtx N`` group."""
    group.nodes.clear()
    node_in = group.nodes.new("NodeGroupInput")
    node_in.name = "Input"
    node_out = group.nodes.new("NodeGroupOutput")
    node_out.name = "Output"
    for row in (0, 1):
        mul_s = group.nodes.new("ShaderNodeMath")
        _hide_node_options(mul_s)
        mul_s.operation = "MULTIPLY"
        mul_s.name = f"bmd_indmtx_r{row}_s"
        mul_s.label = f"M{row}0 * S"
        mul_t = group.nodes.new("ShaderNodeMath")
        _hide_node_options(mul_t)
        mul_t.operation = "MULTIPLY"
        mul_t.name = f"bmd_indmtx_r{row}_t"
        mul_t.label = f"M{row}1 * T"
        sum_node = group.nodes.new("ShaderNodeMath")
        _hide_node_options(sum_node)
        sum_node.operation = "ADD"
        sum_node.name = f"bmd_indmtx_r{row}_sum"
        out_node = group.nodes.new("ShaderNodeMath")
        _hide_node_options(out_node)
        out_node.operation = "ADD"
        out_node.name = f"bmd_indmtx_r{row}_out"
        out_node.label = f"M{row}2 offset"
        group.links.new(node_in.outputs["S"], mul_s.inputs[0])
        group.links.new(node_in.outputs["T"], mul_t.inputs[0])
        group.links.new(mul_s.outputs[0], sum_node.inputs[0])
        group.links.new(mul_t.outputs[0], sum_node.inputs[1])
        group.links.new(sum_node.outputs[0], out_node.inputs[0])
    combine = group.nodes.new("ShaderNodeCombineXYZ")
    combine.name = "bmd_indmtx_combine"
    combine.label = "Combine XYZ"
    combine.inputs["Z"].default_value = 0.0
    group.links.new(group.nodes["bmd_indmtx_r0_out"].outputs[0],
                    combine.inputs["X"])
    group.links.new(group.nodes["bmd_indmtx_r1_out"].outputs[0],
                    combine.inputs["Y"])
    group.links.new(combine.outputs["Vector"], node_out.inputs["Vector"])
    _layout_tree(group)
    _hide_group_options(group)


def _update_indirect_matrix_group(group, values, scale):
    """Update only the coefficients of an existing ``indMtx N`` group."""
    changed = False
    for row in (0, 1):
        for term, role in ((0, "s"), (1, "t")):
            node = group.nodes.get(f"bmd_indmtx_r{row}_{role}")
            if node is None or len(node.inputs) < 2:
                continue
            value = float(values[row * 3 + term]) * scale
            if abs(float(node.inputs[1].default_value) - value) > 1e-9:
                node.inputs[1].default_value = value
                changed = True
        out_node = group.nodes.get(f"bmd_indmtx_r{row}_out")
        if out_node is not None and len(out_node.inputs) > 1:
            value = float(values[row * 3 + 2]) * scale
            if abs(float(out_node.inputs[1].default_value) - value) > 1e-9:
                out_node.inputs[1].default_value = value
                changed = True
    return changed


def _sync_indirect_matrix_group_interface(group):
    """Keep only S/T float inputs and one Vector output on an indMtx group."""
    interface = getattr(group, "interface", None)
    if interface is None:
        return
    for item in list(interface.items_tree):
        in_out = getattr(item, "in_out", None)
        item_name = getattr(item, "name", "")
        if in_out == "OUTPUT" and item_name != "Vector":
            try:
                interface.remove(item)
            except Exception:
                pass
    existing = {item.name for item in interface.items_tree
                if getattr(item, "in_out", None) == "OUTPUT"}
    if "Vector" not in existing:
        interface.new_socket("Vector", in_out="OUTPUT",
                             socket_type="NodeSocketVector")


def _ensure_indirect_matrix_group(material, matrix_index, info):
    """Return the material-local ``indMtx N`` group and refresh its math.

    The group datablock and its node instances are preserved across matrix
    edits; only the coefficient constants inside the group are changed.
    """
    matrix_index = max(1, min(3, int(matrix_index or 1)))
    values = info.get("ind_matrix") or (0.5, 0.0, 0.0, 0.0, 0.5, 0.0)
    try:
        scale = float(2.0 ** int(info.get("exponent", 0) or 0))
    except (TypeError, ValueError):
        scale = 1.0
    owner = material.name if material is not None else "Material"
    name = _indirect_matrix_group_name(material, matrix_index)
    signature = ("indirect_matrix_vector", matrix_index)
    group, rebuilt = _reset_node_group(
        name, owner, signature,
        [("S", "NodeSocketFloat"), ("T", "NodeSocketFloat")],
        [("Vector", "NodeSocketVector")])
    _sync_indirect_matrix_group_interface(group)
    if (rebuilt or group.nodes.get("bmd_indmtx_r0_s") is None
            or group.nodes.get("bmd_indmtx_combine") is None):
        _build_indirect_matrix_group_nodes(group)
    _update_indirect_matrix_group(group, values, scale)
    try:
        group.update_tag()
    except Exception:
        pass
    return group


def _attach_indirect_offset(material, node, slot, info, offset, unit_scale,
                            indirect_slot=None):
    """Feed *offset* into a texture's UV add node, touching only the delta."""
    tree = node.id_data
    slot_id = int(slot if indirect_slot is None else indirect_slot)
    add = tree.nodes.get(f"bmd_indirect_uv{slot_id}")
    linked_to_add = (node.inputs["Vector"].is_linked
                     and node.inputs["Vector"].links[0].from_node == add)
    if (add is not None and add.type == "VECT_MATH" and add.operation == "ADD"
            and add.inputs[0].is_linked and linked_to_add):
        add[ANIM_PROP] = "indirect"
        add["bmd_indirect_slot"] = int(slot_id)
        add["bmd_indirect_chain_slot"] = int(slot)
        add.location = (node.location.x - 780.0, node.location.y - 320.0)
        _link(tree, add.inputs[1], offset)
        return
    _attach_texgen(material, node, slot, info, offset, unit_scale,
                   indirect_slot=slot_id)


def _indirect_coord_source(target_node):
    """Current sampling coordinate vector feeding a target texture node.

    When an indirect UV Add node is already attached, its first input is the
    unmodified texgen/mapping coordinate; otherwise the texture's Vector link
    is that coordinate.  Returned as a socket or a constant (x, y, z) tuple.
    """
    socket = (target_node.inputs.get("Vector")
              if target_node is not None else None)
    if socket is None:
        return (0.0, 0.0, 0.0)
    if not socket.is_linked:
        try:
            return tuple(float(value) for value in socket.default_value)
        except Exception:
            return (0.0, 0.0, 0.0)
    source_node = socket.links[0].from_node
    if (source_node.type == "VECT_MATH" and source_node.operation == "ADD"
            and source_node.name.startswith("bmd_indirect_uv")):
        add = source_node
        if add.inputs[0].is_linked:
            return add.inputs[0].links[0].from_socket
        try:
            return tuple(float(value) for value in add.inputs[0].default_value)
        except Exception:
            return (0.0, 0.0, 0.0)
    return socket.links[0].from_socket


def _indirect_offset(tree, texture_node, slot, info, location,
                     color_slot=None, target_node=None):
    """Create or refresh the offset chain of one GX indirect lookup.

    The sampled texel is biased and, in Offset mode, multiplied by the 2x3
    indirect matrix (which is already scaled by the stored exponent) before
    being added to the TEV texcoord.  GX offsets are expressed in fixed-point
    texture units of the target texcoord's texture scale (its width/height),
    with T pointing down; the preview multiplies by 255/size and negates T
    because its target UV is already V-flipped into Blender's V-up space.
    In S/T scale modes the matrix coefficients are ignored: the sampled S or
    T value (times the matrix exponent) scales both texture coordinates.
    For the 8-bit indirect format GX reads the texture as
    ``(A, B, G) = (S, T, U)``; the smaller formats read ``(R, A, B)``.

    Every part of the chain lives in a stable ``bmd_it{stage}_{role}`` node.
    Existing nodes are reused and only their inputs/constants are refreshed;
    the few nodes a changed setting no longer needs are removed one by one.
    """
    stage_id = int(info["tev_stage"])
    prefix = f"bmd_it{stage_id}_"
    used = set()

    def tag(node, role):
        node.name = prefix + role
        node[ANIM_PROP] = "indirect"
        node["bmd_indirect_stage"] = stage_id
        used.add(role)
        return node

    def bind(socket, value):
        if value is None:
            if socket.is_linked:
                for link in list(socket.links):
                    tree.links.remove(link)
            socket.default_value = 0.0
            return
        if isinstance(value, (int, float)):
            if socket.is_linked:
                for link in list(socket.links):
                    tree.links.remove(link)
            socket.default_value = float(value)
            return
        if socket.is_linked and socket.links[0].from_socket == value:
            return
        for link in list(socket.links):
            tree.links.remove(link)
        tree.links.new(value, socket)

    def ensure_math(role, operation, first, second, location, label=None):
        name = prefix + role
        node = tree.nodes.get(name)
        if node is not None and (node.type != "MATH"
                                 or node.operation != operation):
            tree.nodes.remove(node)
            node = None
        if node is None:
            node = _new_math(tree, operation, first, second, location)
        node.location = location
        if label:
            node.label = label
        bind(node.inputs[0], first)
        bind(node.inputs[1], second)
        tag(node, role)
        return node.outputs[0]

    def bind_vec(socket, value):
        if value is None:
            value = (0.0, 0.0, 0.0)
        if isinstance(value, (tuple, list)):
            if socket.is_linked:
                for link in list(socket.links):
                    tree.links.remove(link)
            try:
                socket.default_value = tuple(
                    float(item) for item in value[:3])
            except Exception:
                pass
            return
        if socket.is_linked and socket.links[0].from_socket == value:
            return
        for link in list(socket.links):
            tree.links.remove(link)
        tree.links.new(value, socket)

    def ensure_vmath(role, operation, first, second, location, label=None):
        name = prefix + role
        node = tree.nodes.get(name)
        if node is not None and (node.type != "VECT_MATH"
                                 or node.operation != operation):
            tree.nodes.remove(node)
            node = None
        if node is None:
            node = tree.nodes.new("ShaderNodeVectorMath")
            _hide_node_options(node)
            node.operation = operation
        node.location = location
        if label:
            node.label = label
        bind_vec(node.inputs[0], first)
        bind_vec(node.inputs[1], second)
        tag(node, role)
        return node.outputs["Vector"]

    def ensure_combine(role, location, x_value, y_value, z_value,
                       label=None):
        name = prefix + role
        node = tree.nodes.get(name)
        if node is not None and node.type != "COMBXYZ":
            tree.nodes.remove(node)
            node = None
        if node is None:
            node = tree.nodes.new("ShaderNodeCombineXYZ")
            _hide_node_options(node)
        node.location = location
        if label:
            node.label = label
        bind(node.inputs["X"], x_value)
        bind(node.inputs["Y"], y_value)
        bind(node.inputs["Z"], z_value)
        tag(node, role)
        return node.outputs["Vector"]

    def ensure_separate():
        name = prefix + "sep"
        node = tree.nodes.get(name)
        if node is not None and node.type != "SEPARATE_COLOR":
            tree.nodes.remove(node)
            node = None
        if node is None:
            node = tree.nodes.new("ShaderNodeSeparateColor")
            _hide_node_options(node)
        node.location = location
        bind(node.inputs["Color"],
             _texture_color(tree, texture_node,
                            slot if color_slot is None else color_slot))
        tag(node, "sep")
        return node

    if "matrix_mode" in info:
        mode = bc.normalize_indirect_matrix_mode(info.get("matrix_mode"))
    else:
        mode = bc.indirect_matrix_mode(info.get("matrix_id", 1))
    values = info.get("ind_matrix") or (0.5, 0.0, 0.0, 0.0, 0.5, 0.0)
    if mode == "S":
        # S/T modes ignore the matrix coefficients; the channel named by the
        # mode supplies the scale factor.
        use_s, use_t = True, False
    elif mode == "T":
        use_s, use_t = False, True
    else:
        use_s = abs(values[0]) >= 1e-9 or abs(values[3]) >= 1e-9
        use_t = abs(values[1]) >= 1e-9 or abs(values[4]) >= 1e-9

    tex_format = int(info.get("format", 0) or 0)
    # IndTexBiasSel subtracts 0.5 from the sampled coordinates for every
    # precision format; the smaller formats only change channel packing.
    center = 0.5
    s_raw = t_raw = None
    if tex_format == 0:                     # GX_ITF_8: (A, B, G) = S, T, U
        if use_s and texture_node is not None:
            s_raw = texture_node.outputs["Alpha"]
        if use_t and texture_node is not None:
            t_raw = ensure_separate().outputs["Blue"]
    else:                                   # GX_ITF_5/4/3: (R, A, B)
        if use_t and texture_node is not None:
            t_raw = texture_node.outputs["Alpha"]
        if use_s and texture_node is not None:
            s_raw = ensure_separate().outputs["Red"]

    bias = int(info.get("bias", 0) or 0)
    x = location[0] + 200.0
    y = location[1]
    if center and use_s and bias & 1:       # S
        s_raw = ensure_math("bias_s", "SUBTRACT", s_raw, center, (x, y),
                            label="Bias S")
    if center and use_t and bias & 2:       # T
        t_raw = ensure_math("bias_t", "SUBTRACT", t_raw, center,
                            (x, y - 120.0), label="Bias T")

    def scale_sample(socket, value, y_offset, axis):
        try:
            exponent = max(0, min(8, int(value)))
        except (TypeError, ValueError):
            exponent = 0
        factor = float(1 << exponent)
        if factor == 1.0:
            return socket
        return ensure_math(f"scale_{axis}", "MULTIPLY", socket, factor,
                           (x, y + y_offset))

    def wrap_sample(socket, mode, y_offset, axis):
        try:
            mode = max(0, min(6, int(mode)))
        except (TypeError, ValueError):
            mode = 0
        if mode in (0, 1):
            return socket
        if mode == 6:
            return 0.0
        period = 1.0 / (1 << (mode - 1))
        scaled = ensure_math(f"wrap_{axis}_mul", "MULTIPLY", socket,
                             1.0 / period, (x + 180.0, y + y_offset))
        wrapped = ensure_math(f"wrap_{axis}_frac", "FRACT", scaled, 0.0,
                              (x + 360.0, y + y_offset))
        return ensure_math(f"wrap_{axis}_out", "MULTIPLY", wrapped, period,
                           (x + 540.0, y + y_offset))

    if use_s:
        s_raw = scale_sample(s_raw, info.get("scale_s", 0), 80.0, "s")
        s_raw = wrap_sample(s_raw, info.get("wrap_s", 0), 40.0, "s")
    if use_t:
        t_raw = scale_sample(t_raw, info.get("scale_t", 0), -40.0, "t")
        t_raw = wrap_sample(t_raw, info.get("wrap_t", 0), -80.0, "t")

    def finish(result):
        # Remove only the parts of this stage that the new settings dropped.
        # The bump-alpha raster chain shares the bmd_it{stage}_ prefix but is
        # owned by the TEV raster inputs, not by the indirect lookup math.
        leftovers = []
        for node in tree.nodes:
            if not node.name.startswith(prefix):
                continue
            if node.name[len(prefix):] in used:
                continue
            if node.name.startswith(prefix + "bump"):
                continue
            leftovers.append(node.name)
        for name in leftovers:
            node = tree.nodes.get(name)
            if node is not None:
                try:
                    tree.nodes.remove(node)
                except (ReferenceError, RuntimeError):
                    pass
        return result

    if mode in ("S", "T"):
        sample_socket = s_raw if mode == "S" else t_raw
        try:
            exponent = max(-16, min(15, int(info.get("exponent", 0) or 0)))
        except (TypeError, ValueError):
            exponent = 0
        # GX multiplies the wrapped texcoord by (sample_byte / 256) * 2^exp.
        # Preview samples are normalized byte / 255, hence the 255/256 term.
        factor = (2.0 ** exponent) * (255.0 / 256.0)
        k_socket = ensure_math(
            "sample_k", "MULTIPLY",
            sample_socket if sample_socket is not None else 0.0,
            factor, (x + 700.0, y - 80.0), label="Scale Factor")
        # The sampled scale multiplies both coordinates.  Blender's UV V axis
        # is flipped against GX T, so scaling T about 0 becomes scaling V
        # about the top edge: offset = (u * k, (v - 1) * k, 0).
        source = _indirect_coord_source(target_node)
        sub = ensure_vmath("uv_sub", "SUBTRACT", source, (0.0, 1.0, 0.0),
                           (x + 860.0, y - 200.0), label="GX V flip")
        axes = ensure_combine("uv_k", (x + 860.0, y - 320.0),
                              k_socket, k_socket, 0.0,
                              label="Scale XY")
        offset_socket = ensure_vmath(
            "uv_mul", "MULTIPLY", sub, axes,
            (x + 1040.0, y - 200.0), label="Scale UV")
        return finish(offset_socket)

    # Matrix math lives in a reusable ``indMtx N`` node group.  Editing the
    # indirect matrix only updates the constants inside that group; neither
    # the group datablock nor its Group node is recreated.
    matrix_index = int(info.get("matrix", 1) or 1)
    material = tree.id_data if isinstance(tree.id_data, bpy.types.Material) \
        else material_for_node(texture_node)
    matrix_group = _ensure_indirect_matrix_group(
        material, matrix_index, info)
    matrix_name = prefix + "mtx"
    matrix_node = tree.nodes.get(matrix_name)
    if matrix_node is not None and matrix_node.type != "GROUP":
        tree.nodes.remove(matrix_node)
        matrix_node = None
    if matrix_node is None:
        matrix_node = tree.nodes.new("ShaderNodeGroup")
        matrix_node.name = matrix_name
        _hide_node_options(matrix_node)
    matrix_node.node_tree = matrix_group
    matrix_node.label = f"indMtx {max(0, matrix_index - 1)}"
    matrix_node["bmd_indirect_matrix"] = matrix_index
    matrix_node.location = (x + 700.0, y - 80.0)
    try:
        matrix_node.width = 140.0
    except Exception:
        pass
    bind(matrix_node.inputs["S"], s_raw)
    bind(matrix_node.inputs["T"], t_raw)
    tag(matrix_node, "mtx")

    # GX applies the offset in the target texcoord's fixed-point units: the
    # stored matrix is in 1/1024 units and divided by the target texture size
    # (the texcoord scale) after the exponent.  In normalized UV that is
    # ``matrix * 2^exponent * (sampled_byte - 128) / size``.  Preview samples
    # are normalized (byte / 255), so apply 255/size.  T is negated because
    # GX's T axis points down while the Blender UV it is added to is V-up.
    target_image = (getattr(target_node, "image", None)
                    if target_node is not None else None)
    width = height = 0
    if target_image is not None:
        try:
            width, height = (int(value) for value in target_image.size)
        except (TypeError, ValueError):
            width = height = 0
    scale_x = (255.0 / width) if width > 0 else 1.0
    scale_y = -(255.0 / height) if height > 0 else -1.0
    scale_name = prefix + "offset_scale"
    scale_node = tree.nodes.get(scale_name)
    if (scale_node is not None and (scale_node.type != "VECT_MATH"
                                    or scale_node.operation != "MULTIPLY")):
        tree.nodes.remove(scale_node)
        scale_node = None
    if scale_node is None:
        scale_node = tree.nodes.new("ShaderNodeVectorMath")
        _hide_node_options(scale_node)
        scale_node.operation = "MULTIPLY"
        scale_node.label = "GX offset scale"
        scale_node.location = (x + 860.0, y - 80.0)
    for link in list(scale_node.inputs[0].links):
        tree.links.remove(link)
    tree.links.new(matrix_node.outputs["Vector"], scale_node.inputs[0])
    scale_node.inputs[1].default_value = (scale_x, scale_y, 1.0)
    tag(scale_node, "offset_scale")

    return finish(scale_node.outputs["Vector"])


def _uv_node(tree, material, index, slot=None):
    """UV Map node dedicated to one texture slot (never shared)."""
    name = f"bmd_uv_tex{slot}" if slot is not None else "bmd_uv_tex"
    node = tree.nodes.get(name)
    if node is not None and node.type != "UVMAP":
        tree.nodes.remove(node)
        node = None
    if node is None:
        node = tree.nodes.new("ShaderNodeUVMap")
        node.name = name
        try:
            node["bmd_tex_slot"] = int(slot) if slot is not None else -1
        except (TypeError, ValueError):
            node["bmd_tex_slot"] = -1
    node["bmd_uv_index"] = int(index)
    node.uv_map = bc.uv_layer_name(material, index)
    return node


def _texmtx_srt(matrix):
    """Mapping node parameters for a MAT3 texture matrix SRT.

    The game transforms GX texture coordinates as
    ``out = R * S * (uv - origin) + origin + translation`` with V=0 at the top
    of the texture.  Blender UVs are V-flipped and the Mapping node evaluates
    ``out = R * S * uv + location``, so the SRT is conjugated with the flip:
    the pivot and the V translation move to the other side and the rotation
    direction reverses.
    """
    origin = matrix.get("center") or [0.5, 0.5, 0.5]
    scale = matrix.get("scale") or [1.0, 1.0]
    rotation = float(matrix.get("rotation") or 0) * math.pi / 32768.0
    translation = matrix.get("translation") or [0.0, 0.0]
    ox = float(origin[0])
    oy = 1.0 - float(origin[1])
    sx = float(scale[0])
    sy = float(scale[1])
    tx = float(translation[0])
    ty = -float(translation[1])
    c, s = math.cos(rotation), math.sin(rotation)
    # R(-rotation) * S * origin, the part the pivot has to cancel out.
    px = c * sx * ox + s * sy * oy
    py = -s * sx * ox + c * sy * oy
    return ((tx + ox - px, ty + oy - py), -rotation, (sx, sy))


def _matrix_is_identity(matrix):
    """True when a texture matrix would leave the UVs unchanged."""
    location, rotation, scale = _texmtx_srt(matrix)
    return (abs(location[0]) < 1e-6 and abs(location[1]) < 1e-6
            and abs(scale[0] - 1.0) < 1e-6
            and abs(scale[1] - 1.0) < 1e-6
            and abs(rotation) < 1e-6)


def _btk_node(tree, slot, info):
    """External Mapping for a UV texture-coordinate slot."""
    matrix = info.get("matrix")
    name = f"bmd_btk_tex{slot}"
    if matrix is None:
        stale = tree.nodes.get(name)
        if stale is not None:
            tree.nodes.remove(stale)
        return None
    identity = _matrix_is_identity(matrix)
    node = tree.nodes.get(name)
    if identity:
        # No Mapping is needed for an identity transform.  Remove the node
        # left by the previous matrix instead of keeping a dead identity node.
        if node is not None:
            tree.nodes.remove(node)
        return None
    if node is not None and node.type != "MAPPING":
        tree.nodes.remove(node)
        node = None
    if node is None:
        node = tree.nodes.new("ShaderNodeMapping")
        _hide_node_options(node)
        node.name = name
    # The same slot can be sampled with another texcoord/matrix later, so an
    # existing Mapping must be rewired to the new values instead of reused
    # with the previous matrix (otherwise the preview keeps the old scale).
    node.label = f"texMtx {_matrix_label(info)}"
    _collapse_node(node, 100.0)
    node[ANIM_PROP] = ANIM_BTK
    node["bmd_anim_component"] = "srt"
    _tag_btk(node, slot, info)
    node.vector_type = "POINT"
    _set_mapping_values(node, _texmtx_srt(matrix))
    return node


def _set_mapping_values(node, values):
    location, rotation, scale = values
    changed = False
    for name, value in (
            ("Location", (location[0], location[1], 0.0)),
            ("Rotation", (0.0, 0.0, rotation)),
            ("Scale", (scale[0], scale[1], 1.0))):
        socket = node.inputs.get(name)
        if socket is None:
            continue
        current = tuple(float(item) for item in socket.default_value)
        wanted = tuple(float(item) for item in value)
        if current != wanted:
            socket.default_value = wanted
            changed = True
    return changed


def _mapping_values(info):
    """Mapping Location/Rotation/Scale for a UV slot's texture matrix."""
    matrix = info.get("matrix")
    if matrix is None or info.get("source") in (0, 1, 2, 3):
        return None
    return _texmtx_srt(matrix)


def _matrix_slots(data, index):
    """All texture slots driven by matrix *index* (UV and texgen).

    *index* 0..9 selects a normal texture matrix; 10..29 selects the matching
    post texture matrix (the TTK1 post table).
    """
    index = int(index)
    want_post = bc.btk_is_post(index)
    want_slot = bc.btk_matrix_slot(index)
    found = {}
    orders = data.get("tevOrder") or []
    for stage_index, stage in _used_stages(data):
        if not _stage_uses_texture(stage):
            continue
        if stage_index >= len(orders) or not orders[stage_index]:
            continue
        try:
            texcoord = int(orders[stage_index][0])
            slot = int(orders[stage_index][1])
        except (IndexError, TypeError, ValueError):
            continue
        info = _texgen_info(data, texcoord)
        if bool(info.get("matrix_post")) != want_post:
            continue
        if info.get("matrix_index") != want_slot:
            continue
        if info.get("matrix") is None:
            continue
        found.setdefault(slot, info)
    # Indirect texture stages use their own texcoord/matrix pair; the matrix
    # may not appear in any regular TEV stage at all.
    try:
        indirect = _indirect_stages(data)
    except Exception:
        indirect = []
    for stage in indirect:
        try:
            texcoord = int(stage.get("texcoord"))
            slot = int(stage.get("texmap"))
        except (TypeError, ValueError):
            continue
        info = _texgen_info(data, texcoord)
        if bool(info.get("matrix_post")) != want_post:
            continue
        if info.get("matrix_index") != want_slot:
            continue
        if info.get("matrix") is None:
            continue
        found.setdefault(slot, info)
    return list(found.items())


def _slot_info(data, slot, matrix_index=None):
    """First texgen info for texture *slot* (optionally matrix *index*)."""
    want_post = want_slot = None
    if matrix_index is not None:
        matrix_index = int(matrix_index)
        want_post = bc.btk_is_post(matrix_index)
        want_slot = bc.btk_matrix_slot(matrix_index)
    orders = data.get("tevOrder") or []
    for stage_index, stage in _used_stages(data):
        if not _stage_uses_texture(stage):
            continue
        if stage_index >= len(orders) or not orders[stage_index]:
            continue
        try:
            if int(orders[stage_index][1]) != int(slot):
                continue
            texcoord = int(orders[stage_index][0])
        except (IndexError, TypeError, ValueError):
            continue
        info = _texgen_info(data, texcoord)
        if matrix_index is not None:
            if bool(info.get("matrix_post")) != want_post:
                continue
            if info.get("matrix_index") != want_slot:
                continue
        return info
    return None


def _place_btk_node(mapping, texture, consumer_node, source):
    """Put a newly created Mapping directly left of the node it feeds."""
    if consumer_node is None:
        consumer_node = texture
    mapping.parent = consumer_node.parent
    mapping.location = (
        consumer_node.location.x - _node_extent(mapping)[0] - H_GAP,
        consumer_node.location.y)
    _align_wrap_chain(texture, mapping, source)


def _insert_btk_node(material, slot, info, mapping, texture=None):
    """Insert the Mapping after the chain's UV node."""
    tree = material.node_tree
    if tree is None:
        return False
    if texture is None:
        texture = (_texture_for_chain(tree, slot)
                   or tree.nodes.get(f"bmd_tex{slot}"))
    if texture is None:
        return False
    uv = tree.nodes.get(f"bmd_uv_tex{slot}")
    if uv is None:
        uv = _uv_node(tree, material, info.get("uv_index", 0), slot)
        _place_uv_node(uv, texture)

    source = uv.outputs["UV"]
    consumer = None
    consumer_node = None
    if source.is_linked:
        link = source.links[0]
        consumer = link.to_socket
        consumer_node = link.to_node
    else:
        # The node that used to consume the UV output was disconnected.
        # Prefer the generated wrap group, then the texture itself.
        wrap = tree.nodes.get(f"bmd_wrap_tex{slot}")
        if wrap is not None and wrap.inputs.get("UV") is not None:
            consumer = wrap.inputs["UV"]
            consumer_node = wrap
        else:
            consumer = texture.inputs["Vector"]
            consumer_node = texture
    _link(tree, mapping.inputs["Vector"], source)
    _link(tree, consumer, mapping.outputs["Vector"])
    _place_btk_node(mapping, texture, consumer_node, source)
    return True


def _ensure_btk_node(material, slot, info):
    """Create/update the external Mapping for a UV slot."""
    tree = getattr(material, "node_tree", None)
    matrix = info.get("matrix")
    if tree is None or matrix is None:
        return None, False
    if info.get("source") in (0, 1, 2, 3):
        return None, False
    values = _mapping_values(info)
    if values is None:
        return None, False
    name = f"bmd_btk_tex{slot}"
    node = tree.nodes.get(name)
    if node is not None and node.type != "MAPPING":
        return None, False
    texture = (_texture_for_chain(tree, slot)
               or tree.nodes.get(f"bmd_tex{slot}"))
    if node is None:
        if texture is None or _matrix_is_identity(matrix):
            return None, False
        node = tree.nodes.new("ShaderNodeMapping")
        _hide_node_options(node)
        node.name = name
        node.vector_type = "POINT"
        created = True
    else:
        created = False
    _collapse_node(node, 100.0)
    node.label = f"texMtx {_matrix_label(info)}"
    node[ANIM_PROP] = ANIM_BTK
    node["bmd_anim_component"] = "srt"
    _tag_btk(node, slot, info)
    _set_mapping_values(node, values)
    if created:
        _insert_btk_node(material, slot, info, node, texture=texture)
    return node, created


def _remove_stale_texgen_nodes(tree, slot):
    """Drop the old UV/BTK/vector-texgen chain after a texcoord change."""
    names = (
        f"bmd_uv_tex{slot}",
        f"bmd_btk_tex{slot}",
        f"bmd_wrap_tex{slot}",
        f"bmd_pos_texgen{slot}",
        f"bmd_normal_texgen{slot}",
        f"bmd_binormal_texgen{slot}",
        f"bmd_tangent_texgen{slot}",
    )
    changed = True
    while changed:
        changed = False
        for name in names:
            node = tree.nodes.get(name)
            if node is not None and not any(
                    output.links for output in node.outputs):
                tree.nodes.remove(node)
                changed = True


def _current_indirect_offset(tree, slot, indirect_slot=None, node=None):
    """The offset socket an existing indirect UV-add node feeds, if any."""
    slot_id = int(slot if indirect_slot is None else indirect_slot)
    add = tree.nodes.get(f"bmd_indirect_uv{slot_id}")
    if (add is None or add.type != "VECT_MATH" or add.operation != "ADD"
            or not add.inputs[1].is_linked):
        return None
    if node is not None:
        socket = node.inputs.get("Vector")
        if (socket is None or not socket.is_linked
                or socket.links[0].from_node != add):
            return None
    return add.inputs[1].links[0].from_socket


def _attach_texgen(material, node, slot, info, offset=None, unit_scale=1.0,
                   indirect_slot=None):
    tree = node.id_data
    source = None
    if info.get("source") in (0, 1, 2, 3):
        # GX_TG_POS / NRM / BIN / TAN: generated from a vertex vector.
        source = _vector_texgen(material, tree, node, slot, info, unit_scale)
    if source is None:
        uv = _uv_node(tree, material, info.get("uv_index", 0), slot)
        _place_uv_node(uv, node)
        source = uv.outputs["UV"]
        mapping = _btk_node(tree, slot, info)
        if mapping is not None:
            _link(tree, mapping.inputs["Vector"], source)
            _place_btk_node(mapping, node, node, source)
            source = mapping.outputs["Vector"]
    if offset is not None:
        # Indirect UV offset; one node per texture sampling context, reused
        # when several stages share that context.
        slot_id = int(slot if indirect_slot is None else indirect_slot)
        name = f"bmd_indirect_uv{slot_id}"
        add = tree.nodes.get(name)
        if add is None or add.type != "VECT_MATH" or add.operation != "ADD":
            if add is not None:
                tree.nodes.remove(add)
            add = _new_vmath(tree, "ADD", source, offset,
                             (node.location.x - 780.0,
                              node.location.y - 320.0))
            add.name = name
        else:
            _link(tree, add.inputs[0], source)
            _link(tree, add.inputs[1], offset)
            add.location = (node.location.x - 780.0,
                            node.location.y - 320.0)
        add[ANIM_PROP] = "indirect"
        add["bmd_indirect_slot"] = int(slot_id)
        add["bmd_indirect_chain_slot"] = int(slot)
        source = add.outputs["Vector"]
    _link(tree, node.inputs["Vector"], source)
    wrap_s, wrap_t = _wrap_modes(node)
    apply_wrap_to_node(node, wrap_s, wrap_t, material)
    _remove_stale_texgen_nodes(tree, slot)


def _tag_indirect_node(node, stage_id):
    if node is None:
        return
    node[ANIM_PROP] = "indirect"
    node["bmd_indirect_stage"] = int(stage_id)


def _register_indirect_map_stage(node, stage_id):
    """Remember which TEV stages consume one Indirect map texture."""
    if node is None:
        return
    values = set()
    raw = node.get("bmd_indirect_tev_stages")
    if raw:
        for part in str(raw).split(","):
            part = part.strip()
            if part.isdigit():
                values.add(int(part))
    values.add(int(stage_id))
    node["bmd_indirect_tev_stages"] = ",".join(
        str(value) for value in sorted(values))


def _material_slot_image(material, slot):
    """Preview image stored in one of the material's texture slots."""
    try:
        slots = bc.material_texture_slots(material)
        index = slots[int(slot)] if 0 <= int(slot) < len(slots) else None
        if index is None:
            return None
        owner = _material_preview_owner(material)
        if owner is not None and 0 <= index < len(owner.bmd_texture_list):
            return owner.bmd_texture_list[index].image
    except Exception:
        pass
    return None


def _ensure_indirect_texture_node(material, map_slot, texcoord, stage_id,
                                  base_node, image=None):
    """Dedicated map texture so shared TEV texture nodes are never rewired."""
    tree = material.node_tree
    name = f"bmd_tex{map_slot}_indirect_{texcoord}"
    node = tree.nodes.get(name)
    if node is not None and node.type != "TEX_IMAGE":
        tree.nodes.remove(node)
        node = None
    if node is None:
        node = tree.nodes.new("ShaderNodeTexImage")
        node.name = name
        node.label = f"tex{map_slot}"
        node.location = (base_node.location.x if base_node else 0.0,
                         (base_node.location.y if base_node else 0.0)
                         - 600.0)
    source_image = (base_node.image if base_node is not None
                    and base_node.image is not None else image)
    if source_image is not None and node.image != source_image:
        node.image = source_image
    if base_node is not None:
        try:
            node.extension = base_node.extension
        except Exception:
            pass
        try:
            node.interpolation = base_node.interpolation
        except Exception:
            pass
        sampler = node_sampler(base_node)
        if sampler:
            set_node_sampler(node, sampler["wrap_s"], sampler["wrap_t"],
                             mag_filter=sampler.get("mag_filter", 1))
    node.label = f"tex{int(map_slot)} Indirect"
    node["bmd_indirect_map_slot"] = int(map_slot)
    virtual_slot = 1000 + int(map_slot) * 16 + int(texcoord)
    node[TEV_TEXCOORD_PROP] = int(texcoord)
    node[TEV_CHAIN_SLOT_PROP] = int(virtual_slot)
    node[TEV_SAMPLE_ID_PROP] = int(virtual_slot)
    node[TEV_COLOR_SLOT_PROP] = int(virtual_slot)
    _tag_indirect_node(node, stage_id)
    return node


def _prune_indirect_dead_nodes(tree):
    """Remove tagged indirect nodes that no longer feed the offset branch."""
    changed = True
    while changed:
        changed = False
        dead = [node.name for node in tree.nodes
                if node.get(ANIM_PROP) == "indirect"
                and not any(output.links for output in node.outputs)]
        for name in dead:
            node = tree.nodes.get(name)
            if node is None:
                continue
            try:
                tree.nodes.remove(node)
            except (ReferenceError, RuntimeError):
                continue
            changed = True


TEV_CONTEXT_PROP = "bmd_tev_context"
TEV_IMAGE_SLOT_PROP = "bmd_tev_image_slot"
TEV_TEXCOORD_PROP = "bmd_tev_texcoord"
TEV_CHAIN_SLOT_PROP = "bmd_tev_chain_slot"
TEV_SAMPLE_ID_PROP = "bmd_tev_sample_id"
TEV_COLOR_SLOT_PROP = "bmd_tev_color_slot"
TEV_CONTEXT_STAGE_PROP = "bmd_tev_context_stage"


def _indirect_entry_active(entry):
    if not entry:
        return False
    mode = str(entry.get("matrix_mode") or "")
    if not mode:
        raw = entry.get("matrix_id", entry.get("matrix", 0))
        mode = bc.indirect_matrix_mode(raw)
    if bc.normalize_indirect_matrix_mode(mode) in ("S", "T"):
        # S/T modes ignore the matrix coefficients; the sampled channel and
        # the selected matrix's exponent always produce an offset.
        return True
    values = entry.get("ind_matrix") or ()
    try:
        return not all(abs(float(value)) < 1e-9 for value in values)
    except (TypeError, ValueError):
        return True


def _indirect_context_signature(entry):
    """Stable identity of one stage's indirect sampling configuration."""
    if not _indirect_entry_active(entry):
        return None
    # ``alpha_sel``/``utc_lod`` affect only the per-stage bump-alpha raster
    # readout, never the sampled UV offset.  Keeping them out of the key
    # avoids needlessly splitting/rebuilding the target texture context when
    # Bump Alpha changes.
    keys = ("format", "bias", "matrix", "matrix_id", "matrix_mode",
            "texcoord", "texmap", "scale_s", "scale_t", "wrap_s",
            "wrap_t", "exponent")

    def norm(value):
        if isinstance(value, (list, tuple)):
            return tuple(norm(item) for item in value)
        if isinstance(value, (int, bool, str)) or value is None:
            return value
        try:
            return round(float(value), 9)
        except (TypeError, ValueError):
            return repr(value)

    values = entry.get("ind_matrix") or ()
    return repr((tuple(norm(entry.get(key)) for key in keys),
                 norm(values)))


def _stage_indirect_entry(data, stage_index):
    for entry in _indirect_stages(data):
        if int(entry.get("tev_stage", -1)) != int(stage_index):
            continue
        if _indirect_entry_active(entry):
            return entry
    return None


def _tev_texture_contexts(data, stages):
    """Unique texture sampling contexts used by the TEV stages.

    A TEV stage samples (texture slot + texcoord generator + optional
    indirect offset).  Stages with identical configurations share one
    context; stages that differ get separate texture nodes.
    """
    by_key = {}
    for stage_index, stage in stages:
        if not _stage_uses_texture(stage):
            continue
        orders = data.get("tevOrder") or []
        if (stage_index >= len(orders) or not orders[stage_index]
                or len(orders[stage_index]) < 2):
            continue
        try:
            slot = int(orders[stage_index][1])
            texcoord = int(orders[stage_index][0])
        except (IndexError, TypeError, ValueError):
            continue
        if not (0 <= slot < 8 and 0 <= texcoord < 8):
            continue
        entry = _stage_indirect_entry(data, stage_index)
        signature = _indirect_context_signature(entry)
        key = (slot, texcoord, signature)
        context = by_key.get(key)
        if context is None:
            context = {
                "key": key,
                "key_text": repr(key),
                "slot": slot,
                "texcoord": texcoord,
                "info": _texgen_info(data, texcoord),
                "indirect": entry if signature is not None else None,
                "stages": [],
            }
            by_key[key] = context
        context["stages"].append(int(stage_index))
    return sorted(by_key.values(),
                  key=lambda item: (item["slot"], min(item["stages"]),
                                    item["texcoord"],
                                    item["key_text"]))


def _copy_texture_node_settings(source, target):
    if source is None or target is None or source == target:
        return
    if source.image is not None and target.image != source.image:
        target.image = source.image
    try:
        target.extension = source.extension
    except Exception:
        pass
    try:
        target.interpolation = source.interpolation
    except Exception:
        pass
    sampler = node_sampler(source)
    if sampler:
        try:
            set_node_sampler(target, sampler["wrap_s"], sampler["wrap_t"],
                             mag_filter=sampler.get("mag_filter", 1))
        except Exception:
            pass


def _remove_tev_context_node(tree, node):
    if tree is None or node is None:
        return
    color_slot = node.get(TEV_COLOR_SLOT_PROP)
    group = None
    if color_slot is not None:
        try:
            group = tree.nodes.get(_texcol_name(int(color_slot)))
        except (TypeError, ValueError):
            group = None
    chain_slot = node.get(TEV_CHAIN_SLOT_PROP)
    node_name = node.name
    try:
        tree.nodes.remove(node)
    except (ReferenceError, RuntimeError):
        return
    if group is not None:
        try:
            group_input = group.inputs.get("Color")
            linked = (group_input is not None and group_input.is_linked
                      and group_input.links[0].from_node.name == node_name)
            if linked:
                for link in list(group.outputs["Color"].links):
                    tree.links.remove(link)
                tree.nodes.remove(group)
        except (ReferenceError, RuntimeError):
            pass
    if chain_slot is not None:
        try:
            _remove_stale_texgen_nodes(tree, int(chain_slot))
        except Exception:
            pass


def _sync_tev_texture_contexts(material, data, stages, slot_nodes=None,
                               unit_scale=None):
    """Create/reuse a texture node for every TEV stage sampling context.

    The canonical ``bmd_tex<slot>`` node serves the primary context of each
    material texture slot.  Additional contexts (different texcoord or
    indirect state) get their own nodes, so neither stage nor indirect
    offsets can ever modify another context's sampled coordinates.
    """
    tree = getattr(material, "node_tree", None)
    result = {"stage_nodes": {}, "stage_contexts": {},
              "contexts": [], "slot_nodes": slot_nodes or {}}
    if tree is None or data is None:
        return result
    if slot_nodes is None:
        slot_nodes = result["slot_nodes"]
        for slot in range(8):
            node = tree.nodes.get(f"bmd_tex{slot}")
            if node is not None:
                slot_nodes[slot] = node
    contexts = _tev_texture_contexts(data, stages)
    result["contexts"] = contexts
    desired_keys = {context["key_text"] for context in contexts}
    by_slot = {}
    for context in contexts:
        by_slot.setdefault(context["slot"], []).append(context)
    existing_by_key = {}
    for node in tree.nodes:
        if node.type != "TEX_IMAGE":
            continue
        key = node.get(TEV_CONTEXT_PROP)
        if key is not None:
            existing_by_key.setdefault(str(key), []).append(node)
    assigned_nodes = set()
    owner = _material_preview_owner(material)
    if unit_scale is None:
        unit_scale = _material_unit_scale(material, owner)

    for slot, slot_contexts in by_slot.items():
        canonical_name = f"bmd_tex{slot}"
        canonical_node = tree.nodes.get(canonical_name)
        if canonical_node is not None and canonical_node.type != "TEX_IMAGE":
            tree.nodes.remove(canonical_node)
            canonical_node = None
        chosen = None
        if canonical_node is not None:
            stored = canonical_node.get(TEV_CONTEXT_PROP)
            if stored is not None:
                for context in slot_contexts:
                    if context["key_text"] == str(stored):
                        chosen = context
                        break
        if chosen is None:
            ordered = sorted(
                slot_contexts,
                key=lambda item: (
                    0 if item["indirect"] is not None else 1,
                    min(item["stages"]), item["texcoord"], item["key_text"]))
            chosen = ordered[0]
        if canonical_node is None:
            image = _material_slot_image(material, slot)
            for candidate in existing_by_key.get(chosen["key_text"], ()):
                if candidate.image is not None:
                    image = candidate.image
                    break
            canonical_node = ensure_texture_node(
                material, slot, image, attach_uv=False)
            if canonical_node is None:
                continue
        slot_nodes[slot] = canonical_node
        used_names = {canonical_node.name}
        for context in slot_contexts:
            if context is chosen:
                node = canonical_node
            else:
                node = None
                for candidate in existing_by_key.get(
                        context["key_text"], ()):
                    if (candidate == canonical_node
                            or candidate.name in used_names
                            or candidate.name not in tree.nodes):
                        continue
                    node = candidate
                    break
                if node is None:
                    representative = min(context["stages"])
                    base_name = f"bmd_tex{slot}_tev{representative}"
                    name = base_name
                    suffix = 2
                    while (tree.nodes.get(name) is not None
                           and tree.nodes.get(name).name not in used_names
                           and str(tree.nodes.get(name).get(
                               TEV_CONTEXT_PROP, "")) not in desired_keys):
                        stale = tree.nodes.get(name)
                        if stale.get(TEV_CONTEXT_PROP) is not None:
                            _remove_tev_context_node(tree, stale)
                        else:
                            break
                    while tree.nodes.get(name) is not None:
                        name = f"{base_name}_{suffix}"
                        suffix += 1
                    node = tree.nodes.new("ShaderNodeTexImage")
                    node.name = name
                    node.location = texture_node_location(tree, slot)
                    node.label = f"tex{slot}"
                    try:
                        node.width = 240.0
                    except Exception:
                        pass
            used_names.add(node.name)
            assigned_nodes.add(node.name)
            node[TEV_CONTEXT_PROP] = context["key_text"]
            node[TEV_IMAGE_SLOT_PROP] = int(slot)
            node[TEV_TEXCOORD_PROP] = int(context["texcoord"])
            if context is chosen:
                chain_slot = int(slot)
                sample_id = int(slot)
            else:
                representative = min(context["stages"])
                # Additional contexts never share a UV/texMtx/texGen/Wrap
                # chain, even when they sample the same texcoord generator.
                chain_slot = (5000 + int(slot) * 1024
                              + int(context["texcoord"]) * 128
                              + (representative % 128))
                sample_id = 4000 + int(slot) * 128 + (representative % 128)
            node[TEV_CHAIN_SLOT_PROP] = int(chain_slot)
            node[TEV_SAMPLE_ID_PROP] = int(sample_id)
            node[TEV_COLOR_SLOT_PROP] = int(sample_id)
            node[TEV_CONTEXT_STAGE_PROP] = int(min(context["stages"]))
            if node is not canonical_node:
                _copy_texture_node_settings(canonical_node, node)
            offset = None
            if context["indirect"] is not None:
                offset = _current_indirect_offset(
                    tree, chain_slot, sample_id, node=node)
            _attach_texgen(
                material, node, chain_slot, context["info"],
                offset=offset, unit_scale=unit_scale,
                indirect_slot=sample_id)
            for stage_index in context["stages"]:
                result["stage_nodes"][int(stage_index)] = node
                result["stage_contexts"][int(stage_index)] = context

    for name in [node.name for node in tree.nodes]:
        node = tree.nodes.get(name)
        if node is None or node.type != "TEX_IMAGE":
            continue
        if node.name in assigned_nodes:
            continue
        key = node.get(TEV_CONTEXT_PROP)
        if key is None:
            continue
        if node.name.startswith("bmd_tex") and node.name[7:].isdigit():
            for prop in (TEV_CONTEXT_PROP, TEV_IMAGE_SLOT_PROP,
                         TEV_TEXCOORD_PROP, TEV_CHAIN_SLOT_PROP,
                         TEV_SAMPLE_ID_PROP, TEV_COLOR_SLOT_PROP,
                         TEV_CONTEXT_STAGE_PROP):
                if prop in node:
                    try:
                        del node[prop]
                    except Exception:
                        pass
            continue
        _remove_tev_context_node(tree, node)

    result["slot_nodes"] = slot_nodes
    return result


def _int_slot(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _attach_indirect_texgen(material, node, info, stage_id, virtual_slot,
                            unit_scale):
    """Texgen chain dedicated to a copied indirect map texture."""
    tree = node.id_data
    source = None
    if info.get("source") in (0, 1, 2, 3):
        source = _vector_texgen(material, tree, node, virtual_slot, info,
                                unit_scale)
        if source is not None:
            _tag_indirect_node(source.node, stage_id)
    if source is None:
        uv = _uv_node(tree, material, info.get("uv_index", 0), virtual_slot)
        _place_uv_node(uv, node)
        _tag_indirect_node(uv, stage_id)
        source = uv.outputs["UV"]
    mapping = _btk_node(tree, virtual_slot, info)
    if mapping is not None:
        _link(tree, mapping.inputs["Vector"], source)
        _place_btk_node(mapping, node, node, source)
        mapping.label = f"texMtx {_matrix_label(info)} Indirect"
        _tag_indirect_node(mapping, stage_id)
        source = mapping.outputs["Vector"]
    _link(tree, node.inputs["Vector"], source)
    wrap_s, wrap_t = _wrap_modes(node)
    apply_wrap_to_node(node, wrap_s, wrap_t, material)
    _remove_stale_texgen_nodes(tree, virtual_slot)


def _apply_indirect_offsets(material, data, stages, slot_nodes,
                            unit_scale=1.0, stage_nodes=None):
    """Refresh the indirect UV-offset branch with targeted node edits.

    Each chain is synchronised node by node: existing nodes keep their
    identity, only the constants/links that changed are updated, and settings
    that add or drop a step create or remove just that step.  The whole
    indirect block is never deleted or rebuilt.
    """
    tree = material.node_tree
    if tree is None:
        return
    if stage_nodes is None:
        stage_nodes = _sync_tev_texture_contexts(
            material, data, stages, slot_nodes,
            unit_scale=unit_scale)["stage_nodes"]

    # Remember which nodes were indirect-map sources before roles are
    # recomputed.  A canonical texture node that stops being a map source (or
    # becomes one again) must get its texgen rebuilt even when the texcoord
    # parameters happen to match the stored key.
    previous_maps = {}
    for node in list(tree.nodes):
        role = None
        if "bmd_indirect_map_source" in node:
            role = "shared"
        elif node.get("bmd_indirect_map_slot") is not None:
            role = "dedicated"
        if role is not None:
            previous_maps[node.name] = (
                node.as_pointer(), role,
                str(node.get(_INDIRECT_TEXGEN_KEY, "")))
        if "bmd_indirect_map_source" in node:
            try:
                del node["bmd_indirect_map_source"]
            except Exception:
                pass
        if _INDIRECT_TEXGEN_KEY in node:
            try:
                del node[_INDIRECT_TEXGEN_KEY]
            except Exception:
                pass
        if "bmd_indirect_stage_slot" in node:
            try:
                del node["bmd_indirect_stage_slot"]
            except Exception:
                pass
        if "bmd_indirect_tev_stages" in node:
            try:
                del node["bmd_indirect_tev_stages"]
            except Exception:
                pass

    orders = data.get("tevOrder") or []
    stage_map = {index: stage for index, stage in stages}

    def stage_node(stage_index):
        if (stage_index >= len(orders) or not orders[stage_index]
                or len(orders[stage_index]) < 2):
            return None, None, None
        if not _stage_uses_texture(stage_map.get(stage_index)):
            return None, None, None
        slot = int(orders[stage_index][1])
        node = stage_nodes.get(int(stage_index))
        if node is None:
            node = slot_nodes.get(slot) or tree.nodes.get(f"bmd_tex{slot}")
        if node is None:
            return None, None, None
        return node, slot, _texgen_info(data, int(orders[stage_index][0]))

    used_stages = {index for index, _stage in stages}
    indirect_entries = _indirect_preview_entries(data)
    # Slots that a normal TEV stage already uses must not be rewired: the
    # indirect lookup needs its own texture node.  The same applies when two
    # indirect stages sample one slot at different texcoords.
    normal_slots = set()
    for index, stage in stages:
        # Only a stage that actually reads TEXC/TEXA claims its texture slot.
        # Corrupt/legacy orders on a stage without a texture input must not
        # force the indirect lookup onto a duplicate texture node.
        if (not _stage_uses_texture(stage)
                or index >= len(orders) or not orders[index]
                or len(orders[index]) < 2):
            continue
        normal_slots.add(int(orders[index][1]))
    map_usage = {}
    for entry in indirect_entries:
        map_usage.setdefault(int(entry["texmap"]), set()).add(
            int(entry["texcoord"]))
    tev_context_slots = {
        int(context["slot"])
        for context in _tev_texture_contexts(data, stages)
    }

    desired = []
    for indirect in indirect_entries:
        tev_stage = int(indirect["tev_stage"])
        if tev_stage not in used_stages:
            continue
        target_node, target_slot, _target_info = stage_node(tev_stage)
        if target_node is None:
            continue
        matrix_values = indirect.get("ind_matrix") or ()
        if "matrix_mode" in indirect:
            matrix_mode = bc.normalize_indirect_matrix_mode(
                indirect.get("matrix_mode"))
        else:
            matrix_mode = bc.indirect_matrix_mode(
                indirect.get("matrix_id", 1))
        if matrix_mode == "OFFSET":
            try:
                if all(abs(float(value)) < 1e-9 for value in matrix_values):
                    # A zero offset matrix adds no offset.  Skip the whole
                    # sample branch instead of leaving dead nodes behind.
                    continue
            except (TypeError, ValueError):
                pass
        map_slot = int(indirect["texmap"])
        if not 0 <= map_slot < 8:
            continue
        texcoord = int(indirect["texcoord"])
        if matrix_mode in ("S", "T"):
            # S/T modes always read the sampled channel, even when the
            # stored matrix coefficients are all zero.
            has_channels = True
        else:
            try:
                has_channels = any(
                    abs(float(matrix_values[index])) >= 1e-9
                    for index in (0, 1, 3, 4))
            except (IndexError, TypeError, ValueError):
                has_channels = True
        # A texture sampled by any TEV Stage is owned by that Stage.  The
        # Indirect lookup gets an independent texture node and its own
        # texcoord chain, never a link into the Stage's MTX/UV nodes.
        shared_map = (has_channels and map_slot not in normal_slots
                      and map_slot not in tev_context_slots
                      and len(map_usage.get(map_slot, ())) <= 1)
        virtual_slot = 1000 + map_slot * 16 + texcoord
        if not has_channels:
            map_name = ""
        elif shared_map:
            map_name = f"bmd_tex{map_slot}"
        else:
            map_name = f"bmd_tex{map_slot}_indirect_{texcoord}"
        desired.append({
            "stage": tev_stage,
            "target_node": target_node,
            "target_key": target_node.name,
            "target_slot": target_slot,
            "map_slot": map_slot,
            "texcoord": texcoord,
            "shared": shared_map,
            "map_name": map_name,
            "map_info": _texgen_info(data, texcoord),
            "info": indirect,
            "has_channels": has_channels,
            "virtual_slot": virtual_slot,
        })

    desired_stages = {entry["stage"] for entry in desired}
    stale_stages = set()
    for node in tree.nodes:
        if not node.name.startswith("bmd_it") or "_bump" in node.name:
            continue
        if node.get(ANIM_PROP) != "indirect":
            continue
        try:
            stage = int(node.get("bmd_indirect_stage", -1))
        except (TypeError, ValueError):
            continue
        if stage >= 0 and stage not in desired_stages:
            stale_stages.add(stage)
    for stage in stale_stages:
        _remove_indirect_stage_chain(tree, stage)

    offsets = {}
    dedicated_maps = {}
    for entry in desired:
        stage_id = entry["stage"]
        map_slot = entry["map_slot"]
        map_node = None
        map_role = None
        color_slot = map_slot
        if entry["has_channels"]:
            if entry["shared"]:
                map_role = "shared"
                map_node = (slot_nodes.get(map_slot)
                            or tree.nodes.get(entry["map_name"]))
                if map_node is None:
                    # Keep the branch valid when the selected indirect map
                    # slot has no texture node yet.  Recover the material
                    # image so a later texture switch does not leave the map
                    # empty.
                    map_node = ensure_texture_node(
                        material, map_slot,
                        _material_slot_image(material, map_slot),
                        attach_uv=False)
                    if map_node is None:
                        continue
                    slot_nodes[map_slot] = map_node
                map_node["bmd_indirect_map_source"] = 1
                if map_node.get(TEV_CONTEXT_PROP) is None:
                    map_node[TEV_CHAIN_SLOT_PROP] = int(map_slot)
                    map_node[TEV_TEXCOORD_PROP] = int(entry["texcoord"])
            else:
                # One copy per (slot, texcoord) pair: several TEV stages
                # usually share the same indirect stage.  It owns a complete
                # independent texcoord/texMtx chain.
                map_role = "dedicated"
                key = (map_slot, entry["texcoord"])
                map_node = dedicated_maps.get(key)
                if map_node is None:
                    base_node = (slot_nodes.get(map_slot)
                                 or tree.nodes.get(f"bmd_tex{map_slot}"))
                    map_node = _ensure_indirect_texture_node(
                        material, map_slot, entry["texcoord"], stage_id,
                        base_node, _material_slot_image(material, map_slot))
                    dedicated_maps[key] = map_node
                color_slot = entry["virtual_slot"]
            try:
                stage_slot = int(entry["info"].get("stage_slot", 0) or 0)
            except (TypeError, ValueError):
                stage_slot = 0
            raw_slot = map_node.get("bmd_indirect_stage_slot")
            if raw_slot is None:
                map_node["bmd_indirect_stage_slot"] = stage_slot
            else:
                try:
                    map_node["bmd_indirect_stage_slot"] = min(
                        int(raw_slot), stage_slot)
                except (TypeError, ValueError):
                    map_node["bmd_indirect_stage_slot"] = stage_slot
            _register_indirect_map_stage(map_node, stage_id)
            texgen_key = _indirect_texgen_key(
                entry["map_info"], entry["texcoord"])
            previous = previous_maps.get(map_node.name)
            current = (map_node.as_pointer(), map_role, texgen_key)
            if previous != current:
                if entry["shared"]:
                    _attach_texgen(material, map_node, map_slot,
                                   entry["map_info"], None, unit_scale)
                else:
                    _attach_indirect_texgen(
                        material, map_node, entry["map_info"], stage_id,
                        entry["virtual_slot"], unit_scale)
                previous_maps[map_node.name] = current
            map_node[_INDIRECT_TEXGEN_KEY] = texgen_key
        if map_node is not None:
            offset_location = (map_node.location.x - 200.0,
                               map_node.location.y - 400.0)
        else:
            offset_location = (entry["target_node"].location.x - 900.0,
                               entry["target_node"].location.y - 400.0)
        offset = _indirect_offset(
            tree, map_node, map_slot, entry["info"], offset_location,
            color_slot=color_slot, target_node=entry["target_node"])
        offsets[stage_id] = offset
        recovery = (tree.nodes.get(_texcol_name(color_slot))
                    if entry["has_channels"] else None)
        if recovery is not None:
            _tag_indirect_node(recovery, stage_id)

    target_entries = {}
    for stage_index, _stage in stages:
        node, slot, info = stage_node(stage_index)
        if node is not None:
            target_entries.setdefault(node.name, (node, slot, info))

    by_target = _group_indirect_offsets(desired, offsets)

    for node_name, (node, slot, info) in target_entries.items():
        context_offsets = by_target.get(node_name)
        chain_slot = int(node.get(TEV_CHAIN_SLOT_PROP, slot))
        sample_id = int(node.get(TEV_SAMPLE_ID_PROP, slot))
        if not context_offsets:
            if (_texture_has_indirect_feed(node)
                    or not node.inputs["Vector"].is_linked):
                _attach_texgen(material, node, chain_slot, info, None,
                               unit_scale, indirect_slot=sample_id)
            continue
        final = _combine_indirect_offsets(
            tree, sample_id, context_offsets,
            (node.location.x + 200.0, node.location.y - 500.0))
        _attach_indirect_offset(material, node, chain_slot, info, final,
                                unit_scale, indirect_slot=sample_id)

    _prune_indirect_dead_nodes(tree)

    # Drop texture nodes that exist only for an indirect map which was
    # switched away or removed.  They are not part of any TEV stage, so an
    # orphaned Image Texture would just sit in the node editor.
    active_map_slots = {
        int(entry["map_slot"]) for entry in desired
        if entry.get("has_channels")
    }
    mapped_slots = set()
    for key in _texture_matrix_map(material):
        try:
            mapped_slots.add(int(key))
        except (TypeError, ValueError):
            continue
    for slot in range(8):
        if (slot in normal_slots or slot in active_map_slots
                or slot in mapped_slots):
            continue
        node = tree.nodes.get(f"bmd_tex{slot}")
        if node is not None and not any(
                output.links for output in node.outputs):
            tree.nodes.remove(node)
            _remove_stale_texgen_nodes(tree, slot)


def _tree_topology_signature(tree):
    nodes = []
    links = []
    for node in tree.nodes:
        try:
            nodes.append(node.as_pointer())
        except (ReferenceError, RuntimeError):
            continue
    for link in tree.links:
        try:
            links.append((link.from_node.as_pointer(), link.from_socket.name,
                          link.to_node.as_pointer(), link.to_socket.name))
        except (ReferenceError, RuntimeError):
            continue
    return tuple(sorted(nodes)), tuple(sorted(links))


def update_indirect_preview(material, layout=True):
    """Update only the indirect branch after an Indirect edit."""
    if _PREVIEW_DEFERRED:
        _queue_preview_job(material, "indirect", bool(layout))
        return True
    data = material_data(material)
    if data is None:
        return False
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    stages = _used_stages(data)
    if not stages:
        return False
    has_frames = any(
        node.type == "FRAME" and (
            node.get("bmd_tev_frame") is not None
            or node.get("bmd_indirect_frame") is not None)
        for node in tree.nodes)
    preserve = bool(layout) and has_frames
    snapshot = _snapshot_tree_positions(tree) if preserve else {}
    topology_before = (_tree_topology_signature(tree) if preserve else None)
    slot_nodes = _canonical_slot_nodes(tree)
    context_result = _reconcile_tev_texture_branch(
        material, data, stages, slot_nodes)
    if _material_uses_bump_alpha(data) or context_result["contexts"]:
        # Context nodes or bump-alpha sources may have changed; reconnect the
        # TEV stage inputs without rebuilding the stage groups.
        stage_entries = _existing_stage_entries(tree, stages, material)
        if stage_entries is not None:
            _wire_tev_stages(material, data, stages, tree, stage_entries,
                             context_result, slot_nodes)
    if layout:
        topology_changed = (
            preserve and topology_before != _tree_topology_signature(tree))
        texgen_only = False
        if topology_changed:
            old_nodes = {
                pointer: entry[0] for pointer, entry in snapshot.items()}
            new_nodes = {}
            for node in tree.nodes:
                try:
                    new_nodes[node.as_pointer()] = node.name
                except (ReferenceError, RuntimeError):
                    continue
            changed_names = [
                name for pointer, name in new_nodes.items()
                if old_nodes.get(pointer) != name]
            changed_names.extend(
                name for pointer, name in old_nodes.items()
                if new_nodes.get(pointer) != name)
            texgen_only = bool(changed_names) and all(
                _is_texgen_layout_node_name(name) for name in changed_names)
        if not preserve:
            layout_material_tree(material)
        elif topology_changed and not texgen_only:
            layout_material_tree(material)
        else:
            # Value edits and UV/texgen swaps keep every existing node in
            # place; only newly created nodes are inserted into free slots.
            _restore_and_place_new_nodes(tree, snapshot)
    _mark_preview_synced(material)
    return True


def _bpk_rgb(tree, kind, value, location, suffix="", label=None, index=0):
    if kind == "mat" and index:
        name = f"bmd_bpk_mat{int(index)}_{suffix}"
        default_label = f"Material Color {int(index)}"
    else:
        name = f"bmd_bpk_{kind}{suffix}"
        default_label = ("Material Color" if kind == "mat"
                         else f"{kind.title()} Color")
    return _anim_rgb(tree, name, ANIM_BPK, value, location,
                     label or default_label, table=kind, index=index)


def _bpk_alpha(tree, kind, value, location, suffix="", label=None, index=0):
    if kind == "mat" and index:
        name = f"bmd_bpk_mat{int(index)}_a_{suffix}"
        default_label = f"Material Color alpha {int(index)}"
    else:
        name = f"bmd_bpk_{kind}_a{suffix}"
        default_label = ("Material Color alpha" if kind == "mat"
                         else f"{kind.title()} Color alpha")
    return _anim_alpha(tree, name, ANIM_BPK, value, location,
                       label or default_label, table=kind, index=index)


def _raster_constant_rgb(tree, location, name, label, value=(0.0, 0.0, 0.0)):
    node = tree.nodes.get(name)
    if node is None or node.type != "RGB":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeRGB")
        node.name = name
    node[ANIM_PROP] = ANIM_TEV_RAS
    node["bmd_ras_kind"] = "color"
    node.outputs[0].default_value = (value[0], value[1], value[2], 1.0)
    node.label = label
    node.location = location
    return node


def _raster_constant_alpha(tree, value, location, name, label):
    node = tree.nodes.get(name)
    if node is None or node.type != "VALUE":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeValue")
        node.name = name
    node[ANIM_PROP] = ANIM_TEV_RAS
    node["bmd_ras_kind"] = "alpha"
    node.outputs[0].default_value = float(value)
    node.label = label
    node.location = location
    return node


def _material_uses_bump_alpha(data):
    """True when a used TEV stage reads GX_ALPHA_BUMP/BUMPN."""
    orders = data.get("tevOrder") or []
    for index, _stage in _used_stages(data):
        if index >= len(orders) or not orders[index]:
            continue
        order = orders[index]
        if len(order) > 2 and int(order[2]) in (7, 8):
            return True
    return False


def _indirect_bump_alpha(material, data, tree, stage_index, normalized,
                         location):
    """Build the GX bump-alpha scalar for one TEV stage, or return None.

    GX derives bump alpha from the indirect texture's S/T/U component.  The
    low bits of that component hold the bump value; the indirect format
    decides the shift, and ``& 248`` keeps the 5-bit result.
    """
    entries = [entry for entry in _indirect_stages(data)
               if int(entry.get("tev_stage", -1)) == int(stage_index)]
    if not entries:
        return None
    entry = entries[0]
    alpha_sel = int(entry.get("alpha_sel", 0) or 0)
    if alpha_sel not in (1, 2, 3):
        return None
    map_slot = int(entry.get("texmap", 0) or 0)
    texcoord = int(entry.get("texcoord", 0) or 0)
    tex_format = int(entry.get("format", 0) or 0)
    stage_id = int(stage_index)
    prefix = f"bmd_it{stage_id}_bump"
    map_node = tree.nodes.get(f"bmd_tex{map_slot}_indirect_{texcoord}")
    color_slot = 1000 + map_slot * 16 + texcoord
    base = tree.nodes.get(f"bmd_tex{map_slot}")
    if map_node is None:
        # A canonical texture node owned by a TEV context must never be
        # borrowed for the indirect lookup.
        if base is not None and base.get(TEV_CONTEXT_PROP) is None:
            map_node = base
            color_slot = map_slot
    if map_node is None:
        map_node = _ensure_indirect_texture_node(
            material, map_slot, texcoord, stage_id, base,
            _material_slot_image(material, map_slot))
        if map_node is None:
            return None
        _attach_indirect_texgen(
            material, map_node, _texgen_info(data, texcoord), stage_id,
            color_slot, _material_unit_scale(material))
    if not map_node.inputs["Vector"].is_linked:
        _attach_indirect_texgen(
            material, map_node, _texgen_info(data, texcoord), stage_id,
            color_slot, _material_unit_scale(material))
    try:
        map_node["bmd_indirect_stage_slot"] = int(
            entry.get("stage_slot", 0) or 0)
    except (TypeError, ValueError):
        map_node["bmd_indirect_stage_slot"] = 0
    _register_indirect_map_stage(map_node, stage_id)

    def separate():
        node = tree.nodes.get(f"bmd_it{stage_id}_sep")
        if node is None or node.type != "SEPARATE_COLOR":
            node = tree.nodes.new("ShaderNodeSeparateColor")
            _hide_node_options(node)
            node.name = f"{prefix}_sep"
            node[ANIM_PROP] = "indirect"
            node["bmd_indirect_stage"] = stage_id
            node.location = (location[0] - 180.0, location[1] - 180.0)
            tree.links.new(_texture_color(tree, map_node, color_slot),
                           node.inputs["Color"])
        return node

    # ITF_8 reads (A, B, G) = (S, T, U); smaller formats read (R, A, B).
    if tex_format == 0:
        if alpha_sel == 1:
            component = map_node.outputs["Alpha"]
        else:
            component = separate().outputs[
                "Blue" if alpha_sel == 2 else "Green"]
    else:
        if alpha_sel == 2:
            component = map_node.outputs["Alpha"]
        else:
            component = separate().outputs[
                "Red" if alpha_sel == 1 else "Blue"]

    def math(role, operation, first, second, y_offset):
        name = f"{prefix}_{role}"
        node = tree.nodes.get(name)
        if node is not None and (node.type != "MATH"
                                 or node.operation != operation):
            tree.nodes.remove(node)
            node = None
        if node is None:
            node = tree.nodes.new("ShaderNodeMath")
            _hide_node_options(node)
            node.name = name
        node[ANIM_PROP] = "indirect"
        node["bmd_indirect_stage"] = stage_id
        node.operation = operation
        node.location = (location[0] + 80.0, location[1] + y_offset)
        for socket, value in ((node.inputs[0], first), (node.inputs[1], second)):
            if isinstance(value, (int, float)):
                _unlink(tree, socket)
                socket.default_value = float(value)
            else:
                _link(tree, socket, value)
        return node.outputs[0]

    value = math("byte", "MULTIPLY", component, 255.0, 0.0)
    shift = {0: 0, 1: 5, 2: 4, 3: 3}.get(tex_format, 0)
    if shift:
        value = math("shift", "MULTIPLY", value, float(1 << shift), -80.0)
    remainder = math("mod", "MODULO", value, 8.0, -160.0)
    value = math("mask", "SUBTRACT", value, remainder, -240.0)
    if normalized:
        low = math("div", "DIVIDE", value, 32.0, -320.0)
        low = math("floor", "FLOOR", low, 0.0, -400.0)
        value = math("normalize", "ADD", value, low, -480.0)
    return math("out", "MULTIPLY", value, 1.0 / 255.0, -560.0)


def _raster_bump_rgb(tree, value, location, name):
    node = tree.nodes.get(name)
    if node is None or node.type != "COMBXYZ":
        if node is not None:
            tree.nodes.remove(node)
        node = tree.nodes.new("ShaderNodeCombineXYZ")
        node.name = name
    node.location = location
    for axis in ("X", "Y", "Z"):
        socket = node.inputs[axis]
        for link in list(socket.links):
            tree.links.remove(link)
        tree.links.new(value, socket)
    return node


def _build_raster(material, data, with_alpha=True, with_color=True,
                  stage_index=0):
    """Raster colour/alpha for one TEV stage.

    Each stage that reads the raster gets its own chain (and its own Color
    Attribute node), so every TEV block is self-contained instead of all
    stages sharing one node.  Stage 0 keeps the historical names; later
    stages append their index.

    Materials that only read the raster *alpha* (RASA) would otherwise get an
    unused node from the BPK matColor x vertex colour multiply.  Build each
    half only when the stage actually selects it.
    """
    tree = material.node_tree
    anchor = _layout_node(tree)
    if anchor is None:
        return None, None
    index = int(stage_index)
    suffix = "" if index == 0 else str(index)
    color_mode, color_channel, alpha_mode, alpha_channel = (
        raster_channel_sources(data, index))
    values = data.get("matColor") or []
    color_value = (values[color_channel]
                   if color_channel < len(values) and values[color_channel]
                   else [255, 255, 255, 255])
    alpha_value = (values[alpha_channel]
                   if alpha_channel < len(values) and values[alpha_channel]
                   else [255, 255, 255, 255])
    x = anchor.location.x - 380.0
    y = anchor.location.y + 260.0
    channel_id = raster_channel_id(data, index)
    bump_value = None
    if channel_id in (7, 8):
        bump_value = _indirect_bump_alpha(
            material, data, tree, index, channel_id == 8, (x, y))
    if with_color:
        if bump_value is not None:
            rgb = _raster_bump_rgb(
                tree, bump_value, (x, y), f"bmd_it{index}_bump_rgb")
            rgb[ANIM_PROP] = "indirect"
            rgb["bmd_indirect_stage"] = index
        elif color_mode == "channel":
            rgb = _bpk_rgb(tree, "mat", color_value, (x, y), suffix,
                           f"Material Color {color_channel}",
                           index=color_channel)
        else:
            rgb = _raster_constant_rgb(
                tree, (x, y), f"bmd_ras_const{suffix}", "Raster One"
                if color_mode == "one" else "Raster Zero",
                (1.0, 1.0, 1.0) if color_mode == "one" else (0.0, 0.0, 0.0))
    else:
        rgb = None
    if with_alpha:
        if bump_value is not None:
            alpha = bump_value
        elif alpha_mode == "channel":
            alpha = _bpk_alpha(tree, "mat", alpha_value, (x, y + 120.0),
                               suffix,
                               f"Material Color alpha {alpha_channel}",
                               index=alpha_channel)
        else:
            alpha = _raster_constant_alpha(
                tree, 1.0 if alpha_mode == "one" else 0.0,
                (x, y + 120.0), f"bmd_ras_const_a{suffix}",
                "Raster One" if alpha_mode == "one" else "Raster Zero Alpha")
    else:
        alpha = None

    color_entry = (_color_channel_entry(data, color_channel, False)
                   if bump_value is None and color_mode == "channel" else None)
    alpha_entry = (_color_channel_entry(data, alpha_channel, True)
                   if bump_value is None and alpha_mode == "channel" else None)
    color_vertex = bool(color_entry and len(color_entry) > 1
                        and int(color_entry[1]) == 1)
    alpha_vertex = bool(alpha_entry and len(alpha_entry) > 1
                        and int(alpha_entry[1]) == 1)

    def _vertex_node(layer_channel, part):
        name = f"bmd_ras_vc{part}{suffix}"
        node = tree.nodes.get(name)
        if node is None or node.type != "VERTEX_COLOR":
            if node is not None:
                tree.nodes.remove(node)
            node = tree.nodes.new("ShaderNodeVertexColor")
            node.name = name
            node[ANIM_PROP] = ANIM_TEV_VC
        node.layer_name = (color_attribute_name(material,
                                                channel=layer_channel)
                           or f"Col{int(layer_channel)}")
        node.location = (anchor.location.x - 400.0,
                         anchor.location.y - 620.0)
        return node

    vc_color = None
    if color_vertex and rgb is not None:
        vc_color = _vertex_node(color_channel, "")
    vc_alpha = vc_color
    if alpha_vertex and alpha is not None:
        if not (vc_color is not None and color_channel == alpha_channel):
            vc_alpha = _vertex_node(alpha_channel, "_a")

    color_out = None
    if rgb is not None:
        if vc_color is not None:
            name = f"bmd_ras_color{suffix}"
            color = tree.nodes.get(name)
            if (color is None or color.type != "VECT_MATH"
                    or color.operation != "MULTIPLY"):
                if color is not None:
                    tree.nodes.remove(color)
                color = tree.nodes.new("ShaderNodeVectorMath")
                _hide_node_options(color)
                color.operation = "MULTIPLY"
                color.name = name
            color.location = (anchor.location.x - 600.0,
                              anchor.location.y - 300.0)
            _link(tree, color.inputs[0], rgb.outputs[0])
            _link(tree, color.inputs[1], vc_color.outputs["Color"])
            color[ANIM_PROP] = ANIM_TEV_RAS
            color["bmd_ras_kind"] = "color"
            color_out = color.outputs["Vector"]
        else:
            color_out = rgb.outputs[0]

    alpha_out = None
    if alpha is not None:
        alpha_socket = (alpha.outputs[0]
                        if hasattr(alpha, "outputs") else alpha)
        if vc_alpha is not None:
            name = f"bmd_ras_alpha{suffix}"
            node = tree.nodes.get(name)
            if (node is None or node.type != "MATH"
                    or node.operation != "MULTIPLY"):
                if node is not None:
                    tree.nodes.remove(node)
                node = tree.nodes.new("ShaderNodeMath")
                _hide_node_options(node)
                node.operation = "MULTIPLY"
                node.name = name
            node.location = (anchor.location.x - 600.0,
                             anchor.location.y - 460.0)
            _link(tree, node.inputs[0], alpha_socket)
            _link(tree, node.inputs[1], vc_alpha.outputs["Alpha"])
            node[ANIM_PROP] = ANIM_TEV_RAS
            node["bmd_ras_kind"] = "alpha"
            alpha_out = node.outputs[0]
        else:
            alpha_out = alpha_socket
    return color_out, alpha_out


def has_tev_graph(material):
    tree = getattr(material, "node_tree", None)
    return tree is not None and any(
        node.get(ANIM_PROP) == ANIM_TEV_STAGE for node in tree.nodes)


def _final_stage_outputs(tree):
    nodes = [node for node in tree.nodes
             if node.get(ANIM_PROP) == ANIM_TEV_STAGE]
    if not nodes:
        return None, None
    nodes.sort(key=lambda item: int(item.get("bmd_tev_index", 0)))
    material = material_for_node(nodes[0])
    mutes = _tev_stage_mute_map(material) if material is not None else {}
    color = None
    alpha = None
    for node in nodes:
        index = int(node.get("bmd_tev_index", 0))
        mute_color, mute_alpha = mutes.get(index, (False, False))
        if not mute_color:
            color = node.outputs.get("Color")
        if not mute_alpha:
            alpha = node.outputs.get("Alpha")
    if color is None:
        color = (0.0, 0.0, 0.0, 1.0)
    if alpha is None:
        alpha = 0.0
    return color, alpha


def _selection(values, index):
    if not values:
        return 0
    try:
        return int(values[index])
    except (IndexError, TypeError, ValueError):
        return 0


def _konst_value(selector):
    if 0 <= selector <= 7:
        value = _KONST_VALUES[selector]
        return value, value, value, 1.0
    return 0.0, 0.0, 0.0, 1.0


def _konst_alpha_value(selector):
    return _KONST_VALUES[selector] if 0 <= selector <= 7 else 0.0


class _TevBuilder:
    """Resolve TEV selectors to linked sockets or constant values."""

    def __init__(self, material, data, anchor, slot_nodes, stages,
                 raster_scale=1.0, stage_nodes=None):
        self.tree = material.node_tree
        self.material = material
        self.data = data
        self.anchor = anchor
        self.slot_nodes = slot_nodes
        self.stage_nodes = dict(stage_nodes or {})
        self.stages = dict(stages)
        self.raster_scale = raster_scale
        self.raster_nodes = {}
        self.raster_cache = {}
        self.texture_cache = {}
        self.swap_nodes = {}
        self.prev_color = (0.0, 0.0, 0.0, 1.0)
        self.prev_alpha = 0.0
        # Values a TEV stage wrote to C0-C2 / the colour registers.  A later
        # stage that selects that register must read the written value, not
        # the static MAT3 entry (GX registers start at the material values and
        # are overwritten as the stages run).
        self.reg_color = {}
        self.reg_alpha = {}
        self.brk_color = {}
        self.brk_alpha = {}
        self.k_rgb = {}
        self.k_alpha = {}
        self.k_channels = {}
        self.mute_map = _tev_stage_mute_map(material)
        self.last_color_reg = 0
        self.last_alpha_reg = 0

    def mute_flags(self, stage_index):
        try:
            return self.mute_map.get(int(stage_index), (False, False))
        except (TypeError, ValueError):
            return False, False

    def final_outputs(self):
        if self.last_color_reg in (1, 2, 3):
            color = self.reg_color.get(self.last_color_reg - 1,
                                       self.prev_color)
        else:
            color = self.prev_color
        if self.last_alpha_reg in (1, 2, 3):
            alpha = self.reg_alpha.get(self.last_alpha_reg - 1,
                                       self.prev_alpha)
        else:
            alpha = self.prev_alpha
        return color, alpha

    def _register(self, index, alpha=False, raw=False):
        written = self.reg_alpha if alpha else self.reg_color
        if index in written:
            return written[index]
        cache = self.brk_alpha if alpha else self.brk_color
        key = (index, raw)
        if key not in cache:
            values = self.data.get("tevColor") or []
            fallback = [0, 0, 0, 0] if index == 3 else [255, 255, 255, 255]
            value = values[index] if index < len(values) else fallback
            location = (self.anchor.location.x - 740.0,
                        self.anchor.location.y + 260.0 + 140.0 * index)
            # GX TEV inputs: A/B/C wrap the register to its low byte, while
            # the D input uses the signed register value directly.  Signed
            # RGB D nodes use CombineColor because ShaderNodeRGB clamps
            # negative components to 0 (Value nodes accept negatives).
            suffix = "_d" if raw else ""
            base_label = "Prev" if index == 3 else f"C{index}"
            if alpha:
                node = _anim_alpha(
                    self.tree, f"bmd_brk_c{index}_a{suffix}", ANIM_BRK,
                    value, (location[0], location[1] - 100.0),
                    f"{base_label} alpha", table="c", index=index,
                    wrap=not raw)
            elif raw:
                node = _anim_signed_rgb(
                    self.tree, f"bmd_brk_c{index}_d", ANIM_BRK, value,
                    location, base_label, table="c", index=index)
            else:
                node = _anim_rgb(
                    self.tree, f"bmd_brk_c{index}", ANIM_BRK, value,
                    location, base_label, table="c", index=index,
                    wrap=True)
            cache[key] = node.outputs[0]
        return cache[key]

    def _k_rgb_node(self, index):
        if index not in self.k_rgb:
            values = self.data.get("kColor") or []
            value = (values[index]
                     if index < len(values) else [255, 255, 255, 255])
            location = (self.anchor.location.x - 560.0,
                        self.anchor.location.y + 260.0 + 140.0 * index)
            self.k_rgb[index] = _anim_rgb(
                self.tree, f"bmd_brk_k{index}", ANIM_BRK, value, location,
                f"K{index}", table="k", index=index)
        return self.k_rgb[index]

    def _k_alpha_node(self, index):
        if index not in self.k_alpha:
            values = self.data.get("kColor") or []
            value = (values[index]
                     if index < len(values) else [255, 255, 255, 255])
            location = (self.anchor.location.x - 560.0,
                        self.anchor.location.y + 160.0 + 140.0 * index)
            self.k_alpha[index] = _anim_alpha(
                self.tree, f"bmd_brk_k{index}_a", ANIM_BRK, value, location,
                f"K{index} alpha", table="k", index=index)
        return self.k_alpha[index]

    def _k_channel(self, index, channel):
        key = (index, channel)
        if key not in self.k_channels:
            rgb = self._k_rgb_node(index)
            name = f"bmd_brk_k{index}_{channel.lower()}"
            node = self.tree.nodes.get(name)
            if node is None:
                node = self.tree.nodes.new("ShaderNodeSeparateColor")
                _hide_node_options(node)
                node.name = name
                node[ANIM_PROP] = ANIM_BRK
                node["bmd_anim_table"] = "k"
                node["bmd_anim_index"] = int(index)
                node.location = (rgb.location.x + 220.0, rgb.location.y)
                self.tree.links.new(rgb.outputs[0], node.inputs["Color"])
            self.k_channels[key] = node.outputs[channel]
        return self.k_channels[key]

    def _konst_color(self, stage_index):
        selector = _selection(self.data.get("kColorSel"), stage_index)
        if selector <= 7:
            return _konst_value(selector)
        if selector <= 11:
            return 0.0, 0.0, 0.0, 1.0
        if selector <= 15:
            return self._k_rgb_node(selector - 12).outputs[0]
        if selector <= 27:
            channel = _KONST_CHANNELS[(selector - 16) // 4]
            return self._k_channel((selector - 16) % 4, channel)
        if selector <= 31:
            return self._k_alpha_node(selector - 28).outputs[0]
        return 0.0, 0.0, 0.0, 1.0

    def _konst_alpha(self, stage_index):
        selector = _selection(self.data.get("kAlphaSel"), stage_index)
        if selector <= 7:
            return _konst_alpha_value(selector)
        if selector <= 15:
            return 0.0
        if selector <= 27:
            channel = _KONST_CHANNELS[(selector - 16) // 4]
            return self._k_channel((selector - 16) % 4, channel)
        if selector <= 31:
            return self._k_alpha_node(selector - 28).outputs[0]
        return 0.0

    def _texture_node(self, stage_index):
        orders = self.data.get("tevOrder") or []
        if stage_index >= len(orders) or not orders[stage_index]:
            return None, None
        slot = orders[stage_index][1]
        node = self.stage_nodes.get(int(stage_index))
        if node is None:
            node = self.slot_nodes.get(slot)
        return node, slot

    def _swap_node(self, stage_index, side):
        """Group node applying one stage-side Swap Table in preview."""
        key = (int(stage_index), str(side))
        if key in self.swap_nodes:
            return self.swap_nodes[key]
        table = stage_swap_table_index(
            self.material, int(stage_index), side, self.data)
        if table is None or _swap_table_is_identity_data(self.data, table):
            self.swap_nodes[key] = None
            return None
        group = _build_swap_table_group(
            self.material, int(table), self.data)
        node = None
        for item in self.tree.nodes:
            if (item.type == "GROUP"
                    and item.get("bmd_swap_preview_stage") == int(stage_index)
                    and item.get("bmd_swap_preview_side") == side):
                node = item
                break
        if node is None:
            node = self.tree.nodes.new("ShaderNodeGroup")
            _hide_node_options(node)
            node["bmd_swap_preview_stage"] = int(stage_index)
            node["bmd_swap_preview_side"] = side
        node.node_tree = group
        node.label = f"SwapTable {int(table)}"
        try:
            node.name = (f"SwapTable{int(table)}_{int(stage_index)}_"
                         f"{str(side)[0].lower()}")
        except Exception:
            pass
        node.location = (
            self.anchor.location.x - 620.0,
            self.anchor.location.y - 220.0 - 260.0 * int(stage_index)
            - (0.0 if side == "TEXTURE" else 140.0))
        self.swap_nodes[key] = node
        return node

    def _apply_swap(self, stage_index, side, color, alpha, want_alpha=False):
        node = self._swap_node(stage_index, side)
        if node is None:
            return alpha if want_alpha else color
        _put(self.tree, node.inputs["Color"], color)
        _put(self.tree, node.inputs["Alpha"], alpha)
        return node.outputs["Alpha" if want_alpha else "Color"]

    def _texture_pair(self, stage_index):
        key = int(stage_index)
        if key in self.texture_cache:
            return self.texture_cache[key]
        node, slot = self._texture_node(key)
        if node is None:
            pair = ((1.0, 1.0, 1.0, 1.0), 1.0)
        else:
            color_slot = node.get(TEV_COLOR_SLOT_PROP, slot)
            pair = (_texture_color(self.tree, node, int(color_slot)),
                    node.outputs["Alpha"])
        self.texture_cache[key] = pair
        return pair

    def _texture_color(self, stage_index):
        """sRGB-recovered texture colour with the stage Swap Table applied."""
        color, alpha = self._texture_pair(stage_index)
        return self._apply_swap(stage_index, "TEXTURE", color, alpha, False)

    def _texture_alpha(self, stage_index):
        """Raw texture alpha with the stage Swap Table applied."""
        color, alpha = self._texture_pair(stage_index)
        return self._apply_swap(stage_index, "TEXTURE", color, alpha, True)

    def _raster_pair(self, stage_index):
        """Raster chain of one TEV stage, built on first use."""
        pair = self.raster_cache.get(stage_index)
        if pair is not None:
            return pair
        stage = self.stages.get(stage_index) or {}
        color_in = [int(arg) for arg in (stage.get("colorIn") or [])]
        alpha_in = [int(arg) for arg in (stage.get("alphaIn") or [])]
        with_color = 10 in color_in
        with_alpha = 5 in alpha_in or 11 in color_in
        if with_color or with_alpha:
            pair = _build_raster(self.material, self.data, with_alpha,
                                 with_color, stage_index)
        else:
            pair = (None, None)
        self.raster_cache[stage_index] = pair
        return pair

    def _raster_alpha_raw(self, stage_index):
        _color, alpha = self._raster_pair(stage_index)
        return alpha if alpha is not None else 1.0

    def _raster_color_raw(self, stage_index):
        """Raster colour before the Swap Table.

        Lit Raster brightness is applied inside the TEV Stage group (see
        ``_fill_tev_group``), never as an external Multiply node.
        """
        color, _alpha = self._raster_pair(stage_index)
        return color if color is not None else (1.0, 1.0, 1.0, 1.0)

    def _raster_alpha(self, stage_index):
        return self._apply_swap(
            stage_index, "RASTER", self._raster_color_raw(stage_index),
            self._raster_alpha_raw(stage_index), True)

    def _raster_color(self, stage_index):
        return self._apply_swap(
            stage_index, "RASTER", self._raster_color_raw(stage_index),
            self._raster_alpha_raw(stage_index), False)

    def color(self, argument, stage_index, raw=False):
        argument = int(argument)
        if argument == 0:
            return self._register(3, alpha=False, raw=raw)
        if argument == 1:
            return self._register(3, alpha=True, raw=raw)
        if 2 <= argument <= 7:
            return self._register((argument - 2) // 2,
                                  alpha=bool(argument & 1), raw=raw)
        if argument == 8:
            return self._texture_color(stage_index)
        if argument == 9:
            return self._texture_alpha(stage_index)
        if argument in (10, 11):
            if argument == 10:
                return self._raster_color(stage_index)
            return self._raster_alpha(stage_index)
        if argument == 12:
            return 1.0, 1.0, 1.0, 1.0
        if argument == 13:
            return 0.5, 0.5, 0.5, 1.0
        if argument == 14:
            return self._konst_color(stage_index)
        return 0.0, 0.0, 0.0, 1.0

    def alpha(self, argument, stage_index, raw=False):
        argument = int(argument)
        if argument == 0:
            return self._register(3, alpha=True, raw=raw)
        if 1 <= argument <= 3:
            return self._register(argument - 1, alpha=True, raw=raw)
        if argument == 4:
            return self._texture_alpha(stage_index)
        if argument == 5:
            return self._raster_alpha(stage_index)
        if argument == 6:
            return self._konst_alpha(stage_index)
        return 0.0


def _open_node_groups():
    """Node groups an editor has open; they must not be freed from Python.

    Removing a group that a Node Editor is currently editing leaves the editor
    with a dangling tree, which crashes (e.g. when an undo step then restores
    the file).
    """
    trees = set()
    try:
        for window in bpy.context.window_manager.windows:
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in screen.areas:
                if area.type != "NODE_EDITOR":
                    continue
                space = area.spaces.active
                for attr in ("node_tree", "edit_tree"):
                    tree = getattr(space, attr, None)
                    if tree is not None:
                        try:
                            trees.add(tree.as_pointer())
                        except ReferenceError:
                            pass
    except Exception:
        pass
    return trees


def _build_unlit_output(material, tree, color, alpha, kind, ref, anchor=None):
    """Preview an unlit GX TEV material with an Emission surface.

    GX materials whose TEV Raster input does not come from a lit colour channel
    ignore scene lights.  Principled would make them react to Blender lights,
    so the final TEV colour goes through Emission instead (with a Transparent
    + Mix Shader visibility path for Cutout / Translucent alpha modes).
    """
    if color is None:
        return False
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    if anchor is not None and not isinstance(anchor, (tuple, list)):
        location = getattr(anchor, "location", None)
        anchor = ((location.x, location.y)
                  if location is not None else None)
    origin = _blend_origin(tree, output, anchor)
    emission_location = (origin[0] + 170.0, origin[1])
    alpha_ref = int(ref) if ref is not None else 128
    visibility = 1.0
    base = (emission_location[0] - 220.0, emission_location[1] - 80.0)
    if kind == mat3.RENDER_CUTOUT:
        test = _alpha_test_socket(
            tree, alpha, _alpha_compare_for(material, kind, alpha_ref),
            base, ROLE_UNLIT, "bmd_unlit_alpha_test")
        if test is True:
            visibility = 1.0
        elif test is False:
            visibility = 0.0
        else:
            visibility = test
    elif kind == mat3.RENDER_TRANSLUCENT:
        compare = _alpha_compare_for(material, kind, alpha_ref)
        test = _alpha_test_socket(
            tree, alpha, compare, base, ROLE_UNLIT, "bmd_unlit_alpha_test")
        if test is False:
            visibility = 0.0
        elif test is True:
            visibility = alpha
        else:
            visibility = _fmul(
                tree, alpha, test,
                (emission_location[0] - 40.0, emission_location[1] - 80.0))
            node = getattr(visibility, "node", None)
            if node is not None:
                node[ROLE_PROP] = ROLE_UNLIT
    if isinstance(visibility, bool):
        visibility = 1.0 if visibility else 0.0

    if isinstance(visibility, (int, float)) and float(visibility) <= 1e-6:
        transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
        transparent.name = "bmd_unlit_transparent"
        transparent[ROLE_PROP] = ROLE_UNLIT
        transparent.location = emission_location
        transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        _unlink(tree, output.inputs["Surface"])
        tree.links.new(transparent.outputs[0], output.inputs["Surface"])
        _set_surface_method(material, kind)
        return True

    linear = _srgb_to_linear_node(
        tree, color, location=(emission_location[0] - 170.0,
                               emission_location[1]))
    linear_node = getattr(linear, "node", None)
    if linear_node is not None:
        linear_node[ROLE_PROP] = ROLE_UNLIT
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.name = "bmd_unlit_emission"
    emission.height = 100.0
    emission[ROLE_PROP] = ROLE_UNLIT
    emission.location = emission_location
    _link(tree, emission.inputs["Color"], linear)
    emission.inputs["Strength"].default_value = 1.0

    if isinstance(visibility, (int, float)):
        if float(visibility) >= 1.0 - 1e-6:
            _unlink(tree, output.inputs["Surface"])
            tree.links.new(emission.outputs[0], output.inputs["Surface"])
            _set_surface_method(material, kind)
            return True
        mix_factor = float(visibility)
    else:
        mix_factor = visibility

    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    transparent.name = "bmd_unlit_transparent"
    transparent[ROLE_PROP] = ROLE_UNLIT
    transparent.location = (origin[0] + 170.0, origin[1] - 140.0)
    transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.name = "bmd_unlit_mix"
    mix[ROLE_PROP] = ROLE_UNLIT
    mix.location = (origin[0] + 340.0, origin[1])
    if hasattr(mix_factor, "is_linked"):
        _link(tree, mix.inputs[0], mix_factor)
    else:
        mix.inputs[0].default_value = float(mix_factor)
    _link(tree, mix.inputs[1], transparent.outputs[0])
    _link(tree, mix.inputs[2], emission.outputs[0])
    _unlink(tree, output.inputs["Surface"])
    tree.links.new(mix.outputs[0], output.inputs["Surface"])
    _set_surface_method(material, kind)
    return True


def _build_tev_final_output(material, tree, data, final_color, final_alpha,
                            special, blend_kind, bsdf, anchor=None):
    """Connect the final TEV color/alpha to the preview output chain."""
    if special:
        if blend_kind == PREVIEW_ADDITIVE:
            linear_color = _srgb_to_linear_node(tree, final_color)
            _build_additive_output(material, tree, linear_color,
                                   final_alpha, data)
        elif blend_kind == PREVIEW_SUBTRACT:
            _build_subtract_output(material, tree, final_color, final_alpha)
        elif blend_kind == PREVIEW_BLEND:
            _build_blend_output(material, tree, final_color, final_alpha,
                                data)
        else:
            _build_replace_output(material, tree, final_color, data,
                                  final_alpha)
        return True

    kind, ref = mat3.classify_alpha(data)
    if kind == mat3.RENDER_TRANSLUCENT and not mat3.blend_uses_alpha(data):
        kind = mat3.RENDER_OPAQUE
    if not _raster_is_lit(data):
        output = _node(tree, "OUTPUT_MATERIAL")
        if bsdf is not None:
            if output is not None:
                output["bmd_bsdf_home"] = [bsdf.location.x,
                                           bsdf.location.y]
            tree.nodes.remove(bsdf)
        _build_unlit_output(material, tree, final_color, final_alpha,
                            kind, ref, anchor=anchor)
        return True

    if bsdf is None:
        _output, bsdf = ensure_output_bsdf(tree)
    linear_color = _srgb_to_linear_node(tree, final_color)
    _link(tree, bsdf.inputs["Base Color"], linear_color)
    if kind == mat3.RENDER_OPAQUE or not hasattr(final_alpha, "is_linked"):
        _unlink(tree, bsdf.inputs["Alpha"])
        _set_surface_method(material, mat3.RENDER_OPAQUE)
    else:
        apply_alpha(material, tree, bsdf, [final_alpha], kind,
                    int(ref) if ref is not None else 128)
    return True


def _build_tev_chain(material, data, anchor, slot_nodes, stages,
                     special, blend_kind, bsdf, stage_nodes=None):
    """Build or rebuild only the TEV stage/raster/output chain."""
    tree = material.node_tree
    # TEV colour input 10 is the raster colour, 11 is the raster alpha.
    # Each stage builds its own raster chain (with its own Color Attribute
    # node) so the TEV blocks stay self-contained.
    cancel_scales, raster_scale = _raster_model(stages, data)
    builder = _TevBuilder(material, data, anchor, slot_nodes, stages,
                          raster_scale=raster_scale,
                          stage_nodes=stage_nodes)
    for stage_index, stage in stages:
        mute_color, mute_alpha = builder.mute_flags(stage_index)
        if mute_color and mute_alpha:
            continue
        node = _add_stage_node(
            tree, material, stage_index, stage, anchor, data,
            stage_index in cancel_scales, raster_scale,
            mute_color=mute_color, mute_alpha=mute_alpha)
        color_args = list(stage.get("colorIn") or [15, 15, 15, 15])
        alpha_args = list(stage.get("alphaIn") or [7, 7, 7, 7])
        if not mute_color:
            for label, argument in zip(("Color A", "Color B", "Color C",
                                        "Color D"), color_args):
                _put(tree, node.inputs[label],
                     builder.color(argument, stage_index,
                                   raw=(label == "Color D")))
        if not mute_alpha:
            for label, argument in zip(("Alpha A", "Alpha B", "Alpha C",
                                        "Alpha D"), alpha_args):
                _put(tree, node.inputs[label],
                     builder.alpha(argument, stage_index,
                                   raw=(label == "Alpha D")))

        # "prev" is a persistent register: a stage updates it only when its
        # destination is Prev.  Writing to C0-C2 leaves prev untouched.
        if not mute_color:
            color = node.outputs["Color"]
            color_reg = int(stage.get("colorReg", 0) or 0)
            if color_reg in (1, 2, 3):
                builder.reg_color[color_reg - 1] = color
            else:
                builder.reg_color[3] = color
                builder.prev_color = color
            builder.last_color_reg = color_reg
        if not mute_alpha:
            alpha = node.outputs["Alpha"]
            alpha_reg = int(stage.get("alphaReg", 0) or 0)
            if alpha_reg in (1, 2, 3):
                builder.reg_alpha[alpha_reg - 1] = alpha
            else:
                builder.reg_alpha[3] = alpha
                builder.prev_alpha = alpha
            builder.last_alpha_reg = alpha_reg

    final_color, final_alpha = builder.final_outputs()
    _build_tev_final_output(material, tree, data, final_color, final_alpha,
                            special, blend_kind, bsdf, anchor=anchor)
    if _tev_mute_used(material):
        try:
            _prune_muted_preview_nodes(material)
        except Exception:
            pass
    layout_material_tree(material)
    sync_frontface_culling(material)


def build_standard_material_nodes(material, data, images):
    """Build a plain Principled BSDF with Image Texture nodes for *data*.

    Used when shader import is disabled (and as the fallback for a material
    without TEV stages): only the textures used by the material are assigned
    to standard image nodes; texture 0 feeds the Principled BSDF.
    """
    if material is None:
        return False
    try:
        material.use_nodes = True
    except Exception:
        pass
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.name = "Material Output"
    output.location = (300.0, 0.0)
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (0.0, 0.0)
    roughness = bsdf.inputs.get("Roughness")
    if roughness is not None:
        roughness.default_value = 1.0
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    names = list((data or {}).get("texNames") or [])[:8]
    images = images or {}
    nodes_by_name = {}
    slot_nodes = {}
    for slot, name in enumerate(names):
        if not name:
            continue
        key = str(name)
        node = nodes_by_name.get(key)
        if node is None:
            node = tree.nodes.new("ShaderNodeTexImage")
            image = images.get(key)
            if image is not None:
                node.image = image
            node.label = key
            count = len(nodes_by_name)
            node.location = (-360.0 - 320.0 * (count // 4),
                             -300.0 * (count % 4))
            nodes_by_name[key] = node
        slot_nodes[slot] = node
    primary = slot_nodes.get(0)
    if primary is None:
        primary = next(iter(slot_nodes.values()), None)
    if primary is not None:
        tree.links.new(primary.outputs["Color"], bsdf.inputs["Base Color"])
        tree.links.new(primary.outputs["Alpha"], bsdf.inputs["Alpha"])
    return True


def build_import_nodes(material, data, images, scale=0.01, samplers=None):
    """Rebuild an imported BMD material's preview nodes from TEV data."""
    try:
        material.use_nodes = True
    except Exception:
        pass
    tree = material.node_tree
    if tree is None:
        return
    if not material.get(bc.MATERIAL_LAST_NAME_PROP):
        material[bc.MATERIAL_LAST_NAME_PROP] = str(material.name)
    tree.nodes.clear()
    protected = _open_node_groups()
    for group in list(bpy.data.node_groups):
        if (group.get("bmd_tev_owner") == material.name
                or group.get("bmd_pos_texgen_owner") == material.name
                or group.get("bmd_wrap_owner") == material.name):
            if group.users == 0:
                try:
                    if group.as_pointer() in protected:
                        continue
                except ReferenceError:
                    continue
                bpy.data.node_groups.remove(group)
    _ensure_output(tree)
    stages = _used_stages(data)
    blend_kind = blend_preview_kind(material, data)
    special = blend_kind is not None
    unlit_tev = bool(stages) and not special and not _raster_is_lit(data)
    bsdf = None
    if not special and not unlit_tev:
        _output, bsdf = ensure_output_bsdf(tree)
    anchor = _layout_node(tree)
    unit_scale = (1.0 / float(scale)) if scale else 100.0

    if not stages:
        build_standard_material_nodes(material, data, images)
        sync_frontface_culling(material)
        _mark_preview_synced(material)
        return

    tex_names = data.get("texNames") or [None] * 8
    # Every texture map a stage samples gets a node, even when the model has no
    # image for it yet (a shader moved from another model): the node stays empty
    # and the user can drop an image in, instead of the stage losing its texture.
    used_maps = set()
    for _index, stage in stages:
        if not _stage_uses_texture(stage):
            continue
        orders = data.get("tevOrder") or []
        if _index < len(orders) and orders[_index]:
            used_maps.add(int(orders[_index][1]))
    # Indirect-map textures are sampled through indTexOrder, not tevOrder:
    # without their slot here a preset whose indirect texture is missing would
    # silently lose the whole indirect branch.
    for entry in _indirect_preview_entries(data):
        used_maps.add(int(entry["texmap"]))
    slot_nodes = {}
    # The material's own slot map is the authority for which slots exist, so
    # an empty preset texture (created by the shader import for a missing
    # image) gets its node exactly like a texture from the BMD itself.
    bound_slots = bc.material_texture_slots(material)
    for slot in range(8):
        texture_name = tex_names[slot] if slot < len(tex_names) else None
        if texture_name is None and slot not in used_maps:
            if slot >= len(bound_slots) or bound_slots[slot] is None:
                continue
        image = images.get(texture_name) if texture_name else None
        slot_nodes[slot] = ensure_texture_node(
            material, slot, image,
            attach_uv=False,
            sampler=(samplers or {}).get(texture_name))

    context_result = _sync_tev_texture_contexts(
        material, data, stages, slot_nodes, unit_scale=unit_scale)
    stage_nodes = context_result["stage_nodes"]
    _apply_indirect_offsets(material, data, stages, slot_nodes, unit_scale,
                            stage_nodes=stage_nodes)
    _apply_unused_texture_matrix_previews(material, data)

    _build_tev_chain(material, data, anchor, slot_nodes, stages, special,
                     blend_kind, bsdf, stage_nodes=stage_nodes)
    _mark_preview_synced(material)


def rebuild_tev_preview(material):
    """Rebuild only the TEV chain, keeping textures and indirect branches."""
    data = material_data(material)
    if data is None:
        return False
    stages = _used_stages(data)
    tree = getattr(material, "node_tree", None)
    if tree is None or not stages:
        return False

    for node in list(tree.nodes):
        role = node.get(ANIM_PROP)
        if role in (ANIM_TEV_STAGE, ANIM_TEV_RAS, ANIM_TEV_VC,
                    ANIM_BRK, ANIM_BPK):
            tree.nodes.remove(node)
            continue
        if node.name == "bmd_tev_linear":
            tree.nodes.remove(node)
            continue
        if role == "indirect" and "_bump" in node.name:
            tree.nodes.remove(node)
            continue
        if node.get(ROLE_PROP) in (ROLE_BLEND_ADD, ROLE_BLEND_MULT,
                                   ROLE_BLEND_SUB, ROLE_BLEND_MIX,
                                   ROLE_UNLIT):
            tree.nodes.remove(node)
            continue
        if node.get(ALPHA_REF_PROP) is not None:
            tree.nodes.remove(node)
            continue

    strip_frontface_culling(tree)
    blend_kind = blend_preview_kind(material, data)
    special = blend_kind is not None
    unlit_tev = not special and not _raster_is_lit(data)
    bsdf = None
    if special or unlit_tev:
        bsdf_node = _node(tree, "BSDF_PRINCIPLED")
        if bsdf_node is not None:
            output = _node(tree, "OUTPUT_MATERIAL")
            if output is not None:
                output["bmd_bsdf_home"] = [bsdf_node.location.x,
                                           bsdf_node.location.y]
            tree.nodes.remove(bsdf_node)
    else:
        _output, bsdf = ensure_output_bsdf(tree)
    _ensure_output(tree)

    anchor = _layout_node(tree)
    slot_nodes = _canonical_slot_nodes(tree)
    context_result = _reconcile_tev_texture_branch(
        material, data, stages, slot_nodes)
    _build_tev_chain(material, data, anchor, slot_nodes, stages, special,
                     blend_kind, bsdf,
                     stage_nodes=context_result["stage_nodes"])
    _mark_preview_synced(material)
    return True


# ---------------------------------------------------------------------------
# Interactive material creation / refresh
# ---------------------------------------------------------------------------


def _created_material_texture_slots(material, owner):
    """Resolve the owner texture index assigned to each material slot."""
    slots = list(bc.material_texture_slots(material, owner))[:8]
    slots += [None] * (8 - len(slots))
    if any(slot is not None for slot in slots):
        return slots
    try:
        textures = bc.ensure_texture_list(owner)
    except Exception:
        textures = ()
    by_image = {}
    for index, texture in enumerate(textures):
        image = getattr(texture, "image", None)
        if image is not None:
            by_image.setdefault(image.as_pointer(), index)
    tree = getattr(material, "node_tree", None)
    if tree is not None:
        used = set()
        for node in tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None:
                continue
            index = by_image.get(node.image.as_pointer())
            if index is None:
                continue
            slot = (_tex_slot(node)
                    if str(node.name).startswith("bmd_tex") else None)
            if slot is None:
                slot = next((i for i in range(8) if i not in used), None)
            if slot is not None and 0 <= slot < 8 and slot not in used:
                slots[slot] = index
                used.add(slot)
    if not any(slot is not None for slot in slots) and len(textures):
        slots[0] = 0
    return slots


def _created_material_texture_names(slots, owner):
    """MAT3 texture keys matching *slots* in the owner texture list."""
    try:
        textures = bc.ensure_texture_list(owner)
    except Exception:
        textures = ()
    names = [None] * 8
    for slot, index in enumerate(slots[:8]):
        if index is None or not (0 <= index < len(textures)):
            continue
        texture = textures[index]
        names[slot] = (str(texture.key or "")
                       or bc.texture_slot_key(texture) or None)
    return names


def _standard_cutout_material_data(texture_name, texture_slot, names):
    """Standard cutout MAT3 with one TEV Stage (like imported besu_face_m)."""
    if texture_name:
        data = mat3.default_material(
            texture_name, use_vertex_colors=False, mode=mat3.RENDER_CUTOUT,
            cull_back=True, cull_front=False, alpha_ref=128)
        # Canonical opaque single-texture TEV layout.
        data["ambColor"] = [[16, 16, 16, 255], [0, 0, 0, 0]]
        data["colorChan"] = [
            [1, 0, 255, 2, 1, 0, 255, 255],
            [0, 0, 0, 2, 1, 0, 255, 255],
            [1, 0, 0, 1, 0, 0, 255, 255],
            [0, 0, 0, 0, 2, 0, 255, 255],
        ]
        data["texGenCount"] = 1
        data["texCoord"] = [[1, 4, 60, 255]] + [None] * 7
        data["texMtx"] = [copy.deepcopy(_IDENTITY_TEXMTX)] + [None] * 9
        data["kColor"] = [[0, 0, 0, 255], [255, 255, 255, 255],
                          [255, 255, 255, 255], [255, 255, 255, 255]]
        data["tevColor"] = [[0, 0, 0, 255], [255, 255, 255, 255],
                            [255, 255, 255, 255], [0, 0, 0, 0]]
        k_alpha = list(data.get("kAlphaSel") or [28] * 16)
        k_alpha[0] = 31
        data["kAlphaSel"] = k_alpha
        data["tevOrder"][0] = [0, int(texture_slot), 4, 255]
        data["tevSwapTable"] = [[0, 1, 2, 3] for _ in range(4)]
        stage = data["tevStage"][0]
        stage["colorIn"] = [14, 8, 10, 2]
        stage["colorScale"] = 2
        stage["alphaIn"] = [7, 6, 4, 7]
    else:
        data = mat3.default_material(
            None, use_vertex_colors=False, mode=mat3.RENDER_CUTOUT,
            cull_back=True, cull_front=False, alpha_ref=128)
    data["texNames"] = list(names[:8])
    return data


def _ensure_created_tev_graph(material):
    try:
        from . import tev_graph
        tev_graph.rebuild_material_graphs(material)
    except Exception:
        pass


def _prepare_material_animation_previews(material, owner):
    """Apply already imported material tracks after a material becomes BMD."""
    if (material is None or owner is None
            or not bc.material_preview_supported(material)):
        return
    try:
        tracks = list(material.bmd.tracks)
    except Exception:
        return
    for track in tracks:
        try:
            kind = str(track.type)
            if kind == "BTP":
                from . import btp_preview
                btp_preview.prepare_preview(
                    material, owner, None, int(track.tex_no))
            elif kind == "BPK":
                from . import bpk_preview
                bpk_preview.prepare_material(material)
            elif kind == "BRK":
                from . import brk_preview
                brk_preview.prepare_material(material)
            elif kind == "BTK":
                from . import btk_preview
                btk_preview.prepare_material(material)
        except Exception:
            pass


def create_material(material, owner, mode=None):
    """Create a full standard cutout BMD MAT3 material with one TEV Stage."""
    if material is None or owner is None:
        return False
    legacy_simple = bool(material.get("bmd_simple"))
    for key in ("bmd_simple", "bmd_simple_data", "bmd_simple_textures"):
        if key in material:
            try:
                del material[key]
            except Exception:
                pass
    try:
        material.use_fake_user = True
    except Exception:
        pass
    for key in ("bmd_shader_active", "bmd_shader_material",
                "bmd_texture_slots_backup", "bmd_shader_mode_backup",
                "bmd_shader_alpha_backup", "bmd_shader_cull_backup",
                "bmd_shader_created_slots"):
        if key in material:
            try:
                del material[key]
            except Exception:
                pass

    existing = None if legacy_simple else material_data(material)
    if existing is not None:
        images, samplers, _names = _owner_texture_maps(owner)
        try:
            build_import_nodes(
                material, existing, images,
                _material_scale(material, owner), samplers=samplers)
        except Exception:
            return False
        _ensure_created_tev_graph(material)
        _prepare_material_animation_previews(material, owner)
        return True

    slots = _created_material_texture_slots(material, owner)
    bc.set_material_texture_slots(material, slots)
    names = _created_material_texture_names(slots, owner)
    texture_slot = next((index for index, name in enumerate(names)
                         if name), None)
    texture_name = names[texture_slot] if texture_slot is not None else None
    data = _standard_cutout_material_data(
        texture_name, 0 if texture_slot is None else texture_slot, names)
    material["bmd_material"] = json.dumps(data, separators=(",", ":"))
    _apply_data_settings(material, data)
    capture_shader_defaults(material)
    images, samplers, _names = _owner_texture_maps(owner)
    try:
        build_import_nodes(
            material, data, images, _material_scale(material, owner),
            samplers=samplers)
    except Exception:
        return False
    _ensure_created_tev_graph(material)
    _prepare_material_animation_previews(material, owner)
    return True


def _capture_sources(tree):
    """Remove our generated link nodes, keeping their input sources.

    The vertex colour node itself is kept so toggling the Render Mode does not
    re-create it on every change.
    """
    generated = ROLES - {ROLE_VC}
    captured = {}

    def external_alpha(node, seen):
        """Follow generated alpha helpers back to the original alpha socket."""
        for socket in node.inputs:
            if not socket.is_linked:
                continue
            source = socket.links[0].from_socket
            source_node = source.node
            if source_node.get(ROLE_PROP) in {ROLE_ALPHA_MUL,
                                               ROLE_ALPHA_CUTOUT}:
                marker = id(source_node)
                if marker in seen:
                    continue
                seen.add(marker)
                found = external_alpha(source_node, seen)
                if found is not None:
                    return found
            elif source_node.get(ROLE_PROP) != ROLE_VC:
                return source
        return None

    for node in list(tree.nodes):
        role = node.get(ROLE_PROP)
        if role not in generated:
            continue
        if role == ROLE_VC_MIX:
            for socket in node.inputs:
                if socket.type == "RGBA" and socket.is_linked:
                    source = socket.links[0].from_socket
                    if source.node.get(ROLE_PROP) != ROLE_VC:
                        captured.setdefault("color", source)
        elif role in {ROLE_ALPHA_MUL, ROLE_ALPHA_CUTOUT}:
            source = external_alpha(node, set())
            if source is not None:
                captured.setdefault("alpha", source)

    for link in list(tree.links):
        if (link.from_node.get(ROLE_PROP) in generated
                or link.to_node.get(ROLE_PROP) in generated):
            tree.links.remove(link)
    for node in list(tree.nodes):
        if node.get(ROLE_PROP) in generated:
            tree.nodes.remove(node)

    return captured


FRONT_CULL_PROP = "bmd_frontface_cull"
_FRONT_CULL_NAMES = ("bmd_cull_geometry", "bmd_cull_math",
                     "bmd_cull_replace_mix", "bmd_cull_replace_transparent")


def strip_frontface_culling(tree):
    """Remove the preview Frontface Culling nodes and restore their link."""
    if tree is None:
        return False
    removed = False
    output = _node(tree, "OUTPUT_MATERIAL")
    # Replace without an alpha test gets a temporary visibility Mix only while
    # Frontface Culling is on; restore the direct Emission link first.
    replace_mix = tree.nodes.get("bmd_cull_replace_mix")
    if (replace_mix is not None and output is not None
            and output.inputs["Surface"].is_linked):
        link = output.inputs["Surface"].links[0]
        if (link.from_node == replace_mix
                and replace_mix.inputs[2].is_linked):
            _link(tree, output.inputs["Surface"],
                  replace_mix.inputs[2].links[0].from_socket)
    # Alpha/Strength multiplier: put the original source back.
    for node in list(tree.nodes):
        if node.name != "bmd_cull_math":
            continue
        for link in list(node.outputs[0].links):
            target = link.to_socket
            if node.inputs[0].is_linked:
                _link(tree, target, node.inputs[0].links[0].from_socket)
            else:
                _unlink(tree, target)
    # Subtract culling wraps Invert -> Mix -> Transparent.Color; restore the
    # direct Invert -> Transparent link before deleting the Mix.
    for node in list(tree.nodes):
        if node.type != "MIX" or not node.get(FRONT_CULL_PROP):
            continue
        if not node.inputs[7].is_linked:
            continue
        source = node.inputs[7].links[0].from_socket
        for link in list(node.outputs[2].links):
            _link(tree, link.to_socket, source)
    for node in list(tree.nodes):
        if node.get(FRONT_CULL_PROP) or node.name in _FRONT_CULL_NAMES:
            tree.nodes.remove(node)
            removed = True
    return removed


def _store_cull_data(material):
    """Keep the MAT3 cull byte in sync with both material checkboxes."""
    data = material_data(material)
    if data is None:
        return
    back = bool(getattr(material, "use_backface_culling", False))
    front = bool(getattr(getattr(material, "bmd", None),
                         "frontface_culling", False))
    cull = (2 if back else 0) | (1 if front else 0)
    try:
        current = int(data.get("cull", 0) or 0)
    except (TypeError, ValueError):
        current = 0
    if current != cull:
        data["cull"] = cull
        bc.set_active_mat3_json(material,
                                json.dumps(data, separators=(",", ":")))


def _relayout_after_cull(material, tree):
    """Re-pack the output side from the links, after culling is rewired.

    TEV materials only need the chain after the stages rebuilt; everything
    before them is untouched.  Previews without stages use the regular
    whole-tree layout.
    """
    has_stages = any(node.get(ANIM_PROP) == ANIM_TEV_STAGE
                     for node in tree.nodes)
    if has_stages:
        _layout_tail(tree)
    else:
        layout_material_tree(material)


def _apply_frontface_to_socket(tree, socket, target_node):
    """Multiply an alpha/strength socket by Geometry.Backfacing."""
    if socket is None:
        return False
    source = socket.links[0].from_socket if socket.is_linked else None

    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    geometry.name = "bmd_cull_geometry"
    geometry[FRONT_CULL_PROP] = 1
    geometry.parent = target_node.parent
    geometry.location = target_node.location

    factor = None
    if source is not None:
        factor = tree.nodes.new("ShaderNodeMath")
        _hide_node_options(factor)
        factor.name = "bmd_cull_math"
        factor.operation = "MULTIPLY"
        factor[FRONT_CULL_PROP] = 1
        factor.parent = target_node.parent
        factor.location = target_node.location
        _link(tree, factor.inputs[0], source)
        _link(tree, factor.inputs[1], geometry.outputs["Backfacing"])
        _link(tree, socket, factor.outputs[0])
    else:
        _link(tree, socket, geometry.outputs["Backfacing"])
    # Link first: the connected Backfacing output must stay visible.
    _collapse_node(geometry, 60.0)
    return True


def _apply_frontface_to_replace(tree, mix):
    """Scale the Replace visibility Mix by Geometry.Backfacing."""
    factor = mix.inputs[0]
    return _apply_frontface_to_socket(tree, factor, mix)


def _wrap_direct_replace_for_cull(tree, emission):
    """Wrap a direct Replace Emission in Transparent + Mix for culling.

    Built only while Frontface Culling is enabled; :func:`strip_frontface_culling`
    removes it again and restores the direct Emission link.
    """
    output = _node(tree, "OUTPUT_MATERIAL")
    if output is None:
        return False
    surface = output.inputs.get("Surface")
    if surface is None or not surface.is_linked:
        return False
    if surface.links[0].from_node != emission:
        return False
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    transparent.name = "bmd_cull_replace_transparent"
    transparent[FRONT_CULL_PROP] = 1
    transparent.parent = emission.parent
    transparent.location = (emission.location.x, emission.location.y - 160.0)
    transparent.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.name = "bmd_cull_replace_mix"
    mix[FRONT_CULL_PROP] = 1
    mix.location = (emission.location.x + 170.0, emission.location.y)
    _link(tree, mix.inputs[1], transparent.outputs[0])
    _link(tree, mix.inputs[2], emission.outputs[0])
    _unlink(tree, surface)
    tree.links.new(mix.outputs[0], surface)
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    geometry.name = "bmd_cull_geometry"
    geometry[FRONT_CULL_PROP] = 1
    geometry.parent = emission.parent
    geometry.location = (mix.location.x - 200.0, mix.location.y)
    _link(tree, mix.inputs[0], geometry.outputs["Backfacing"])
    _collapse_node(geometry, 60.0)
    return True


def _apply_frontface_to_dstcolor_filter(tree):
    """Frontface culling for the pure Transparent BSDF DstClr multiply path."""
    transparent = next(
        (node for node in tree.nodes
         if node.type == "BSDF_TRANSPARENT"
         and node.get(ROLE_PROP) == ROLE_BLEND_MIX), None)
    if transparent is None:
        return False
    color = transparent.inputs.get("Color")
    if color is None:
        return False
    mix = _new_rgba_mix(tree)
    mix.blend_type = "MIX"
    mix[FRONT_CULL_PROP] = 1
    mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    if color.is_linked:
        _link(tree, mix.inputs[7], color.links[0].from_socket)
    else:
        try:
            mix.inputs[7].default_value = tuple(color.default_value)
        except Exception:
            pass
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    geometry.name = "bmd_cull_geometry"
    geometry[FRONT_CULL_PROP] = 1
    geometry.parent = transparent.parent
    geometry.location = transparent.location
    mix.parent = transparent.parent
    mix.location = transparent.location
    _link(tree, mix.inputs[0], geometry.outputs["Backfacing"])
    _link(tree, color, mix.outputs[2])
    _collapse_node(geometry, 60.0)
    return True


def _apply_frontface_to_subtract(tree):
    """Wrap the subtract filter in a pass-through Mix for frontface culling."""
    translucent = next((node for node in tree.nodes
                        if node.type == "BSDF_TRANSPARENT"
                        and node.get(ROLE_PROP) == ROLE_BLEND_SUB), None)
    if translucent is None:
        return False
    color = translucent.inputs.get("Color")
    if color is None or not color.is_linked:
        return False
    source = color.links[0].from_socket

    mix = _new_rgba_mix(tree)
    mix.blend_type = "MIX"
    mix[FRONT_CULL_PROP] = 1
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    mix.parent = translucent.parent
    mix.location = translucent.location
    _link(tree, mix.inputs[7], source)
    _link(tree, color, mix.outputs[2])

    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    geometry.name = "bmd_cull_geometry"
    geometry[FRONT_CULL_PROP] = 1
    geometry.parent = translucent.parent
    geometry.location = translucent.location
    _link(tree, mix.inputs[0], geometry.outputs["Backfacing"])
    _collapse_node(geometry, 60.0)
    return True


def _apply_frontface_to_blend(tree):
    """Add frontface culling to the universal blend output.

    When an alpha-test Mix already exists, its factor and the Emission Strength
    are fed by one shared ``bmd_cull_math`` (test * Backfacing), so culling adds
    no second Mix.  Without an alpha test the transparent tint needs the Mix
    only when it is not already white; the emission is scaled through the
    ordinary alpha helper.
    """
    emission = next((node for node in tree.nodes
                     if node.type == "EMISSION"
                     and node.get(ROLE_PROP) == ROLE_BLEND_MIX), None)
    transparent = next((node for node in tree.nodes
                        if node.type == "BSDF_TRANSPARENT"
                        and node.get(ROLE_PROP) == ROLE_BLEND_MIX), None)
    if emission is None or transparent is None:
        return False

    test = tree.nodes.get("bmd_blend_alpha_test")
    if test is not None:
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        geometry.name = "bmd_cull_geometry"
        geometry[FRONT_CULL_PROP] = 1
        geometry.parent = emission.parent
        geometry.location = emission.location

        cull = tree.nodes.new("ShaderNodeMath")
        _hide_node_options(cull)
        cull.name = "bmd_cull_math"
        cull.operation = "MULTIPLY"
        cull[FRONT_CULL_PROP] = 1
        cull.parent = emission.parent
        cull.location = (emission.location.x - 200.0, emission.location.y)
        _link(tree, cull.inputs[0], test.outputs[0])
        _link(tree, cull.inputs[1], geometry.outputs["Backfacing"])

        strength = emission.inputs.get("Strength")
        if strength is not None and strength.is_linked:
            source = strength.links[0].from_node
            if source == test:
                _link(tree, strength, cull.outputs[0])
            elif source.type == "MATH":
                for socket in source.inputs:
                    if socket.is_linked and socket.links[0].from_node == test:
                        _link(tree, socket, cull.outputs[0])
                        break

        mix = next((node for node in tree.nodes
                    if node.type == "MIX" and node.data_type == "RGBA"
                    and node.get(ROLE_PROP) == ROLE_BLEND_MIX), None)
        if mix is not None:
            _link(tree, mix.inputs[0], cull.outputs[0])
        _collapse_node(geometry, 60.0)
        return True

    if not _apply_frontface_to_socket(
            tree, emission.inputs.get("Strength"), emission):
        return False

    color = transparent.inputs.get("Color")
    if color is None:
        return True
    source = color.links[0].from_socket if color.is_linked else None
    if source is None:
        try:
            default = tuple(color.default_value)
            if all(abs(float(value) - 1.0) < 1e-6 for value in default[:3]):
                # White tint means the background is untouched anyway; only
                # the emission needed the culling factor.
                return True
        except Exception:
            pass
    mix = _new_rgba_mix(tree)
    mix.blend_type = "MIX"
    mix[FRONT_CULL_PROP] = 1
    mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    if source is not None:
        _link(tree, mix.inputs[7], source)
    else:
        try:
            mix.inputs[7].default_value = tuple(color.default_value)
        except Exception:
            pass
    mix.parent = transparent.parent
    mix.location = transparent.location
    geometry = tree.nodes.get("bmd_cull_geometry")
    if geometry is not None:
        _link(tree, mix.inputs[0], geometry.outputs["Backfacing"])
    _link(tree, color, mix.outputs[2])
    return True


def sync_frontface_culling(material):
    """Hide front faces by multiplying the shader alpha by Backfacing."""
    if sync_suppressed():
        return False
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    removed = strip_frontface_culling(tree)
    _store_cull_data(material)
    applied = False
    if bool(getattr(getattr(material, "bmd", None),
                    "frontface_culling", False)):
        bsdf = _node(tree, "BSDF_PRINCIPLED")
        if bsdf is not None:
            applied = _apply_frontface_to_socket(
                tree, bsdf.inputs.get("Alpha"), bsdf)
        else:
            # Unlit TEV previews use Emission (+ optional visibility Mix).
            unlit_mix = tree.nodes.get("bmd_unlit_mix")
            if unlit_mix is not None:
                applied = _apply_frontface_to_socket(
                    tree, unlit_mix.inputs[0], unlit_mix)
            if not applied:
                unlit_emission = tree.nodes.get("bmd_unlit_emission")
                if unlit_emission is not None:
                    applied = _wrap_direct_replace_for_cull(
                        tree, unlit_emission)
            if not applied:
                # Replace with an alpha test is a Transparent/Emission Mix;
                # culling belongs on its visibility factor, not on Emission.
                replace_mix = tree.nodes.get("bmd_replace_mix")
                if replace_mix is not None:
                    applied = _apply_frontface_to_replace(tree, replace_mix)
            if not applied:
                # Replace without a test has a direct Emission link.  Wrap it
                # only while culling is enabled, so no extra nodes stay behind.
                replace_emission = next(
                    (node for node in tree.nodes
                     if node.type == "EMISSION"
                     and node.get(ROLE_PROP) == ROLE_BLEND_MULT), None)
                if replace_emission is not None:
                    applied = _wrap_direct_replace_for_cull(
                        tree, replace_emission)
            if not applied:
                # Additive previews have no Principled BSDF; their Emission
                # Strength is the equivalent alpha control.
                for node in tree.nodes:
                    if (node.type == "EMISSION"
                            and node.get(ROLE_PROP) == ROLE_BLEND_ADD):
                        applied = _apply_frontface_to_socket(
                            tree, node.inputs.get("Strength"), node)
                        if applied:
                            break
            if not applied:
                # Subtract is a Transparent BSDF tinted by 1-src; front
                # faces select the pass-through white instead.
                applied = _apply_frontface_to_subtract(tree)
            if not applied:
                # Universal blend output uses one visibility factor for both
                # the emission and the transparent tint.
                applied = _apply_frontface_to_blend(tree)
            if not applied:
                # DstClr source factor is a pure Transparent BSDF tint filter.
                applied = _apply_frontface_to_dstcolor_filter(tree)
    if applied or removed:
        _relayout_after_cull(material, tree)
    return applied or removed


def sync_shading(material):
    """Adjust alpha/output links for the material's render mode.

    The imported TEV graph is never rebuilt here; a Render Mode change only
    rewires the final alpha path (or swaps the special blend output).
    """
    if material is None or sync_suppressed():
        return
    tree = material.node_tree
    if tree is None:
        return
    # The culling wrapper is rebuilt around the final surface below; remove it
    # first so a Render Mode switch does not treat it as part of the BSDF chain.
    strip_frontface_culling(tree)
    has_tev = has_tev_graph(material)
    data = material_data(material) or {}
    blend = _material_blend(material)
    if blend is not None:
        data["blend"] = list(blend)
    blend_kind = blend_preview_kind(material, data) if has_tev else None

    if has_tev:
        try:
            _sync_tev_stage_lighting(material, data)
        except Exception:
            pass

    if blend_kind is not None:
        _capture_sources(tree)
        bsdf = _node(tree, "BSDF_PRINCIPLED")
        anchor = None
        if bsdf is not None:
            anchor = (bsdf.location.x, bsdf.location.y)
            output = _node(tree, "OUTPUT_MATERIAL")
            if output is not None:
                # Remember where the BSDF lived so switching back does not
                # shift the pair on every mode change.
                output["bmd_bsdf_home"] = [anchor[0], anchor[1]]
            tree.nodes.remove(bsdf)
        color, alpha = _final_stage_outputs(tree)
        if blend_kind == PREVIEW_ADDITIVE:
            linear_color = _srgb_to_linear_node(tree, color)
            _build_additive_output(material, tree, linear_color, alpha, data,
                                   anchor=anchor)
        elif blend_kind == PREVIEW_SUBTRACT:
            _build_subtract_output(material, tree, color, alpha, anchor=anchor)
        elif blend_kind == PREVIEW_BLEND:
            _build_blend_output(material, tree, color, alpha, data,
                                anchor=anchor)
        else:
            _build_replace_output(material, tree, color, data, alpha,
                                  anchor=anchor)
        _layout_tail(tree)
        sync_frontface_culling(material)
        return

    if any(node.get(ROLE_PROP) in (ROLE_BLEND_ADD, ROLE_BLEND_MULT,
                                   ROLE_BLEND_SUB, ROLE_BLEND_MIX,
                                   ROLE_UNLIT)
           for node in tree.nodes):
        _capture_sources(tree)

    # Imported TEV materials: unlit GX materials use Emission so scene lights
    # cannot affect them; lit materials keep the Principled BSDF path.
    if has_tev and not _raster_is_lit(data):
        bsdf = _node(tree, "BSDF_PRINCIPLED")
        anchor = None
        if bsdf is not None:
            anchor = (bsdf.location.x, bsdf.location.y)
            output = _node(tree, "OUTPUT_MATERIAL")
            if output is not None:
                output["bmd_bsdf_home"] = [anchor[0], anchor[1]]
            tree.nodes.remove(bsdf)
        kind, ref = mat3.classify_alpha(data)
        if (kind == mat3.RENDER_TRANSLUCENT
                and not mat3.blend_uses_alpha(data)):
            kind = mat3.RENDER_OPAQUE
        color, alpha = _final_stage_outputs(tree)
        _build_unlit_output(material, tree, color, alpha, kind, ref,
                            anchor=anchor)
        _layout_tail(tree)
        sync_frontface_culling(material)
        return

    _output, bsdf = ensure_output_bsdf(tree)
    _link_bsdf_output(material, tree)

    if has_tev:
        kind, ref = mat3.classify_alpha(data)
        if (kind == mat3.RENDER_TRANSLUCENT
                and not mat3.blend_uses_alpha(data)):
            kind = mat3.RENDER_OPAQUE
        _capture_sources(tree)
        _link_bsdf_output(material, tree)
        color, alpha = _final_stage_outputs(tree)
        linear_color = _srgb_to_linear_node(tree, color)
        _link(tree, bsdf.inputs["Base Color"], linear_color)
        apply_alpha(material, tree, bsdf, [alpha] if alpha else [], kind,
                    int(ref) if ref is not None else material.bmd.alpha_ref)
        _layout_tail(tree)
        sync_frontface_culling(material)
        return

    base_color = bsdf.inputs["Base Color"]
    alpha = bsdf.inputs["Alpha"]
    texture = main_texture_node(material)

    captured = _capture_sources(tree)
    _link_bsdf_output(material, tree)

    color_source = captured.get("color")
    if color_source is None and base_color.is_linked:
        color_source = base_color.links[0].from_socket
    if color_source is None and texture is not None:
        color_source = texture.outputs["Color"]

    alpha_source = captured.get("alpha")
    if alpha_source is None and alpha.is_linked:
        alpha_source = alpha.links[0].from_socket
    if alpha_source is None and texture is not None:
        alpha_source = texture.outputs["Alpha"]

    mode, ref = mat3.classify_alpha(data)
    if mode == mat3.RENDER_TRANSLUCENT and not mat3.blend_uses_alpha(data):
        mode = mat3.RENDER_OPAQUE
    alpha_ref = int(ref) if ref is not None else material.bmd.alpha_ref
    if mode not in READY_MODES:
        mode = mat3.RENDER_OPAQUE

    vc = None
    if material.get("bmd_material") and mat3.uses_vertex_colors(data):
        vc = add_vertex_color(tree, bsdf, color_attribute_name(material))
    else:
        for node in [node for node in tree.nodes
                     if node.get(ROLE_PROP) == ROLE_VC]:
            tree.nodes.remove(node)

    apply_color(tree, bsdf, color_source, vc)

    sources = []
    if alpha_source is not None:
        sources.append(alpha_source)
    if vc is not None and mode != mat3.RENDER_OPAQUE:
        sources.append(vc.outputs["Alpha"])
    apply_alpha(material, tree, bsdf, sources, mode, alpha_ref)
    layout_material_tree(material)
    sync_frontface_culling(material)


# ---------------------------------------------------------------------------
# shader presets (SuperBMD materials.json)
# ---------------------------------------------------------------------------

def _slot_image(slot):
    """Image of a texture slot, finding it by key when the pointer is lost."""
    if slot is None:
        return None
    image = slot.image
    if image is None:
        key = str(slot.key or "")
        if key:
            image = bc.image_by_key(key)
    return image


def _texture_match_name(value):
    """Normalised texture name used to match preset names to slots."""
    name = str(value or "").strip()
    if not name:
        return ""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    base, sep, suffix = name.rpartition(".")
    if sep and len(suffix) == 3 and suffix.isdigit():
        name = base
    low = name.lower()
    for ext in (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff",
                ".dds", ".webp", ".bti"):
        if low.endswith(ext):
            return name[: -len(ext)].casefold()
    return name.casefold()


def _texture_match_aliases(value):
    """Normalised texture name plus the base of a ``name:index`` annotation."""
    name = _texture_match_name(value)
    names = {name} if name else set()
    if ":" in name:
        base, _sep, tail = name.rpartition(":")
        if base and tail.isdigit():
            names.add(base)
    return names


def _slot_match_names(slot, image):
    """Every name a preset may use for this texture slot."""
    names = set()
    for value in (getattr(slot, "name", ""), getattr(slot, "key", "")):
        names.update(_texture_match_aliases(value))
    if image is not None:
        names.update(_texture_match_aliases(image.get("bmd_name")))
        names.update(_texture_match_aliases(bc.clean_texture_name(image)))
    names.discard("")
    return names


def _owner_texture_maps(owner):
    """(images by key, samplers by key, texture index by BMD name) of a model."""
    images, samplers, by_name = {}, {}, {}
    if owner is None:
        return images, samplers, by_name
    try:
        textures = owner.bmd_texture_list
    except AttributeError:
        return images, samplers, by_name
    for index, slot in enumerate(textures):
        key = str(slot.key or "") or bc.texture_slot_key(slot)
        image = _slot_image(slot)
        if key and image is not None:
            images[key] = image
            samplers[key] = bc.slot_sampler(slot)
        for name in _slot_match_names(slot, image):
            by_name.setdefault(name, index)
    return images, samplers, by_name


def _material_scale(material, owner=None):
    for obj in (owner, material):
        try:
            value = bc.bmd_scale_value(obj)
        except Exception:
            value = None
        if value:
            return float(value)
    return 0.01


def _material_unit_scale(material, owner=None):
    """Multiplier that converts Blender position back to MAT3 model units."""
    if owner is None and material is not None:
        try:
            owner = _material_preview_owner(material)
        except Exception:
            owner = None
    scale = _material_scale(material, owner)
    return (1.0 / scale) if scale else 100.0


def _texture_reference_parts(value):
    """Split SuperBMD ``name:instance``; plain names have no instance."""
    raw = str(value or "").strip()
    base, sep, suffix = raw.rpartition(":")
    if sep and base and suffix.isdigit():
        return raw, base, int(suffix)
    return raw, raw, None


def _preset_texture_slots(owner, names):
    """Resolve preset texture names to TEX1 indices of *owner*.

    SuperBMD texture references use ``name:occurrence`` (zero-based among all
    TEX1 entries with that name), which disambiguates duplicate texture names.
    Missing textures are not an error: a slot for every name the preset needs
    is appended (empty, with the base name), so the user can drop an image into
    it. Returns ``(mapping, created, empty)``.
    """
    mapping, created, empty = {}, [], []
    if owner is None:
        return mapping, created, empty
    try:
        textures = bc.ensure_texture_list(owner)
    except Exception:
        return mapping, created, empty

    occurrences = {}
    filled, blank = {}, {}

    def register(index, slot):
        image = _slot_image(slot)
        present = image is not None
        for match in _slot_match_names(slot, image):
            occurrences.setdefault(match, []).append((index, present))
            (filled if present else blank).setdefault(match, index)

    for index, slot in enumerate(textures):
        register(index, slot)

    for name in names:
        name = str(name or "")
        if not name or name in mapping:
            continue
        _raw, base, instance = _texture_reference_parts(name)
        if instance is not None:
            key = _texture_match_name(base)
            sequence = occurrences.get(key, [])
            if 0 <= instance < len(sequence):
                index, present = sequence[instance]
                mapping[name] = index
                if not present:
                    empty.append(name)
                continue
        else:
            aliases = _texture_match_aliases(name)
            match = next((alias for alias in aliases if alias in filled), None)
            if match is not None:
                mapping[name] = filled[match]
                continue
            match = next((alias for alias in aliases if alias in blank), None)
            if match is not None:
                mapping[name] = blank[match]
                empty.append(name)
                continue

        slot_name = base if instance is not None else name
        slot = textures.add()
        slot.name = slot_name
        try:
            slot.sampler_ready = True
        except Exception:
            pass
        index = len(textures) - 1
        mapping[name] = index
        created.append(name)
        for match in _texture_match_aliases(slot_name):
            occurrences.setdefault(match, []).append((index, False))
            blank.setdefault(match, index)

    if created:
        try:
            bc.sync_texture_legacy(owner)
        except Exception:
            pass
    return mapping, created, empty


def _apply_data_settings(material, data):
    """Preview settings that always come from MAT3 data, not from the preset.

    Alpha Reference is the preset's alpha test reference and Backface Culling
    comes from the cull-mode table, exactly as on a normal BMD import.
    """
    data = data or {}
    begin_sync()
    try:
        if hasattr(material, "bmd"):
            material.bmd.frontface_culling = (data.get("cull") in (1, 3))
        material.use_backface_culling = (data.get("cull") in (2, 3))
    finally:
        end_sync()
    sync_blend_properties(material, data)
    sync_alpha_compare_properties(material, data)
    sync_depth_properties(material, data)
    sync_dither_properties(material, data)
    sync_fog_properties(material, data)
    sync_color_channel_properties(material, data)
    sync_ambient_properties(material, data)
    sync_light_properties(material, data)
    sync_indirect_properties(material, data)


def apply_shader_preset(material, owner, preset):
    """Replace the material's shader from a SuperBMD preset.

    Returns ``(applied_name, created_slots, empty_slots)``.  Textures that the
    target model does not have are appended as empty slots, so a shader can be
    moved between models with different texture sets.  The imported shader
    replaces the previous MAT3 data; no backup is kept for reset.
    """
    from .j3d import mat3_json

    preset_names = [str(name) for name in (preset.get("TextureNames") or [])
                    if name]
    by_name, created, empty = _preset_texture_slots(owner, preset_names)
    images, samplers, _names = _owner_texture_maps(owner)
    data, slots = mat3_json.from_superbmd(preset, by_name)
    textures = owner.bmd_texture_list if owner is not None else ()

    keys = [None] * 8
    for index, name in enumerate(list(data.get("texNames") or [])[:8]):
        if not name:
            continue
        slot_index = slots[index] if index < len(slots) else None
        if slot_index is None or not (0 <= slot_index < len(textures)):
            continue
        slot = textures[slot_index]
        keys[index] = str(slot.key or "") or bc.texture_slot_key(slot) or None
    data["texNames"] = keys

    # The imported shader is now the material's own data.  Drop leftovers of
    # the old "preset shadows the original" mode so no reset backup remains.
    for key in ("bmd_shader_active", "bmd_shader_material",
                "bmd_texture_slots_backup", "bmd_shader_mode_backup",
                "bmd_shader_alpha_backup", "bmd_shader_cull_backup",
                "bmd_shader_created_slots", "bmd_simple",
                "bmd_simple_textures", "bmd_simple_data"):
        if key in material:
            del material[key]
    material["bmd_material"] = json.dumps(data, separators=(",", ":"))
    capture_shader_defaults(material)
    bc.set_material_texture_slots(material, slots)

    _apply_data_settings(material, data)

    try:
        build_import_nodes(material, data, images,
                           _material_scale(material, owner),
                           samplers=samplers)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"nodes could not be rebuilt: {exc}") from exc
    try:
        from . import tev_graph
        tev_graph.rebuild_material_graphs(material)
    except Exception:
        pass
    _prepare_material_animation_previews(material, owner)
    return str(preset.get("Name") or ""), created, empty


