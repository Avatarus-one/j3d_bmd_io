"""Sidebar panels, material/texture operators and menus.

The import/export operators live in :mod:`j3d_bmd_io`; this module owns every
piece of UI that is drawn in the 3D View sidebar, the Material and Image
Editor tabs, and the File/Image/Node menus.
"""

from __future__ import annotations

import json
import math
import os

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       IntProperty, IntVectorProperty, PointerProperty,
                       StringProperty)
from bpy.types import Menu, Operator, Panel, PropertyGroup, UIList
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Euler, Matrix, Vector

from . import blender_common as bc
from .blender_utility import (
    _ATTACH_OFFSET_PRESETS,
    _attach_offset_owner,
    _attach_pre_matrix,
    _attach_preset,
    _attach_preset_label,
    _auto_attach_bone,
    _preset_bone,
    _attach_sources,
    _attach_target_info,
    _armature_is_attached,
    _attach_armature_to_bone,
    _attach_chain_contains,
    _attach_constraint,
    _bmd_attach_targets,
    _bone_joint_matrix,
    _collection_visible,
    _custom_kcl_meshes,
    _custom_meshes,
    _detach_armature_object,
    _detach_attached_armatures,
    _is_bmd_attach_constraint,
    _local_attach_offset,
    _model_target,
    _normalize_attach_offset,
    _preset_offset_matrix,
    _scene_bmd_armatures,
    _screen_segment_distance,
    _selected_bmd_armature,
    _selected_bmd_armatures,
    _set_attach_preset,
    _sync_model_active,
    _sync_models_active,
    _update_view_layer,
    initialize_bmd_meshes,
    scene_fps_needs_update,
    set_scene_30_fps,
)

MATERIAL_TABS = (
    ("TEXTURES", "Textures", "Textures used by this material"),
    ("COLORS", "Colors", "Material Color and TEV Colors"),
    ("MATRICES", "Matrices", "Texture matrices: UV or Pos/Normal/Binormal/Tangent texGen"),
    ("INDIRECT", "Indirect", "Indirect texture stages, matrices and TEV mapping"),
    ("ANIMATION", "Animation", "Material animation tracks"),
)

PRESET_ITEMS = tuple(bc.RENDER_ITEMS)
PRESET_MODES = {item[0] for item in PRESET_ITEMS}


def _shader_export_available(material):
    """True when Export Shader applies to *material* (not a simple preview)."""
    if material is None:
        return False
    if material.get("bmd_shader_active"):
        return True
    return "bmd_material" in material and not material.get("bmd_simple")


class MATERIAL_PT_bmd(Panel):
    bl_label = "BMD Material"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        layout = self.layout
        mat = context.material
        owner = _texture_owner(context)

        shader_active = bool(mat.get("bmd_shader_active"))
        if not (bc.is_bmd_material(mat) or shader_active):
            layout.label(text="Not a BMD material", icon="INFO")
            row = layout.row(align=True)
            row.operator_context = "INVOKE_DEFAULT"
            op = row.operator(BMD_OT_material_shader_import.bl_idname,
                              text="Import Shader", icon="IMPORT")
            op.material_name = mat.name
            op.owner_name = owner.name if owner is not None else ""
            column = layout.column()
            column.enabled = owner is not None
            op = column.operator(BMD_OT_material_create.bl_idname,
                                 text="Create BMD Material", icon="MATERIAL")
            op.mode = "OPAQUE"
            op.material_name = mat.name
            op.owner_name = owner.name if owner is not None else ""
            return

        row = layout.row(align=True)
        row.operator_context = "INVOKE_DEFAULT"
        op = row.operator(BMD_OT_material_shader_import.bl_idname,
                          text="Import Shader", icon="IMPORT")
        op.material_name = mat.name
        op.owner_name = owner.name if owner is not None else ""
        export_row = row.row(align=True)
        export_row.enabled = _shader_export_available(mat)
        op = export_row.operator(BMD_OT_material_shader_export.bl_idname,
                                 text="Export Shader", icon="EXPORT")
        op.material_name = mat.name
        op.owner_name = owner.name if owner is not None else ""

        rebuild_row = layout.row(align=True)
        op = rebuild_row.operator(BMD_OT_material_rebuild.bl_idname,
                                  text="Rebuild Material",
                                  icon="FILE_REFRESH")
        op.material_name = mat.name

        header, body = layout.panel("bmd_material_render_settings",
                                    default_closed=False)
        header.label(text="Render Settings")
        header.menu("BMD_MT_material_preset", text="", icon="PRESET")
        if body:
            _draw_material_settings(body, mat)

        tab = str(getattr(context.scene, "bmd_material_tab", "TEXTURES"))
        if tab not in {item[0] for item in MATERIAL_TABS}:
            tab = "TEXTURES"
        content = layout.box()
        _draw_material_tabs(content, context.scene)
        if tab == "COLORS":
            _draw_colors_content(content, mat)
        elif tab == "MATRICES":
            _draw_matrices_content(content, mat, owner=owner)
        elif tab == "INDIRECT":
            _draw_indirect_content(content, mat, owner=owner)
        elif tab == "ANIMATION":
            _draw_animation_content(content, mat, owner)
        else:
            _draw_textures_content(content, mat, owner)


def _draw_material_tabs(layout, scene):
    """Browser-style tabs shared by every material in the scene."""
    row = layout.row(align=True)
    row.prop(scene, "bmd_material_tab", expand=True)


def _draw_material_settings(layout, mat):
    """Blend, alpha, depth, culling, fog and misc settings for a BMD material."""
    from . import blender_mat as bm

    def settings_reset(cell, kind):
        cell.enabled = not bm.shader_group_is_default(mat, kind)
        op = cell.operator("bmd.shader_param_reset", text="",
                           icon="LOOP_BACK", emboss=False)
        op.material_name = mat.name
        op.kind = kind
        op.index = 0

    def settings_panel(idname, label, kind):
        # One indented row per panel: wrapping several panels in one column
        # clips the headers after the first one.
        row = layout.row()
        spacer = row.column()
        spacer.ui_units_x = 0.7
        inner = row.column()
        header, body = inner.panel(idname, default_closed=True)
        split = header.split(factor=0.9)
        split.label(text=label)
        reset = split.row(align=True)
        reset.alignment = "RIGHT"
        settings_reset(reset, kind)
        return body

    body = settings_panel("bmd_material_blend", "Blend", "blend")
    if body:
        _draw_settings_field(body, mat.bmd, "blend_mode", "Blend Mode")
        _draw_settings_field(body, mat.bmd, "blend_src_factor",
                             "Source Factor")
        _draw_settings_field(body, mat.bmd, "blend_dst_factor",
                             "Destination Factor")
        _draw_settings_field(body, mat.bmd, "blend_logic_op",
                             "Logic Operation")

    body = settings_panel("bmd_material_alpha_compare", "Alpha Compare",
                          "alpha_compare")
    if body:
        _draw_settings_field(body, mat.bmd, "alpha_compare_0", "Compare 1")
        _draw_settings_field(body, mat.bmd, "alpha_ref", "Alpha Ref 1")
        _draw_settings_field(body, mat.bmd, "alpha_op", "Operation")
        _draw_settings_field(body, mat.bmd, "alpha_compare_1", "Compare 2")
        _draw_settings_field(body, mat.bmd, "alpha_ref2", "Alpha Ref 2")

    body = settings_panel("bmd_material_depth", "Depth", "depth")
    if body:
        _draw_settings_field(body, mat.bmd, "depth_test", "Depth Test")
        _draw_settings_field(body, mat.bmd, "depth_func", "Depth Function")
        _draw_settings_field(body, mat.bmd, "depth_write", "Depth Write")
        _draw_settings_field(body, mat.bmd, "z_comp_loc", "Depth Compare")

    body = settings_panel("bmd_material_culling", "Culling", "culling")
    if body:
        _draw_settings_field(body, mat, "use_backface_culling", "Backface Culling")
        _draw_settings_field(body, mat.bmd, "frontface_culling", "Frontface Culling")

    body = settings_panel("bmd_material_nbt", "NBT Scale", "nbt")
    if body:
        _draw_settings_field(body, mat.bmd, "nbt_enable", "Enable")
        _draw_shader_xyz_row(body, mat.bmd, "nbt_scale", "Scale")

    body = settings_panel("bmd_material_fog", "Fog", "fog")
    if body:
        _draw_settings_field(body, mat.bmd, "fog_enable", "Enable")
        _draw_settings_field(body, mat.bmd, "fog_type", "Type")
        _draw_settings_field(body, mat.bmd, "fog_center", "Center")
        _draw_settings_field(body, mat.bmd, "fog_start_z", "Start Z")
        _draw_settings_field(body, mat.bmd, "fog_end_z", "End Z")
        _draw_settings_field(body, mat.bmd, "fog_near_z", "Near Z")
        _draw_settings_field(body, mat.bmd, "fog_far_z", "Far Z")
        _draw_settings_field(body, mat.bmd, "fog_color", "Color")
        body.label(text="Range Adjustment")
        grid = body.grid_flow(row_major=True, columns=5,
                              even_columns=True, align=True)
        for index in range(10):
            grid.prop(mat.bmd, "fog_adjust", index=index, text=str(index))

    body = settings_panel("bmd_material_color_channels", "Color Channels",
                          "color_channels")
    if body:
        _draw_color_channels(body, mat.bmd)

    body = settings_panel("bmd_material_ambient", "Ambient Colors", "ambient")
    if body:
        _draw_ambient_colors(body, mat.bmd)

    body = settings_panel("bmd_material_light_colors", "Light Colors",
                          "light_colors")
    if body:
        _draw_light_colors(body, mat.bmd)

    body = settings_panel("bmd_material_misc", "Misc", "dither")
    if body:
        _draw_settings_field(body, mat.bmd, "dither", "Dither")


def _draw_color_channels(layout, bmd):
    """GX color-channel controls (MAT3 ``colorChan``)."""
    _draw_settings_field(layout, bmd, "color_chan_count", "Color Channels")
    count = max(0, min(2, int(bmd.color_chan_count)))
    labels = ("Color 0", "Alpha 0", "Color 1", "Alpha 1")
    for index in range(4):
        active = index < 2 * count
        box = layout.box()
        header = box.row(align=True)
        label = labels[index] if active else f"{labels[index]} (unused)"
        header.prop(bmd, f"color_chan_{index}_enable", text=label)
        body = box.column(align=True)
        _draw_settings_field(body, bmd, f"color_chan_{index}_material_src",
                             "Material Source")
        light_row = body.row(align=True)
        light_split = light_row.split(factor=0.42)
        _shader_param_label(light_split, "Lights")
        light_cells = light_split.row(align=True)
        for bit in range(8):
            light_cells.prop(bmd, f"color_chan_{index}_lights",
                             index=bit, text=str(bit), toggle=True)
        _draw_settings_field(body, bmd, f"color_chan_{index}_diffuse",
                             "Diffuse Function")
        _draw_settings_field(body, bmd, f"color_chan_{index}_attenuation",
                             "Attenuation")
        _draw_settings_field(body, bmd, f"color_chan_{index}_ambient_src",
                             "Ambient Source")


def _draw_ambient_colors(layout, bmd):
    """GX ambient colors (MAT3 ``ambColor``)."""
    for index in range(2):
        row = layout.row(align=True)
        split = row.split(factor=0.42)
        _shader_param_label(split, f"Ambient {index}")
        split.prop(bmd, f"ambient_{index}", text="")


def _draw_light_colors(layout, bmd):
    """MAT3 light object colors (``light``)."""
    for index in range(8):
        row = layout.row(align=True)
        split = row.split(factor=0.42)
        _shader_param_label(split, f"Light {index}")
        cells = split.row(align=True)
        cells.prop(bmd, "light_enabled", index=index, text="", toggle=True)
        color_cell = cells.row(align=True)
        color_cell.enabled = bool(bmd.light_enabled[index])
        color_cell.prop(bmd, f"light_{index}_color", text="")


def _draw_textures_content(layout, mat, owner):
    from . import blender_mat as bm

    slots = _material_texture_slots(mat, owner)
    items = _texture_items(owner)
    data = bm.material_data(mat) or {}
    if slots:
        for slot in sorted(slots):
            owner_index = slots[slot]
            owner_slot = owner.bmd_texture_list[owner_index]
            row = layout.row()
            # An empty slot (a texture the imported shader expects) needs an
            # image from the user, so highlight the texture dropdown itself.
            missing = owner_slot.image is None
            index_cell = row.column()
            index_cell.ui_units_x = 0.8
            index_cell.alert = missing
            index_cell.label(text=f"[{slot}]")
            selector = row.row()
            # Menu buttons do not draw the alert background in Blender, so the
            # index keeps the red highlight as the fallback.
            selector.alert = missing
            _material_texture_menu(
                selector, owner, slot, owner_index, owner_slot.image)
            matrix_index = bm.texture_matrix_index(mat, slot)
            matrix_label = (bm.texture_matrix_short_label(data, matrix_index)
                            if matrix_index is not None else "None")
            matrix_cell = row.row()
            matrix_cell.menu(f"BMD_MT_texture_matrix_{slot}",
                             text=matrix_label)
            actions = row.row(align=True)
            op = actions.operator(BMD_OT_texture_focus.bl_idname, text="",
                                  icon="PREFERENCES")
            op.owner_name = owner.name if owner is not None else ""
            op.texture_index = owner_index
            op = actions.operator(BMD_OT_material_remove_texture.bl_idname,
                                  text="", icon="X")
            op.slot = slot
    else:
        if owner is not None:
            if not items:
                layout.label(text="Add textures in the J3D → Textures first", icon="INFO")
            elif not slots:
                layout.label(text="No textures", icon="INFO")
    if owner is None:
        layout.label(text="No BMD texture list for this material", icon="INFO")
    elif items:
        if len(slots) < 8:
            layout.menu("BMD_MT_material_add_texture", text="Add Texture", icon="ADD")


def _shader_param_label(layout, text, used=True):
    """Property name, right-aligned like Blender's native field labels."""
    name = layout.row(align=True)
    name.alignment = "RIGHT"
    name.enabled = bool(used)
    name.label(text=text)
    return name


def _draw_settings_field(layout, data, prop, label):
    """One Settings field aligned like the Texture Matrix rows."""
    row = layout.row(align=True)
    split = row.split(factor=0.42)
    _shader_param_label(split, label)
    split.prop(data, prop, text="")


def _shader_value_ops(layout, mat, kind, index, clipboard=""):
    """Copy/paste buttons for one shader color or texture matrix."""
    from . import blender_mat as bm

    for idname, icon in (("bmd.shader_value_copy", "COPYDOWN"),
                         ("bmd.shader_value_paste", "PASTEDOWN")):
        cell = layout.row(align=True)
        if idname == "bmd.shader_value_paste":
            cell.enabled = bm.shader_clipboard_matches(kind, clipboard)
        op = cell.operator(idname, text="", icon=icon)
        op.material_name = mat.name
        op.kind = kind
        op.index = int(index)


def _draw_shader_color_row(layout, mat, params, kind, index, label, prop,
                           used=True, clipboard="", data=None,
                           defaults=None):
    from . import blender_mat as bm

    row = layout.row(align=True)
    split = row.split(factor=0.42)
    # Values of an unused register are still valid MAT3 data (the game may read
    # them in another stage), so the field stays editable.  Only the name is
    # greyed out to show that this shader does not read it.
    _shader_param_label(split, label, used)
    values = split.row(align=True)
    values.prop(params, prop, text="")
    if kind == "tevColor":
        raw_cell = values.row(align=True)
        raw_op = raw_cell.operator(
            "bmd.shader_color_edit_raw", text="", icon="OPTIONS")
        raw_op.material_name = mat.name
        raw_op.kind = kind
        raw_op.index = int(index)
    _shader_value_ops(values, mat, kind, index, clipboard)
    reset_cell = values.row(align=True)
    reset_cell.enabled = not bm.shader_parameter_is_default(
        mat, kind, index, data=data, defaults=defaults)
    op = reset_cell.operator("bmd.shader_param_reset", text="",
                             icon="LOOP_BACK")
    op.material_name = mat.name
    op.kind = kind
    op.index = index


def _draw_shader_xy_row(layout, group, prop, label):
    row = layout.row(align=True)
    split = row.split(factor=0.42)
    _shader_param_label(split, label)
    values = split.row(align=True)
    values.prop(group, prop, index=0, text="X")
    values.prop(group, prop, index=1, text="Y")


def _draw_shader_xyz_row(layout, group, prop, label):
    row = layout.row(align=True)
    split = row.split(factor=0.42)
    _shader_param_label(split, label)
    values = split.row(align=True)
    values.prop(group, prop, index=0, text="X")
    values.prop(group, prop, index=1, text="Y")
    values.prop(group, prop, index=2, text="Z")


def _matrix_texture_image(material, owner, index):
    """Image of the first texture stage driven by a texture matrix."""
    from . import blender_mat as bm

    if owner is None:
        return None
    data = bm.material_data(material) or {}
    try:
        material_slots = bc.material_texture_slots(material, owner)
    except Exception:
        material_slots = []
    for slot, _info in bm._matrix_slots(data, index):
        if not (0 <= slot < len(material_slots)):
            continue
        owner_index = material_slots[slot]
        if (owner_index is not None
                and 0 <= owner_index < len(owner.bmd_texture_list)):
            image = owner.bmd_texture_list[owner_index].image
            if image is not None:
                return image
    return None


def _shader_param_context(mat):
    """Shared state for the Colors and Matrices tabs."""
    from . import blender_mat as bm

    params = mat.bmd.shader_params
    data = bm.material_data(mat) or {}
    defaults = bm._stored_shader_defaults(mat)
    try:
        clipboard = bpy.context.window_manager.clipboard or ""
    except Exception:
        clipboard = ""
    return params, data, defaults, clipboard


def _draw_colors_content(layout, mat, colors=None):
    """Editable MAT3 material and TEV colors used by the shader."""
    from . import blender_mat as bm

    if colors is None:
        colors = bm.shader_color_parameters(mat)
    if colors:
        bm.schedule_shader_parameter_sync(mat)
    if not colors:
        layout.label(text="No shader colors", icon="INFO")
        return

    params, data, defaults, clipboard = _shader_param_context(mat)
    mat_colors = [row for row in colors if row[0] == "matColor"]
    if mat_colors:
        color_split = layout.split(factor=0.5)
        color_columns = (color_split.column(align=True),
                         color_split.column(align=True))
        for index, row in enumerate(mat_colors[:2]):
            _draw_shader_color_row(color_columns[index], mat, params, *row,
                                   clipboard=clipboard, data=data,
                                   defaults=defaults)

    split = layout.split(factor=0.5)
    c_column = split.column(align=True)
    k_column = split.column(align=True)
    for row in colors:
        kind, index, label, prop, used = row
        if kind == "tevColor":
            _draw_shader_color_row(c_column, mat, params, *row,
                                   clipboard=clipboard, data=data,
                                   defaults=defaults)
        elif kind == "kColor":
            _draw_shader_color_row(k_column, mat, params, *row,
                                   clipboard=clipboard, data=data,
                                   defaults=defaults)


def _draw_matrices_content(layout, mat, matrices=None, owner=None):
    """Editable MAT3 texture matrices referenced by texcoord generators."""
    from . import blender_mat as bm

    if matrices is None:
        matrices = bm.generator_matrix_parameters(mat)
    if matrices:
        bm.schedule_shader_parameter_sync(mat)

    params, data, defaults, clipboard = _shader_param_context(mat)
    scene = getattr(bpy.context, "scene", None)
    add_row = layout.row(align=True)
    add_op = add_row.operator("bmd.shader_matrix_add", text="Add Matrix",
                              icon="ADD")
    add_op.material_name = mat.name
    show_all = bool(getattr(scene, "bmd_matrix_show_all", False))
    if scene is not None:
        layout.prop(scene, "bmd_matrix_show_all",
                    text="Show All Effect Matrix Values")
    if not matrices:
        layout.label(text="No texture matrices", icon="INFO")
        return
    for index, label in matrices:
        item = layout.box()
        group = getattr(params, f"tex{index}")
        header = item.row(align=True)
        image = _matrix_texture_image(mat, owner, index)
        icon_value = _preview_icon(image) if image is not None else 0
        if icon_value:
            header.label(text="", icon_value=icon_value)
        else:
            header.label(text="", icon="TEXTURE")
        header.label(text=label)
        _shader_value_ops(header, mat, "texMtx", index, clipboard)
        reset_cell = header.row(align=True)
        reset_cell.enabled = not bm.shader_parameter_is_default(
            mat, "texMtx", index, data=data, defaults=defaults)
        op = reset_cell.operator("bmd.shader_param_reset", text="",
                                 icon="LOOP_BACK")
        op.material_name = mat.name
        op.kind = "texMtx"
        op.index = index
        remove_cell = header.row(align=True)
        remove_cell.enabled = not bm.matrix_generator_is_used(mat, index)
        remove_op = remove_cell.operator("bmd.shader_matrix_remove", text="",
                                         icon="X")
        remove_op.material_name = mat.name
        remove_op.matrix_index = index

        tex_header, tex_body = item.panel(
            f"bmd_matrix_texture_{index}", default_closed=True)
        tex_header.label(text="Texture Matrix")
        tex_source = tex_header.row(align=True)
        tex_source.menu(
            MATRIX_SOURCE_MENUS[index].__name__,
            text=_matrix_source_label(group))
        if tex_body:
            _draw_shader_xy_row(tex_body, group, "location", "Location")
            rotation = tex_body.row(align=True)
            split = rotation.split(factor=0.42)
            _shader_param_label(split, "Rotation")
            # Native ANGLE field: Blender draws the degree sign inside.
            split.row(align=True).prop(group, "rotation", text="")
            _draw_shader_xy_row(tex_body, group, "scale", "Scale")
            _draw_shader_xyz_row(tex_body, group, "center", "Center")
            maya_row = tex_body.row(align=True)
            maya_split = maya_row.split(factor=0.42)
            _shader_param_label(maya_split, "Maya SRT")
            maya_split.prop(group, "maya", text="")

        eff_header, eff_body = item.panel(
            f"bmd_matrix_effect_{index}", default_closed=True)
        eff_header.label(text="Effect Matrix")
        eff_header.prop(group, "effect", text="")
        if eff_body:
            effect = int(group.effect)
            used_rows = bc.tex_effect_used_rows(effect)
            uses_matrix = bc.tex_effect_uses_matrix(effect)
            if not uses_matrix:
                info_row = eff_body.row(align=True)
                info_split = info_row.split(factor=0.42)
                info_split.label(text="")
                info_split.label(
                    text="This Effect does not read the Effect Matrix",
                    icon="INFO")
            if uses_matrix or show_all:
                count = 4 if show_all else used_rows
                for column, name in enumerate(("X Axis", "Y Axis", "Z Axis",
                                               "Offset")):
                    line = eff_body.row(align=True)
                    split = line.split(factor=0.42)
                    _shader_param_label(split, name)
                    values = split.row(align=True)
                    for row in range(count):
                        values.prop(group, "matrix", index=row * 4 + column,
                                    text=("X", "Y", "Z", "W")[row])


def _texture_index_cell(row):
    """Fixed-width index cell shared by the material and texture lists.

    ``split(factor=...)`` is relative to the available width, so a UIList
    (whose width changes with the side panel) stretches it.  ``ui_units_x``
    keeps the column the same size at every panel width.
    """
    cell = row.column()
    cell.ui_units_x = 2.0
    return cell


def _btp_slot_texture(material, owner, slot):
    """BMD texture index/image bound to a material texture slot."""
    slot = int(slot)
    slots = bc.material_texture_slots(material, owner)
    index = slots[slot] if 0 <= slot < len(slots) else None
    image = None
    if (index is not None and owner is not None
            and 0 <= index < len(owner.bmd_texture_list)):
        image = owner.bmd_texture_list[index].image
    return index, image


def _btp_texture_name(owner, index):
    if owner is None or index is None:
        return ""
    index = int(index)
    if not (0 <= index < len(owner.bmd_texture_list)):
        return ""
    slot = owner.bmd_texture_list[index]
    return slot.name or bc.texture_slot_key(slot) or (
        slot.image.name if slot.image is not None else "")


def _btp_texture_label(owner, index):
    index = int(index)
    name = _btp_texture_name(owner, index)
    missing = (owner is not None
               and 0 <= index < len(owner.bmd_texture_list)
               and owner.bmd_texture_list[index].image is None)
    suffix = " (no image)" if missing else ""
    return f"{index:02d} · {name}{suffix}" if name else f"{index:02d}{suffix}"


def _btp_available_slots(material, owner):
    """Material texture slots that actually reference a BMD texture."""
    slots = bc.material_texture_slots(material, owner)
    result = []
    for slot, index in enumerate(slots):
        if index is None:
            continue
        if owner is not None and not (0 <= index < len(owner.bmd_texture_list)):
            continue
        result.append(slot)
    return result


def _btp_slot_valid(material, owner, tex_no):
    return int(tex_no) in _btp_available_slots(material, owner)


def _btp_slot_label(material, owner, slot):
    index, _image = _btp_slot_texture(material, owner, slot)
    if index is None:
        return f"[{int(slot)}] (empty)"
    name = _btp_texture_name(owner, index)
    missing = (owner is not None
               and 0 <= index < len(owner.bmd_texture_list)
               and owner.bmd_texture_list[index].image is None)
    suffix = " (no image)" if missing else ""
    return (f"[{int(slot)}] {index:02d} · {name}{suffix}" if name
            else f"[{int(slot)}] {index:02d}{suffix}")


def _btp_texture_operator(layout, operator_id, text, image, **props):
    icon_value = _preview_icon(image) if image is not None else 0
    if icon_value:
        op = layout.operator(operator_id, text=text, icon_value=icon_value)
    else:
        op = layout.operator(operator_id, text=text, icon="TEXTURE")
    for name, value in props.items():
        setattr(op, name, value)
    return op


def _btp_menu(layout, menu_id, text, image, alert=False):
    if alert:
        return layout.menu(menu_id, text=text, icon="ERROR")
    icon_value = _preview_icon(image) if image is not None else 0
    if icon_value:
        return layout.menu(menu_id, text=text, icon_value=icon_value)
    return layout.menu(menu_id, text=text, icon="TEXTURE")


def _btp_slot_rows(material, owner):
    """Shared slot list for Add Track and re-target menus.

    Returns ``(slot, label, image, used)`` rows.
    """
    used = {int(track.tex_no) for track in material.bmd.tracks
            if track.type == "BTP"}
    rows = []
    for slot in _btp_available_slots(material, owner):
        _index, image = _btp_slot_texture(material, owner, slot)
        rows.append((slot, _btp_slot_label(material, owner, slot), image,
                     slot in used))
    return rows


def _track_key_op(layout, material, track_type, brk_no=0, tex_no=0, btk_no=0):
    """Standard Animate Property diamond for one material track."""
    from . import bpk_preview, btp_preview, brk_preview, btk_preview

    frame = int(bpy.context.scene.frame_current)
    if track_type == "BRK":
        table, index = bc.brk_track_item(brk_no)
        keyed = brk_preview.keyed_at(material, table, index, frame)
        has_keys = brk_preview.has_keys(material, table, index)
    elif track_type == "BTK":
        keyed = btk_preview.keyed_at(material, btk_no, frame)
        has_keys = btk_preview.has_keys(material, btk_no)
    elif track_type == "BTP":
        keyed = btp_preview.keyed_at(material, tex_no, frame)
        has_keys = btp_preview.has_keys(material, tex_no)
    else:
        keyed = bpk_preview.keyed_at(material, frame)
        has_keys = bpk_preview.has_keys(material)
    if keyed:
        icon = "KEYFRAME_HLT"
    elif has_keys:
        icon = "KEYFRAME"
    else:
        icon = "DOT"
    cell = layout.row(align=True)
    op = cell.operator("bmd.material_track_insert_key", text="",
                       icon=icon, emboss=False, depress=bool(keyed))
    op.material_name = material.name
    op.track_type = track_type
    op.brk_no = int(brk_no)
    op.tex_no = int(tex_no)
    op.btk_no = int(btk_no)


def _track_value_ops(layout, material, track_type, brk_no, payload, btk_no=0):
    """Copy / paste buttons for one material track value."""
    cell = layout.row(align=True)
    op = cell.operator("bmd.material_track_value_copy", text="",
                       icon="COPYDOWN")
    op.material_name = material.name
    op.track_type = track_type
    op.brk_no = int(brk_no)
    op.btk_no = int(btk_no)
    cell = layout.row(align=True)
    cell.enabled = payload is not None
    op = cell.operator("bmd.material_track_value_paste", text="",
                       icon="PASTEDOWN")
    op.material_name = material.name
    op.track_type = track_type
    op.brk_no = int(brk_no)
    op.btk_no = int(btk_no)


def _indirect_used_tev(mat):
    from . import blender_mat as bm

    data = bm.material_data(mat) or {}
    return sorted(index for index, _stage in bm._used_stages(data))


def _indirect_effect_data(mat, owner):
    from . import blender_mat as bm

    bmd = mat.bmd
    data = bm.material_data(mat) or {}
    used = _indirect_used_tev(mat)
    effects = []
    for tev in used:
        if tev >= len(bmd.indirect_tevs):
            continue
        item = bmd.indirect_tevs[tev]
        if not item.enabled:
            continue
        matrix = int(item.matrix_id)
        stage = int(item.indirect_stage)
        effects.append((tev, item, stage, matrix))
    return data, used, effects


def _draw_indirect_effect(layout, mat, owner, data, tev, item, stage, matrix,
                          defaults=None):
    from . import blender_mat as bm

    bmd = mat.bmd
    enabled = bool(item.enabled)
    header, body = layout.panel(
        f"bmd_indirect_effect_{tev}", default_closed=True)
    if enabled:
        header.label(
            text=(f"TEV {tev + 1} \u00b7 Stage {stage + 1}"
                  f" \u00b7 Matrix {matrix}"))
    else:
        header.label(text=f"TEV {tev + 1} \u00b7 Off")
    reset_cell = header.row(align=True)
    reset_cell.enabled = not bm.indirect_effect_is_default(
        mat, tev, defaults)
    op = reset_cell.operator("bmd.indirect_effect_reset", text="",
                             icon="LOOP_BACK")
    op.material_name = mat.name
    op.tev_stage = int(tev)
    if enabled:
        op = header.operator("bmd.indirect_remove", text="", icon="X")
        op.material_name = mat.name
        op.tev_stage = int(tev)
    if not body:
        return
    stage_label = next(
        (label for identifier, label, _description
         in bm.indirect_stage_items(mat) if identifier == str(stage)),
        f"Stage {stage + 1}")
    stage_row = body.row(align=True)
    stage_split = stage_row.split(factor=0.42)
    _shader_param_label(stage_split, "Indirect Stage")
    stage_split.menu(f"BMD_MT_indirect_stage_{tev}", text=stage_label)
    _draw_settings_field(body, item, "format", "Format")
    _draw_settings_field(body, item, "bias", "Bias")
    matrix_row = body.row(align=True)
    matrix_split = matrix_row.split(factor=0.42)
    _shader_param_label(matrix_split, "Matrix")
    if enabled:
        matrix_label = next(
            (label for identifier, label, _description
             in bm.indirect_matrix_choice_items(mat)
             if identifier == str(matrix)),
            f"Matrix {matrix}")
        matrix_split.menu(f"BMD_MT_indirect_matrix_{tev}", text=matrix_label)
    else:
        matrix_split.label(text="None")
    _draw_settings_field(body, item, "wrap_s", "Wrap S")
    _draw_settings_field(body, item, "wrap_t", "Wrap T")
    _draw_settings_field(body, item, "add_prev", "Add Previous")
    _draw_settings_field(body, item, "utc_lod", "UTC LOD")
    _draw_settings_field(body, item, "alpha_sel", "Alpha Source")


def _draw_indirect_stage(layout, mat, owner, data, slot, tev_list,
                         defaults=None):
    from . import blender_mat as bm

    stage = mat.bmd.indirect_stages[slot]
    tex_map = int(stage.tex_map)
    tex_coord = int(stage.tex_coord)
    image = None
    tex_name = ""
    if 0 <= tex_map < 8:
        texture_index, image = _btp_slot_texture(mat, owner, tex_map)
        if texture_index is not None:
            tex_name = _btp_texture_name(owner, texture_index)
        if not tex_name:
            tex_name = f"Slot {tex_map}"
    coord_label = ("" if tex_coord >= 8
                   else bm.indirect_texcoord_label(data, tex_coord))
    summary = " · ".join(part for part in
                         (f"Stage {slot + 1}", tex_name, coord_label) if part)
    header, body = layout.panel(
        f"bmd_indirect_stage_used_{slot}", default_closed=True)
    split = header.split(factor=INDIRECT_HEADER_FIRST_COLUMN)
    split.label(text=summary)
    right = split.row(align=True)
    if tev_list:
        right.label(text="Used by TEV "
                    + ", ".join(str(index + 1) for index in tev_list))
    else:
        right.label(text="Unused")
    reset_cell = right.row(align=True)
    reset_cell.enabled = not bm.indirect_stage_is_default(
        mat, slot, defaults)
    op = reset_cell.operator("bmd.indirect_stage_reset", text="",
                             icon="LOOP_BACK")
    op.material_name = mat.name
    op.stage_slot = int(slot)
    if not body:
        return
    row = body.row(align=True)
    split = row.split(factor=0.42)
    _shader_param_label(split, "Texture")
    cell = split.row(align=True)
    label = (_btp_slot_label(mat, owner, tex_map)
             if 0 <= tex_map < 8 else "None")
    _btp_menu(cell, f"BMD_MT_indirect_texture_{slot}", label, image)
    row = body.row(align=True)
    split = row.split(factor=0.42)
    _shader_param_label(split, "Tex Coord")
    texcoord_choice_label = next(
        (label for identifier, label, _description
         in bm.indirect_texcoord_items(mat)
         if identifier == str(tex_coord)), None)
    if texcoord_choice_label is None:
        # A matrix can be referenced by several generators while the menu
        # lists it once; still name the matrix this stage really uses.
        info = bm._texgen_info(data, tex_coord)
        matrix_index = info.get("matrix_index")
        if matrix_index is None:
            texcoord_choice_label = "None"
        else:
            matrix_index = int(matrix_index)
            if info.get("matrix_post"):
                matrix_index += bc.BTK_NORMAL_MATRIX_COUNT
            texcoord_choice_label = bm.texture_matrix_label(
                data, matrix_index)
    split.row(align=True).menu(
        f"BMD_MT_indirect_texcoord_{slot}", text=texcoord_choice_label)
    _draw_settings_field(body, stage, "scale_s", "Scale S")
    _draw_settings_field(body, stage, "scale_t", "Scale T")


def _draw_indirect_matrix(layout, mat, matrix, tev_list, defaults=None):
    from . import blender_mat as bm

    item = mat.bmd.indirect_matrices[matrix - 1]
    preset_names = {identifier: name for identifier, name, _description
                    in bc.INDIRECT_MATRIX_PRESET_ITEMS}
    scale_names = {identifier: name for identifier, name, _description
                   in bc.INDIRECT_MATRIX_SCALE_ITEMS}
    preset_name = preset_names.get(str(item.matrix_preset), "Custom")
    scale_name = scale_names.get(str(item.exponent),
                                 f"{item.matrix_scale}x")
    header, body = layout.panel(
        f"bmd_indirect_matrix_used_{matrix}", default_closed=True)
    split = header.split(factor=INDIRECT_HEADER_FIRST_COLUMN)
    split.label(text=f"Matrix {matrix} · {preset_name} · {scale_name}")
    right = split.row(align=True)
    if tev_list:
        right.label(text="Used by TEV "
                    + ", ".join(str(index + 1) for index in tev_list))
    else:
        right.label(text="Unused")
    reset_cell = right.row(align=True)
    reset_cell.enabled = not bm.indirect_matrix_is_default(
        mat, matrix, defaults)
    op = reset_cell.operator("bmd.indirect_matrix_reset", text="",
                             icon="LOOP_BACK")
    op.material_name = mat.name
    op.matrix_index = int(matrix)
    if body:
        _draw_settings_field(body, item, "matrix_preset", "Preset")
        _draw_settings_field(body, item, "matrix_scale", "Scale")
        header = body.row(align=True)
        split = header.split(factor=0.42)
        split.label(text="")
        values = split.row(align=True)
        for text in ("S in", "T in", "Offset"):
            values.label(text=text)
        for row_index, row_label in enumerate(("S out", "T out")):
            row = body.row(align=True)
            split = row.split(factor=0.42)
            label = split.row(align=True)
            label.alignment = "RIGHT"
            label.label(text=row_label)
            values = split.row(align=True)
            for column in range(3):
                values.prop(item, "matrix",
                            index=row_index * 3 + column, text="")


INDIRECT_HEADER_FIRST_COLUMN = 0.68


def _draw_indirect_content(layout, mat, owner=None):
    """Effect-oriented editor for MAT3 indirect texturing."""
    from . import blender_mat as bm

    bmd = mat.bmd
    if (not len(bmd.indirect_stages) or not len(bmd.indirect_matrices)
            or not len(bmd.indirect_tevs)):
        bm.sync_indirect_properties(mat)
    defaults = bm.indirect_default_info(mat)

    scene = getattr(bpy.context, "scene", None)
    show_all_effects = bool(getattr(
        scene, "bmd_indirect_show_all_effects", False))
    show_all_stages = bool(getattr(
        scene, "bmd_indirect_show_all_stages", False))
    show_all_matrices = bool(getattr(
        scene, "bmd_indirect_show_all_matrices", False))

    data, used_tev, effects = _indirect_effect_data(mat, owner)
    enabled_tev = {tev for tev, _item, _stage, _matrix in effects}
    unused = [index for index in used_tev if index not in enabled_tev]

    effects_box = layout.box()
    header = effects_box.row(align=True)
    split = header.split(factor=INDIRECT_HEADER_FIRST_COLUMN)
    split.label(text="Indirect Effects", icon="SHADERFX")
    right = split.row(align=True)
    if scene is not None:
        right.prop(scene, "bmd_indirect_show_all_effects",
                   text="Show all Effects")

    shown = set()
    if show_all_effects:
        # The raw MAT3 block always has 16 TEV mapping entries; show them all
        # when the section is expanded, including stages the material does
        # not use.
        entries = [(tev, bmd.indirect_tevs[tev])
                   for tev in range(len(bmd.indirect_tevs))]
    else:
        entries = [(tev, item) for tev, item, _stage, _matrix in effects]
    for tev, item in entries:
        _draw_indirect_effect(
            effects_box, mat, owner, data, tev, item,
            int(item.indirect_stage), int(item.matrix_id),
            defaults=defaults)
        shown.add(tev)
    if not shown:
        effects_box.label(text="No indirect texturing", icon="INFO")
    if used_tev:
        add_row = effects_box.row()
        add_row.enabled = bool(unused)
        add_row.menu("BMD_MT_indirect_add", text="Add Effect", icon="ADD")
    elif not shown:
        effects_box.label(text="This material has no used TEV stages")

    stage_users = {}
    matrix_users = {}
    for tev, _item, stage, matrix in effects:
        stage_users.setdefault(stage, []).append(tev)
        matrix_users.setdefault(matrix, []).append(tev)

    stages_box = layout.box()
    header = stages_box.row(align=True)
    split = header.split(factor=INDIRECT_HEADER_FIRST_COLUMN)
    split.label(text="Indirect Stages", icon="NODE_TEXTURE")
    right = split.row(align=True)
    if scene is not None:
        right.prop(scene, "bmd_indirect_show_all_stages",
                   text="Show all Stages")
    indices = list(range(4)) if show_all_stages else sorted(stage_users)
    if indices:
        for stage in indices:
            _draw_indirect_stage(
                stages_box, mat, owner, data, stage,
                stage_users.get(stage, []), defaults=defaults)
    else:
        stages_box.label(text="No indirect stages in use", icon="INFO")

    matrices_box = layout.box()
    header = matrices_box.row(align=True)
    split = header.split(factor=INDIRECT_HEADER_FIRST_COLUMN)
    split.label(text="Indirect Matrices", icon="VIEW_ORTHO")
    right = split.row(align=True)
    if scene is not None:
        right.prop(scene, "bmd_indirect_show_all_matrices",
                   text="Show all Matrices")
    indices = list(range(1, 4)) if show_all_matrices else sorted(matrix_users)
    if indices:
        for matrix in indices:
            _draw_indirect_matrix(
                matrices_box, mat, matrix, matrix_users.get(matrix, []),
                defaults=defaults)
    else:
        matrices_box.label(text="No indirect matrices in use", icon="INFO")


def _draw_animation_content(layout, mat, owner):
    from . import anim_registry as anim
    from . import blender_mat as bm

    # The tab content already lives in the shared tab group; no extra box.
    box = layout
    tracks = mat.bmd.tracks
    
    if not tracks:
        box.label(text="No animation tracks", icon="INFO")
    
    try:
        clipboard = bpy.context.window_manager.clipboard
    except Exception:
        clipboard = ""
    clipboard_payload = bm.color_clipboard_data(clipboard)
    matrix_payload = bm.matrix_clipboard_data(clipboard)
    usage = {(kind, index): is_used
             for kind, index, _label, _prop, is_used
             in bm.shader_color_parameters(mat)}
    mat_color_used = usage.get(("matColor", 0), True)
    for index, track in enumerate(tracks):
        row = box.row(align=True)
        icon_name = anim.FORMAT_ICONS.get(track.type)
        if icon_name:
            row.label(text="", icon=icon_name)
        if track.type == "BTP":
            tex_no = int(track.tex_no)
            value = int(getattr(mat.bmd, bc.btp_index_prop(tex_no)))
            missing = not _btp_slot_valid(mat, owner, tex_no)
            row.label(text=f"Texture Index [{tex_no}]")
            image = None
            if owner is not None and 0 <= value < len(owner.bmd_texture_list):
                image = owner.bmd_texture_list[value].image
            _btp_menu(row, BTP_TEXTURE_MENUS[tex_no].__name__,
                      _btp_texture_label(owner, value), image)
            target_cell = row.row(align=True)
            target_cell.alert = missing
            target_cell.menu(BTP_SLOT_MENUS[tex_no].__name__, text="",
                             icon="NOT_FOUND" if missing else "ACTION_TWEAK")
        elif track.type == "BPK":
            label_cell = row.row()
            label_cell.enabled = mat_color_used
            label_cell.label(text="Material Color")
            row.prop(mat, "bmd_bpk_color", text="")
            _track_value_ops(row, mat, "BPK", 0, clipboard_payload)
            color_target = row.row(align=True)
            color_target.menu(COLOR_RETARGET_MENUS[0].__name__, text="",
                              icon="ACTION_TWEAK")
        elif track.type == "BRK":
            table, _colour_index = bc.brk_track_item(track.brk_no)
            row.label(text=f"TEV Color {bc.brk_track_label(track.brk_no)}")
            # Spacer to compensate Raw Color button
            if table == "c":
                row.separator(factor=3.4)
            row.prop(track, "color", text="")
            if table == "c":
                raw_cell = row.row(align=True)
                raw_op = raw_cell.operator(
                    "bmd.material_track_color_edit_raw", text="",
                    icon="OPTIONS")
                raw_op.material_name = mat.name
                raw_op.brk_no = int(track.brk_no)
            _track_value_ops(row, mat, "BRK", int(track.brk_no),
                             clipboard_payload)
            color_target = row.row(align=True)
            color_target.menu(
                COLOR_RETARGET_MENUS[1 + int(track.brk_no)].__name__,
                text="", icon="ACTION_TWEAK")
        elif track.type == "BTK":
            matrix_index = int(track.btk_no)
            label_cell = row.row()
            label_cell.ui_units_x = 5.6
            label_cell.label(text=bm.texture_matrix_short_label(
                bm.material_data(mat) or {}, matrix_index))
            location_cell = row.row(align=True)
            location_cell.ui_units_x = 4.6
            location_cell.prop(track, "location", text="")
            rotation_cell = row.row(align=True)
            rotation_cell.ui_units_x = 2.3
            rotation_cell.prop(track, "rotation", text="")
            scale_cell = row.row(align=True)
            scale_cell.ui_units_x = 4.6
            scale_cell.prop(track, "scale", text="")
            center_cell = row.row(align=True)
            center_op = center_cell.operator(
                "bmd.material_track_center_edit", text="",
                icon="PIVOT_BOUNDBOX")
            center_op.material_name = mat.name
            center_op.btk_no = matrix_index
            _track_value_ops(row, mat, "BTK", 0, matrix_payload,
                             btk_no=matrix_index)
            target_cell = row.row(align=True)
            missing_matrix = not any(
                item_index == matrix_index
                for item_index, _label
                in bm.generator_matrix_parameters(mat))
            target_cell.alert = missing_matrix
            target_cell.menu(BTK_MATRIX_RETARGET_MENUS[
                matrix_index].__name__, text="",
                icon="NOT_FOUND" if missing_matrix else "ACTION_TWEAK")
        else:
            row.label(text=track.type)
        op = row.operator("bmd.material_track_remove", text="", icon="X")
        op.index = index
        op.material_name = mat.name
        row.separator(factor=0.2)
        if track.type == "BTP":
            _track_key_op(row, mat, "BTP", tex_no=int(track.tex_no))
        elif track.type == "BPK":
            _track_key_op(row, mat, "BPK")
        elif track.type == "BRK":
            _track_key_op(row, mat, "BRK", brk_no=int(track.brk_no))
        elif track.type == "BTK":
            _track_key_op(row, mat, "BTK", btk_no=int(track.btk_no))
    
    box.menu("BMD_MT_btp_add_track", text="Add Track", icon="ADD")


def _draw_bmd_prop(layout, data, prop, label, factor=0.42, alert=False):
    """Label + property field with a fixed-width label column."""
    row = layout.split(factor=factor)
    row.alert = alert
    row.alignment = "RIGHT"
    row.label(text=label)
    row.prop(data, prop, text="")


def _draw_bmd_image_settings(layout, img):
    """Image (pixel block) settings: format, mips, external storage."""
    _draw_bmd_prop(layout, img.bmd, "mip_count", "Mip Levels", 0.3)
    row = layout.split(factor=0.3)
    row.label(text="")
    row.prop(img.bmd, "external")


def _draw_slot_sampler(layout, slot):
    """GX sampler state of one TEX1 entry."""
    _draw_bmd_prop(layout, slot, "wrap_s", "Wrap S", 0.3)
    _draw_bmd_prop(layout, slot, "wrap_t", "Wrap T", 0.3)
    _draw_bmd_prop(layout, slot, "min_filter", "Min Filter", 0.3)
    _draw_bmd_prop(layout, slot, "mag_filter", "Mag Filter", 0.3)
    _draw_bmd_prop(layout, slot, "min_lod", "Min LOD", 0.3)
    _draw_bmd_prop(layout, slot, "max_lod", "Max LOD", 0.3)
    _draw_bmd_prop(layout, slot, "lod_bias", "LOD Bias", 0.3)


class IMAGE_PT_bmd(Panel):
    bl_label = "BMD Texture"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Image"

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return (space is not None
                and getattr(space, "image", None) is not None)

    def draw(self, context):
        img = context.space_data.image

        if not bc.is_bmd_image(img):
            self.layout.label(text="Not a BMD texture", icon="INFO")
            return

        _draw_bmd_prop(self.layout, img.bmd, "format", "GX Format", 0.3)
        _draw_bmd_image_settings(self.layout, img)
        external_path = img.get("bmd_external_path")
        if external_path:
            self.layout.label(text=f"External: {os.path.basename(external_path)}")


def menu_node_import_bti(self, context):
    space = getattr(context, "space_data", None)

    if (space is None or getattr(space, "type", None) != "NODE_EDITOR"
            or getattr(space, "tree_type", None) != "ShaderNodeTree"):
        return

    self.layout.operator("import_image.bti_node",
                         text="Import J3D Texture (.bti)", icon="IMPORT")


def _draw_format_box(layout, title, items):
    box = layout.box()
    box.label(text=title)
    row = box.row(align=True)
    for idname, text, icon in items:
        row.operator(idname, text=text, icon=icon)


class BMD_PT_j3d(Panel):
    bl_idname = "BMD_PT_j3d"
    bl_label = "Import / Export"
    bl_order = 0
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "J3D"

    def draw(self, context):
        layout = self.layout

        _draw_format_box(layout, "Model (.bmd/.bdl)", (
            ("import_scene.bmd", "Import", "IMPORT"),
            ("export_scene.bmd", "Export", "EXPORT"),
        ))

        _draw_format_box(layout, "Shape Keys (.bls)", (
            ("bmd_shape_keys.import_files", "Import", "IMPORT"),
            ("bmd_shape_keys.export_files", "Export", "EXPORT"),
        ))

        _draw_format_box(layout, "Collision (.kcl)", (
            ("import_scene.kcl", "Import", "IMPORT"),
            ("export_scene.kcl", "Export", "EXPORT"),
        ))


class BMD_OT_initialize_bmd(Operator):
    bl_idname = "bmd.initialize_bmd"
    bl_label = "Initialize as BMD"
    bl_description = ("Add the standard BMD data to the selected mesh and "
                      "create a BMD armature when it has none")
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_custom_meshes(context))

    def execute(self, context):
        return ({"FINISHED"} if initialize_bmd_meshes(context, self.report)
                else {"CANCELLED"})


class BMD_OT_initialize_kcl(Operator):
    bl_idname = "bmd.initialize_kcl"
    bl_label = "Initialize as KCL"
    bl_description = ("Mark the selected mesh as a KCL collision mesh and "
                      "add the fields needed for KCL export")
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_custom_kcl_meshes(context))

    def execute(self, context):
        meshes = _custom_kcl_meshes(context)

        if not meshes:
            self.report({"ERROR"}, "Select a custom mesh first")
            return {"CANCELLED"}

        from . import blender_kcl

        for mesh in meshes:
            try:
                blender_kcl.initialize_as_kcl(mesh)
            except Exception as exc:
                self.report({"ERROR"}, f"{mesh.name}: {exc}")

        return {"FINISHED"}


class BMD_OT_set_30_fps(Operator):
    bl_idname = "bmd.set_30_fps"
    bl_label = "Set 30 FPS"
    bl_description = "Set the scene frame rate to 30 FPS"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return scene_fps_needs_update(context)

    def execute(self, context):
        return ({"FINISHED"} if set_scene_30_fps(context)
                else {"CANCELLED"})


def _selection_snapshot(context):
    view_layer = getattr(context, "view_layer", None)
    if view_layer is None:
        return None
    selected = []
    for obj in view_layer.objects:
        try:
            if obj.select_get():
                selected.append(obj)
        except Exception:
            pass
    return selected, view_layer.objects.active


def _restore_selection(context, snapshot):
    if snapshot is None:
        return
    selected, active = snapshot
    view_layer = getattr(context, "view_layer", None)
    if view_layer is None:
        return
    for obj in view_layer.objects:
        try:
            obj.select_set(False)
        except Exception:
            pass
    for obj in selected:
        try:
            obj.select_set(True)
        except Exception:
            pass
    try:
        view_layer.objects.active = active
    except Exception:
        pass


class BMD_OT_attach_armature_pick_bone(Operator):
    bl_idname = "bmd.attach_armature_pick_bone"
    bl_label = "Attach Armature"
    bl_description = "Pick a bone in the target armature"
    bl_options = {"REGISTER", "UNDO"}

    source_name: StringProperty(options={"HIDDEN"})
    source_names: StringProperty(options={"HIDDEN"})
    target_name: StringProperty(options={"HIDDEN"})

    # View navigation must keep working while the bone is being picked.
    _NAVIGATION_EVENTS = frozenset({
        "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE",
        "TRACKPADPAN", "TRACKPADZOOM",
        "NDOF_MOTION", "NDOF_BUTTON_MENU", "NDOF_BUTTON_FIT",
        "NDOF_BUTTON_VIEW", "NDOF_BUTTON_PERSP_ORTH", "NDOF_BUTTON_ZOOM",
    })

    def _read_sources(self):
        names = []
        if self.source_names:
            try:
                names = [str(name) for name in json.loads(self.source_names)]
            except (TypeError, ValueError):
                names = []
        if not names and self.source_name:
            names = [self.source_name]
        sources = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "ARMATURE" or obj is self._target:
                continue
            if obj not in sources:
                sources.append(obj)
        return sources

    def _source_label(self):
        if len(self._sources) == 1:
            return self._sources[0].name
        return f"{len(self._sources)} armatures"

    def invoke(self, context, event):
        self._target = bpy.data.objects.get(self.target_name)
        if self._target is None or self._target.type != "ARMATURE":
            return {"CANCELLED"}
        self._sources = self._read_sources()
        if not self._sources:
            return {"CANCELLED"}
        self._source = self._sources[0]
        self._selection = _selection_snapshot(context)
        auto_bone = _auto_attach_bone(self._target)
        if auto_bone:
            return self._confirm(context, auto_bone, snap=True)
        # The button lives in the sidebar, so ``context.region`` is the narrow
        # UI region.  Screen positions must be measured against the 3D view
        # WINDOW region instead, otherwise every projection is off.
        area = getattr(context, "area", None)
        space = getattr(context, "space_data", None)
        self._region = None
        self._rv3d = getattr(space, "region_3d", None)
        if area is not None:
            for region in area.regions:
                if region.type == "WINDOW":
                    self._region = region
                    break
        if self._region is None or self._rv3d is None:
            return {"CANCELLED"}
        if not self._target.data.bones:
            self.report({"WARNING"}, "The target armature has no bones")
            return {"CANCELLED"}
        self._hover_bone = None
        self._reveal_target(context)
        _sync_models_active(context, [self._target])
        self._status(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _reveal_target(self, context):
        """Show the target armature while picking, even if it was hidden."""
        target = self._target
        self._target_state = (bool(target.hide_get()),
                              bool(target.hide_viewport),
                              bool(target.show_in_front))
        target.hide_set(False)
        target.hide_viewport = False
        target.show_in_front = True
        context.view_layer.update()
        try:
            visible = target.visible_get()
        except Exception:
            visible = True
        if not visible:
            self.report({"WARNING"},
                        "The target armature is not visible in the current view")

    def _restore_target(self):
        state = getattr(self, "_target_state", None)
        self._target_state = None
        if state is None or self._target is None:
            return
        hidden, hidden_viewport, show_in_front = state
        try:
            self._target.hide_set(hidden)
        except Exception:
            pass
        self._target.hide_viewport = hidden_viewport
        self._target.show_in_front = show_in_front

    def _window_xy(self, event):
        region = self._region
        return (event.mouse_x - region.x, event.mouse_y - region.y)

    def _inside_view(self, x, y):
        region = self._region
        return 0 <= x < region.width and 0 <= y < region.height

    def _bone_at(self, context, x, y):
        region = self._region
        rv3d = self._rv3d
        target = self._target
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        best = None
        best_distance = 1e9
        matrix = target.matrix_world
        for bone in target.pose.bones:
            if bone.bone.hide:
                continue
            head = location_3d_to_region_2d(region, rv3d,
                                           matrix @ bone.head)
            tail = location_3d_to_region_2d(region, rv3d,
                                           matrix @ bone.tail)
            if head is None or tail is None:
                continue
            distance = _screen_segment_distance(
                x, y, head.x, head.y, tail.x, tail.y)
            if distance < best_distance:
                best_distance = distance
                best = bone.name
        return best if best_distance <= 70.0 else None

    def _status(self, context, bone=None, warning=None):
        label = self._source_label()
        if warning:
            text = warning
        elif bone:
            text = (f"Attach {label} to {self._target.name} / "
                    f"{bone}  |  Click to attach (Alt: keep transform)"
                    "  |  Enter to attach  |  Esc to cancel")
        else:
            text = (f"Attach {label}: click a bone in "
                    f"{self._target.name}  |  Esc to cancel")
        context.workspace.status_text_set(text)

    def _cancel(self, context):
        self._restore_target()
        context.workspace.status_text_set(None)
        if getattr(self, "_selection", None) is not None:
            _restore_selection(context, self._selection)
        else:
            _sync_models_active(context, self._sources)
        return {"CANCELLED"}

    def _confirm(self, context, bone, snap=True):
        if bone is None:
            self.report({"WARNING"}, "No armature bone under the cursor")
            return None
        attached = _attach_sources(self._sources, self._target, bone,
                                   snap=snap)
        if not attached:
            self.report({"WARNING"}, "Could not attach the armature")
            return self._cancel(context)
        self._restore_target()
        context.workspace.status_text_set(None)
        if getattr(self, "_selection", None) is not None:
            _restore_selection(context, self._selection)
        else:
            _sync_models_active(context, self._sources)
        return {"FINISHED"}

    def modal(self, context, event):
        if event.type in self._NAVIGATION_EVENTS:
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return self._cancel(context)
        if event.type == "MOUSEMOVE":
            x, y = self._window_xy(event)
            bone = (self._bone_at(context, x, y)
                    if self._inside_view(x, y) else None)
            if bone != self._hover_bone:
                self._hover_bone = bone
                self._status(context, bone)
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value != "PRESS":
                return {"RUNNING_MODAL"}
            x, y = self._window_xy(event)
            if not self._inside_view(x, y):
                return {"RUNNING_MODAL"}
            result = self._confirm(context, self._bone_at(context, x, y),
                                   snap=not event.alt)
            return result or {"RUNNING_MODAL"}
        if (event.type in {"RET", "NUMPAD_ENTER"}
                and event.value == "PRESS"):
            result = self._confirm(context, self._hover_bone)
            return result or {"RUNNING_MODAL"}
        return {"RUNNING_MODAL"}


class BMD_OT_detach_armature(Operator):
    bl_idname = "bmd.detach_armature"
    bl_label = "Detach Armature"
    bl_description = "Detach the selected armature and reset it to the origin"
    bl_options = {"REGISTER", "UNDO"}

    armature_name: StringProperty(options={"HIDDEN"})
    armature_names: StringProperty(options={"HIDDEN"})

    def _read_armatures(self, context):
        names = []
        if self.armature_names:
            try:
                names = [str(name) for name in json.loads(self.armature_names)]
            except (TypeError, ValueError):
                names = []
        if not names and self.armature_name:
            names = [self.armature_name]
        armatures = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.type == "ARMATURE":
                armatures.append(obj)
        if not armatures:
            armatures = _selected_bmd_armatures(context)
        return armatures

    def execute(self, context):
        selection = _selection_snapshot(context)
        armatures = self._read_armatures(context)
        detached = _detach_attached_armatures(armatures)
        if not detached:
            return {"CANCELLED"}
        if selection is not None:
            _restore_selection(context, selection)
        else:
            _sync_models_active(context, armatures)
        return {"FINISHED"}


class BMD_MT_attach_armature(Menu):
    bl_label = "Attach Armature"
    bl_description = "Attach the selected model to another armature"

    def draw(self, context):
        sources = _selected_bmd_armatures(context)
        layout = self.layout
        if not sources:
            layout.label(text="Select one or more BMD armatures", icon="INFO")
            return
        candidates = [arm for arm in _scene_bmd_armatures(context)
                      if arm not in sources]
        if not candidates:
            layout.label(text="No available BMD armatures", icon="INFO")
            return
        candidates = [arm for arm in candidates
                      if not _attach_chain_contains(arm, sources)]
        if not candidates:
            layout.label(text="No available BMD armatures", icon="INFO")
            return
        names = json.dumps([arm.name for arm in sources])
        for target in candidates:
            visible = _collection_visible(target, context)
            row = layout.row()
            row.enabled = visible
            op = row.operator(
                "bmd.attach_armature_pick_bone",
                text=target.name if visible else f"{target.name} (hidden)",
                icon="ARMATURE_DATA")
            op.source_names = names
            op.source_name = sources[0].name if len(sources) == 1 else ""
            op.target_name = target.name


class BMD_OT_attach_offset_preset(Operator):
    bl_idname = "bmd.attach_offset_preset"
    bl_label = "Attachment Offset"
    bl_description = "Apply an attachment offset preset"
    bl_options = {"REGISTER", "UNDO"}

    armature_name: StringProperty(options={"HIDDEN"})
    preset: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        owner = (bpy.data.objects.get(self.armature_name)
                 if self.armature_name else None)
        if owner is None:
            owner = _attach_offset_owner(context)
        if owner is None or owner.type != "ARMATURE":
            return {"CANCELLED"}
        if not _set_attach_preset(owner, self.preset):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_MT_attach_offset_preset(Menu):
    bl_label = "Offsets"
    bl_description = "Attachment offset presets"

    def draw(self, context):
        owner = _attach_offset_owner(context)
        target = None
        if owner is not None and _armature_is_attached(owner):
            target, _bone_name = _attach_target_info(owner)
        current = _attach_preset(owner)
        for identifier, label in _ATTACH_OFFSET_PRESETS:
            bone = _preset_bone(identifier)
            enabled = (target is None or not bone
                       or bone in target.pose.bones)
            row = self.layout.row()
            row.enabled = enabled
            op = row.operator(
                "bmd.attach_offset_preset", text=label,
                icon="CHECKMARK" if identifier == current else "NONE")
            op.armature_name = owner.name if owner is not None else ""
            op.preset = identifier


class BMD_PT_utility(Panel):
    bl_label = "Utility"
    bl_order = 1
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "J3D"

    def draw(self, context):
        layout = self.layout
        column = layout.column(align=True)

        initialize_row = column.row(align=True)
        initialize_row.enabled = bool(_custom_meshes(context))
        initialize_row.operator(BMD_OT_initialize_bmd.bl_idname,
                                text="Initialize as BMD", icon="MESH_DATA")

        kcl_row = column.row(align=True)
        kcl_row.enabled = bool(_custom_kcl_meshes(context))
        kcl_row.operator(BMD_OT_initialize_kcl.bl_idname,
                         text="Initialize as KCL", icon="MESH_DATA")

        column.separator()

        column.operator(BMD_OT_set_30_fps.bl_idname, text="Set 30 FPS",
                        icon="TIME")

        column.separator()

        header, body = column.panel("bmd_utility_attachment",
                                    default_closed=False)
        header.label(text="Attachment")
        if body:
            source = _selected_bmd_armature(context)
            sources = _selected_bmd_armatures(context)
            targets = _bmd_attach_targets(context, sources)
            attached = [arm for arm in sources if _armature_is_attached(arm)]

            active_owner = _attach_offset_owner(context)
            parent_target, parent_bone = (
                _attach_target_info(active_owner)
                if active_owner is not None else (None, None))
            parent_row = body.row(align=True)
            parent_row.label(
                text=(f"Parent: {parent_target.name} · {parent_bone}"
                      if parent_target is not None else "Parent: None"),
                icon="OUTLINER_DATA_ARMATURE")

            action_row = body.row(align=True)
            attach_cell = action_row.row(align=True)
            attach_cell.enabled = bool(sources and targets)
            attach_cell.menu("BMD_MT_attach_armature",
                             text="Attach Armature", icon="LINKED")
            detach_cell = action_row.row(align=True)
            detach_cell.ui_units_x = 1.2
            detach_cell.enabled = bool(attached)
            op = detach_cell.operator(BMD_OT_detach_armature.bl_idname,
                                      text="", icon="UNLINKED")
            op.armature_names = json.dumps([arm.name for arm in sources])
            op.armature_name = source.name if source is not None else ""

            offset_owner = _attach_offset_owner(context)
            attached_owner = bool(offset_owner is not None
                                  and _armature_is_attached(offset_owner))
            offset = body.column(align=True)
            offset.enabled = offset_owner is not None
            preset_row = offset.row(align=True)
            preset_label = _attach_preset_label(offset_owner)
            preset_row.menu(
                "BMD_MT_attach_offset_preset",
                text=f"Offsets: {preset_label}",
                icon="TRIA_DOWN")
            if attached_owner and _attach_preset(offset_owner) == "CUSTOM":
                offset.label(text="Location")
                location_row = offset.row(align=True)
                for index, axis in enumerate(("X", "Y", "Z")):
                    location_row.prop(offset_owner, "location",
                                      index=index, text=axis)
                offset.label(text="Rotation")
                rotation_row = offset.row(align=True)
                for index, axis in enumerate(("X", "Y", "Z")):
                    rotation_row.prop(offset_owner, "rotation_euler",
                                      index=index, text=axis)


class BMD_PT_animations(Panel):
    bl_idname = "BMD_PT_animations"
    bl_label = "Animations"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "J3D"

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        from . import anim_registry as anim
        from . import anim_export_ui

        layout = self.layout
        layout.use_property_decorate = False
        owner = _selected_model(context)
        registry = anim.registry_for(owner) if owner is not None else None
        has_animations = anim_export_ui.scene_has_animations(context)

        if registry is None:
            layout.label(text="Select a BMD model", icon="INFO")
            row = layout.row(align=True)
            row.operator("import_anim.j3d", text="Import Animations",
                         icon="IMPORT")
            export_row = row.row(align=True)
            export_row.enabled = has_animations
            export_row.operator("export_anim.j3d", text="Export Animations",
                                icon="EXPORT")
            return

        layout.label(text=f"Owner: {owner.name}", icon="OBJECT_DATA")
        row = layout.row()
        row.template_list(
            "BMD_UL_animations", "",
            registry, "animations",
            registry, "active_index",
            item_dyntip_propname="tooltip",
            rows=6,
        )
        column = row.column(align=True)
        column.operator("bmd_shape_keys.animation_new", text="", icon="ADD")
        entry = anim._active_entry(registry)
        column.operator("bmd_shape_keys.animation_delete", text="",
                        icon="REMOVE")
        column.separator()
        copy_row = column.row(align=True)
        copy_row.enabled = bool(
            entry is not None
            and any(anim._track_has_keys(track) for track in entry.tracks))
        copy_row.operator("bmd_shape_keys.animation_copy", text="",
                          icon="DUPLICATE")
        column.operator("bmd_shape_keys.animation_retarget", text="",
                        icon="ARMATURE_DATA")
        column.separator()
        column.operator("import_anim.j3d", text="", icon="IMPORT")
        export_row = column.row(align=True)
        export_row.enabled = has_animations
        export_row.operator("export_anim.j3d", text="", icon="EXPORT")

        if entry is None:
            layout.label(text="No animations", icon="INFO")
            return

        box = layout.box()
        anim._draw_prop_row(box, entry, "display_name", "Name", 0.2)
        row = box.split(factor=0.2)
        row.alignment = "RIGHT"
        row.label(text="Range")
        frames = row.row(align=True)
        frames.prop(entry, "frame_start", text="Start")
        frames.prop(entry, "frame_end", text="End")
        anim._draw_prop_row(box, entry, "loop_mode", "Loop Mode")

        for track in anim.ordered_tracks(entry.tracks):
            if not anim._track_has_keys(track):
                continue
            icon_name = anim.FORMAT_ICONS.get(track.format, "DOT")
            row = box.row(align=True)
            row.label(text=f"{track.format}: {track.target}",
                      icon=icon_name)
            cell = row.row(align=True)
            cell.alignment = "RIGHT"
            op = cell.operator(
                "bmd_shape_keys.animation_track_remove", text="", icon="X")
            op.entry_name = entry.name
            op.format = track.format
            op.target = track.target


_LAST_MODEL = None


def _valid_model(obj):
    if obj is None:
        return None
    try:
        if obj.name in bpy.data.objects:
            return obj
    except ReferenceError:
        pass
    return None


def _selected_model(context):
    """The BMD model targeted by every sidebar panel.

    The active model has priority (orange outline).  When the active object is
    not a BMD model, the first selected BMD model is used instead (red outline).
    Selecting an unrelated mesh/armature returns ``None`` so the panels can
    show "Select a BMD model" and avoid writing data into it.
    """
    global _LAST_MODEL
    active = getattr(context, "active_object", None)
    model = _model_target(active)
    if model is not None:
        _LAST_MODEL = model
        return model

    if active is not None and active.type in {"MESH", "ARMATURE"}:
        return None

    selected = list(getattr(context, "selected_objects", ()) or ())
    for obj in selected:
        model = _model_target(obj)
        if model is not None:
            _LAST_MODEL = model
            return model

    if active is not None or selected:
        return None

    model = _valid_model(_LAST_MODEL)
    if model is None or not bc.is_bmd_object(model):
        _LAST_MODEL = None
        return None
    return model


def _texture_owner(context):
    return _selected_model(context)


def _format_owner(context):
    return _selected_model(context)


def _active_material(context):
    mat = getattr(context, "material", None)
    if mat is not None:
        return mat
    obj = getattr(context, "active_object", None)
    if obj is not None:
        return obj.active_material
    return None


def _texture_items(owner):
    """[(BMD texture index, slot, image)] for every slot, including empty ones."""
    if owner is None:
        return []
    coll = bc.texture_list(owner)
    return [(i, slot, slot.image) for i, slot in enumerate(coll)]


def _material_texture_slots(mat, owner=None):
    """{material texture slot: BMD texture index}."""
    indices = bc.material_texture_slots(mat, owner, store=False)
    out = {}
    for n, s in enumerate(indices):
        if (s is not None and owner is not None
                and 0 <= s < len(owner.bmd_texture_list)):
            out[n] = s
    return out


def _set_material_texname(mat, slot, key):
    from . import blender_mat as bm

    data = bm.material_data(mat)
    if data is None:
        return
    names = list(data.get("texNames") or [])
    while len(names) < 8:
        names.append(None)
    names[slot] = key
    data["texNames"] = names
    bm._write_shader_data(mat, data)


def _set_material_texture(mat, slot, image, texture_index, owner=None):
    from . import blender_mat
    tree = getattr(mat, "node_tree", None)
    node = tree.nodes.get(f"bmd_tex{slot}") if tree is not None else None
    if node is not None and node.type != "TEX_IMAGE":
        node = None
    # Imported TEV materials already have a graph; adding an unused texture
    # slot must not create a detached Image Texture.  The node is created
    # later when the slot is actually used by a TEV stage or indirect map.
    create = node is not None
    if not create and not blender_mat.has_tev_graph(mat):
        # A simple preview shows one visible texture.  Only create a node
        # while there is no connected texture yet, so extra slots stay data.
        create = tree is not None and not any(
            other.type == "TEX_IMAGE"
            and any(output.links for output in other.outputs)
            for other in tree.nodes)
    if create:
        node = blender_mat.ensure_texture_node(
            mat, slot, image, attach_uv=True, link_base=True)
        if image is None and node is not None:
            # Selecting an empty BMD texture slot must clear the old image.
            node.image = None
            blender_mat.refresh_texture_wrap(node, mat)
    key = bc.texture_key(image) if image is not None else ""

    if owner is not None and 0 <= texture_index < len(owner.bmd_texture_list):
        slot_item = owner.bmd_texture_list[texture_index]
        key = str(slot_item.key or "") or key

    _set_material_texname(mat, slot, key)
    slots = bc.material_texture_slots(mat, owner)
    slots[slot] = texture_index
    bc.set_material_texture_slots(mat, slots)


def _first_free_slot(mat, owner=None):
    used = set(_material_texture_slots(mat, owner))
    for i in range(8):
        if i not in used:
            return i
    return None


def _preview_icon(image):
    """Preview icon id for an image, or 0 when no preview is available."""
    try:
        if image.preview is None:
            image.preview_ensure()
        preview = image.preview
        if preview is not None:
            return preview.icon_id
    except Exception:
        pass
    return 0


class BMD_OT_material_set_texture(Operator):
    bl_idname = "bmd.material_set_texture"
    bl_label = "Set Material Texture"
    bl_description = "Change the texture used by this material slot"
    bl_options = {"UNDO"}

    slot: IntProperty(name="Slot", default=0, min=0, max=7)
    owner_name: StringProperty(name="Owner", default="")
    texture: StringProperty(name="Texture", default="")

    def execute(self, context):
        mat = _active_material(context)
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _texture_owner(context))
        if mat is None or owner is None:
            return {"CANCELLED"}
        try:
            index = int(self.texture)
        except (TypeError, ValueError):
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(owner)
        if not (0 <= index < len(coll)):
            return {"CANCELLED"}
        _set_material_texture(mat, self.slot, coll[index].image, index, owner)
        return {"FINISHED"}


class BMD_OT_material_add_texture(Operator):
    bl_idname = "bmd.material_add_texture"
    bl_label = "Add Material Texture"
    bl_description = "Add a texture from the BMD texture list to this material"
    bl_options = {"UNDO"}

    owner_name: StringProperty(name="Owner", default="")
    texture: StringProperty(name="Texture", default="")

    def execute(self, context):
        mat = _active_material(context)
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _texture_owner(context))
        if mat is None or owner is None:
            return {"CANCELLED"}
        try:
            index = int(self.texture)
        except (TypeError, ValueError):
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(owner)
        if not (0 <= index < len(coll)):
            return {"CANCELLED"}
        slot = _first_free_slot(mat, owner)
        if slot is None:
            self.report({"ERROR"}, "All 8 material texture slots are used")
            return {"CANCELLED"}
        _set_material_texture(mat, slot, coll[index].image, index, owner)
        return {"FINISHED"}


class BMD_OT_material_remove_texture(Operator):
    bl_idname = "bmd.material_remove_texture"
    bl_label = "Remove Material Texture"
    bl_description = "Remove this texture slot from the material"
    bl_options = {"UNDO"}

    slot: IntProperty(name="Slot", default=0, min=0, max=7)

    def execute(self, context):
        mat = _active_material(context)
        if mat is None:
            return {"CANCELLED"}
        owner = _texture_owner(context)
        tree = mat.node_tree
        if tree is not None:
            for name in (f"bmd_tex{self.slot}", f"bmd_uv_tex{self.slot}",
                         f"bmd_wrap_tex{self.slot}"):
                node = tree.nodes.get(name)
                if node is None:
                    continue
                group = node.node_tree if node.type == "GROUP" else None
                tree.nodes.remove(node)
                if group is not None and group.users == 0:
                    bpy.data.node_groups.remove(group)
        _set_material_texname(mat, self.slot, None)
        slots = bc.material_texture_slots(mat, owner)
        slots[self.slot] = None
        bc.set_material_texture_slots(mat, slots)
        return {"FINISHED"}


class BMD_OT_texture_focus(Operator):
    bl_idname = "bmd.texture_focus"
    bl_label = "Texture Settings"
    bl_description = "Show this texture's settings"
    bl_options = set()

    owner_name: StringProperty(name="Owner", default="")
    texture_index: IntProperty(name="Texture Index", default=-1)

    def _owner(self, context):
        if self.owner_name:
            return bpy.data.objects.get(self.owner_name)

        return _texture_owner(context)

    def invoke(self, context, _event):
        owner = self._owner(context)

        if owner is None:
            return {"CANCELLED"}

        coll = bc.ensure_texture_list(owner)

        if not (0 <= self.texture_index < len(coll)):
            return {"CANCELLED"}

        return context.window_manager.invoke_popup(self, width=360)

    def draw(self, context):
        owner = self._owner(context)

        if owner is None:
            self.layout.label(text="Texture owner not found", icon="ERROR")
            return

        coll = bc.texture_list(owner)

        if not (0 <= self.texture_index < len(coll)):
            self.layout.label(text="Texture not found", icon="ERROR")
            return

        _draw_texture_details(self.layout, owner, self.texture_index,
                              boxed=False)

    def execute(self, context):
        return {"FINISHED"}


class BMD_OT_material_texture_menu(Operator):
    bl_idname = "bmd.material_texture_menu"
    bl_label = "Select Material Texture"
    bl_description = "Choose a texture from the BMD texture list"
    bl_options = {"INTERNAL"}

    owner_name: StringProperty(name="Owner", default="")
    slot: IntProperty(name="Slot", default=-1)
    add: BoolProperty(name="Add", default=False)

    def invoke(self, context, event):
        mat = _active_material(context)
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _texture_owner(context))
        if mat is None or owner is None:
            return {"CANCELLED"}
        bc.ensure_texture_list(owner)
        items = _texture_items(owner)
        if not items:
            self.report({"INFO"}, "No textures assigned in Textures")
            return {"CANCELLED"}
        slot = self.slot
        add = self.add

        def draw(menu, context):
            for index, texture_slot, image in items:
                label = _btp_texture_label(owner, index)
                op_id = (BMD_OT_material_add_texture.bl_idname if add
                         else BMD_OT_material_set_texture.bl_idname)
                icon_value = _preview_icon(image)
                if icon_value:
                    op = menu.layout.operator(op_id, text=label,
                                              icon_value=icon_value)
                else:
                    op = menu.layout.operator(op_id, text=label,
                                              icon="IMAGE_DATA")
                op.owner_name = owner.name
                op.texture = str(index)
                if not add:
                    op.slot = slot

        context.window_manager.popup_menu(draw, title="Texture", icon="IMAGE_DATA")
        return {"FINISHED"}


def _material_texture_menu(layout, owner, slot, index, image):
    """Full-width dropdown for one material texture slot."""
    menu_id = f"BMD_MT_material_texture_{int(slot)}"
    label = _btp_texture_label(owner, index)
    icon_value = _preview_icon(image) if image is not None else 0
    if icon_value:
        layout.menu(menu_id, text=label, icon_value=icon_value)
    else:
        layout.menu(menu_id, text=label, icon="TEXTURE")


def _make_material_texture_menu(slot):
    slot = max(0, min(7, int(slot)))
    class_name = f"BMD_MT_material_texture_{slot}"

    class _TextureMenu(Menu):
        bl_label = "Texture"

        def draw(self, context):
            material = _active_material(context)
            owner = _texture_owner(context)
            if material is None or owner is None:
                self.layout.label(text="No BMD texture list")
                return
            items = _texture_items(owner)
            if not items:
                self.layout.label(text="No textures assigned in Textures")
                return
            for index, _texture_slot, image in items:
                _btp_texture_operator(
                    self.layout, BMD_OT_material_set_texture.bl_idname,
                    _btp_texture_label(owner, index), image,
                    slot=slot, owner_name=owner.name, texture=str(index))

    _TextureMenu.__name__ = class_name
    _TextureMenu.__qualname__ = class_name
    return _TextureMenu


MATERIAL_TEXTURE_MENUS = tuple(_make_material_texture_menu(i)
                                for i in range(8))


class BMD_MT_material_add_texture(Menu):
    bl_label = "Add Texture"

    def draw(self, context):
        material = _active_material(context)
        owner = _texture_owner(context)
        if material is None or owner is None:
            self.layout.label(text="No material or BMD texture list")
            return
        items = _texture_items(owner)
        if not items:
            self.layout.label(text="No textures assigned in Textures")
            return
        for index, _texture_slot, image in items:
            label = _btp_texture_label(owner, index)
            icon_value = _preview_icon(image)
            if icon_value:
                op = self.layout.operator(
                    BMD_OT_material_add_texture.bl_idname, text=label,
                    icon_value=icon_value)
            else:
                op = self.layout.operator(
                    BMD_OT_material_add_texture.bl_idname, text=label,
                    icon="TEXTURE")
            op.owner_name = owner.name
            op.texture = str(index)


class BMD_UL_textures(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, *args):
        row = layout.row(align=True)
        # Empty slots (e.g. textures an imported shader expects) need an image.
        row.alert = item.image is None
        index_cell = _texture_index_cell(row)
        index_cell.label(text=f"{index:02d}")
        content = row.row(align=True)
        content.alert = row.alert
        if item.image is None and item.name:
            name = f"{item.name} (no image)"
        else:
            name = item.name or (item.image.name if item.image is not None else "(no image)")
        content.label(text=name)


class BMD_OT_texture_add(Operator):
    bl_idname = "bmd.texture_add"
    bl_label = "Add BMD Texture"
    bl_description = "Add an empty texture slot to the exported BMD texture list"
    bl_options = {"UNDO"}

    def execute(self, context):
        arm = _texture_owner(context)
        if arm is None:
            self.report({"ERROR"}, "Select the imported armature first")
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(arm)
        slot = coll.add()
        # The BMD name belongs to the assigned texture: an empty slot has none.
        slot.name = ""
        arm.bmd_texture_index = len(coll) - 1
        bc.sync_texture_legacy(arm)
        bc.refresh_btp_mapping(arm)
        return {"FINISHED"}


class BMD_OT_texture_remove(Operator):
    bl_idname = "bmd.texture_remove"
    bl_label = "Remove BMD Texture"
    bl_description = "Remove the selected texture from the BMD texture list"
    bl_options = {"UNDO"}

    index: IntProperty(name="Index", default=-1)

    def execute(self, context):
        arm = _texture_owner(context)
        if arm is None:
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(arm)
        index = self.index if self.index >= 0 else int(arm.bmd_texture_index)
        if not (0 <= index < len(coll)):
            return {"CANCELLED"}
        from . import blender_mat
        blender_mat.ensure_owner_material_copies(arm)
        key = bc.texture_slot_key(coll[index])
        users = bc.material_slot_users(arm, index) if key else 0
        if key:
            bc.retarget_material_textures(key, "", None, index, arm, drop_slot=True)
        coll.remove(index)
        bc.remove_material_texture_slot(arm, index)
        arm.bmd_texture_index = min(index, max(0, len(coll) - 1))
        bc.sync_texture_legacy(arm)
        bc.refresh_btp_mapping(arm)
        if users:
            self.report({"WARNING"},
                        f"Removed a texture that was used by {users} material slot(s)")
        return {"FINISHED"}


class BMD_OT_texture_clear_image(Operator):
    bl_idname = "bmd.texture_clear_image"
    bl_label = "Clear BMD Texture Image"
    bl_description = "Remove the image from the selected BMD texture slot"
    bl_options = {"UNDO"}

    def execute(self, context):
        arm = _texture_owner(context)
        if arm is None:
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(arm)
        index = int(arm.bmd_texture_index)
        if not (0 <= index < len(coll)):
            return {"CANCELLED"}
        coll[index].image = None
        return {"FINISHED"}


class BMD_OT_texture_move(Operator):
    bl_idname = "bmd.texture_move"
    bl_label = "Move BMD Texture"
    bl_description = "Move the texture up or down in the exported texture order"
    bl_options = {"UNDO"}

    index: IntProperty(name="Index", default=-1)
    direction: EnumProperty(name="Direction",
                            items=(("UP", "Up", ""), ("DOWN", "Down", "")))

    def execute(self, context):
        arm = _texture_owner(context)
        if arm is None:
            return {"CANCELLED"}
        coll = bc.ensure_texture_list(arm)
        index = self.index if self.index >= 0 else int(arm.bmd_texture_index)
        target = index - 1 if self.direction == "UP" else index + 1
        if not (0 <= index < len(coll) and 0 <= target < len(coll)):
            return {"CANCELLED"}
        from . import blender_mat
        blender_mat.ensure_owner_material_copies(arm)
        order = list(range(len(coll)))
        order.pop(index)
        order.insert(target, index)
        mapping = {old: new for new, old in enumerate(order)}
        coll.move(index, target)
        bc.remap_material_texture_slots(arm, mapping)
        arm.bmd_texture_index = target
        bc.sync_texture_legacy(arm)
        bc.refresh_btp_mapping(arm)
        return {"FINISHED"}


class BMD_PT_formats(Panel):
    bl_label = "Vertex Formats"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "J3D"

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        layout = self.layout
        layout.use_property_decorate = False
        owner = _selected_model(context)
        if owner is None:
            layout.label(text="Select a BMD model", icon="INFO")
            return
        formats = bc.ensure_vertex_formats(owner, read_only=True)
        if formats is None:
            layout.label(text="Select a BMD model", icon="INFO")
            return
        _draw_bmd_prop(layout, formats, "position_format", "Positions", 0.3)
        if formats.position_format == "S16":
            _draw_bmd_prop(layout, formats, "position_frac", "Fraction", 0.3)
            layout.label(text="16-bit positions: BLS blend shapes will not deform",
                         icon="ERROR")
        _draw_bmd_prop(layout, formats, "normal_format", "Normals", 0.3)
        if formats.normal_format == "S16":
            _draw_bmd_prop(layout, formats, "normal_frac", "Fraction", 0.3)
        _draw_bmd_prop(layout, formats, "uv_format", "UVs", 0.3)
        if formats.uv_format == "S16":
            _draw_bmd_prop(layout, formats, "uv_frac", "Fraction", 0.3)


def _draw_texture_details(layout, owner, index, boxed=True):
    """Preview and parameters of one texture, shared by the panel and popup."""
    coll = bc.texture_list(owner)

    if not coll:
        layout.label(text="No textures in this model", icon="INFO")
        return

    index = min(max(int(index), 0), len(coll) - 1)
    slot = coll[index]
    target = layout.box() if boxed else layout
    target.label(text=f"Texture {index}", icon="TEXTURE")

    if slot.image is None:
        target.label(text="No image (skipped on export)", icon="ERROR")
    else:
        _draw_bmd_prop(target, slot, "name", "BMD Name", 0.3)
        image_settings = slot.image.bmd
        _draw_bmd_prop(target, image_settings, "format", "GX Format", 0.3)
        _draw_bmd_prop(target, image_settings, "mip_count", "Mip Levels", 0.3)
        _draw_bmd_prop(target, image_settings, "external", "External Texture", 0.3)
    image_col = target.column()

    if slot.image is not None:
        try:
            slot.image.preview_ensure()
        except Exception:
            pass

    image_col.template_ID_preview(
        slot, "image", new="image.new", open="image.open",
        unlink=BMD_OT_texture_clear_image.bl_idname)

    target.label(
        text=f"Used by {bc.material_slot_users(owner, index)} "
             "material slot(s)",
        icon="MATERIAL")

    settings = target.box()
    settings.label(text="Sample Settings", icon="PREFERENCES")
    _draw_slot_sampler(settings, slot)


class BMD_PT_textures(Panel):
    bl_label = "Textures"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "J3D"

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        layout = self.layout
        owner = _selected_model(context)
        if owner is None:
            layout.label(text="Select a BMD model", icon="INFO")
            row = layout.row(align=True)
            row.operator("import_image.bti", text="Import Textures",
                         icon="IMPORT")
            row.operator("export_scene.bti", text="Export Textures",
                         icon="EXPORT")
            return
        coll = bc.texture_list(owner)
        row = layout.row()
        row.template_list("BMD_UL_textures", "", owner, "bmd_texture_list",
                          owner, "bmd_texture_index", rows=8)
        column = row.column(align=True)
        column.operator(BMD_OT_texture_add.bl_idname, text="", icon="ADD")
        column.operator(BMD_OT_texture_remove.bl_idname, text="", icon="REMOVE")
        column.separator()
        up = column.operator(BMD_OT_texture_move.bl_idname, text="",
                             icon="TRIA_UP")
        up.direction = "UP"
        down = column.operator(BMD_OT_texture_move.bl_idname, text="",
                               icon="TRIA_DOWN")
        down.direction = "DOWN"
        column.separator()
        column.operator("import_image.bti", text="", icon="IMPORT")
        column.operator("export_scene.bti", text="", icon="EXPORT")
        if not len(coll):
            layout.label(text="No textures in this model", icon="INFO")
            return
        index = min(max(int(owner.bmd_texture_index), 0), len(coll) - 1)
        _draw_texture_details(layout, owner, index)


def menu_import(self, context):
    self.layout.operator("import_scene.bmd", text="J3D Model (.bmd/.bdl)")
    self.layout.operator("import_image.bti", text="J3D Textures (.bti)")
    self.layout.operator("import_anim.j3d", text="J3D Animations (.bck/.blk/.btp/.bpk/.brk/.btk)")
    self.layout.operator("import_scene.kcl", text="TP Collision (.kcl)")
    self.layout.operator("bmd_shape_keys.import_files", text="J3D Shape Keys (.bls)")
    self.layout.operator("bmd_shape_keys.import_folder", text="J3D Shape Keys from Folder (.bls)")


def menu_image_import_bti(self, context):
    self.layout.operator("import_image.bti", text="Import J3D Texture (.bti)")


def menu_export(self, context):
    self.layout.operator("export_scene.bmd", text="J3D Model (.bmd)")
    self.layout.operator("export_scene.bti", text="J3D Textures (.bti)")
    self.layout.operator("export_anim.j3d", text="J3D Animations (.bck/.blk/.btp/.bpk/.brk/.btk)")
    self.layout.operator("export_scene.kcl", text="TP Collision (.kcl)")
    self.layout.operator("bmd_shape_keys.export_files", text="J3D Shape Keys (.bls)")


CREATE_MODE_ITEMS = tuple(item for item in bc.RENDER_ITEMS
                           if item[0] in ("OPAQUE", "CUTOUT", "TRANSLUCENT"))


def _run_material_create(operator, context, mode):
    from . import blender_mat
    material = (bpy.data.materials.get(operator.material_name)
                if operator.material_name else context.material)
    owner = (bpy.data.objects.get(operator.owner_name)
             if operator.owner_name else _texture_owner(context))
    if material is None or owner is None:
        operator.report({"ERROR"}, "Select a BMD model first")
        return {"CANCELLED"}
    blender_mat.create_material(material, owner, mode)
    return {"FINISHED"}


class BMD_OT_material_rebuild(Operator):
    bl_idname = "bmd.material_rebuild"
    bl_label = "Rebuild Material"
    bl_description = ("Rebuild the generated BMD preview nodes from the "
                      "active shader data")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not bm.refresh_material_preview(material):
            self.report({"WARNING"}, "Could not rebuild this material")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_material_preset(Operator):
    bl_idname = "bmd.material_preset"
    bl_label = "Apply Blend Preset"
    bl_description = "Apply one of the standard blend presets to this material"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    mode: StringProperty()

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        mode = str(self.mode or "")
        if mode not in PRESET_MODES:
            return {"CANCELLED"}
        if not bm.apply_preset(material, mode):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_MT_material_preset(Menu):
    bl_idname = "BMD_MT_material_preset"
    bl_label = "Blend Presets"

    def draw(self, context):
        layout = self.layout
        material = context.material
        for identifier, label, _description in PRESET_ITEMS:
            op = layout.operator("bmd.material_preset", text=label)
            op.material_name = material.name if material is not None else ""
            op.mode = identifier


class BMD_OT_material_create(Operator):
    bl_idname = "bmd.material_create"
    bl_label = "Create BMD Material"
    bl_description = ("Create the BMD preview nodes for this material using "
                      "the selected render mode")
    # The operator edits the node tree and material properties; its own undo
    # step keeps Ctrl+Z from reverting the texture that was just added (which
    # would free the image while the material preview is still rendering it).
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(name="Render Mode", items=CREATE_MODE_ITEMS,
                       default="OPAQUE")
    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        return _run_material_create(self, context, self.mode)


def _shader_read_entries(path):
    """Load a materials.json file as a list of material objects."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise ValueError("no materials in the file")
    return [entry for entry in payload if isinstance(entry, dict)]


class BMD_OT_material_shader_import(Operator, ImportHelper):
    """Import a shader preset into this material."""

    bl_idname = "bmd.material_shader_import"
    bl_label = "Import Shader"
    bl_description = (
        "Apply a shader preset to this material. Make a copy if you need to keep a backup of the original shader.")
    # The operator rewrites the material's node tree and its MAT3 data; its own
    # undo step keeps Ctrl+Z from restoring a half-rebuilt tree.
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})
    index: IntProperty(default=-1, options={"HIDDEN"})

    def invoke(self, context, event):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            self.report({"ERROR"}, "Select a material")
            return {"CANCELLED"}
        self.material_name = material.name
        if not self.owner_name:
            owner = _texture_owner(context)
            self.owner_name = owner.name if owner is not None else ""
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            entries = _shader_read_entries(self.filepath)
        except Exception as exc:
            self.report({"ERROR"}, f"Cannot read {os.path.basename(self.filepath)}: {exc}")
            return {"CANCELLED"}
        index = self.index
        if not (0 <= index < len(entries)):
            index = self._match_index(entries)
        if index is None:
            self._pick(entries)
            return {"FINISHED"}
        return self._apply(context, entries[index])

    def _match_index(self, entries):
        """Index of the entry named like this material, when there is one."""
        material = bpy.data.materials.get(self.material_name)
        if material is None:
            return 0 if len(entries) == 1 else None
        wanted = bc.material_shader_name(material)
        for index, entry in enumerate(entries):
            if str(entry.get("Name") or "") == wanted:
                return index
        if len(entries) == 1:
            return 0
        return None

    def _pick(self, entries):
        # The popup outlives this operator, so nothing here may reference
        # ``self`` (the operator instance is freed as soon as execute returns).
        names = [str(entry.get("Name") or f"material{i}")
                 for i, entry in enumerate(entries)]
        filepath = str(self.filepath)
        material_name = str(self.material_name)
        owner_name = str(self.owner_name)

        def draw(menu, _context):
            for index, name in enumerate(names):
                item = menu.layout.operator(BMD_OT_material_shader_apply.bl_idname,
                                            text=name)
                item.filepath = filepath
                item.index = index
                item.material_name = material_name
                item.owner_name = owner_name

        window_manager = bpy.context.window_manager
        if window_manager is None:
            self.report({"ERROR"},
                        "Several materials in the file; export one material per "
                        "file or name one of them like the target material")
            return
        try:
            window_manager.popup_menu(draw, title="Import Shader")
        except Exception as exc:
            self.report({"ERROR"}, f"Cannot show the material list: {exc}")

    def _apply(self, context, preset):
        return BMD_OT_material_shader_apply.apply_preset(
            self, context, preset, self.material_name, self.owner_name)


class BMD_OT_material_shader_apply(Operator):
    """Apply one material object from a shader preset file"""

    bl_idname = "bmd.material_shader_apply"
    bl_label = "Apply Shader"
    bl_description = "Apply the selected material from the shader preset file"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(options={"HIDDEN"})
    index: IntProperty(default=0, options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})

    @staticmethod
    def apply_preset(operator, context, preset, material_name, owner_name):
        from . import blender_mat

        material = (bpy.data.materials.get(material_name)
                    if material_name else context.material)
        if material is None:
            operator.report({"ERROR"}, "Select a material")
            return {"CANCELLED"}
        owner = (bpy.data.objects.get(owner_name)
                 if owner_name else _texture_owner(context))
        try:
            name, created, empty = blender_mat.apply_shader_preset(material, owner, preset)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            operator.report({"ERROR"}, f"Cannot import shader: {exc}")
            return {"CANCELLED"}
        notes = []
        if created:
            notes.append(f"{len(created)} empty texture slot(s) added: "
                         + ", ".join(created[:8]))
        if empty:
            notes.append("still without a texture: " + ", ".join(empty[:8]))
        message = f"Imported shader {name or '(unnamed)'} into {material.name}"
        if notes:
            message += " (" + "; ".join(notes) + ")"
        operator.report({"INFO"}, message)
        return {"FINISHED"}

    def execute(self, context):
        try:
            entries = _shader_read_entries(self.filepath)
        except Exception as exc:
            self.report({"ERROR"}, f"Cannot read {os.path.basename(self.filepath)}: {exc}")
            return {"CANCELLED"}
        index = self.index if 0 <= self.index < len(entries) else 0
        return self.apply_preset(self, context, entries[index],
                                 self.material_name, self.owner_name)


def _shader_export_path(current, material):
    """Default export path: the current material name, previous folder."""
    directory = os.path.dirname(current or "")
    name = bc.material_shader_name(material).strip() or "material"
    # A datablock name may contain characters Windows cannot put in a file
    # name; the JSON "Name" keeps the exact material name.
    for char in '<>:"/\\|?*':
        name = name.replace(char, "_")
    name = name.rstrip(" .") or "material"
    name += ".json"
    return os.path.join(directory, name) if directory else name


class BMD_OT_material_shader_export(Operator, ExportHelper):
    """Export this material's shader as a json preset"""

    bl_idname = "bmd.material_shader_export"
    bl_label = "Export Shader"
    bl_description = (
        "Save the material's MAT3 data as a json preset, so "
        "it can be applied to another model or material. "
        "Textures are referenced by name")

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})

    def invoke(self, context, event):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not (material.get("bmd_material")
                                    or material.get("bmd_shader_active")):
            self.report({"ERROR"}, "Nothing to export: no imported shader")
            return {"CANCELLED"}
        self.material_name = material.name
        if not self.owner_name:
            owner = _texture_owner(context)
            self.owner_name = owner.name if owner is not None else ""
        # Always name the file after the material: Blender keeps the path of the
        # previous export in the operator properties, which must not leak into
        # the next (different) material's file name.
        self.filepath = _shader_export_path(self.filepath, material)
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not (material.get("bmd_material")
                                    or material.get("bmd_shader_active")):
            self.report({"ERROR"}, "Nothing to export: no imported shader")
            return {"CANCELLED"}
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _texture_owner(context))
        payload = [bc.material_preset_payload(material, owner)]
        path = bpy.path.ensure_ext(self.filepath, self.filename_ext)
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
        except OSError as exc:
            self.report({"ERROR"}, f"Cannot write {path}: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"},
                    f"Wrote shader preset {os.path.basename(path)}")
        return {"FINISHED"}


class BMD_OT_shader_param_reset(Operator):
    bl_idname = "bmd.shader_param_reset"
    bl_label = "Reset"
    bl_description = "Reset to original value"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    kind: StringProperty()
    index: IntProperty(default=0)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        if (self.kind in {"blend", "alpha_compare", "depth", "culling",
                          "dither", "color_channels", "ambient",
                          "light_colors"}
                and bm.shader_group_is_default(material, self.kind)):
            return {"CANCELLED"}
        if not bm.reset_shader_parameter(material, self.kind, int(self.index)):
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_shader_matrix_add(Operator):
    bl_idname = "bmd.shader_matrix_add"
    bl_label = "Add Matrix"
    bl_description = "Add a texcoord generator for texture matrix"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else getattr(context, "material", None))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        index = bm.add_matrix_generator(material)
        if index < 0:
            self.report({"WARNING"}, "No free texcoord/matrix slot")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added Texture Matrix {index}")
        return {"FINISHED"}


class BMD_OT_shader_matrix_remove(Operator):
    bl_idname = "bmd.shader_matrix_remove"
    bl_label = "Remove Matrix"
    bl_description = "Remove this matrix's texcoord generator"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    matrix_index: IntProperty(default=0, min=0)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else getattr(context, "material", None))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        if bm.matrix_generator_is_used(material, int(self.matrix_index)):
            self.report({"WARNING"},
                        "Matrix is used by a TEV stage and cannot be removed")
            return {"CANCELLED"}
        if not bm.remove_matrix_generator(material, int(self.matrix_index)):
            self.report({"WARNING"}, "Matrix has no texcoord generator")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_texture_set_matrix(Operator):
    bl_idname = "bmd.texture_set_matrix"
    bl_label = "Set Texture Matrix"
    bl_description = "Choose the texture matrix this texture samples with"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    slot: IntProperty(default=0, min=0, max=7)
    matrix_index: IntProperty(default=-1, min=-1)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else getattr(context, "material", None))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        matrix = None if self.matrix_index < 0 else int(self.matrix_index)
        if not bm.set_texture_matrix(material, int(self.slot), matrix):
            self.report({"WARNING"},
                        "Texture is not sampled by a TEV stage")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_shader_value_copy(Operator):
    bl_idname = "bmd.shader_value_copy"
    bl_label = "Copy Shader Value"
    bl_description = "Copy this shader color or texture matrix to the clipboard"
    bl_options = {"REGISTER"}

    material_name: StringProperty(options={"HIDDEN"})
    kind: StringProperty()
    index: IntProperty(default=0)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        text = bm.shader_value_text(material, self.kind, int(self.index))
        if not text:
            return {"CANCELLED"}
        try:
            context.window_manager.clipboard = text
        except Exception as exc:
            self.report({"WARNING"}, f"Clipboard is unavailable: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_MT_indirect_add(Menu):
    bl_idname = "BMD_MT_indirect_add"
    bl_label = "Add Indirect Effect"

    def draw(self, context):
        layout = self.layout
        material = _active_material(context)
        if material is None or not hasattr(material, "bmd"):
            layout.label(text="No active material")
            return
        used = _indirect_used_tev(material)
        if not used:
            layout.label(text="No used TEV stages")
            return
        for tev in used:
            item = material.bmd.indirect_tevs[tev]
            row = layout.row()
            row.enabled = not item.enabled
            op = row.operator("bmd.indirect_add",
                              text=f"TEV Stage {tev + 1}")
            op.material_name = material.name
            op.tev_stage = int(tev)


class BMD_OT_indirect_set_texture(Operator):
    bl_idname = "bmd.indirect_set_texture"
    bl_label = "Set Indirect Texture"
    bl_description = "Use one of the material's textures for this stage"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    stage_slot: IntProperty(default=0, min=0, max=3)
    tex_map: IntProperty(default=0, min=0, max=255)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.stage_slot < len(bmd.indirect_stages)):
            return {"CANCELLED"}
        stage = bmd.indirect_stages[self.stage_slot]
        bm.begin_sync()
        try:
            stage.tex_map = str(max(0, min(255, int(self.tex_map))))
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_set_stage(Operator):
    bl_idname = "bmd.indirect_set_stage"
    bl_label = "Set Indirect Stage"
    bl_description = ("Use this indirect stage slot for the selected TEV "
                      "effect")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)
    stage_slot: IntProperty(default=0, min=0, max=3)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.tev_stage < len(bmd.indirect_tevs)):
            return {"CANCELLED"}
        item = bmd.indirect_tevs[self.tev_stage]
        bm.begin_sync()
        try:
            bmd.indirect_use = True
            item.indirect_stage = str(int(self.stage_slot))
            bmd.indirect_stage_count = max(
                1, int(bmd.indirect_stage_count), int(self.stage_slot) + 1)
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_set_texcoord(Operator):
    bl_idname = "bmd.indirect_set_texcoord"
    bl_label = "Set Indirect Tex Coord"
    bl_description = ("Choose the texcoord generator used to sample the "
                      "indirect texture")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    stage_slot: IntProperty(default=0, min=0, max=3)
    tex_coord: IntProperty(default=0, min=0, max=255)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.stage_slot < len(bmd.indirect_stages)):
            return {"CANCELLED"}
        stage = bmd.indirect_stages[self.stage_slot]
        bm.begin_sync()
        try:
            stage.tex_coord = str(max(0, min(255, int(self.tex_coord))))
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_set_matrix_choice(Operator):
    bl_idname = "bmd.indirect_set_matrix_choice"
    bl_label = "Set Indirect Matrix"
    bl_description = "Use this indirect matrix for the selected TEV effect"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)
    matrix_choice: IntProperty(default=1, min=1, max=3)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.tev_stage < len(bmd.indirect_tevs)):
            return {"CANCELLED"}
        item = bmd.indirect_tevs[self.tev_stage]
        choice = max(1, min(3, int(self.matrix_choice)))
        bm.begin_sync()
        try:
            bmd.indirect_use = True
            item.enabled = True
            item.matrix_choice = str(choice)
            item.matrix_id = str(choice)
            bmd.indirect_stage_count = max(
                1, int(bmd.indirect_stage_count),
                int(item.indirect_stage) + 1)
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_effect_reset(Operator):
    bl_idname = "bmd.indirect_effect_reset"
    bl_label = "Reset Indirect Effect"
    bl_description = "Restore this effect to its imported values"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        info = bm.indirect_default_info(material)
        entries = list(info.get("TevStages") or [])
        item = material.bmd.indirect_tevs[self.tev_stage]
        if not (0 <= self.tev_stage < len(entries)):
            # The material had no indirect effect in its captured defaults;
            # Reset removes the effect that was added afterwards.
            bm.begin_sync()
            try:
                item.enabled = False
                item.matrix_id = "0"
                item.matrix_choice = "0"
            finally:
                bm.end_sync()
            if not bm.write_indirect_props(material):
                return {"CANCELLED"}
            bm.update_indirect_preview(material)
            return {"FINISHED"}
        stage = entries[self.tev_stage] or {}
        matrix_id = max(0, min(3, bm._indirect_int(
            stage.get("IndTexMtxId"), 0)))
        bm.begin_sync()
        try:
            item.matrix_id = str(matrix_id)
            item.matrix_choice = str(matrix_id if matrix_id else 1)
            item.enabled = 1 <= matrix_id <= 3
            item.indirect_stage = str(max(0, min(3, bm._indirect_int(
                stage.get("TevStage"), 0))))
            item.format = str(max(0, min(3, bm._indirect_int(
                stage.get("IndTexFormat"), 0))))
            item.bias = str(max(0, min(7, bm._indirect_int(
                stage.get("IndTexBiasSel"), 0))))
            item.wrap_s = str(max(0, min(6, bm._indirect_int(
                stage.get("IndTexWrapS"), 0))))
            item.wrap_t = str(max(0, min(6, bm._indirect_int(
                stage.get("IndTexWrapT"), 0))))
            item.add_prev = bool(stage.get("AddPrev"))
            item.utc_lod = bool(stage.get("UtcLod"))
            item.alpha_sel = str(max(0, min(3, bm._indirect_int(
                stage.get("AlphaSel"), 0))))
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_stage_reset(Operator):
    bl_idname = "bmd.indirect_stage_reset"
    bl_label = "Reset Indirect Stage"
    bl_description = "Restore this stage to its imported values"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    stage_slot: IntProperty(default=0, min=0, max=3)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        slot = int(self.stage_slot)
        texcoord, texmap, scale_s, scale_t = bm.indirect_stage_default_values(
            material, slot)
        item = material.bmd.indirect_stages[slot]
        bm.begin_sync()
        try:
            item.tex_coord = str(texcoord) if texcoord < 8 else "255"
            item.tex_map = str(texmap) if texmap < 8 else "255"
            item.scale_s = str(scale_s)
            item.scale_t = str(scale_t)
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_matrix_reset(Operator):
    bl_idname = "bmd.indirect_matrix_reset"
    bl_label = "Reset Indirect Matrix"
    bl_description = "Restore this matrix to its imported values"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    matrix_index: IntProperty(default=1, min=1, max=3)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        index = int(self.matrix_index)
        info = bm.indirect_default_info(material)
        entries = list(info.get("Matrices") or [])
        entry = (entries[index - 1]
                 if 0 <= index - 1 < len(entries) else {}) or {}
        flat = bm._indirect_default_matrix(entry)
        item = material.bmd.indirect_matrices[index - 1]
        exponent = max(-16, min(15, bm._indirect_int(
            entry.get("Exponent"), 0)))
        bm.begin_sync()
        try:
            item.matrix = tuple(flat)
            item.exponent = exponent
            item.matrix_scale = str(exponent)
            item.matrix_preset = bm.indirect_matrix_preset(flat)
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_add(Operator):
    bl_idname = "bmd.indirect_add"
    bl_label = "Add Indirect Effect"
    bl_description = "Enable indirect texturing for one TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = bm._ensure_indirect_collections(material)
        if bmd is None or not (0 <= self.tev_stage < len(bmd.indirect_tevs)):
            return {"CANCELLED"}
        bm.begin_sync()
        try:
            item = bmd.indirect_tevs[self.tev_stage]
            bmd.indirect_use = True
            bmd.indirect_stage_count = max(
                1, int(bmd.indirect_stage_count),
                int(item.indirect_stage) + 1)
            item.enabled = True
            item.matrix_id = "1"
            item.matrix_choice = "1"
            stage = bmd.indirect_stages[int(item.indirect_stage)]
            if not 0 <= int(stage.tex_coord) < 8:
                stage.tex_coord = "0"
            if not 0 <= int(stage.tex_map) < 8:
                stage.tex_map = "0"
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_indirect_remove(Operator):
    bl_idname = "bmd.indirect_remove"
    bl_label = "Remove Indirect Effect"
    bl_description = "Disable indirect texturing for this TEV stage"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    tev_stage: IntProperty(default=0, min=0, max=15)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bmd = material.bmd
        if not (0 <= self.tev_stage < len(bmd.indirect_tevs)):
            return {"CANCELLED"}
        bm.begin_sync()
        try:
            item = bmd.indirect_tevs[self.tev_stage]
            item.enabled = False
            item.matrix_id = "0"
            item.matrix_choice = "1"
            if not any(entry.enabled for entry in bmd.indirect_tevs):
                bmd.indirect_use = False
        finally:
            bm.end_sync()
        if not bm.write_indirect_props(material):
            return {"CANCELLED"}
        bm.update_indirect_preview(material)
        return {"FINISHED"}


class BMD_OT_material_track_center_edit(Operator):
    bl_idname = "bmd.material_track_center_edit"
    bl_label = "Edit Matrix Center"
    bl_description = "Edit the constant texture-space pivot of this matrix"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)

    def _material(self, context):
        return (bpy.data.materials.get(self.material_name)
                if self.material_name else context.material)

    def invoke(self, context, _event):
        if self._material(context) is None:
            return {"CANCELLED"}
        return context.window_manager.invoke_popup(self, width=300)

    def draw(self, context):
        material = self._material(context)
        layout = self.layout
        if material is None:
            layout.label(text="Material not found", icon="ERROR")
            return
        index = int(self.btk_no)
        from . import blender_mat as bm
        prefix = "Post Matrix" if bc.btk_is_post(index) else "Texture Matrix"
        layout.label(text=f"Edit Matrix Center · {prefix} {bm._matrix_display_index(index)}", icon="PIVOT_BOUNDBOX")
        box = layout.box()
        track = next((item for item in material.bmd.tracks
                      if item.type == "BTK" and int(item.btk_no) == index),
                     None)
        if track is None:
            box.label(text="BTK track not found", icon="ERROR")
            return
        for axis, component in (("X", 0), ("Y", 1), ("Z", 2)):
            row = box.row(align=True)
            split = row.split(factor=0.25)
            _shader_param_label(split, axis)
            split.prop(track, "center", index=component, text="")

    def execute(self, context):
        return {"FINISHED"}


class BMD_OT_material_track_color_edit(Operator):
    bl_idname = "bmd.material_track_color_edit_raw"
    bl_label = "Edit Raw TEV Color"
    bl_description = ("Edit the raw components of this TEV color: signed s10 "
                      "for C registers, 0..255 bytes for K registers")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    brk_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)
    raw: IntVectorProperty(
        name="Raw", size=4, min=-32768, max=32767, default=(0, 0, 0, 255),
        options=set())

    def _material(self, context):
        return (bpy.data.materials.get(self.material_name)
                if self.material_name else context.material)

    def invoke(self, context, _event):
        material = self._material(context)
        if material is None:
            return {"CANCELLED"}
        from . import brk_preview

        table, index = bc.brk_track_item(self.brk_no)
        frame = int(context.scene.frame_current)
        values = brk_preview.current_color(material, table, index, frame)
        self.raw = tuple(max(-32768, min(32767, int(round(float(value)))))
                         for value in values)
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        material = self._material(context)
        layout = self.layout
        if material is None:
            layout.label(text="Material not found", icon="ERROR")
            return
        table, _index = bc.brk_track_item(self.brk_no)
        label = bc.brk_track_label(self.brk_no)
        layout.label(text=f"TEV Color {label} · Raw", icon="OPTIONS")
        layout.label(
            text=("C registers: signed s10, -1024..1023" if table == "c"
                  else "K registers: GXColor bytes, 0..255"))
        box = layout.box()
        for channel, channel_label in enumerate(("R", "G", "B", "A")):
            row = box.row(align=True)
            split = row.split(factor=0.22)
            split.alignment = "RIGHT"
            split.label(text=channel_label)
            split.prop(self, "raw", index=channel, text="")
        if table == "k":
            layout.label(text="Values outside 0..255 are clamped", icon="INFO")
        else:
            layout.label(text="Values outside s16 are clamped", icon="INFO")

    def execute(self, context):
        material = self._material(context)
        if material is None:
            return {"CANCELLED"}
        from . import brk_preview

        table, index = bc.brk_track_item(self.brk_no)
        raw = tuple(max(-32768, min(32767, int(value)))
                    for value in self.raw)
        if table == "k":
            raw = tuple(max(0, min(255, value)) for value in raw)
        if bc.auto_key_enabled(context):
            brk_preview.auto_key(
                material, "kColor" if table == "k" else "tevColor",
                index, raw, context)
        else:
            brk_preview.set_track_value(material, table, index, raw)
        return {"FINISHED"}


class BMD_OT_shader_color_edit_raw(Operator):
    bl_idname = "bmd.shader_color_edit_raw"
    bl_label = "Edit Raw Color"
    bl_description = ("Edit the raw MAT3 components of this TEV color: signed "
                      "s10 for C registers, 0..255 bytes for K registers")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    kind: StringProperty(default="tevColor", options={"HIDDEN"})
    index: IntProperty(default=0, min=0, max=3)
    raw: IntVectorProperty(
        name="Raw", size=4, min=-32768, max=32767, default=(0, 0, 0, 255),
        options=set())

    def _material(self, context):
        return (bpy.data.materials.get(self.material_name)
                if self.material_name else context.material)

    def invoke(self, context, _event):
        material = self._material(context)
        if material is None:
            return {"CANCELLED"}
        from . import blender_mat as bm

        values = bm.get_shader_color_raw(material, self.kind, int(self.index))
        self.raw = tuple(max(-32768, min(32767, int(round(float(value)))))
                         for value in values)
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        material = self._material(context)
        layout = self.layout
        if material is None:
            layout.label(text="Material not found", icon="ERROR")
            return
        table = "K" if self.kind == "kColor" else "C"
        layout.label(text=f"{table}{int(self.index)} · Raw", icon="OPTIONS")
        layout.label(
            text=("C registers: signed s10, -1024..1023" if table == "C"
                  else "K registers: GXColor bytes, 0..255"))
        box = layout.box()
        for channel, channel_label in enumerate(("R", "G", "B", "A")):
            row = box.row(align=True)
            split = row.split(factor=0.22)
            split.alignment = "RIGHT"
            split.label(text=channel_label)
            split.prop(self, "raw", index=channel, text="")
        if table == "K":
            layout.label(text="Values outside 0..255 are clamped", icon="INFO")
        else:
            layout.label(text="Values outside s16 are clamped", icon="INFO")

    def execute(self, context):
        material = self._material(context)
        if material is None:
            return {"CANCELLED"}
        from . import blender_mat as bm

        bm.set_shader_color_raw(material, self.kind, int(self.index),
                                self.raw)
        return {"FINISHED"}


class BMD_OT_material_track_value_copy(Operator):
    bl_idname = "bmd.material_track_value_copy"
    bl_label = "Copy Material Track Value"
    bl_description = "Copy this track's value to the clipboard"
    bl_options = {"REGISTER"}

    material_name: StringProperty(options={"HIDDEN"})
    track_type: StringProperty(default="BPK")
    brk_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)
    btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)

    def execute(self, context):
        from . import blender_mat as bm
        from . import btk_preview

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        if self.track_type == "BTK":
            text = btk_preview.matrix_text(material, int(self.btk_no))
            if not text:
                return {"CANCELLED"}
        elif self.track_type == "BRK":
            from . import brk_preview

            table, index = bc.brk_track_item(self.brk_no)
            raw_values = [int(round(float(value))) for value in
                          brk_preview.current_color(material, table, index)]
            base_values = brk_preview.base_colors(material).get(
                (table, index),
                (0, 0, 0, 255) if table == "c" else (255, 255, 255, 255))
            text = bm.color_clipboard_text(
                bm._bmd_rgba(raw_values, wrap=True), "BRK", raw_values,
                track_table=table, track_base=base_values)
        else:
            values = [float(value) for value in material.bmd_bpk_color]
            text = bm.color_clipboard_text(values, "BPK", values)
        try:
            context.window_manager.clipboard = text
        except Exception as exc:
            self.report({"WARNING"}, f"Clipboard is unavailable: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class BMD_OT_material_track_value_paste(Operator):
    bl_idname = "bmd.material_track_value_paste"
    bl_label = "Paste Material Track Value"
    bl_description = "Paste a color or texture matrix from the clipboard"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    track_type: StringProperty(default="BPK")
    brk_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)
    btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)

    def execute(self, context):
        from . import blender_mat as bm
        from . import bpk_preview, brk_preview, btk_preview

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        if self.track_type == "BTK":
            try:
                text = context.window_manager.clipboard
            except Exception:
                text = ""
            data = btk_preview.clipboard_values(text)
            if data is None:
                self.report(
                    {"WARNING"},
                    "Clipboard does not contain a compatible texture matrix")
                return {"CANCELLED"}
            location, rotation, scale, center = data
            if center is None:
                center = btk_preview.current_values(
                    material, int(self.btk_no))[3]
            values = (location, rotation, scale, center)
            if bc.auto_key_enabled(context):
                btk_preview.auto_key(material, int(self.btk_no), values,
                                      context)
            else:
                btk_preview.set_track_value(material, int(self.btk_no),
                                            values)
            return {"FINISHED"}
        try:
            data = bm.color_clipboard_data(
                context.window_manager.clipboard)
        except Exception:
            data = None
        if data is None:
            self.report({"WARNING"},
                        "Clipboard does not contain a compatible value")
            return {"CANCELLED"}
        if self.track_type == "BRK":
            table, index = bc.brk_track_item(self.brk_no)
            raw = bm.color_clipboard_raw_for_table(data, table, material, index)
            if bc.auto_key_enabled(context):
                brk_preview.auto_key(
                    material, "kColor" if table == "k" else "tevColor",
                    index, raw, context)
            else:
                brk_preview.set_track_value(material, table, index, raw)
        else:
            values = bm.color_clipboard_unit(data)
            if bc.auto_key_enabled(context):
                bpk_preview.auto_key(material, values, context)
            else:
                bpk_preview.set_track_value(material, values)
        return {"FINISHED"}


class BMD_OT_material_track_insert_key(Operator):
    bl_idname = "bmd.material_track_insert_key"
    bl_label = "Animate Property"
    bl_description = ("Insert a keyframe for this track at the current frame "
                      "(click again to remove it)")
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    track_type: StringProperty(default="BPK")
    brk_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)
    btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)
    tex_no: IntProperty(default=0, min=0, max=7)
    mode: EnumProperty(
        name="Mode",
        items=(("TOGGLE", "Toggle", "Insert or remove the key"),
               ("INSERT", "Insert", "Insert or update the key"),
               ("REMOVE", "Remove", "Remove the key")),
        default="TOGGLE", options={"HIDDEN"})

    def execute(self, context):
        from . import bpk_preview, btp_preview, brk_preview, btk_preview

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        scene = getattr(context, "scene", None)
        frame = int(scene.frame_current) if scene is not None else 0

        if self.track_type == "BTK":
            index = int(self.btk_no)
            values = btk_preview.held_values(material, index, frame)
            if values is None:
                values = btk_preview.current_values(material, index)
            keyed = btk_preview.keyed_at(material, index, frame)
            if self.mode == "REMOVE" and not keyed:
                return {"FINISHED"}
            if keyed and self.mode != "INSERT":
                btk_preview.remove_key_at(material, index, frame)
                btk_preview.set_track_value(material, index, values, frame)
            else:
                btk_preview.auto_key(material, index, values, context)
        elif self.track_type == "BRK":
            table, index = bc.brk_track_item(self.brk_no)
            raw = brk_preview.current_color(material, table, index, frame)
            keyed = brk_preview.keyed_at(material, table, index, frame)
            if self.mode == "REMOVE" and not keyed:
                return {"FINISHED"}
            if keyed and self.mode != "INSERT":
                brk_preview.remove_key_at(material, table, index, frame)
                brk_preview.set_track_value(material, table, index, raw)
            else:
                brk_preview.auto_key(
                    material, "kColor" if table == "k" else "tevColor",
                    index, raw, context)
        elif self.track_type == "BPK":
            values = bpk_preview.held_color(material, frame)
            if values is None:
                values = tuple(material.bmd_bpk_color)
            keyed = bpk_preview.keyed_at(material, frame)
            if self.mode == "REMOVE" and not keyed:
                return {"FINISHED"}
            if keyed and self.mode != "INSERT":
                bpk_preview.remove_key_at(material, frame)
                bpk_preview.set_track_value(material, values)
            else:
                bpk_preview.auto_key(material, values, context)
        else:
            tex_no = int(self.tex_no)
            value = btp_preview.held_index(material, tex_no, frame)
            if value is None:
                value = int(getattr(material.bmd,
                                    bc.btp_index_prop(tex_no)))
            keyed = btp_preview.keyed_at(material, tex_no, frame)
            if self.mode == "REMOVE" and not keyed:
                return {"FINISHED"}
            if keyed and self.mode != "INSERT":
                btp_preview.remove_key_at(material, tex_no, frame)
                btp_preview.set_track_value(material, value, tex_no)
            else:
                btp_preview.auto_key(material, value, tex_no,
                                     context, force=True)
                btp_preview.update_material(material, frame)
        return {"FINISHED"}


class BMD_OT_shader_value_paste(Operator):
    bl_idname = "bmd.shader_value_paste"
    bl_label = "Paste Shader Value"
    bl_description = "Paste a shader color or texture matrix from the clipboard"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    kind: StringProperty()
    index: IntProperty(default=0)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        try:
            text = context.window_manager.clipboard
        except Exception:
            text = ""
        if not bm.apply_shader_value_text(material, self.kind,
                                          int(self.index), text):
            self.report({"WARNING"},
                        "Clipboard does not contain a compatible shader value")
            return {"CANCELLED"}
        return {"FINISHED"}


def _run_material_track_add(operator, context, track_type):
    from . import bpk_preview, btp_preview, brk_preview, btk_preview
    material = (bpy.data.materials.get(operator.material_name)
                if operator.material_name else context.material)
    if material is None:
        return {"CANCELLED"}
    tex_no = int(getattr(operator, "tex_no", 0) or 0)
    brk_no = int(getattr(operator, "brk_no", 0) or 0)
    btk_no = int(getattr(operator, "btk_no", 0) or 0)
    bc.ensure_material_track(material, track_type, tex_no, brk_no=brk_no,
                             btk_no=btk_no)
    owner = (bpy.data.objects.get(operator.owner_name)
             if operator.owner_name else _texture_owner(context))
    if track_type == "BTP" and owner is not None:
        # Build the BTP texture mapping as soon as the field is added.
        btp_preview.prepare_preview(material, owner, None, tex_no)
    elif track_type == "BPK":
        bpk_preview.prepare_material(material, keep_holds=True)
    elif track_type == "BRK":
        brk_preview.prepare_material(material, keep_holds=True)
    elif track_type == "BTK":
        btk_preview.initialize_track(material, btk_no)
    return {"FINISHED"}


def _make_track_operator(track_type, label, description):
    """One operator per track type so the menu item gets its own tooltip."""
    class_name = f"BMD_OT_material_track_add_{track_type.lower()}"

    class _AddOperator(Operator):
        bl_idname = f"bmd.material_track_add_{track_type.lower()}"
        bl_label = label
        bl_description = description
        bl_options = {"REGISTER", "UNDO"}

        material_name: StringProperty(options={"HIDDEN"})
        owner_name: StringProperty(options={"HIDDEN"})
        tex_no: IntProperty(default=0, min=0, max=7)
        btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)

        def execute(self, context):
            return _run_material_track_add(self, context, track_type)

    _AddOperator.__name__ = class_name
    _AddOperator.__qualname__ = class_name
    return _AddOperator


TRACK_ADD_OPERATORS = tuple(_make_track_operator(*item)
                            for item in bc.MATERIAL_TRACK_ITEMS)


class BMD_OT_material_track_add(Operator):
    bl_idname = "bmd.material_track_add"
    bl_label = "Add Material Track"
    bl_description = "Add an animatable field to Material Animation"
    bl_options = {"REGISTER", "UNDO"}

    track_type: EnumProperty(name="Track", items=bc.MATERIAL_TRACK_ITEMS,
                             default="BTP")
    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})
    tex_no: IntProperty(name="Texture Slot", default=0, min=0, max=7)

    def execute(self, context):
        return _run_material_track_add(self, context, self.track_type)


def _make_btp_slot_add_operator(slot):
    class _AddSlot(Operator):
        bl_idname = f"bmd.material_track_add_btp_{slot}"
        bl_label = "BTP animation"
        bl_description = f"BTP animation: Texture Slot {slot}"
        bl_options = {"REGISTER", "UNDO"}

        material_name: StringProperty(options={"HIDDEN"})
        owner_name: StringProperty(options={"HIDDEN"})
        tex_no: IntProperty(default=0, min=0, max=7)

        def execute(self, context):
            return _run_material_track_add(self, context, "BTP")

    _AddSlot.__name__ = f"BMD_OT_material_track_add_btp_{slot}"
    _AddSlot.__qualname__ = _AddSlot.__name__
    return _AddSlot


BTP_SLOT_ADD_OPERATORS = tuple(_make_btp_slot_add_operator(slot)
                               for slot in range(bc.BTP_SLOT_COUNT))


def _make_brk_color_add_operator(number):
    label = bc.brk_track_label(number)

    class _AddColor(Operator):
        bl_idname = f"bmd.material_track_add_brk_{number}"
        bl_label = label
        bl_description = f"BRK animation: {label} TEV color"
        bl_options = {"REGISTER", "UNDO"}
        colour_number = number

        material_name: StringProperty(options={"HIDDEN"})
        owner_name: StringProperty(options={"HIDDEN"})
        brk_no: IntProperty(default=0, min=0,
                            max=bc.BRK_TRACK_COUNT - 1)

        def execute(self, context):
            self.brk_no = int(type(self).colour_number)
            return _run_material_track_add(self, context, "BRK")

    _AddColor.__name__ = f"BMD_OT_material_track_add_brk_{number}"
    _AddColor.__qualname__ = _AddColor.__name__
    return _AddColor


BRK_COLOR_ADD_OPERATORS = tuple(
    _make_brk_color_add_operator(number)
    for number in range(bc.BRK_TRACK_COUNT))


def _make_btk_matrix_add_operator(number):
    class _AddMatrix(Operator):
        bl_idname = f"bmd.material_track_add_btk_{number}"
        bl_label = f"Texture Matrix {number}"
        bl_description = f"BTK animation: Texture Matrix {number}"
        bl_options = {"REGISTER", "UNDO"}
        matrix_number = number

        material_name: StringProperty(options={"HIDDEN"})
        owner_name: StringProperty(options={"HIDDEN"})
        btk_no: IntProperty(default=0, min=0,
                            max=bc.BTK_MATRIX_COUNT - 1)

        def execute(self, context):
            self.btk_no = int(type(self).matrix_number)
            return _run_material_track_add(self, context, "BTK")

    _AddMatrix.__name__ = f"BMD_OT_material_track_add_btk_{number}"
    _AddMatrix.__qualname__ = _AddMatrix.__name__
    return _AddMatrix


BTK_MATRIX_ADD_OPERATORS = tuple(
    _make_btk_matrix_add_operator(number)
    for number in range(bc.BTK_MATRIX_COUNT))


def _btk_add_matrix_items(material, post):
    """Matrices listed in the Matrices tab"""
    from . import blender_mat as bm

    data = bm.material_data(material) or {}
    items = [
        index for index, _label in bm.generator_matrix_parameters(material)
        if bc.btk_is_post(index) == bool(post)]
    return data, items


def _btk_matrix_rows(material, post):
    """Shared matrix list for Add Track and re-target menus."""
    from . import blender_mat as bm

    data, items = _btk_add_matrix_items(material, post)
    used = {int(track.btk_no) for track in material.bmd.tracks
            if track.type == "BTK"}
    return data, [
        (index, bm.texture_matrix_label(data, index), index in used)
        for index in items]


def _draw_btk_add_matrices(layout, context, post):
    from . import anim_registry as anim

    material = _active_material(context)
    owner = _texture_owner(context)
    if material is None:
        layout.label(text="No material")
        return
    data, rows = _btk_matrix_rows(material, post)
    if not rows:
        layout.label(
            text=("No post texture matrices" if post
                  else "No texture matrices"))
        return
    owner_name = owner.name if owner is not None else ""
    icon_name = anim.FORMAT_ICONS.get("BTK")
    for index, label, used in rows:
        row = layout.column()
        row.enabled = not used
        operator_id = BTK_MATRIX_ADD_OPERATORS[index].bl_idname
        if icon_name:
            op = row.operator(operator_id, text=label, icon=icon_name)
        else:
            op = row.operator(operator_id, text=label)
        op.material_name = material.name
        op.owner_name = owner_name
        op.btk_no = index


class BMD_MT_btk_add_matrices(Menu):
    bl_label = "Texture Matrix"
    bl_description = "BTK animation: texture matrix SRT"

    def draw(self, context):
        _draw_btk_add_matrices(self.layout, context, post=False)


class BMD_MT_btk_add_post_matrices(Menu):
    bl_label = "Post Texture Matrix"
    bl_description = "BTK animation: post texture matrix SRT"

    def draw(self, context):
        _draw_btk_add_matrices(self.layout, context, post=True)


def _brk_color_entries(material):
    """Color rows used by the TEV shader, with added tracks flagged."""
    from . import blender_mat as bm

    usage = {(kind, index): is_used
             for kind, index, _label, _prop, is_used
             in bm.shader_color_parameters(material)}
    tracks = material.bmd.tracks
    brk_added = {int(track.brk_no) for track in tracks
                 if track.type == "BRK"}
    bpk_added = any(track.type == "BPK" for track in tracks)
    entries = []
    if usage.get(("matColor", 0), False):
        entries.append(("bpk", None, "Material Color", bpk_added, "BPK"))
    for number in range(bc.BRK_TRACK_COUNT):
        table, index = bc.brk_track_item(number)
        kind = "kColor" if table == "k" else "tevColor"
        if not usage.get((kind, index), False):
            continue
        entries.append(("brk", number, bc.brk_track_label(number),
                        number in brk_added, "BRK"))
    return entries


def _make_color_retarget_menu(from_kind, from_no):
    from_no = int(from_no)
    suffix = "bpk" if from_kind == "BPK" else f"brk_{from_no}"
    class_name = f"BMD_MT_color_retarget_{suffix}"

    class _ColorMenu(Menu):
        bl_label = "Re-target Track"
        bl_description = "Re-target this color track to another register"

        def draw(self, context):
            from . import anim_registry as anim

            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No material")
                return
            entries = _brk_color_entries(material)
            if not entries:
                layout.label(text="No colors used")
                return
            for kind, number, label, added, fmt in entries:
                row = layout.column()
                row.enabled = not added
                icon_name = anim.FORMAT_ICONS.get(fmt, "COLOR")
                op = row.operator(
                    "bmd.color_track_retarget", text=label,
                    icon=icon_name)
                op.material_name = material.name
                op.from_kind = from_kind
                op.from_no = from_no
                op.to_kind = "BPK" if kind == "bpk" else "BRK"
                op.to_no = 0 if kind == "bpk" else int(number)

    _ColorMenu.__name__ = class_name
    _ColorMenu.__qualname__ = class_name
    return _ColorMenu


COLOR_RETARGET_MENUS = (
    _make_color_retarget_menu("BPK", 0),
    *[_make_color_retarget_menu("BRK", number)
      for number in range(bc.BRK_TRACK_COUNT)],
)


class BMD_MT_brk_add_colors(Menu):
    bl_label = "Colors"
    bl_description = "BRK animation: TEV register or konst color"

    def draw(self, context):
        from . import anim_registry as anim

        material = _active_material(context)
        owner = _texture_owner(context)
        if material is None:
            self.layout.label(text="No material")
            return
        entries = _brk_color_entries(material)
        if not entries:
            self.layout.label(text="No colors used")
            return
        owner_name = owner.name if owner is not None else ""
        for kind, number, label, added, fmt in entries:
            row = self.layout.column()
            row.enabled = not added
            icon_name = anim.FORMAT_ICONS.get(fmt)
            if kind == "bpk":
                if icon_name:
                    op = row.operator("bmd.material_track_add_bpk",
                                      text=label, icon=icon_name)
                else:
                    op = row.operator("bmd.material_track_add_bpk",
                                      text=label)
                op.material_name = material.name
                op.owner_name = owner_name
                self.layout.separator()
            else:
                operator_id = BRK_COLOR_ADD_OPERATORS[number].bl_idname
                if icon_name:
                    op = row.operator(operator_id, text=label,
                                      icon=icon_name)
                else:
                    op = row.operator(operator_id, text=label)
                op.material_name = material.name
                op.owner_name = owner_name
                op.brk_no = number


class BMD_MT_btp_add_slots(Menu):
    bl_label = "Texture Index"
    bl_description = "BTP animation: Texture Slot"

    def draw(self, context):
        material = _active_material(context)
        owner = _texture_owner(context)
        if material is None:
            self.layout.label(text="No material")
            return
        items = _btp_slot_rows(material, owner)
        if not items:
            self.layout.label(text="No textures to animate")
            return
        owner_name = owner.name if owner is not None else ""
        for slot, label, image, used in items:
            row = self.layout.column()
            row.enabled = not used
            _btp_texture_operator(
                row, BTP_SLOT_ADD_OPERATORS[slot].bl_idname,
                label, image, tex_no=slot, material_name=material.name,
                owner_name=owner_name)


class BMD_MT_btp_add_track(Menu):
    bl_label = "Add Track"

    def draw(self, context):
        from . import anim_registry as anim

        material = _active_material(context)
        owner = _texture_owner(context)
        if material is None:
            self.layout.label(text="No material")
            return
        used = {int(track.tex_no) for track in material.bmd.tracks
                if track.type == "BTP"}
        owner_name = owner.name if owner is not None else ""
        added = False
        for track_type, label, _description in bc.MATERIAL_TRACK_ITEMS:
            icon_name = anim.FORMAT_ICONS.get(track_type)
            if track_type == "BRK":
                label = "Colors"
            if track_type == "BTP":
                available = _btp_available_slots(material, owner)
                can_add = (len(used) < bc.BTP_SLOT_COUNT
                           and any(slot not in used for slot in available))
                # Keep the item visible when the material has no textures,
                # but grey it out so it cannot be selected.
                column = self.layout.column()
                column.enabled = can_add
                if icon_name:
                    column.menu("BMD_MT_btp_add_slots", text=label,
                                icon=icon_name)
                else:
                    column.menu("BMD_MT_btp_add_slots", text=label)
                added = True
                continue
            if track_type == "BPK":
                # Material Color now lives at the top of the TEV Colors list.
                continue
            if track_type == "BRK":
                color_entries = _brk_color_entries(material)
                column = self.layout.column()
                column.enabled = any(not added for _k, _n, _l, added, _f
                                     in color_entries)
                if icon_name:
                    column.menu("BMD_MT_brk_add_colors", text=label,
                                icon=icon_name)
                else:
                    column.menu("BMD_MT_brk_add_colors", text=label)
                added = True
                continue
            if track_type == "BTK":
                animated_btk = {int(track.btk_no) for track in material.bmd.tracks
                                if track.type == "BTK"}
                _data, normal_items = _btk_add_matrix_items(material, False)
                _data, post_items = _btk_add_matrix_items(material, True)
                column = self.layout.column()
                column.enabled = any(index not in animated_btk
                                     for index in normal_items)
                if icon_name:
                    column.menu("BMD_MT_btk_add_matrices", text=label,
                                icon=icon_name)
                else:
                    column.menu("BMD_MT_btk_add_matrices", text=label)
                post_column = self.layout.column()
                post_column.enabled = any(index not in animated_btk
                                          for index in post_items)
                if icon_name:
                    post_column.menu("BMD_MT_btk_add_post_matrices",
                                     text="Post Texture Matrix",
                                     icon=icon_name)
                else:
                    post_column.menu("BMD_MT_btk_add_post_matrices",
                                     text="Post Texture Matrix")
                added = True
                continue
            operator_id = f"bmd.material_track_add_{track_type.lower()}"
            if icon_name:
                op = self.layout.operator(operator_id, text=label,
                                          icon=icon_name)
            else:
                op = self.layout.operator(operator_id, text=label)
            op.material_name = material.name
            op.owner_name = owner_name
            op.tex_no = 0
            added = True
        if not added:
            self.layout.label(text="No available material tracks")


def _make_btp_slot_menu(from_tex_no):
    from_tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(from_tex_no)))
    class_name = f"BMD_MT_btp_slot_{from_tex_no}"

    class _SlotMenu(Menu):
        bl_label = "Re-target Track"
        bl_description = "Re-target this BTP track to another texture slot"

        def draw(self, context):
            material = _active_material(context)
            owner = _texture_owner(context)
            if material is None:
                self.layout.label(text="No material")
                return
            items = _btp_slot_rows(material, owner)
            if not items:
                self.layout.label(text="No textures to animate")
                return
            for slot, label, image, used in items:
                row = self.layout.column()
                row.enabled = not used
                _btp_texture_operator(
                    row, BTP_SLOT_MOVE_OPERATORS[slot].bl_idname,
                    label, image, material_name=material.name,
                    from_tex_no=from_tex_no, tex_no=slot)

    _SlotMenu.__name__ = class_name
    _SlotMenu.__qualname__ = class_name
    return _SlotMenu


def _make_btp_texture_menu(tex_no):
    tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(tex_no)))
    class_name = f"BMD_MT_btp_texture_{tex_no}"

    class _TextureMenu(Menu):
        bl_label = "Texture Index"

        def draw(self, context):
            material = _active_material(context)
            owner = _texture_owner(context)
            if material is None or owner is None:
                self.layout.label(text="No BMD texture list")
                return
            items = list(enumerate(owner.bmd_texture_list))
            if not items:
                self.layout.label(text="The model has no textures")
                return
            for index, texture_slot in items:
                image = texture_slot.image
                _btp_texture_operator(
                    self.layout, "bmd.btp_set_index",
                    _btp_texture_label(owner, index), image,
                    material_name=material.name, owner_name=owner.name,
                    tex_no=tex_no, value=int(index))

    _TextureMenu.__name__ = class_name
    _TextureMenu.__qualname__ = class_name
    return _TextureMenu


BTP_SLOT_MENUS = tuple(_make_btp_slot_menu(i)
                       for i in range(bc.BTP_SLOT_COUNT))
BTP_TEXTURE_MENUS = tuple(_make_btp_texture_menu(i)
                          for i in range(bc.BTP_SLOT_COUNT))


def _make_btk_matrix_menu(from_btk_no):
    from_btk_no = max(0, min(bc.BTK_MATRIX_COUNT - 1, int(from_btk_no)))
    class_name = f"BMD_MT_btk_matrix_{from_btk_no}"

    class _MatrixMenu(Menu):
        bl_label = "Re-target Track"
        bl_description = "Re-target this BTK track to another texture matrix"

        def draw(self, context):
            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No material")
                return
            _data, rows = _btk_matrix_rows(
                material, bc.btk_is_post(from_btk_no))
            if not rows:
                layout.label(text="No texture matrices")
                return
            for index, label, used in rows:
                row = layout.column()
                row.enabled = not used
                op = row.operator(
                    "bmd.btk_track_set_matrix", text=label,
                    icon="ORIENTATION_VIEW")
                op.material_name = material.name
                op.from_btk_no = from_btk_no
                op.btk_no = index

    _MatrixMenu.__name__ = class_name
    _MatrixMenu.__qualname__ = class_name
    return _MatrixMenu


BTK_MATRIX_RETARGET_MENUS = tuple(
    _make_btk_matrix_menu(index) for index in range(bc.BTK_MATRIX_COUNT))


def _make_indirect_texture_menu(stage_slot):
    stage_slot = max(0, min(3, int(stage_slot)))
    class_name = f"BMD_MT_indirect_texture_{stage_slot}"

    class _TextureMenu(Menu):
        bl_label = "Indirect Texture"

        def draw(self, context):
            material = _active_material(context)
            owner = _texture_owner(context)
            if material is None:
                self.layout.label(text="No material")
                return
            stage_used = any(
                item.enabled and int(item.indirect_stage) == stage_slot
                for item in material.bmd.indirect_tevs)
            if not stage_used:
                op = self.layout.operator(
                    "bmd.indirect_set_texture", text="None", icon="X")
                op.material_name = material.name
                op.stage_slot = stage_slot
                op.tex_map = 255
            slots = _btp_available_slots(material, owner)
            if not slots:
                self.layout.label(text="No material textures", icon="INFO")
                return
            self.layout.separator()
            for candidate in slots:
                label = _btp_slot_label(material, owner, candidate)
                _index, image = _btp_slot_texture(
                    material, owner, candidate)
                _btp_texture_operator(
                    self.layout, "bmd.indirect_set_texture", label, image,
                    material_name=material.name, stage_slot=stage_slot,
                    tex_map=int(candidate))

    _TextureMenu.__name__ = class_name
    _TextureMenu.__qualname__ = class_name
    return _TextureMenu


INDIRECT_TEXTURE_MENUS = tuple(_make_indirect_texture_menu(i)
                               for i in range(4))


def _make_indirect_stage_menu(tev_index):
    class_name = f"BMD_MT_indirect_stage_{tev_index}"

    class _StageMenu(Menu):
        bl_label = "Indirect Stage"

        def draw(self, context):
            from . import blender_mat as bm

            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No active material")
                return
            try:
                current = str(material.bmd.indirect_tevs[
                    tev_index].indirect_stage)
            except (AttributeError, IndexError):
                current = "0"
            for identifier, label, _description in bm.indirect_stage_items(
                    material):
                row = layout.row()
                op = row.operator(
                    "bmd.indirect_set_stage", text=label,
                    depress=(identifier == current))
                op.material_name = material.name
                op.tev_stage = int(tev_index)
                op.stage_slot = int(identifier)

    _StageMenu.__name__ = class_name
    _StageMenu.__qualname__ = class_name
    return _StageMenu


def _make_indirect_matrix_menu(tev_index):
    class_name = f"BMD_MT_indirect_matrix_{tev_index}"

    class _MatrixMenu(Menu):
        bl_label = "Indirect Matrix"

        def draw(self, context):
            from . import blender_mat as bm

            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No active material")
                return
            try:
                current = str(material.bmd.indirect_tevs[tev_index].matrix_choice)
            except (AttributeError, IndexError):
                current = "1"
            for identifier, label, _description in (
                    bm.indirect_matrix_choice_items(material)):
                row = layout.row()
                op = row.operator(
                    "bmd.indirect_set_matrix_choice", text=label,
                    depress=(identifier == current))
                op.material_name = material.name
                op.tev_stage = int(tev_index)
                op.matrix_choice = int(identifier)

    _MatrixMenu.__name__ = class_name
    _MatrixMenu.__qualname__ = class_name
    return _MatrixMenu


INDIRECT_STAGE_MENUS = tuple(_make_indirect_stage_menu(i)
                             for i in range(16))
INDIRECT_MATRIX_MENUS = tuple(_make_indirect_matrix_menu(i)
                              for i in range(16))


def _make_indirect_texcoord_menu(stage_slot):
    stage_slot = max(0, min(3, int(stage_slot)))
    class_name = f"BMD_MT_indirect_texcoord_{stage_slot}"

    class _TexCoordMenu(Menu):
        bl_label = "Tex Coord"

        def draw(self, context):
            from . import blender_mat as bm

            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No active material")
                return
            try:
                current = str(material.bmd.indirect_stages[
                    stage_slot].tex_coord)
            except (AttributeError, IndexError):
                current = "0"
            for identifier, label, _description in (
                    bm.indirect_texcoord_items(material)):
                row = layout.row()
                op = row.operator(
                    "bmd.indirect_set_texcoord", text=label,
                    depress=(identifier == current))
                op.material_name = material.name
                op.stage_slot = stage_slot
                op.tex_coord = int(identifier)

    _TexCoordMenu.__name__ = class_name
    _TexCoordMenu.__qualname__ = class_name
    return _TexCoordMenu


INDIRECT_TEXCOORD_MENUS = tuple(_make_indirect_texcoord_menu(i)
                                for i in range(4))


def _matrix_source_label(group):
    """Short label for the combined Type/UV source menu."""
    if group is None:
        return ""
    kind = str(group.source_kind)
    if kind == "UV":
        return f"UV{int(group.uv_channel)}"
    return next((label for identifier, label, _description
                 in bc.TEX_SOURCE_KIND_ITEMS if identifier == kind), kind)


class BMD_OT_shader_matrix_source_set(Operator):
    bl_idname = "bmd.shader_matrix_source_set"
    bl_label = "Set Texture Matrix Source"
    bl_description = "Choose what this texture matrix transforms"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    matrix_index: IntProperty(default=0, min=0,
                              max=bc.BTK_MATRIX_COUNT - 1)
    source_kind: StringProperty(default="UV")
    uv_channel: IntProperty(default=0, min=0, max=7)

    def execute(self, context):
        from . import blender_mat as bm

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else _active_material(context))
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        bm.write_matrix_generator_source(
            material, int(self.matrix_index), str(self.source_kind),
            int(self.uv_channel))
        return {"FINISHED"}


def _make_matrix_source_menu(matrix_index):
    matrix_index = max(0, min(bc.BTK_MATRIX_COUNT - 1, int(matrix_index)))
    class_name = f"BMD_MT_matrix_source_{matrix_index}"

    class _SourceMenu(Menu):
        bl_label = "Texture Matrix Source"
        bl_description = "Choose a UV channel or a generated vertex source"

        def draw(self, context):
            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No material")
                return
            params = getattr(material.bmd, "shader_params", None)
            group = getattr(params, f"tex{matrix_index}", None)
            kind = str(group.source_kind) if group is not None else "UV"
            uv = int(group.uv_channel) if group is not None else 0
            for channel in range(8):
                op = layout.operator(
                    "bmd.shader_matrix_source_set", text=f"UV{channel}",
                    depress=(kind == "UV" and uv == channel))
                op.material_name = material.name
                op.matrix_index = matrix_index
                op.source_kind = "UV"
                op.uv_channel = channel
            layout.separator()
            for identifier, label, _description in bc.TEX_SOURCE_KIND_ITEMS:
                if identifier == "UV":
                    continue
                op = layout.operator(
                    "bmd.shader_matrix_source_set", text=label,
                    depress=(kind == identifier))
                op.material_name = material.name
                op.matrix_index = matrix_index
                op.source_kind = identifier
                op.uv_channel = 0

    _SourceMenu.__name__ = class_name
    _SourceMenu.__qualname__ = class_name
    return _SourceMenu


MATRIX_SOURCE_MENUS = tuple(
    _make_matrix_source_menu(index)
    for index in range(bc.BTK_MATRIX_COUNT))


def _make_texture_matrix_menu(slot):
    slot = max(0, min(7, int(slot)))
    class_name = f"BMD_MT_texture_matrix_{slot}"

    class _TextureMatrixMenu(Menu):
        bl_label = "Texture Matrix"
        bl_description = "Texture matrix this texture samples with"

        def draw(self, context):
            from . import blender_mat as bm

            material = _active_material(context)
            layout = self.layout
            if material is None or not hasattr(material, "bmd"):
                layout.label(text="No active material")
                return
            rows = bm.generator_matrix_parameters(material)
            current = bm.texture_matrix_index(material, slot)
            none_op = layout.operator(
                "bmd.texture_set_matrix", text="None",
                depress=(current is None))
            none_op.material_name = material.name
            none_op.slot = slot
            none_op.matrix_index = -1
            if not rows:
                return
            layout.separator()
            for identifier, label in rows:
                op = layout.operator(
                    "bmd.texture_set_matrix", text=label,
                    depress=(identifier == current))
                op.material_name = material.name
                op.slot = slot
                op.matrix_index = int(identifier)

    _TextureMatrixMenu.__name__ = class_name
    _TextureMatrixMenu.__qualname__ = class_name
    return _TextureMatrixMenu


TEXTURE_MATRIX_MENUS = tuple(_make_texture_matrix_menu(i)
                             for i in range(8))


class BMD_OT_btp_track_set_slot(Operator):
    bl_idname = "bmd.btp_track_set_slot"
    bl_label = "Move BTP Track"
    bl_description = "Move this track to another material texture slot"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    from_tex_no: IntProperty(default=0, min=0, max=7)
    tex_no: IntProperty(default=0, min=0, max=7)

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        for track in material.bmd.tracks:
            if (track.type == "BTP"
                    and int(track.tex_no) == int(self.from_tex_no)):
                old = int(track.tex_no)
                new = int(self.tex_no)
                if old == new:
                    return {"FINISHED"}
                track["bmd_prev_tex_no"] = old
                track.tex_no = new
                if int(track.tex_no) != new:
                    self.report(
                        {"WARNING"},
                        "Cannot move the track: the target slot already "
                        "has animation")
                return {"FINISHED"}
        return {"CANCELLED"}


def _make_btp_slot_move_operator(slot):
    class _MoveSlot(BMD_OT_btp_track_set_slot):
        bl_idname = f"bmd.btp_track_set_slot_{slot}"
        bl_description = f"BTP animation: Texture Slot {slot}"

    _MoveSlot.__name__ = f"BMD_OT_btp_track_set_slot_{slot}"
    _MoveSlot.__qualname__ = _MoveSlot.__name__
    return _MoveSlot


BTP_SLOT_MOVE_OPERATORS = tuple(_make_btp_slot_move_operator(slot)
                                for slot in range(bc.BTP_SLOT_COUNT))


class BMD_OT_btk_track_set_matrix(Operator):
    bl_idname = "bmd.btk_track_set_matrix"
    bl_label = "Move BTK Track"
    bl_description = "Move this track to another texture matrix"
    bl_options = {"REGISTER", "UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    from_btk_no: IntProperty(default=0, min=0,
                             max=bc.BTK_MATRIX_COUNT - 1)
    btk_no: IntProperty(default=0, min=0, max=bc.BTK_MATRIX_COUNT - 1)

    def execute(self, context):
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        old = int(self.from_btk_no)
        new = int(self.btk_no)
        if old == new:
            return {"FINISHED"}
        track = next(
            (item for item in material.bmd.tracks
             if item.type == "BTK" and int(item.btk_no) == old), None)
        if track is None:
            return {"CANCELLED"}
        if any(item is not track and item.type == "BTK"
               and int(item.btk_no) == new for item in material.bmd.tracks):
            self.report({"WARNING"},
                        "Cannot move the track: the target matrix already "
                        "has animation")
            return {"CANCELLED"}
        from . import btk_preview

        if (new in btk_preview.present_matrices(material)
                or material.get(bc.btk_value_key(new)) is not None):
            self.report({"WARNING"},
                        "Cannot move the track: the target matrix already "
                        "has animation data")
            return {"CANCELLED"}
        if not btk_preview.move_matrix(material, old, new):
            self.report({"WARNING"}, "Could not move the BTK track")
            return {"CANCELLED"}
        track.btk_no = new
        if int(track.btk_no) != new:
            self.report({"WARNING"}, "Cannot move the BTK track")
        btk_preview.prepare_material(material)
        return {"FINISHED"}


class BMD_OT_color_track_retarget(Operator):
    bl_idname = "bmd.color_track_retarget"
    bl_label = "Move Color Track"
    bl_description = "Move this color track to another color register"
    bl_options = {"REGISTER"}

    material_name: StringProperty(options={"HIDDEN"})
    from_kind: StringProperty(default="BPK")
    from_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)
    to_kind: StringProperty(default="BRK")
    to_no: IntProperty(default=0, min=0, max=bc.BRK_TRACK_COUNT - 1)

    def execute(self, context):
        from . import brk_preview, bpk_preview

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None or not hasattr(material, "bmd"):
            return {"CANCELLED"}
        from_kind = str(self.from_kind)
        to_kind = str(self.to_kind)
        from_no = int(self.from_no)
        to_no = int(self.to_no)
        track = None
        for item in material.bmd.tracks:
            if from_kind == "BPK":
                if item.type == "BPK":
                    track = item
                    break
            elif item.type == "BRK" and int(item.brk_no) == from_no:
                track = item
                break
        if track is None:
            return {"CANCELLED"}
        if ((track.type == "BPK" and to_kind == "BPK")
                or (track.type == "BRK" and to_kind == "BRK"
                    and int(track.brk_no) == to_no)):
            return {"FINISHED"}
        for item in material.bmd.tracks:
            if item is track:
                continue
            if to_kind == "BPK" and item.type == "BPK":
                self.report({"WARNING"},
                            "Cannot move the track: Material Color already "
                            "has animation")
                return {"CANCELLED"}
            if (to_kind == "BRK" and item.type == "BRK"
                    and int(item.brk_no) == to_no):
                self.report({"WARNING"},
                            "Cannot move the track: the target color already "
                            "has animation")
                return {"CANCELLED"}
        try:
            bpy.ops.ed.undo_push(message="Re-target Track")
        except Exception:
            pass
        if not brk_preview.retarget_color(
                material, from_kind, from_no, to_kind, to_no):
            self.report({"WARNING"}, "Could not move the color track")
            return {"CANCELLED"}
        if to_kind == "BPK":
            track.type = "BPK"
            track.brk_no = 0
            bpk_preview.refresh_material(material)
        else:
            track.type = "BRK"
            track.brk_no = to_no
            brk_preview.prepare_material(material)
        return {"FINISHED"}


class BMD_OT_btp_set_index(Operator):
    bl_idname = "bmd.btp_set_index"
    bl_label = "Set BTP Texture"
    bl_description = "Set this BTP texture index at the current frame"
    bl_options = {"UNDO"}

    material_name: StringProperty(options={"HIDDEN"})
    owner_name: StringProperty(options={"HIDDEN"})
    tex_no: IntProperty(default=0, min=0, max=7)
    value: IntProperty(default=0, min=0, max=65535)

    def execute(self, context):
        from . import btp_preview
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        owner = (bpy.data.objects.get(self.owner_name)
                 if self.owner_name else _texture_owner(context))
        if material is None:
            return {"CANCELLED"}
        tex_no = max(0, min(bc.BTP_SLOT_COUNT - 1, int(self.tex_no)))
        if owner is not None:
            btp_preview.prepare_preview(material, owner, None, tex_no)
        try:
            setattr(material.bmd, bc.btp_index_prop(tex_no), int(self.value))
        except Exception:
            return {"CANCELLED"}
        return {"FINISHED"}


def _restore_material_action(owner, registry, material):
    """Reattach the active clip's remaining material action to *material*.

    Removing one format can unassign an action that is shared with another
    material format (BTP, BPK and BRK all use the same material action).
    """
    from . import anim_registry

    if owner is None or registry is None or material is None:
        return
    entry = anim_registry._active_entry(registry)

    if entry is None:
        return

    for track in entry.tracks:
        if track.target == material.name:
            anim_registry._assign_track(owner, track)


class BMD_OT_material_track_remove(Operator):
    bl_idname = "bmd.material_track_remove"
    bl_label = "Remove Material Track"
    bl_description = "Remove this field from the Material Animation list"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)
    material_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        from . import anim_registry

        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        if material is None:
            return {"CANCELLED"}
        tracks = material.bmd.tracks
        if not (0 <= self.index < len(tracks)):
            return {"CANCELLED"}
        track = tracks[self.index]
        track_type = track.type
        tex_no = int(track.tex_no) if track_type == "BTP" else 0
        brk_no = int(track.brk_no) if track_type == "BRK" else 0
        btk_no = int(track.btk_no) if track_type == "BTK" else 0
        # Remove the field first so the frame handler cannot put the BTP
        # texture back while the keys are being deleted.
        tracks.remove(self.index)
        if track_type == "BTP":
            from . import btp_preview
            btp_preview.remove_slot_keys(material, tex_no)
            # Drop animation tracks that no longer have any BTP keys.
            owner = btp_preview._owner_for_material(material, context)
            registry = (anim_registry.registry_for(owner)
                        if owner is not None else None)
            if registry is not None:
                for entry in registry.animations:
                    anim_registry._prune_tracks(entry, registry, owner)
                _restore_material_action(owner, registry, material)
            if not any(track.type == "BTP" for track in tracks):
                # Nothing left to preview: stop the frame handler from touching
                # this material's texture nodes and drop its BTP metadata.
                btp_preview.clear_preview_metadata(material)
        elif track_type == "BPK":
            from . import bpk_preview
            owner = bpk_preview.owner_for_material(material, context)
            bpk_preview.remove_keys(material)
            registry = (anim_registry.registry_for(owner)
                        if owner is not None else None)
            if registry is not None:
                for entry in registry.animations:
                    anim_registry._prune_tracks(entry, registry, owner)
                _restore_material_action(owner, registry, material)
        elif track_type == "BRK":
            from . import brk_preview
            owner = brk_preview.owner_for_material(material, context)
            brk_preview.remove_color_keys(material, brk_no)
            if not any(track.type == "BRK" for track in tracks):
                # No TEV color track is left: the material keeps no BRK data,
                # so drop the remaining constant keys as well.
                brk_preview.remove_keys(material)
            registry = (anim_registry.registry_for(owner)
                        if owner is not None else None)
            if registry is not None:
                for entry in registry.animations:
                    anim_registry._prune_tracks(entry, registry, owner)
                _restore_material_action(owner, registry, material)
        elif track_type == "BTK":
            from . import btk_preview
            owner = btk_preview.owner_for_material(material, context)
            btk_preview.remove_matrix_keys(material, btk_no)
            btk_preview.reset_matrix(material, btk_no)
            if not any(track.type == "BTK" for track in tracks):
                btk_preview.reset_material(material)
            btk_preview.remove_matrix_values(material, btk_no)
            registry = (anim_registry.registry_for(owner)
                        if owner is not None else None)
            if registry is not None:
                for entry in registry.animations:
                    anim_registry._prune_tracks(entry, registry, owner)
                _restore_material_action(owner, registry, material)
        return {"FINISHED"}


class BMD_OT_btp_insert_key(Operator):
    bl_idname = "bmd.btp_insert_key"
    bl_label = "Insert BTP Texture Key"
    bl_description = ("Insert the current Texture Index into the active "
                      "animation at the current frame")
    bl_options = {"UNDO"}

    material_name: StringProperty(options={"HIDDEN"})

    def execute(self, context):
        from . import anim_registry, btp_preview
        material = (bpy.data.materials.get(self.material_name)
                    if self.material_name else context.material)
        owner = _texture_owner(context)
        if owner is None and context.active_object is not None:
            owner = anim_registry.owner_for(context.active_object)
        if material is None:
            self.report({"ERROR"}, "No active material")
            return {"CANCELLED"}

        try:
            value = int(material.bmd.btp_texture_index)
        except Exception:
            value = 0

        if owner is not None:
            btp_preview.prepare_preview(material, owner, None, 0)
        animation_data = material.animation_data
        if animation_data is not None and animation_data.action is not None:
            btp_preview.migrate_action(animation_data.action)

        btp_preview.set_field(material, value, 0)
        material.keyframe_insert(data_path="bmd.btp_texture_index",
                                 frame=context.scene.frame_current)
        animation_data = material.animation_data
        if animation_data is not None:
            btp_preview.set_step_interpolation(animation_data.action)

        if owner is not None:
            registry = anim_registry.registry_for(owner)
            if registry is not None:
                entry = anim_registry._active_entry(registry)
                if entry is None:
                    entry = anim_registry.ensure_default_animation(
                        context, owner, select=False)
                if entry is not None:
                    anim_registry._attach_active_actions(
                        entry, owner, registry)
                anim_registry.sort_animations(registry)
        return {"FINISHED"}


class BMDTransferTexture(PropertyGroup):
    selected: BoolProperty(default=True)
    label: StringProperty()
    key: StringProperty()
    name: StringProperty()
    image: StringProperty()
    source_owner: StringProperty()
    source_index: IntProperty(default=-1)
    sampler: StringProperty()


class BMD_OT_material_transfer_textures(Operator):
    """Transfer textures missing from the target model"""

    bl_idname = "bmd.material_transfer_textures"
    bl_label = "Transfer Missing Textures"
    bl_options = {"UNDO"}

    owner_name: StringProperty(options={"HIDDEN"})
    material_name: StringProperty(options={"HIDDEN"})
    items: CollectionProperty(type=BMDTransferTexture, options={"HIDDEN"})

    def invoke(self, context, _event):
        from . import blender_mat
        pending = blender_mat.take_texture_transfer_pending()
        if not pending:
            return {"CANCELLED"}
        self.owner_name = pending["owner"]
        self.material_name = pending["material"]
        self.items.clear()
        for candidate in pending["candidates"]:
            item = self.items.add()
            item.selected = True
            item.label = str(candidate.get("label") or "")
            item.key = str(candidate.get("key") or "")
            item.name = str(candidate.get("name") or "")
            item.image = str(candidate.get("image") or "")
            item.source_owner = str(candidate.get("source_owner") or "")
            item.source_index = int(candidate.get("source_index", -1))
            item.sampler = json.dumps(candidate.get("sampler") or {},
                                      separators=(",", ":"))
        return context.window_manager.invoke_props_dialog(
            self, width=460, confirm_text="Transfer")

    def draw(self, context):
        layout = self.layout
        layout.label(text="The model is missing textures. "
                          "Choose which ones to transfer:")
        for item in self.items:
            row = layout.row(align=True)
            row.prop(item, "selected", text="")
            row.label(text=item.label or item.key, icon="IMAGE_DATA")

    def execute(self, context):
        from . import blender_mat
        selected = []
        for item in self.items:
            if not item.selected:
                continue
            try:
                sampler = json.loads(item.sampler) if item.sampler else {}
            except Exception:
                sampler = {}
            selected.append({
                "label": item.label,
                "key": item.key,
                "name": item.name,
                "image": item.image,
                "source_owner": item.source_owner,
                "source_index": int(item.source_index),
                "sampler": sampler,
            })
        count = blender_mat.apply_texture_transfer(
            self.owner_name, self.material_name, selected)
        restored = blender_mat.restore_redundant_material_copy(
            self.owner_name, self.material_name)
        if count:
            self.report({"INFO"}, f"Transferred {count} texture(s)")
        else:
            self.report({"WARNING"}, "No textures were transferred")
        if restored:
            self.report({"INFO"},
                        "Textures now match: restored the original material")
        blender_mat.prompt_next_transfer()
        return {"FINISHED"}

    def cancel(self, context):
        from . import blender_mat
        blender_mat.prompt_next_transfer()
        return None


CLASSES = (
    BMDTransferTexture,
    BMD_OT_material_transfer_textures,
    MATERIAL_PT_bmd,
    IMAGE_PT_bmd,
    BMD_PT_j3d,
    BMD_UL_textures,
    BMD_OT_texture_add,
    BMD_OT_texture_remove,
    BMD_OT_texture_clear_image,
    BMD_OT_texture_move,
    BMD_OT_material_set_texture,
    BMD_OT_material_add_texture,
    BMD_OT_material_remove_texture,
    BMD_OT_material_texture_menu,
    *MATERIAL_TEXTURE_MENUS,
    BMD_MT_material_add_texture,
    BMD_OT_texture_focus,
    BMD_OT_initialize_bmd,
    BMD_OT_initialize_kcl,
    BMD_OT_set_30_fps,
    BMD_OT_attach_armature_pick_bone,
    BMD_OT_detach_armature,
    BMD_MT_attach_armature,
    BMD_OT_attach_offset_preset,
    BMD_MT_attach_offset_preset,
    BMD_OT_material_create,
    BMD_OT_material_shader_import,
    BMD_OT_material_shader_apply,
    BMD_OT_material_shader_export,
    BMD_OT_material_rebuild,
    BMD_OT_material_preset,
    BMD_MT_material_preset,
    BMD_OT_shader_param_reset,
    BMD_OT_shader_matrix_add,
    BMD_OT_shader_matrix_remove,
    BMD_OT_texture_set_matrix,
    BMD_OT_shader_matrix_source_set,
    BMD_OT_shader_value_copy,
    BMD_OT_shader_value_paste,
    BMD_MT_btp_add_track,
    BMD_MT_btp_add_slots,
    BMD_MT_brk_add_colors,
    BMD_MT_btk_add_matrices,
    BMD_MT_btk_add_post_matrices,
    *BTP_SLOT_MENUS,
    *BTP_TEXTURE_MENUS,
    *BTK_MATRIX_RETARGET_MENUS,
    *COLOR_RETARGET_MENUS,
    *INDIRECT_TEXTURE_MENUS,
    *INDIRECT_STAGE_MENUS,
    *INDIRECT_MATRIX_MENUS,
    *INDIRECT_TEXCOORD_MENUS,
    *TEXTURE_MATRIX_MENUS,
    *MATRIX_SOURCE_MENUS,
    BMD_OT_material_track_add,
    *TRACK_ADD_OPERATORS,
    *BTP_SLOT_ADD_OPERATORS,
    *BRK_COLOR_ADD_OPERATORS,
    *BTK_MATRIX_ADD_OPERATORS,
    BMD_OT_btp_track_set_slot,
    *BTP_SLOT_MOVE_OPERATORS,
    BMD_OT_btk_track_set_matrix,
    BMD_OT_color_track_retarget,
    BMD_OT_btp_set_index,
    BMD_OT_material_track_remove,
    BMD_MT_indirect_add,
    BMD_OT_indirect_set_texture,
    BMD_OT_indirect_set_stage,
    BMD_OT_indirect_set_texcoord,
    BMD_OT_indirect_set_matrix_choice,
    BMD_OT_indirect_effect_reset,
    BMD_OT_indirect_stage_reset,
    BMD_OT_indirect_matrix_reset,
    BMD_OT_indirect_add,
    BMD_OT_indirect_remove,
    BMD_OT_material_track_center_edit,
    BMD_OT_material_track_color_edit,
    BMD_OT_shader_color_edit_raw,
    BMD_OT_material_track_value_copy,
    BMD_OT_material_track_value_paste,
    BMD_OT_material_track_insert_key,
    BMD_OT_btp_insert_key,
    BMD_PT_utility,
    BMD_PT_formats,
    BMD_PT_textures,
    BMD_PT_animations,
)


def _register_child_ui():
    from . import (anim_registry, anim_copy_ui, anim_export_ui, anim_import_ui,
                   anim_retarget_ui,
                   bti_export_ui, bti_import_ui,
                   bls_import_ui, bls_export_ui)

    for c in anim_registry.CLASSES:
        bpy.utils.register_class(c)
    anim_registry.register_properties()
    for c in anim_copy_ui.CLASSES:
        bpy.utils.register_class(c)
    anim_copy_ui.register_properties()
    for c in anim_import_ui.CLASSES:
        bpy.utils.register_class(c)
    anim_import_ui.register_properties()
    for c in anim_export_ui.CLASSES:
        bpy.utils.register_class(c)
    anim_export_ui.register_properties()
    for c in anim_retarget_ui.CLASSES:
        bpy.utils.register_class(c)
    anim_retarget_ui.register_properties()
    for c in bti_import_ui.CLASSES:
        bpy.utils.register_class(c)
    for c in bti_export_ui.CLASSES:
        bpy.utils.register_class(c)
    for c in bls_import_ui.CLASSES:
        bpy.utils.register_class(c)
    for c in bls_export_ui.CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.bmd_shape_keys_settings = PointerProperty(
        type=bls_import_ui.BMD_SK_Settings)
    bpy.types.Scene.bmd_shape_keys_export_settings = PointerProperty(
        type=bls_export_ui.BMD_SK_ExportSettings)


def _unregister_child_ui():
    from . import (anim_registry, anim_copy_ui, anim_export_ui, anim_import_ui,
                   anim_retarget_ui,
                   bti_export_ui, bti_import_ui,
                   bls_import_ui, bls_export_ui)

    anim_registry.unregister_properties()
    anim_copy_ui.unregister_properties()
    anim_import_ui.unregister_properties()
    anim_export_ui.unregister_properties()
    anim_retarget_ui.unregister_properties()
    for c in reversed(anim_retarget_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(anim_copy_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(anim_export_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(anim_import_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(bti_export_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(bti_import_ui.CLASSES):
        bpy.utils.unregister_class(c)
    if hasattr(bpy.types.Scene, "bmd_shape_keys_export_settings"):
        del bpy.types.Scene.bmd_shape_keys_export_settings
    if hasattr(bpy.types.Scene, "bmd_shape_keys_settings"):
        del bpy.types.Scene.bmd_shape_keys_settings
    for c in reversed(bls_export_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(bls_import_ui.CLASSES):
        bpy.utils.unregister_class(c)
    for c in reversed(anim_registry.CLASSES):
        bpy.utils.unregister_class(c)


def _matrix_show_all_update(self, context):
    _tag_redraw()


def _tag_redraw():
    screen = getattr(bpy.context, "screen", None)

    if screen is None:
        return

    for area in screen.areas:
        try:
            area.tag_redraw()
        except Exception:
            pass


def register():
    for cls in CLASSES:
        try:
            bpy.utils.register_class(cls)
        except Exception:
            import traceback
            traceback.print_exc()

    if not hasattr(bpy.types.Scene, "bmd_material_tab"):
        bpy.types.Scene.bmd_material_tab = EnumProperty(
            name="Material Tab",
            items=[(identifier, label, description)
                   for identifier, label, description in MATERIAL_TABS],
            default="TEXTURES")
    if not hasattr(bpy.types.Scene, "bmd_matrix_show_all"):
        bpy.types.Scene.bmd_matrix_show_all = BoolProperty(
            name="Show All Values", default=False,
            description="Show matrices the selected Effect does not read",
            update=_matrix_show_all_update, options=set())
    for prop, label, description in (
            ("bmd_indirect_show_all_effects", "Show all Effects",
             "List all 16 TEV mapping entries, including unused stages"),
            ("bmd_indirect_show_all_stages", "Show all Stages",
             "Show all four indirect stages, not only the used ones"),
            ("bmd_indirect_show_all_matrices", "Show all Matrices",
             "Show all three indirect matrices, not only the used ones")):
        if not hasattr(bpy.types.Scene, prop):
            setattr(bpy.types.Scene, prop, BoolProperty(
                name=label, default=False,
                description=description, options=set()))
    # Older versions stored the tab per material; the panel is shared now.
    if hasattr(bpy.types.Material, "bmd_material_tab"):
        try:
            del bpy.types.Material.bmd_material_tab
        except Exception:
            pass

    for owner, menu in (
            (bpy.types.TOPBAR_MT_file_import, menu_import),
            (bpy.types.TOPBAR_MT_file_export, menu_export),
            (bpy.types.IMAGE_MT_image, menu_image_import_bti),
            (bpy.types.NODE_MT_context_menu, menu_node_import_bti)):
        try:
            owner.append(menu)
        except Exception:
            pass

    try:
        _register_child_ui()
    except Exception:
        import traceback
        traceback.print_exc()

    _tag_redraw()


def unregister():
    for owner, menu in (
            (bpy.types.NODE_MT_context_menu, menu_node_import_bti),
            (bpy.types.IMAGE_MT_image, menu_image_import_bti),
            (bpy.types.TOPBAR_MT_file_export, menu_export),
            (bpy.types.TOPBAR_MT_file_import, menu_import)):
        try:
            owner.remove(menu)
        except Exception:
            pass

    try:
        _unregister_child_ui()
    except Exception:
        import traceback
        traceback.print_exc()

    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

    for owner, name in ((bpy.types.Scene, "bmd_material_tab"),
                        (bpy.types.Scene, "bmd_matrix_show_all"),
                        (bpy.types.Scene, "bmd_indirect_show_all_effects"),
                        (bpy.types.Scene, "bmd_indirect_show_all_stages"),
                        (bpy.types.Scene, "bmd_indirect_show_all_matrices"),
                        (bpy.types.Material, "bmd_material_tab")):
        if hasattr(owner, name):
            try:
                delattr(owner, name)
            except Exception:
                pass

    _tag_redraw()
