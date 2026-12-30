"""J3D BMD Import/Export for Blender (Zelda: Twilight Princess / Dusklight).

Includes BMD/BDL models, BCK animations, BLS shape keys and KCL collision.
"""

import bpy

from . import blender_common as bc
from . import kcl_import
from . import kcl_material
from .bmd_import_ui import (IMPORT_OT_bmd, BMDImportFileState,
                            BMDImportSettings, BMDImportTreeRow,
                            BMD_UL_import_bti_tree, BMD_UL_import_gtx_tree,
                            IMPORT_OT_bmd_select_texc,
                            IMPORT_OT_bmd_select_texc_gtx,
                            IMPORT_OT_bmd_select_gmx,
                            IMPORT_OT_bmd_select_gtx, IMPORT_OT_bmd_texc,
                            register_properties as register_bmd_import_properties,
                            unregister_properties as unregister_bmd_import_properties)
from .kcl_import import (IMPORT_OT_kcl_settings,
                         IMPORT_OT_kcl_select_plc, KCLImportSettings,
                         KCLImportTreeRow, BMD_UL_import_kcl_tree)
from .kcl_export import BMD_OT_kcl_set_auto_area


@bpy.app.handlers.persistent
def _load_post_initialize_vertex_formats(*_args):
    try:
        bc.initialize_vertex_formats()
    except Exception:
        pass


@bpy.app.handlers.persistent
def _migrate_texture_lists(*_args):
    """Rebuild legacy texture arrays outside UI draw.

    ``ensure_texture_list`` writes to the object, which Blender forbids while
    a panel is drawn.  Saved files may still store only ``bmd_textures`` /
    ``bmd_texture_keys``, so migrate them after loading (and once at add-on
    registration) instead of from the Textures panel.
    """
    try:
        objects = list(bpy.data.objects)
    except AttributeError:
        # The timer can fire while Blender is still loading the file.
        return
    for obj in objects:
        if obj.type == "MESH":
            owner = bc.target_armature(obj) or obj
        elif obj.type == "ARMATURE":
            owner = obj
        else:
            continue

        if not bc.is_bmd_object(owner):
            continue

        try:
            bc.ensure_texture_list(owner)
        except Exception:
            pass


_classes = (BMDImportFileState, BMDImportTreeRow, BMDImportSettings,
            BMD_UL_import_bti_tree, BMD_UL_import_gtx_tree,
            IMPORT_OT_bmd_select_texc, IMPORT_OT_bmd_select_texc_gtx,
            IMPORT_OT_bmd_select_gmx, IMPORT_OT_bmd_select_gtx,
            IMPORT_OT_bmd, IMPORT_OT_bmd_texc,
            KCLImportSettings, KCLImportTreeRow,
            BMD_UL_import_kcl_tree,
            IMPORT_OT_kcl_settings, IMPORT_OT_kcl_select_plc,
            BMD_OT_kcl_set_auto_area)
_file_handlers = []


def _make_file_handlers():
    """Drag & drop support (Blender 4.1+); silently skipped if unavailable."""
    try:
        from bpy_extras.io_utils import poll_file_object_drop

        class BMD_FH_import(bpy.types.FileHandler):
            bl_idname = "BMD_FH_import"
            bl_label = "J3D Model / Collision"
            bl_import_operator = "import_scene.bmd"
            bl_file_extensions = ".bmd;.bdl;.kcl"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BCK_FH_import(bpy.types.FileHandler):
            bl_idname = "BCK_FH_import"
            bl_label = "J3D BCK"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".bck"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BLK_FH_import(bpy.types.FileHandler):
            bl_idname = "BLK_FH_import"
            bl_label = "J3D BLK Shape Key Animation"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".blk"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BTP_FH_import(bpy.types.FileHandler):
            bl_idname = "BTP_FH_import"
            bl_label = "J3D BTP Texture Animation"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".btp"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BPK_FH_import(bpy.types.FileHandler):
            bl_idname = "BPK_FH_import"
            bl_label = "J3D BPK Material Colour Animation"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".bpk"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BRK_FH_import(bpy.types.FileHandler):
            bl_idname = "BRK_FH_import"
            bl_label = "J3D BRK TEV Colour Animation"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".brk"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BTK_FH_import(bpy.types.FileHandler):
            bl_idname = "BTK_FH_import"
            bl_label = "J3D BTK Texture Matrix Animation"
            bl_import_operator = "import_anim.j3d"
            bl_file_extensions = ".btk"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BLS_FH_import(bpy.types.FileHandler):
            bl_idname = "BLS_FH_import"
            bl_label = "J3D Shape Keys"
            bl_import_operator = "bmd_shape_keys.import_files"
            bl_file_extensions = ".bls"

            @classmethod
            def poll_drop(cls, context):
                return poll_file_object_drop(context)

        class BTI_FH_import(bpy.types.FileHandler):
            bl_idname = "BTI_FH_import"
            bl_label = "J3D BTI Texture"
            bl_import_operator = "import_image.bti"
            bl_file_extensions = ".bti"

            @classmethod
            def poll_drop(cls, context):
                area = context.area

                if area is not None:
                    if area.type == "IMAGE_EDITOR":
                        return True

                    if area.type == "NODE_EDITOR":
                        space = context.space_data
                        return (space is not None and
                                getattr(space, "tree_type", None) == "ShaderNodeTree")

                return poll_file_object_drop(context)

        class GTX_FH_import(bpy.types.FileHandler):
            bl_idname = "GTX_FH_import"
            bl_label = "J3D GTX Texture"
            bl_import_operator = "import_image.gtx"
            bl_file_extensions = ".gtx"

            @classmethod
            def poll_drop(cls, context):
                area = context.area

                if area is not None:
                    if area.type == "IMAGE_EDITOR":
                        return True

                    if area.type == "NODE_EDITOR":
                        space = context.space_data
                        return (space is not None and
                                getattr(space, "tree_type", None) == "ShaderNodeTree")

                return poll_file_object_drop(context)

        return [BMD_FH_import, BCK_FH_import, BLK_FH_import, BTP_FH_import,
                BPK_FH_import, BRK_FH_import, BTK_FH_import,
                BLS_FH_import, BTI_FH_import, GTX_FH_import]
    except Exception:
        return []


def register():
    global _file_handlers
    bc.register_classes()
    try:
        bc.initialize_vertex_formats()
    except Exception:
        pass
    if _load_post_initialize_vertex_formats not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post_initialize_vertex_formats)
    if _migrate_texture_lists not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_migrate_texture_lists)

    try:
        if not bpy.app.timers.is_registered(_migrate_texture_lists):
            bpy.app.timers.register(_migrate_texture_lists,
                                    first_interval=0.05, persistent=True)
    except Exception:
        pass
    for c in _classes:
        bpy.utils.register_class(c)
    kcl_import.register_properties()
    kcl_material.register_properties()
    register_bmd_import_properties()

    from . import ui
    ui.register()

    from . import tev_graph
    tev_graph.register()

    from . import btp_preview, bpk_preview, brk_preview, btk_preview
    btp_preview.install()
    bpk_preview.install()
    brk_preview.install()
    btk_preview.install()

    from . import blender_mat
    blender_mat.install_texture_recovery()

    _file_handlers = _make_file_handlers()
    for fh in _file_handlers:
        try:
            bpy.utils.register_class(fh)
        except Exception:
            import traceback
            traceback.print_exc()


def unregister():
    global _file_handlers
    try:
        from . import btp_preview, bpk_preview, brk_preview, btk_preview
        btp_preview.uninstall()
        bpk_preview.uninstall()
        brk_preview.uninstall()
        btk_preview.uninstall()
    except Exception:
        pass
    try:
        from . import blender_mat
        blender_mat.uninstall_texture_recovery()
    except Exception:
        pass
    try:
        if bpy.app.timers.is_registered(_migrate_texture_lists):
            bpy.app.timers.unregister(_migrate_texture_lists)
    except Exception:
        pass
    try:
        bpy.app.handlers.load_post.remove(_load_post_initialize_vertex_formats)
    except ValueError:
        pass
    try:
        bpy.app.handlers.load_post.remove(_migrate_texture_lists)
    except ValueError:
        pass
    from . import tev_graph
    tev_graph.unregister()
    from . import ui
    ui.unregister()
    for fh in _file_handlers:
        try:
            bpy.utils.unregister_class(fh)
        except Exception:
            pass
    _file_handlers = []

    kcl_import.unregister_properties()
    kcl_material.unregister_properties()
    unregister_bmd_import_properties()
    for c in reversed(_classes):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
    bc.unregister_classes()
