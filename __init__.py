"""J3D BMD Import/Export for Blender (Zelda: Twilight Princess / Dusklight).

Includes BMD/BDL models, BCK animations, BLS shape keys and KCL collision.
"""

import bpy

from . import blender_common as bc
from .blender_import import (IMPORT_OT_bmd, BMDImportFileState,
                             IMPORT_OT_bmd_texc)
from .blender_export import EXPORT_OT_bmd
from .blender_kcl import IMPORT_OT_kcl, EXPORT_OT_kcl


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


_classes = (IMPORT_OT_bmd, BMDImportFileState, IMPORT_OT_bmd_texc,
            EXPORT_OT_bmd, IMPORT_OT_kcl, EXPORT_OT_kcl)
_file_handlers = []


def _make_file_handlers():
    """Drag & drop support (Blender 4.1+); silently skipped if unavailable."""
    try:
        from bpy_extras.io_utils import poll_file_object_drop

        class BMD_FH_import(bpy.types.FileHandler):
            bl_idname = "BMD_FH_import"
            bl_label = "J3D BMD"
            bl_import_operator = "import_scene.bmd"
            bl_file_extensions = ".bmd;.bdl"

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

        class KCL_FH_import(bpy.types.FileHandler):
            bl_idname = "KCL_FH_import"
            bl_label = "TP Collision KCL"
            bl_import_operator = "import_scene.kcl"
            bl_file_extensions = ".kcl"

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

        return [BMD_FH_import, BCK_FH_import, BLK_FH_import, BTP_FH_import,
                BPK_FH_import, BRK_FH_import, BTK_FH_import, KCL_FH_import,
                BLS_FH_import, BTI_FH_import]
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

    for c in reversed(_classes):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
    bc.unregister_classes()
