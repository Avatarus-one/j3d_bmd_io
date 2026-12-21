"""File-browser UI for importing J3D textures (``.bti``)."""

from __future__ import annotations

import os

from bpy.props import CollectionProperty, StringProperty
from bpy.types import Operator, OperatorFileListElement
from bpy_extras.io_utils import ImportHelper

from . import bti_import
from .j3d.common import J3DError


def _import_texture_path(context, path, report):
    """Import one .bti or .gtx file and return the last created image."""
    if os.path.splitext(str(path))[1].casefold() == ".gtx":
        images = bti_import.import_gtx(context, path, report)
        return images[-1] if images else None
    return bti_import.import_bti(context, path, report)


class IMPORT_OT_bti(Operator, ImportHelper):
    """Import J3D textures (.bti /.gtx) as Blender images"""

    bl_idname = "import_image.bti"
    bl_label = "Import Textures"
    bl_options = {"UNDO"}

    filename_ext = ".bti"
    filter_glob: StringProperty(default="*.bti;*.gtx", options={"HIDDEN"})
    filepath: StringProperty(
        name="File Path",
        description="Filepath used for importing the file",
        maxlen=1024,
        subtype="FILE_PATH",
        options={"SKIP_SAVE", "HIDDEN"},
    )
    files: CollectionProperty(type=OperatorFileListElement,
                              options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})

    def invoke(self, context, event):
        if self.filepath:
            return self.execute(context)

        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = ([os.path.join(self.directory, file.name)
                  for file in self.files] if self.files else [])

        if not paths:
            paths = [self.filepath]

        if not paths[0]:
            self.report({"ERROR"}, "No texture file selected")
            return {"CANCELLED"}

        for path in paths:
            try:
                _import_texture_path(context, path, self.report)
            except (J3DError, OSError) as exc:
                self.report({"ERROR"}, f"{os.path.basename(path)}: {exc}")
                return {"CANCELLED"}

        return {"FINISHED"}


class IMPORT_OT_bti_node(Operator, ImportHelper):
    """Import a .bti/.gtx texture and assign it to the active Image Texture node"""

    bl_idname = "import_image.bti_node"
    bl_label = "Import Textures"
    bl_options = {"UNDO"}

    filename_ext = ".bti"
    filter_glob: StringProperty(default="*.bti;*.gtx", options={"HIDDEN"})
    filepath: StringProperty(
        name="File Path",
        description="Filepath used for importing the file",
        maxlen=1024,
        subtype="FILE_PATH",
        options={"SKIP_SAVE", "HIDDEN"},
    )
    files: CollectionProperty(type=OperatorFileListElement,
                              options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})

    def invoke(self, context, event):
        space = getattr(context, "space_data", None)
        self._node_tree = None
        self._node_name = ""
        self._node_location = (0.0, 0.0)

        if (space is not None and getattr(space, "type", None) == "NODE_EDITOR"
                and getattr(space, "tree_type", None) == "ShaderNodeTree"):
            tree = getattr(space, "edit_tree", None)

            if tree is not None:
                self._node_tree = tree
                self._node_location = getattr(
                    space, "cursor_location", (0.0, 0.0))
                node = tree.nodes.active
                self._node_name = node.name if node is not None else ""

        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = ([os.path.join(self.directory, file.name)
                  for file in self.files] if self.files else [])

        if not paths:
            paths = [self.filepath]

        if not paths[0]:
            self.report({"ERROR"}, "No texture file selected")
            return {"CANCELLED"}

        image = None

        for path in paths:
            try:
                image = _import_texture_path(context, path, self.report)
            except (J3DError, OSError) as exc:
                self.report({"ERROR"}, f"{os.path.basename(path)}: {exc}")
                return {"CANCELLED"}

        tree = getattr(self, "_node_tree", None)

        if tree is not None and image is not None:
            node = (tree.nodes.get(self._node_name)
                    if self._node_name else None)

            if node is None or node.type != "TEX_IMAGE":
                node = tree.nodes.new("ShaderNodeTexImage")
                node.location = getattr(
                    self, "_node_location", (0.0, 0.0))

            node.image = image

            for other in tree.nodes:
                other.select = False

            node.select = True
            tree.nodes.active = node

        return {"FINISHED"}


class IMPORT_OT_gtx(Operator, ImportHelper):
    """Import Wii U / TPHD GX2 textures (.gtx) as Blender images"""

    bl_idname = "import_image.gtx"
    bl_label = "Import GTX"
    bl_options = {"UNDO"}

    filename_ext = ".gtx"
    filter_glob: StringProperty(default="*.gtx", options={"HIDDEN"})
    filepath: StringProperty(
        name="File Path",
        description="Filepath used for importing the file",
        maxlen=1024,
        subtype="FILE_PATH",
        options={"SKIP_SAVE", "HIDDEN"},
    )
    files: CollectionProperty(type=OperatorFileListElement,
                              options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN"})

    def invoke(self, context, event):
        if self.filepath:
            return self.execute(context)

        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        paths = ([os.path.join(self.directory, file.name)
                  for file in self.files] if self.files else [])

        if not paths:
            paths = [self.filepath]

        if not paths[0]:
            self.report({"ERROR"}, "No texture file selected")
            return {"CANCELLED"}

        for path in paths:
            try:
                bti_import.import_gtx(context, path, self.report)
            except (J3DError, OSError) as exc:
                self.report({"ERROR"}, f"{os.path.basename(path)}: {exc}")
                return {"CANCELLED"}

        return {"FINISHED"}


CLASSES = (
    IMPORT_OT_bti,
    IMPORT_OT_bti_node,
    IMPORT_OT_gtx,
)
