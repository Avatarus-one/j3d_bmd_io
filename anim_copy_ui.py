"""Copy Animation dialog for the J3D animation registry."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList

from . import blender_common as bc
from .anim_registry import (
    FORMAT_ICONS,
    MATERIAL_FORMATS,
    _active_entry,
    _animation_copy_destination_material,
    _track_action,
    _track_has_keys,
    _track_internal_items,
    _track_internal_keys,
    context_owner,
    copy_animation_tracks,
    entry_display_name,
    find_animation,
    ordered_tracks,
    registry_for,
)


_ANIMATION_COPY_UPDATING = False


def _animation_copy_guarded(func, *args, **kwargs):
    """Run a state mutation without re-entering the selection callback."""
    global _ANIMATION_COPY_UPDATING
    previous = _ANIMATION_COPY_UPDATING
    _ANIMATION_COPY_UPDATING = True
    try:
        return func(*args, **kwargs)
    finally:
        _ANIMATION_COPY_UPDATING = previous


def _animation_copy_state_from(item):
    return getattr(getattr(item, "id_data", None), "bmd_anim_copy_state",
                   None)


def _animation_copy_target_entry(state):
    owner = (bpy.data.objects.get(state.source_owner)
             if state is not None and state.source_owner else None)
    registry = registry_for(owner)
    if registry is None or state.target_entry == "__new__":
        return None
    if state.target_entry == "__same__":
        return find_animation(registry, state.source_entry)
    return find_animation(registry, state.target_entry)


def _animation_copy_target_maps(target):
    """Internal material tracks and simple tracks present in *target*."""
    internals = {}
    simple = set()
    if target is None:
        return internals, simple
    for track in target.tracks:
        if not _track_has_keys(track):
            continue
        if track.format in MATERIAL_FORMATS:
            keys = _track_internal_keys(_track_action(track), track.format)
            if keys:
                internals.setdefault(
                    (track.format, track.target), set()).update(keys)
        else:
            simple.add((track.format, track.target))
    return internals, simple


def _animation_copy_value(row, key):
    if isinstance(row, dict):
        return row.get(key)
    return getattr(row, key, None)


def _animation_copy_conflict_state(rows, target_internals):
    """Internal/group conflicts for ordered copy rows.

    Duplicate destinations are resolved like the destination's own tracks: the
    first group that targets a material owns a given internal track, later
    groups with the same track are disabled.
    """
    dest_for_group = {}
    for row in rows:
        if _animation_copy_value(row, "kind") == "group":
            fmt = _animation_copy_value(row, "format")
            target = _animation_copy_value(row, "target")
            dest_for_group[(fmt, target)] = (
                _animation_copy_value(row, "dest_material") or target)

    claimed = set()
    internal_conflict = {}
    group_children = {}
    for row in rows:
        if _animation_copy_value(row, "kind") != "internal":
            continue
        fmt = _animation_copy_value(row, "format")
        parent = (_animation_copy_value(row, "parent_format"),
                  _animation_copy_value(row, "parent_target"))
        dest = dest_for_group.get(parent, parent[1])
        internal = _animation_copy_value(row, "internal")
        key = (fmt, dest, internal)
        conflict = internal in target_internals.get((fmt, dest), set())
        if key in claimed:
            conflict = True
        else:
            claimed.add(key)
        row_key = (parent[0], parent[1], internal)
        internal_conflict[row_key] = conflict
        group_children.setdefault(parent, []).append(conflict)

    group_conflict = {
        key: bool(conflicts) and all(conflicts)
        for key, conflicts in group_children.items()}
    return internal_conflict, group_conflict


def _animation_copy_material_items(self, context):
    """Materials of the current armature for the group's destination menu."""
    state = _animation_copy_state_from(self)
    owner = (bpy.data.objects.get(state.source_owner)
             if state is not None and state.source_owner else None)
    names = []
    seen = set()
    for material in bc.owner_materials(owner):
        if material.name in seen:
            continue
        seen.add(material.name)
        names.append(material.name)
    target = str(getattr(self, "target", "") or "")
    if target and target not in seen:
        names.append(target)
    if not names:
        return [("__none__", "(no materials)", "")]
    return [(name, name, "") for name in names]


def _animation_copy_dest_material_updated(self, context):
    global _ANIMATION_COPY_UPDATING
    if _ANIMATION_COPY_UPDATING or self.kind != "group":
        return
    state = _animation_copy_state_from(self)
    if state is None:
        return
    target = _animation_copy_target_entry(state)
    target_internals, _target_simple = _animation_copy_target_maps(target)
    internal_conflicts, group_conflicts = _animation_copy_conflict_state(
        list(state.tracks), target_internals)
    _ANIMATION_COPY_UPDATING = True
    try:
        for item in state.tracks:
            if item.kind != "internal":
                continue
            was_conflict = bool(item.conflict)
            conflict = internal_conflicts.get(
                (item.parent_format, item.parent_target, item.internal),
                False)
            item.conflict = conflict
            if conflict:
                item.selected = False
            elif was_conflict:
                item.selected = True
        for item in state.tracks:
            if item.kind != "group":
                continue
            key = (item.format, item.target)
            item.conflict = group_conflicts.get(key, False)
            children = [child for child in state.tracks
                        if child.kind == "internal"
                        and (child.parent_format, child.parent_target) == key]
            item.selected = _animation_copy_group_selected(children)
    finally:
        _ANIMATION_COPY_UPDATING = False
    _animation_copy_rebuild_result(state)


def _animation_copy_group_selected(children):
    """True while at least one selectable internal track is checked."""
    return any(child.selected for child in children if not child.conflict)


def _animation_copy_selection_updated(self, context):
    global _ANIMATION_COPY_UPDATING
    if _ANIMATION_COPY_UPDATING:
        return
    state = getattr(self.id_data, "bmd_anim_copy_state", None)
    if state is None:
        return
    _ANIMATION_COPY_UPDATING = True
    try:
        if self.kind == "group":
            key = (self.format, self.target)
            value = bool(self.selected)
            for item in state.tracks:
                if (item.kind == "internal" and not item.conflict
                        and (item.parent_format, item.parent_target) == key):
                    item.selected = value
            children = [item for item in state.tracks
                        if item.kind == "internal"
                        and (item.parent_format, item.parent_target) == key]
            self.selected = _animation_copy_group_selected(children)
        elif self.kind == "internal":
            key = (self.parent_format, self.parent_target)
            children = [item for item in state.tracks
                        if item.kind == "internal"
                        and (item.parent_format, item.parent_target) == key]
            group = next((item for item in state.tracks
                          if item.kind == "group"
                          and (item.format, item.target) == key), None)
            if group is not None:
                group.selected = _animation_copy_group_selected(children)
    finally:
        _ANIMATION_COPY_UPDATING = False
    _animation_copy_rebuild_result(state)


class BMDAnimationCopyTrack(PropertyGroup):
    """One dialog row for the Copy Animation lists."""

    kind: StringProperty(default="source")
    format: StringProperty()
    target: StringProperty()
    action_name: StringProperty()
    parent_format: StringProperty()
    parent_target: StringProperty()
    internal: StringProperty()
    internal_label: StringProperty()
    origin: StringProperty(default="source")
    expanded: BoolProperty(default=True)
    dest_material: EnumProperty(
        name="Material", items=_animation_copy_material_items,
        description="Material that receives this group's animation tracks",
        update=_animation_copy_dest_material_updated)
    selected: BoolProperty(default=True, update=_animation_copy_selection_updated)
    conflict: BoolProperty(default=False)


class BMD_UL_animation_copy_source(UIList):
    """Source tracks of the Copy Animation dialog (scrollable list)."""

    bl_idname = "BMD_UL_animation_copy_source"

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        expanded = {(row.format, row.target): bool(row.expanded)
                    for row in rows if row.kind == "group"}
        flags = []
        for row in rows:
            if row.kind == "internal":
                visible = expanded.get(
                    (row.parent_format, row.parent_target), True)
            else:
                visible = row.kind in {"group", "simple"}
            flags.append(self.bitflag_filter_item if visible else 0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        row = layout.row(align=True)
        if item.kind == "group":
            check = row.row(align=True)
            check.enabled = not item.conflict
            check.prop(item, "selected", text="")
            row.prop(item, "expanded", text="",
                     icon="TRIA_DOWN" if item.expanded else "TRIA_RIGHT",
                     emboss=False)
            split = row.split(factor=0.5, align=True)
            split.label(text=f"{item.format}: {item.target}")
            split.prop(item, "dest_material", text="")
            return
        if item.kind == "simple":
            row.enabled = not item.conflict
            row.prop(item, "selected", text="")
            row.label(text=f"{item.format}: {item.target}",
                      icon=FORMAT_ICONS.get(item.format, "DOT"))
            return
        if item.kind != "internal":
            return
        row.label(text="", icon="BLANK1")
        row.enabled = not item.conflict
        row.prop(item, "selected", text="")
        row.label(text=item.internal_label,
                  icon=FORMAT_ICONS.get(item.format, "DOT"))


class BMD_UL_animation_copy_result(UIList):
    """Result tracks of the Copy Animation dialog (scrollable list)."""

    bl_idname = "BMD_UL_animation_copy_result"

    def filter_items(self, context, data, propname):
        rows = getattr(data, propname)
        expanded = {(row.format, row.target): bool(row.expanded)
                    for row in rows if row.kind == "group"}
        flags = []
        for row in rows:
            if row.kind == "internal":
                visible = expanded.get(
                    (row.parent_format, row.parent_target), True)
            else:
                visible = row.kind in {"group", "simple"}
            flags.append(self.bitflag_filter_item if visible else 0)
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index, flt_flag=0):
        row = layout.row(align=True)
        if item.kind == "group":
            key = (item.format, item.target)
            has_source = any(
                child.kind == "internal" and child.origin != "target"
                and (child.parent_format, child.parent_target) == key
                for child in data.result_tracks)
            row.prop(item, "expanded", text="",
                     icon="TRIA_DOWN" if item.expanded else "TRIA_RIGHT",
                     emboss=False)
            name = row.row()
            name.enabled = has_source
            name.label(text=f"{item.format}: {item.target}")
            return
        if item.kind == "internal":
            row.label(text="", icon="BLANK1")
            row.enabled = item.origin != "target"
            row.label(text=item.internal_label,
                      icon=FORMAT_ICONS.get(item.format, "DOT"))
            return
        if item.kind == "simple":
            row.enabled = item.origin != "target"
            row.label(text=f"{item.format}: {item.target}",
                      icon=FORMAT_ICONS.get(item.format, "DOT"))


_RESULT_ACTIVE_GUARD = False


def _animation_copy_result_active_updated(self, context):
    global _RESULT_ACTIVE_GUARD
    if _RESULT_ACTIVE_GUARD or self.active_result < 0:
        return
    _RESULT_ACTIVE_GUARD = True
    try:
        self.active_result = -1
    finally:
        _RESULT_ACTIVE_GUARD = False


def _animation_copy_source_items(self, context):
    owner = (bpy.data.objects.get(self.source_owner)
             if self.source_owner else None)
    if owner is None:
        owner = context_owner(context)
    registry = registry_for(owner)
    items = []
    if registry is not None:
        for entry in registry.animations:
            items.append((entry.name, entry_display_name(entry),
                          "Use this animation as the copy source"))
    return items


def _animation_copy_target_items(self, context):
    owner = (bpy.data.objects.get(self.source_owner)
             if self.source_owner else None)
    if owner is None:
        owner = context_owner(context)
    registry = registry_for(owner)
    items = [("__new__", "New Animation", "Create a new animation"),
             ("__same__", "Same Animation",
              "Copy tracks inside the source animation")]
    if registry is not None:
        for entry in registry.animations:
            items.append((entry.name, entry_display_name(entry),
                          "Copy tracks into this animation"))
    return items


def _animation_copy_state_target_updated(self, context):
    _animation_copy_refresh(self)


def _animation_copy_state_source_updated(self, context):
    owner = (bpy.data.objects.get(self.source_owner)
             if self.source_owner else None)
    registry = registry_for(owner)
    entry = (find_animation(registry, self.source_entry)
             if registry is not None else None)
    if entry is not None:
        self.new_name = entry_display_name(entry)
    _animation_copy_populate_source(self, context)


class BMDAnimationCopyState(PropertyGroup):
    """Persistent state of the Copy Animation destination dialog."""

    source_owner: StringProperty()
    source_entry: EnumProperty(
        name="Source Animation", items=_animation_copy_source_items,
        update=_animation_copy_state_source_updated)
    target_entry: EnumProperty(
        name="Destination", items=_animation_copy_target_items,
        update=_animation_copy_state_target_updated)
    new_name: StringProperty(name="Name")
    tracks: CollectionProperty(type=BMDAnimationCopyTrack)
    result_tracks: CollectionProperty(type=BMDAnimationCopyTrack)
    active_source: IntProperty(default=0, min=0)
    active_result: IntProperty(default=-1, min=-1,
                               update=_animation_copy_result_active_updated)


def _animation_copy_populate_source(self, context):
    return _animation_copy_guarded(_animation_copy_populate_source_impl,
                                   self, context)


def _animation_copy_populate_source_impl(self, context):
    owner = (bpy.data.objects.get(self.source_owner)
             if self.source_owner else None)
    registry = registry_for(owner)
    entry = (find_animation(registry, self.source_entry)
             if registry is not None else None)

    while len(self.tracks):
        self.tracks.remove(0)
    while len(self.result_tracks):
        self.result_tracks.remove(0)
    if entry is not None:
        for track in ordered_tracks(entry.tracks):
            if not _track_has_keys(track):
                continue
            fmt = track.format
            if fmt in MATERIAL_FORMATS:
                internals = _track_internal_items(
                    _track_action(track), fmt)
                if not internals:
                    continue
                group = self.tracks.add()
                group.kind = "group"
                group.format = fmt
                group.target = track.target
                group.action_name = track.action_name
                group.expanded = True
                group.dest_material = track.target
                group.selected = False
                for key, label in internals:
                    item = self.tracks.add()
                    item.kind = "internal"
                    item.format = fmt
                    item.target = track.target
                    item.action_name = track.action_name
                    item.parent_format = fmt
                    item.parent_target = track.target
                    item.internal = key
                    item.internal_label = label
                    item.origin = "source"
                    item.selected = True
                    item.conflict = False
                group.selected = True
            else:
                item = self.tracks.add()
                item.kind = "simple"
                item.format = fmt
                item.target = track.target
                item.action_name = track.action_name
                item.origin = "source"
                item.selected = True
                item.conflict = False
    self.active_source = 0
    _animation_copy_refresh(self)


def _animation_copy_source_updated(self, context):
    _animation_copy_populate_source(self, context)


def _animation_copy_refresh(self):
    return _animation_copy_guarded(_animation_copy_refresh_impl, self)


def _animation_copy_refresh_impl(self):
    target = _animation_copy_target_entry(self)

    # Keep the expanded state of result groups across destination changes.
    expanded = {}
    for item in self.result_tracks:
        if item.kind == "group":
            expanded[(item.format, item.target)] = bool(item.expanded)

    rows = []
    for item in self.tracks:
        rows.append({
            "kind": item.kind, "format": item.format,
            "target": item.target, "action_name": item.action_name,
            "parent_format": item.parent_format,
            "parent_target": item.parent_target,
            "internal": item.internal,
            "internal_label": item.internal_label,
            "origin": item.origin, "expanded": bool(item.expanded),
            "dest_material": item.dest_material,
            "selected": bool(item.selected),
            "conflict": bool(item.conflict),
        })

    target_internals, target_simple = _animation_copy_target_maps(target)
    internal_conflicts, group_conflict = _animation_copy_conflict_state(
        rows, target_internals)

    while len(self.tracks):
        self.tracks.remove(0)
    while len(self.result_tracks):
        self.result_tracks.remove(0)

    for row in rows:
        kind = row["kind"]
        item = self.tracks.add()
        item.kind = kind
        item.format = row["format"]
        item.target = row["target"]
        item.action_name = row["action_name"]
        item.parent_format = row["parent_format"]
        item.parent_target = row["parent_target"]
        item.internal = row["internal"]
        item.internal_label = row["internal_label"]
        item.origin = row["origin"]
        item.expanded = row["expanded"]
        item.dest_material = row["dest_material"]
        item.selected = row["selected"]
        item.conflict = row["conflict"]
        if kind == "group":
            item.conflict = group_conflict.get(
                (row["format"], row["target"]), False)
        elif kind == "internal":
            conflict = internal_conflicts.get(
                (row["parent_format"], row["parent_target"],
                 row["internal"]), False)
            item.conflict = conflict
            if conflict:
                item.selected = False
            elif row["conflict"]:
                item.selected = True
        elif kind == "simple":
            conflict = (row["format"], row["target"]) in target_simple
            item.conflict = conflict
            if conflict:
                item.selected = False
            elif row["conflict"]:
                item.selected = True

    # A group checkbox mirrors its enabled internal tracks.
    for item in self.tracks:
        if item.kind != "group":
            continue
        key = (item.format, item.target)
        children = [child for child in self.tracks
                    if (child.kind == "internal"
                        and (child.parent_format, child.parent_target) == key)]
        item.selected = _animation_copy_group_selected(children)

    _animation_copy_rebuild_result(self, target, expanded)
    self.active_source = 0
    self.active_result = -1


def _animation_copy_rebuild_result(self, target=None, expanded=None):
    return _animation_copy_guarded(_animation_copy_rebuild_result_impl,
                                   self, target, expanded)


def _animation_copy_rebuild_result_impl(self, target=None, expanded=None):
    if target is None:
        target = _animation_copy_target_entry(self)
    if expanded is None:
        expanded = {}
        for item in self.result_tracks:
            if item.kind == "group":
                expanded[(item.format, item.target)] = bool(item.expanded)

    while len(self.result_tracks):
        self.result_tracks.remove(0)

    order = []
    groups = {}
    keys = set()

    def add_group(fmt, target_name, origin):
        key = (fmt, target_name)
        if key not in groups:
            groups[key] = {"origin": origin, "children": []}
            order.append(("group", fmt, target_name))
        return groups[key]

    def add_simple(fmt, target_name, origin):
        marker = (fmt, target_name, None)
        if marker in keys:
            return
        keys.add(marker)
        order.append(("simple", fmt, target_name, origin))

    def add_internal(fmt, target_name, key, label, origin):
        marker = (fmt, target_name, key)
        if marker in keys:
            return
        keys.add(marker)
        group = add_group(fmt, target_name, origin)
        group["children"].append(
            {"internal": key, "label": label, "origin": origin})

    if target is not None:
        for track in ordered_tracks(target.tracks):
            if not _track_has_keys(track):
                continue
            fmt = track.format
            if fmt in MATERIAL_FORMATS:
                internals = _track_internal_items(
                    _track_action(track), fmt)
                if not internals:
                    continue
                add_group(fmt, track.target, "target")
                for key, label in internals:
                    add_internal(fmt, track.target, key, label, "target")
            else:
                add_simple(fmt, track.target, "target")

    dest_for_group = {
        (item.format, item.target): (item.dest_material or item.target)
        for item in self.tracks if item.kind == "group"}

    for item in self.tracks:
        if item.kind == "simple":
            if item.selected and not item.conflict:
                add_simple(item.format, item.target, "source")
        elif (item.kind == "internal" and item.selected
                and not item.conflict):
            dest = dest_for_group.get(
                (item.parent_format, item.parent_target), item.target)
            add_internal(item.format, dest, item.internal,
                         item.internal_label, "source")

    for entry in order:
        if entry[0] == "simple":
            _, fmt, target_name, origin = entry
            row = self.result_tracks.add()
            row.kind = "simple"
            row.format = fmt
            row.target = target_name
            row.origin = origin
            row.selected = False
            continue
        _, fmt, target_name = entry
        group_data = groups[(fmt, target_name)]
        group = self.result_tracks.add()
        group.kind = "group"
        group.format = fmt
        group.target = target_name
        group.origin = group_data["origin"]
        group.expanded = expanded.get((fmt, target_name), True)
        group.selected = False
        for child in group_data["children"]:
            row = self.result_tracks.add()
            row.kind = "internal"
            row.format = fmt
            row.target = target_name
            row.parent_format = fmt
            row.parent_target = target_name
            row.internal = child["internal"]
            row.internal_label = child["label"]
            row.origin = child["origin"]
            row.selected = False
    self.active_result = -1


def _animation_copy_state(context):
    scene = getattr(context, "scene", None)
    return getattr(scene, "bmd_anim_copy_state", None) if scene is not None else None


class BMD_OT_animation_copy(Operator):
    bl_idname = "bmd_shape_keys.animation_copy"
    bl_label = "Copy Animation"
    bl_description = "Copy selected tracks into another or a new animation"
    bl_options = {"UNDO"}

    def invoke(self, context, event):
        owner = context_owner(context)
        registry = registry_for(owner)
        state = _animation_copy_state(context)
        if registry is None or state is None:
            self.report({"ERROR"}, "Select a mesh or armature")
            return {"CANCELLED"}
        entry = _active_entry(registry)
        if entry is None:
            self.report({"ERROR"}, "No animation to copy")
            return {"CANCELLED"}
        source_tracks = [track for track in entry.tracks
                         if _track_has_keys(track)]
        if not source_tracks:
            self.report({"ERROR"}, "The active animation has no tracks")
            return {"CANCELLED"}

        state.source_owner = owner.name
        state.source_entry = entry.name
        state.target_entry = "__new__"
        state.new_name = entry_display_name(entry)
        _animation_copy_populate_source(state, context)
        return context.window_manager.invoke_props_dialog(
            self, width=650, confirm_text="Copy")

    def draw(self, context):
        layout = self.layout
        state = _animation_copy_state(context)
        if state is None:
            layout.label(text="Copy settings are unavailable", icon="ERROR")
            return
        layout.use_property_split = False

        layout.prop(state, "source_entry", text="Source Animation")
        destination = layout.row()
        destination.alert = (state.target_entry == "__new__"
                             and not state.new_name.strip())
        destination.prop(state, "target_entry", text="Destination")
        if state.target_entry == "__new__":
            layout.prop(state, "new_name")

        split = layout.split(factor=0.66)
        left = split.column(align=True)
        right = split.column(align=True)
        left.label(text="Source Tracks", icon="IMPORT")
        right.label(text="Result Tracks", icon="EXPORT")
        left.template_list(
            "BMD_UL_animation_copy_source", "",
            state, "tracks", state, "active_source",
            rows=10, maxrows=20)
        right.template_list(
            "BMD_UL_animation_copy_result", "",
            state, "result_tracks", state, "active_result",
            rows=10, maxrows=20)

    def execute(self, context):
        owner = context_owner(context)
        registry = registry_for(owner)
        state = _animation_copy_state(context)
        if registry is None or state is None:
            self.report({"ERROR"}, "Select a mesh or armature")
            return {"CANCELLED"}
        source = find_animation(registry, state.source_entry)
        target = _animation_copy_target_entry(state)
        dest_for_group = {
            (item.format, item.target): (item.dest_material or item.target)
            for item in state.tracks if item.kind == "group"}
        simple_selected = []
        internal_selected = []
        for item in state.tracks:
            if item.kind == "simple":
                if item.selected and not item.conflict:
                    simple_selected.append((item.format, item.target))
            elif item.kind == "internal":
                if not item.selected or item.conflict:
                    continue
                dest = dest_for_group.get(
                    (item.parent_format, item.parent_target), item.target)
                if not dest or dest == "__none__":
                    continue
                internal_selected.append(
                    (item.format, item.target, item.internal, dest))
        resolved = {}
        for _fmt, _source, _internal, dest in internal_selected:
            if dest not in resolved:
                resolved[dest] = _animation_copy_destination_material(
                    owner, state, dest)
        selected = simple_selected + [
            (fmt, source_target, internal,
             resolved.get(dest, dest))
            for fmt, source_target, internal, dest in internal_selected]
        if source is None or not selected:
            self.report({"ERROR"}, "No tracks selected for copying")
            return {"CANCELLED"}
        result = copy_animation_tracks(
            context, owner, source, target, selected,
            new_name=state.new_name if target is None else None)
        if result is None:
            self.report({"ERROR"}, "Could not copy the selected tracks")
            return {"CANCELLED"}
        return {"FINISHED"}

CLASSES = (
    BMDAnimationCopyTrack,
    BMDAnimationCopyState,
    BMD_UL_animation_copy_source,
    BMD_UL_animation_copy_result,
    BMD_OT_animation_copy,
)


def register_properties():
    bpy.types.Scene.bmd_anim_copy_state = PointerProperty(
        type=BMDAnimationCopyState)


def unregister_properties():
    if hasattr(bpy.types.Scene, "bmd_anim_copy_state"):
        del bpy.types.Scene.bmd_anim_copy_state
