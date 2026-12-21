"""Create Blender data from a parsed J3D model."""

import base64
import hashlib
import json
import os
import uuid
import zlib

import bpy
import numpy as np
from mathutils import Matrix

from . import blender_common as bc
from . import blender_mat
from . import bti_import
from . import gmx_import
from . import gtx_import
from . import bmd_metadata
from .j3d import gx_texture as gx
from .j3d import material as mat3
from .j3d import model as j3d
from .j3d.common import J3DError


def _warn(warn, message):
    if warn is not None:
        warn(message)
    else:
        print(f"[BMD] {message}")


def import_bmd(context, filepath, scale=0.01, bone_axis="X", import_textures=True,
               report=None, texc_dir=None, gtx_path=None, import_meshes=True,
               import_shaders=True, texc_gtx_path=None, gmx_path=None):
    with open(filepath, "rb") as f:
        raw = f.read()
    bmd = j3d.parse(raw)
    base = os.path.splitext(os.path.basename(filepath))[0]

    def warn(message):
        if report:
            report({"WARNING"}, message)
        else:
            print(f"[BMD] {message}")

    missing_external = []
    profile = bc.detect_bmd_profile(bmd, filepath if import_textures else None)
    if import_textures and any(t.external for t in bmd.textures):
        bti_textures, gtx_textures = bti_import.classify_bmd_textures(
            bmd.textures, filepath, texc_dir)
        for texture in bti_textures:
            texture.external = True
            texture.external_gtx = False
        if gtx_textures:
            missing_external.extend(
                gtx_import.load_for_bmd(bmd, filepath, gtx_path))
        if bti_textures:
            missing_external.extend(
                bti_import.load_for_bmd(bmd, filepath, texc_dir,
                                        texc_gtx_path))

    if import_textures:
        for texture in bmd.textures:
            bc.ensure_texture_format_settings(texture, profile=profile)

    coll = bpy.data.collections.new(base) if import_meshes else None
    if coll is not None:
        context.scene.collection.children.link(coll)

    if import_textures:
        images = _create_images(bmd, base, uuid.uuid4().hex)
    else:
        images = {}
    if not import_meshes and not import_shaders:
        if report:
            report({"INFO"},
                   f"Imported {base}: {len(images)} textures "
                   "(meshes and materials skipped)")
        return None
    folder = bc.imported_bmd_folder(filepath)
    materials = [_create_material(bmd, i, m, images, warn, scale,
                                  import_shaders=import_shaders,
                                  build_preview=not import_meshes)
                 for i, m in enumerate(bmd.materials)]

    if not import_meshes:
        _ensure_tev_graphs(materials)
        if report:
            report({"INFO"},
                   f"Imported {base}: {len(materials)} materials, "
                   f"{len(images)} textures (meshes skipped)")
        return None

    arm_obj = _create_armature(context, coll, bmd, base, scale, bone_axis)
    archive_dir = bc.imported_bmd_archive_dir(filepath)
    if import_textures:
        gtx_dir = bti_import.used_bmd_gtx_directory(
            bmd.textures, gtx_path, filepath)
        bti_dir, bti_gtx_dir = bti_import.used_import_directories(
            bmd.textures, texc_dir, texc_gtx_path)
    else:
        bti_dir = bti_gtx_dir = gtx_dir = ""

    gmx_source = None
    gmx_dir = ""
    meshes = None
    try:
        gmx_source = gmx_import.find_gmx_file(filepath, gmx_path)
    except (OSError, J3DError):
        gmx_source = None
    if gmx_source is not None:
        try:
            meshes = gmx_import.extract_meshes(bmd, gmx_source)
        except (OSError, J3DError) as exc:
            warn(f"GMX geometry could not be used "
                 f"({os.path.basename(str(gmx_source))}): {exc}; "
                 "using BMD geometry")
            meshes = None
        else:
            gmx_dir = os.path.dirname(os.path.abspath(str(gmx_source)))
            if profile != "WiiU":
                profile = "WiiU"
    if meshes is None:
        meshes = j3d.extract_meshes(bmd)
    merged = j3d.merge_meshes(bmd, meshes)

    bc.store_bmd_model_metadata(
        arm_obj, profile=profile,
        material_version=getattr(bmd, "material_version", "MAT3"),
        folder=folder, archive_dir=archive_dir, bti_dir=bti_dir,
        bti_gtx_dir=bti_gtx_dir, gtx_dir=gtx_dir, gmx_dir=gmx_dir)
    bone_names = [b for b in arm_obj["bmd_bone_names"]]

    if merged is not None:
        _create_mesh_object(
            coll, arm_obj, bone_names, bmd, merged, materials,
            base, scale, warn)
        mesh_count = 1
    else:
        mesh_count = 0

    # keep the raw model data that is not editable in Blender
    # texture order matters in-game (texture animations switch textures by index)
    # The texture list is the exported TEX1 order and the UI for replacing /
    # re-ordering textures; materials reference textures by key, not by index.
    arm_obj["bmd_texture_loading"] = True
    try:
        slots = arm_obj.bmd_texture_list
        for texture in bmd.textures:
            slot = slots.add()
            slot.key = texture.key
            slot.name = texture.name
            slot.image = images.get(texture.key)
            apply_slot_sampler(slot, texture)
    finally:
        if "bmd_texture_loading" in arm_obj:
            del arm_obj["bmd_texture_loading"]
    bc.sync_texture_legacy(arm_obj)
    arm_obj["bmd_source"] = os.path.abspath(filepath)
    arm_obj["bmd_vtx_formats"] = json.dumps({str(a): [c, t, f] for a, c, t, f in bmd.vtx_formats})
    if hasattr(arm_obj, "bmd_vtx"):
        bc.apply_vertex_formats(arm_obj, bmd.vtx_formats)
    arm_obj["bmd_inf_flags"] = int(bmd.inf_flags)
    arm_obj["bmd_sub_version"] = bmd.sub_version.hex()
    arm_obj["bmd_scale"] = float(scale)
    arm_obj["bmd_bone_axis"] = bone_axis

    # Preview texGen depends on the model's bmd_settings folder (bmwr uses
    # the PostTexMtx path), so build imported preview nodes once the model
    # owner exists and the texture list and scale are in place.
    if import_shaders:
        for material in materials:
            if not blender_mat.refresh_material_preview(material):
                _warn(warn, f"Material '{material.name}': preview nodes "
                            "could not be built")
    _ensure_tev_graphs(materials)
    if report:
        report({"INFO"}, f"Imported {base}: {len(bmd.joints)} joints, {mesh_count} mesh"
                         f"{'' if mesh_count == 1 else 'es'}, {len(bmd.materials)} materials, "
                         f"{len(bmd.textures)} textures")
        if missing_external:
            report({"WARNING"},
                   f"{len(missing_external)} external texture(s) not found, using "
                   f"placeholders: {', '.join(missing_external)}")
    return arm_obj


# --------------------------------------------------------------------------
# textures & materials
# --------------------------------------------------------------------------

def _texture_signature(t):
    """Pixel identity of a texture (format, mips, palette, payload).

    The sampler state lives on the texture slot, so it must not split images:
    two entries that share pixels and only differ in wrap are one image.
    """
    external = bool(t.external or getattr(t, "external_gtx", False))
    bti_external = bool(t.external)
    gtx_backed = bool(getattr(t, "external_gtx", False)) and not bti_external
    header = (
        external,
        int(t.format), int(t.mip_count),
        int(t.pal_enabled), int(t.pal_format), int(t.pal_count),
        tuple(int(v) for v in (t.external_size or ())),
    )
    digest = hashlib.sha1()
    digest.update(repr(header).encode("utf-8", "surrogatepass"))
    if t.raw_palette:
        # Indexed formats: the same indices with another TLUT are another image.
        digest.update(bytes(t.raw_palette))

    if bti_external:
        # External BTI pixels live in a .bti file.  Identity is the BMD header
        # (name/format/size/sampling), not the currently resolved pixels:
        # the same external texture may be loaded from a .bti or still be a
        # placeholder when another model is imported.
        digest.update(b"placeholder")

        if t.external_size:
            width, height = t.external_size
        elif t.rgba is not None:
            height, width = t.rgba.shape[:2]
        else:
            width = height = 0

        digest.update(f"{width}x{height}".encode("ascii"))
    elif gtx_backed and t.rgba is not None:
        # BMD textures stored in a .bmd.gtx have their pixels inside that
        # sidecar; different textures with the same name/format/size must not
        # be merged into one Blender image.
        if getattr(t, "rgba_float", None) is not None:
            digest.update(np.ascontiguousarray(
                t.rgba_float, dtype=np.float32).tobytes())
        else:
            digest.update(np.ascontiguousarray(
                t.rgba, dtype=np.uint8).tobytes())
    elif t.raw_data is not None:
        # Hash the original encoded payload instead of the decoded RGBA.  This
        # is exact and much faster for large (e.g. 4K CMPR) textures.
        digest.update(t.raw_data)
    else:
        digest.update(b"placeholder")
        if t.rgba is not None:
            digest.update(f"{t.rgba.shape[1]}x{t.rgba.shape[0]}".encode("ascii"))

    return digest.hexdigest()


def _image_texture_signature(image):
    height, width = image.size[1], image.size[0]
    if width == 0 or height == 0:
        return None
    fmt = gx.NAME_TO_FORMAT.get(str(image.get("bmd_orig_format", "")), None)
    if fmt is None:
        fmt = gx.NAME_TO_FORMAT.get(str(image.bmd.format), None)
    if fmt is None:
        fmt = int(image.get("bmd_raw_fmt", 0))
    external = bool(image.bmd.external) or bool(image.get("bmd_external_gtx", False))
    bti_external = bool(image.bmd.external)
    header = (
        external,
        int(fmt), int(image.bmd.mip_count),
        int(image.get("bmd_pal_en", 0)), int(image.get("bmd_pal_fmt", 0)),
        int(image.get("bmd_pal_count", 0)),
        tuple(int(v) for v in (image.get("bmd_external_size") or ())),
    )
    digest = hashlib.sha1()
    digest.update(repr(header).encode("utf-8", "surrogatepass"))
    raw_pal = image.get("bmd_raw_pal")
    if raw_pal:
        try:
            digest.update(zlib.decompress(base64.b64decode(raw_pal)))
        except Exception:
            pass
    if bti_external:
        digest.update(b"placeholder")
        ext_size = image.get("bmd_external_size")
        if ext_size and len(ext_size) == 2:
            width, height = int(ext_size[0]), int(ext_size[1])
        digest.update(f"{width}x{height}".encode("ascii"))
        return digest.hexdigest()
    raw = image.get("bmd_raw")
    if raw and not image.is_dirty:
        try:
            # Same basis as _texture_signature: the original encoded payload.
            digest.update(zlib.decompress(base64.b64decode(raw)))
            return digest.hexdigest()
        except Exception:
            pass
    if image.get("bmd_float_pixels"):
        buf = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(buf)
        pixels = buf.reshape(height, width, 4)[::-1].astype(np.float32)
        digest.update(np.ascontiguousarray(pixels).tobytes())
        return digest.hexdigest()
    buf = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(buf)
    pixels = buf.reshape(height, width, 4)[::-1]
    pixels *= 255.0
    np.rint(pixels, out=pixels)
    np.clip(pixels, 0, 255, out=pixels)
    digest.update(pixels.astype(np.uint8).tobytes())
    return digest.hexdigest()


def _add_image_key(image, key):
    """Remember every TEX1 key that shares this image's pixel block."""
    if image is None or not key:
        return

    raw = image.get("bmd_keys")
    keys = []

    if raw:
        try:
            keys = list(json.loads(raw))
        except Exception:
            keys = []

    key = str(key)

    if key not in keys:
        keys.append(key)
        image["bmd_keys"] = json.dumps(keys, separators=(",", ":"))


def apply_slot_sampler(slot, texture):
    """Store one TEX1 entry's sampler state on its texture slot."""
    slot.wrap_s = str(int(texture.wrap_s))
    slot.wrap_t = str(int(texture.wrap_t))
    slot.min_filter = str(int(texture.min_filter))
    slot.mag_filter = str(int(texture.mag_filter))
    slot.min_lod = int(texture.min_lod)
    slot.max_lod = int(texture.max_lod)
    slot.max_lod_custom = (
        int(texture.max_lod) != (max(1, int(texture.mip_count)) - 1) * 8)
    slot.lod_bias = int(texture.lod_bias)
    slot["bmd_transparency"] = int(texture.transparency)
    slot["bmd_flags10"] = texture.flags10.hex()
    slot.sampler_ready = True


def apply_texture_metadata(image, texture, path=None, store_sampler=False):
    """Copy parsed J3D texture metadata to a Blender image.

    Only pixel-block data lives here: format, mips, external flag and the raw
    payload.  The GX sampler state (wrap, filters, LOD, bias) belongs to the
    TEX1 entry and is stored on the texture slot, because entries may share
    one image and sample it differently.  *store_sampler* keeps it on the image
    for a standalone ``.bti``, which has no slot.
    """
    bc.ensure_texture_format_settings(texture)
    h, w = texture.rgba.shape[:2]
    image["bmd_name"] = texture.name
    image["bmd_key"] = texture.key
    image["bmd_transparency"] = int(texture.transparency)
    image["bmd_flags10"] = texture.flags10.hex()
    image["bmd_orig_format"] = gx.FORMAT_NAMES.get(texture.format, str(texture.format))
    gx2_format_raw = int(getattr(texture, "gx2_format_raw", 0) or 0)
    gx2_comp_raw = int(getattr(texture, "gx2_comp_map_raw", 0x00010203) or 0)
    image["bmd_gx2_format_raw"] = gx2_format_raw
    image["bmd_gx2_comp_map_raw"] = gx2_comp_raw
    image["bmd_orig_gx2_format"] = bc.gx2_format_key(gx2_format_raw)
    image["bmd_orig_gx2_comp_map"] = bc.gx2_comp_map_key(gx2_comp_raw)
    if getattr(texture, "external_gtx", False):
        image["bmd_external_gtx"] = True
    else:
        image.pop("bmd_external_gtx", None)
    source_path = getattr(texture, "gx2_source_path", None)
    if source_path:
        image["bmd_gtx_source_path"] = os.path.abspath(str(source_path))
        source_index = getattr(texture, "gx2_source_index", None)
        if source_index is not None:
            image["bmd_gtx_source_index"] = int(source_index)
    else:
        image.pop("bmd_gtx_source_path", None)
        image.pop("bmd_gtx_source_index", None)
    if texture.rgba is not None:
        # Fast "unchanged since import" check on export (avoids decoding 4K
        # textures just to compare every pixel).
        image["bmd_pixel_hash"] = hashlib.sha1(
            np.ascontiguousarray(texture.rgba)).hexdigest()
    rgba_float = getattr(texture, "rgba_float", None)
    if rgba_float is not None:
        image["bmd_float_pixels"] = True
        image["bmd_pixel_float_hash"] = hashlib.sha1(
            np.ascontiguousarray(rgba_float, dtype=np.float32).tobytes()
        ).hexdigest()
    else:
        image.pop("bmd_float_pixels", None)
        image.pop("bmd_pixel_float_hash", None)
    # Never keep duplicate pixel buffers in the scene/Blender metadata.
    image.pop("bmd_float64_pixels", None)
    if texture.external or getattr(texture, "external_gtx", False):
        external_size = texture.external_size or (w, h)
        image["bmd_external_size"] = [int(external_size[0]), int(external_size[1])]
    if texture.external_path:
        image["bmd_external_path"] = texture.external_path
    if texture.raw_data is not None:
        image["bmd_raw"] = base64.b64encode(
            zlib.compress(texture.raw_data, 6)).decode("ascii")
        image["bmd_raw_fmt"] = int(texture.format)
        image["bmd_raw_size"] = [int(w), int(h)]
        image["bmd_raw_mips"] = int(texture.mip_count)
        if texture.raw_palette:
            image["bmd_raw_pal"] = base64.b64encode(
                zlib.compress(texture.raw_palette, 6)).decode("ascii")
            image["bmd_pal_fmt"] = int(texture.pal_format)
            image["bmd_pal_count"] = int(texture.pal_count)
        image["bmd_pal_en"] = int(texture.pal_enabled)
    if texture.raw_bti is not None:
        image["bmd_raw_bti"] = base64.b64encode(
            zlib.compress(texture.raw_bti, 6)).decode("ascii")
    raw_bti_stub = getattr(texture, "raw_bti_stub", None)
    if raw_bti_stub and len(raw_bti_stub) == gx.TEXTURE_HEADER_SIZE:
        image["bmd_raw_bti_stub"] = base64.b64encode(
            zlib.compress(bytes(raw_bti_stub), 6)).decode("ascii")
    else:
        image.pop("bmd_raw_bti_stub", None)
    bti_path = getattr(texture, "external_bti_path", None)
    if bti_path:
        image["bmd_bti_path"] = os.path.abspath(str(bti_path))
    else:
        image.pop("bmd_bti_path", None)
    fmt_name = gx.FORMAT_NAMES.get(texture.format, "CMPR")
    try:
        image.bmd.format = (
            fmt_name if fmt_name in {i[0] for i in bc.IMAGE_FORMAT_ITEMS}
            else "CMPR")
        # Older files may still carry this import hint; the real format is now
        # stored in the enum itself.
        image.pop("bmd_format_auto", None)
        image.bmd.key = texture.key
        image.bmd.mip_count = int(texture.mip_count)
        image.bmd.gx2_format = getattr(
            texture, "gx2_format", None) or bc.gx2_format_key(gx2_format_raw)
        image.bmd.gx2_comp_map = getattr(
            texture, "gx2_comp_map", None) or bc.gx2_comp_map_key(gx2_comp_raw)
        image.bmd.external = bool(texture.external)
        # Restore exact imported descriptor values after the format setter
        # applied its automatic channel-map default.
        image["bmd_gx2_format_raw"] = gx2_format_raw
        image["bmd_gx2_comp_map_raw"] = gx2_comp_raw
        if store_sampler:
            image["bmd_wrap_s"] = int(texture.wrap_s)
            image["bmd_wrap_t"] = int(texture.wrap_t)
            image["bmd_min_filter"] = int(texture.min_filter)
            image["bmd_mag_filter"] = int(texture.mag_filter)
            image["bmd_min_lod"] = int(texture.min_lod)
            image["bmd_max_lod"] = int(texture.max_lod)
            image["bmd_lod_bias"] = int(texture.lod_bias)
            image.bmd.wrap_s = str(int(texture.wrap_s))
            image.bmd.wrap_t = str(int(texture.wrap_t))
            image.bmd.min_filter = str(int(texture.min_filter))
            image.bmd.mag_filter = str(int(texture.mag_filter))
            image.bmd.min_lod = int(texture.min_lod)
            image.bmd.max_lod = int(texture.max_lod)
            image.bmd.max_lod_custom = (
                int(texture.max_lod)
                != (max(1, int(texture.mip_count)) - 1) * 8)
            image.bmd.lod_bias = int(texture.lod_bias)
    except Exception:
        pass

    _add_image_key(image, texture.key)


def create_texture_image(texture, name=None, path=None, store_sampler=False):
    """Create a packed Blender image from a parsed J3D texture."""
    rgba_float = getattr(texture, "rgba_float", None)
    if rgba_float is not None:
        height, width = rgba_float.shape[:2]
        image = bpy.data.images.new(
            name or texture.key, width, height, alpha=True,
            float_buffer=True)
    else:
        height, width = texture.rgba.shape[:2]
        image = bpy.data.images.new(name or texture.key, width, height,
                                    alpha=True)
    if int(texture.format) in gx.DATA_FORMATS:
        # I4/I8 are intensity masks used raw by the TEV; keep the sampled
        # value equal to the stored byte instead of sRGB decoding it.  Set the
        # colours space before the pixels: changing it afterwards makes
        # Blender regenerate the generated image and drop the buffer.
        try:
            image.colorspace_settings.name = "Non-Color"
        except Exception:
            pass

    if rgba_float is not None:
        pixels = np.ascontiguousarray(
            rgba_float[::-1], dtype=np.float32).reshape(-1)
    else:
        pixels = (texture.rgba[::-1].astype(np.float32) / 255.0).reshape(-1)
    image.pixels.foreach_set(pixels)

    try:
        image.alpha_mode = "STRAIGHT"
    except Exception:
        pass

    apply_texture_metadata(image, texture, path=path,
                           store_sampler=store_sampler)

    try:
        image.pack()
    except Exception:
        pass

    image.use_fake_user = True
    return image


def _create_images(bmd, base, import_id):
    images = {}
    candidates = {}
    for image in bpy.data.images:
        name = image.get("bmd_name")
        if (not name or not image.get("bmd_key")
                or image.get("bmd_import_id") == import_id):
            continue
        candidates.setdefault(str(name), []).append(image)
    candidate_signatures = {}

    def reusable(t, signature):
        same_name = candidates.get(t.name)
        if not same_name:
            return None
        for image in same_name:
            key = image.name
            if key not in candidate_signatures:
                candidate_signatures[key] = _image_texture_signature(image)
            if candidate_signatures[key] == signature:
                return image
        return None

    # Two TEX1 entries may point at one pixel block.  The sampler state lives on
    # the texture slot now, so they share one image; only a different palette
    # changes the decoded pixels and forces a second datablock.
    shared_images = {}

    for t in bmd.textures:
        block = getattr(t, "data_block", None) if not t.external else None
        signature = _texture_signature(t)

        if block is not None:
            image = shared_images.get((block, bytes(t.raw_palette or b"")))
            if image is not None:
                # Same pixels and palette under another index.
                images[t.key] = image
                _add_image_key(image, t.key)
                continue

        existing = reusable(t, signature)
        if existing is not None:
            apply_texture_metadata(existing, t)
            images[t.key] = existing

            if block is not None:
                shared_images[(block, bytes(t.raw_palette or b""))] = existing
            continue

        img = create_texture_image(t, name=t.key)
        img["bmd_import_id"] = import_id
        images[t.key] = img

        if block is not None:
            shared_images[(block, bytes(t.raw_palette or b""))] = img

    return images


def _get_json_material(bmd_mat):
    return json.dumps(bmd_mat, separators=(",", ":"))


def _create_material(bmd, index, m, images, warn=None, scale=0.01,
                     import_shaders=True, build_preview=True):
    name = bmd.material_names[index] if index < len(bmd.material_names) else f"material{index}"
    mat = bpy.data.materials.new(name)
    mat.use_fake_user = True
    if not import_shaders:
        # Import Shaders off: a plain Blender material with standard Image
        # Texture nodes; no MAT3 metadata or other shader data is imported.
        try:
            blender_mat.build_standard_material_nodes(mat, m, images)
        except Exception as exc:
            _warn(warn, f"Material '{name}': preview nodes could not be built: {exc}")
        return mat
    mat["bmd_name"] = name
    mat[bc.MATERIAL_LAST_NAME_PROP] = str(mat.name)
    key_to_index = {t.key: i for i, t in enumerate(bmd.textures)}
    mat["bmd_texture_slots"] = json.dumps(
        [key_to_index.get(key) if key else None
         for key in m.get("texNames", [])], separators=(",", ":"))
    mat.use_backface_culling = (m.get("cull") in (2, 3))
    try:
        mat.bmd.frontface_culling = (m.get("cull") in (1, 3))
    except Exception:
        pass
    blender_mat.sync_blend_properties(mat, m)
    blender_mat.sync_alpha_compare_properties(mat, m)
    blender_mat.sync_depth_properties(mat, m)
    blender_mat.sync_dither_properties(mat, m)
    blender_mat.sync_fog_properties(mat, m)
    blender_mat.sync_color_channel_properties(mat, m)
    blender_mat.sync_ambient_properties(mat, m)
    blender_mat.sync_light_properties(mat, m)
    blender_mat.sync_indirect_properties(mat, m)
    mat["bmd_material"] = _get_json_material(m)
    blender_mat.capture_shader_defaults(mat)
    if build_preview:
        try:
            samplers = {texture.key: {
                "wrap_s": int(texture.wrap_s),
                "wrap_t": int(texture.wrap_t),
                "mag_filter": int(texture.mag_filter),
            } for texture in bmd.textures}
            blender_mat.build_import_nodes(mat, m, images, scale,
                                           samplers=samplers)
        except Exception as exc:  # node API differences must never break the import
            _warn(warn, f"Material '{name}': preview nodes could not be built: {exc}")

    return mat


def _ensure_tev_graphs(materials):
    """Create the editable TEV graph for every imported BMD material."""
    if not materials:
        return
    try:
        from . import tev_graph
    except Exception:
        return
    for material in materials:
        try:
            tev_graph.rebuild_material_graphs(material)
        except Exception:
            continue


# --------------------------------------------------------------------------
# armature
# --------------------------------------------------------------------------

def _unique_names(joints):
    seen, out = set(), []
    for i, j in enumerate(joints):
        n = j.name or f"joint{i}"
        if n in seen:
            n = f"{n}.{i}"
        seen.add(n)
        out.append(n)
    return out


def _create_armature(context, coll, bmd, base, scale, bone_axis):
    joints = bmd.joints
    names = _unique_names(joints)
    arm = bpy.data.armatures.new(base)
    obj = bpy.data.objects.new(f"{base}_bmd", arm)
    coll.objects.link(obj)
    obj.show_in_front = True

    fix = bc.R_FIX if bone_axis == "X" else np.eye(4)
    rest = []  # bone matrices in Blender armature space
    for i, j in enumerate(joints):
        W = bc.C @ bmd.world[i] @ bc.C_INV
        W[:3, 3] *= scale
        rest.append(bc.orthonormalize(W) @ fix)

    heads = [r[:3, 3] for r in rest]
    children = {i: [] for i in range(len(joints))}
    for i, j in enumerate(joints):
        if j.parent >= 0:
            children[j.parent].append(i)
    default_len = 5.0 * scale
    lengths = [0.0] * len(joints)
    for i in range(len(joints)):
        d = [np.linalg.norm(heads[c] - heads[i]) for c in children[i]]
        d = [x for x in d if x > 1e-6]
        lengths[i] = min(d) if d else 0.0
    for i in range(len(joints)):
        if lengths[i] <= 0:
            p = joints[i].parent
            lengths[i] = max(lengths[p] * 0.5, default_len * 0.2) if p >= 0 and lengths[p] > 0 else default_len
        lengths[i] = max(lengths[i], default_len * 0.2)

    view_layer = context.view_layer
    prev_active = view_layer.objects.active
    for o in view_layer.objects:
        o.select_set(False)
    view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = []
    for i, j in enumerate(joints):
        eb = arm.edit_bones.new(names[i])
        eb.head = (0.0, 0.0, 0.0)
        eb.tail = (0.0, float(lengths[i]), 0.0)
        eb.matrix = Matrix(rest[i].tolist())
        ebones.append(eb)
    for i, j in enumerate(joints):
        if j.parent >= 0:
            ebones[i].parent = ebones[j.parent]
            ebones[i].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    view_layer.objects.active = prev_active

    for i, j in enumerate(joints):
        b = arm.bones[names[i]]
        b["bmd_index"] = i
        b["bmd_parent"] = int(j.parent)
        b["bmd_joint_name"] = j.name
        b["bmd_bone_name"] = names[i]
        b["bmd_kind"] = int(j.kind)
        b["bmd_scale_comp"] = int(j.scale_compensate)
        if bmd.maya and j.scale_compensate and j.parent >= 0:
            # Maya "segment scale compensate": the parent's scale is not inherited
            try:
                b.inherit_scale = "NONE"
            except Exception:
                pass
        b["bmd_local"] = [float(x) for x in (*j.trans, *j.rot, *j.scale)]
        b["bmd_rest"] = [float(x) for x in bc.to_np(b.matrix_local).reshape(-1)]
    obj["bmd_bone_names"] = names
    return obj


# --------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------

def _create_mesh_object(coll, arm_obj, bone_names, bmd, md, materials, base, scale,
                        warn=None):
    shape_name = base
    verts = bc.point_to_blender(md.verts, scale)
    # GX front faces are wound the opposite way to Blender's: flip every triangle and
    # permute the per-corner attributes to match.
    faces = md.faces[:, [0, 2, 1]]
    perm = (np.arange(len(faces))[:, None] * 3 + np.array([0, 2, 1])).reshape(-1)
    md.loop_normals = None if md.loop_normals is None else md.loop_normals[perm]
    md.loop_normal_indices = (
        None if md.loop_normal_indices is None
        else md.loop_normal_indices[perm])
    md.loop_colors = [None if c is None else c[perm] for c in md.loop_colors]
    md.loop_uvs = [None if u is None else u[perm] for u in md.loop_uvs]
    me = bpy.data.meshes.new(shape_name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    n_loops = len(faces) * 3

    # smooth shading so custom normals take effect
    try:
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    except Exception:
        pass

    for t in range(8):
        uv = md.loop_uvs[t]
        if uv is None:
            continue
        layer = me.uv_layers.new(name=f"UV{t}")
        a = uv.astype(np.float32).copy()
        a[:, 1] = 1.0 - a[:, 1]
        layer.data.foreach_set("uv", a.reshape(-1))
    for c in range(2):
        col = md.loop_colors[c]
        if col is None:
            continue
        attr = me.color_attributes.new(name=f"Col{c}", type="FLOAT_COLOR", domain="CORNER")
        attr.data.foreach_set("color", col.astype(np.float32).reshape(-1))

    if md.loop_normals is not None:
        n = bc.point_to_blender(md.loop_normals, 1.0)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1
        try:
            me.normals_split_custom_set((n / ln).tolist())
        except Exception as exc:
            _warn(warn, f"Mesh '{shape_name}': custom normals failed: {exc}")

    if md.loop_normal_indices is not None and len(md.loop_normal_indices) == n_loops:
        normal_count = len(bmd.arrays.get(j3d.VA_NRM, ()))
        try:
            bmd_metadata.write_metadata(
                me, md.loop_normal_indices, normal_count, source="import",
                position_offset=0, vertex_order=True)
        except ValueError as exc:
            _warn(warn, f"Mesh '{shape_name}': could not store normal metadata: {exc}")

    # Keep the original material indices.  The exporter groups faces by the
    # source shape node, so one material slot per source material is enough.
    for mat in materials:
        me.materials.append(mat)
    if md.face_material is not None and len(md.face_material):
        me.polygons.foreach_set("material_index", md.face_material.astype(np.int32))

    obj = bpy.data.objects.new(shape_name, me)
    coll.objects.link(obj)
    # The single mesh keeps the source node number on each face.  The small table
    # below is only used to restore the shape/joint/material grouping on export.
    attr = me.attributes.new("bmd_node", "INT", "FACE")
    attr.data.foreach_set("value", md.face_node.astype(np.int32))
    obj["bmd_shape_nodes"] = json.dumps(
        [[int(j), int(m), int(s), i,
          int(bmd.shapes[s].matrix_type) if 0 <= s < len(bmd.shapes) else 0]
         for i, (j, m, s) in enumerate(bmd.shape_nodes)])
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj

    groups = {}
    for set_idx, infl in enumerate(md.influence_sets):
        verts_idx = np.nonzero(md.vert_influence == set_idx)[0].tolist()
        if not verts_idx:
            continue
        for joint, weight in infl:
            if joint >= len(bone_names):
                continue
            vg = groups.get(joint)
            if vg is None:
                vg = obj.vertex_groups.new(name=bone_names[joint])
                groups[joint] = vg
            vg.add(verts_idx, float(weight), "REPLACE")
    return obj
