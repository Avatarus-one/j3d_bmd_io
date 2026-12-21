"""Blender-side export of standalone J3D textures (.bti)."""

from __future__ import annotations

import base64
import hashlib
import os
import zlib

import bpy
import numpy as np

from . import blender_common as bc
from .bmd_export import ExportError, texture_from_image
from .j3d import bti as bti_writer
from .j3d import gx2_texture as gx2
from .j3d import gx_texture as gx
from .j3d.common import J3DError


def _bti_filename(name):
    """Texture name -> safe ``.bti`` file name (case preserved)."""
    safe = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in str(name))
    safe = safe.strip().rstrip(".")
    return (safe or "texture") + ".bti"


def _image_external(image):
    """Whether *image* is an external BMD texture, without creating ``bmd``."""
    if image is None:
        return False

    if "bmd" not in image and not any(
            str(key).startswith("bmd_") for key in image.keys()):
        return False

    try:
        return bool(image.bmd.external)
    except Exception:
        return False


def scene_bti_groups(external_only=True):
    """Group the scene's textures by imported BMD/model.

    With *external_only* (the historical behaviour) only textures whose data
    lives outside the BMD are listed; otherwise every texture of the models is
    returned.
    """
    models = [obj for obj in bpy.data.objects
              if obj.type == "ARMATURE" and ("bmd_textures" in obj
                                             or len(obj.bmd_texture_list))]
    models.sort(key=lambda arm: arm.name)

    groups = []
    seen_by_arm = {}
    for arm in models:
        group = {
            "label": arm.name,
            "arm": arm,
            "images": [],
        }
        seen = set()
        seen_by_arm[arm] = seen
        groups.append(group)
        for slot in bc.ensure_texture_list(arm):
            image = slot.image
            if image is None and slot.key:
                image = bc.image_by_key(slot.key)
            if image is None or image.name in seen:
                continue
            if external_only and not _image_external(image):
                continue
            seen.add(image.name)
            group["images"].append(image)

    groups = [group for group in groups if group["images"]]
    return groups


def _export_model_arms():
    models = [obj for obj in bpy.data.objects
              if obj.type == "ARMATURE" and ("bmd_textures" in obj
                                             or len(obj.bmd_texture_list))]
    models.sort(key=lambda arm: arm.name)
    return models


def has_exportable_textures():
    """True when the Export Textures dialog would list at least one texture.

    Read-only (safe from operator poll and menu/panel drawing): only external
    textures are exported here for any profile.
    """
    for arm in _export_model_arms():
        slots = bc.texture_list(arm)
        if len(slots):
            seen = set()
            for slot in slots:
                image = slot.image
                if image is None and slot.key:
                    image = bc.image_by_key(slot.key)
                if image is None or image.name in seen:
                    continue
                if not _image_external(image):
                    continue
                seen.add(image.name)
                return True
            continue
        for key in arm.get("bmd_texture_keys", []) or ():
            image = bc.image_by_key(str(key))
            if image is None:
                continue
            if not _image_external(image):
                continue
            return True
    return False


def scene_bti_export_groups():
    """Group scene textures for the export dialog using each model's target.

    Only external textures are listed for every profile; the model's internal
    textures are exported as the ``.bmd.gtx`` sidecar together with the BMD.
    """
    models = _export_model_arms()

    groups = []
    for arm in models:
        profile = _normalize_profile(bc.bmd_profile_value(arm))
        group = {
            "label": arm.name,
            "arm": arm,
            "images": [],
            "profile": profile,
        }
        seen = set()
        for slot in bc.ensure_texture_list(arm):
            image = slot.image
            if image is None and slot.key:
                image = bc.image_by_key(slot.key)
            if image is None or image.name in seen:
                continue
            if not _image_external(image):
                continue
            seen.add(image.name)
            group["images"].append(image)
        groups.append(group)

    groups = [group for group in groups if group["images"]]
    return groups


def _image_signature(image):
    """Content signature used to deduplicate same-named textures."""
    w, h = image.size
    if w == 0 or h == 0:
        return None
    buf = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(buf)
    if image.get("bmd_float_pixels"):
        pixels = np.ascontiguousarray(buf, dtype=np.float32)
        pixel_bytes = pixels.tobytes()
    else:
        pixels = np.clip(np.rint(buf * 255.0), 0, 255).astype(np.uint8)
        pixel_bytes = pixels.tobytes()
    props = image.bmd
    sampler = bc.sampler_for_image(image)
    header = (
        int(w), int(h), str(props.format), int(props.mip_count),
        bool(image.get("bmd_float_pixels")),
        image.get("bmd_orig_format"),
        int(sampler.get("wrap_s", 1)), int(sampler.get("wrap_t", 1)),
        int(sampler.get("min_filter", 1)), int(sampler.get("mag_filter", 1)),
        int(sampler.get("min_lod", 0)), sampler.get("flags10"),
        tuple(int(v) for v in (image.get("bmd_external_size") or ())),
    )
    digest = hashlib.sha1()
    digest.update(str(header).encode("utf-8", "surrogatepass"))
    digest.update(pixel_bytes)
    return digest.hexdigest()


def _source_identity_path(image):
    """Per-texture source path used for deduplication.

    A ``.bmd.gtx`` sidecar contains all textures of a model, so it is not a
    unique source for one image and must not collapse them into one export.
    """
    path = image.get("bmd_external_path")
    if not path:
        return None
    if str(path).casefold().endswith(".bmd.gtx"):
        return None
    return path


def _read_bytes(path):
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def _normalize_profile(profile):
    return "WiiU" if str(profile) == "WiiU" else "GC"


def _image_gtx_mip_count(image, texture):
    """Mip levels requested by the image, clamped to its dimensions."""
    requested = max(1, int(getattr(texture, "mip_count", 1) or 1))
    rgba = getattr(texture, "rgba", None)
    if rgba is None:
        return 1
    height, width = rgba.shape[:2]
    return max(1, min(requested, gx2.max_mip_levels(width, height)))


def _load_source_gtx(path, cache):
    key = os.path.normcase(os.path.abspath(str(path)))
    if key in cache:
        return cache[key]
    data = _read_bytes(path)
    textures = None
    if data is not None:
        try:
            textures = gx2.parse_gtx(data, label=str(path))
        except J3DError:
            textures = None
    cache[key] = textures
    return textures


def _texture_gtx_pixels(texture):
    """Pixel data used by GTX encoding (float for high-precision formats)."""
    values = getattr(texture, "rgba_float", None)
    return values if values is not None else texture.rgba


def _decode_gtx_for_compare(gtx_tex, expected):
    if getattr(expected, "dtype", None) is not None and expected.dtype.kind == "f":
        return gx2.decode_gtx_texture_float(gtx_tex, 0)
    return gx2.decode_gtx_texture(gtx_tex, 0)


def _source_gtx_for_image(image, texture, fmt, comp, mip_count, cache):
    """Original GTX entry if the image is still identical to it.

    Preserving the source descriptor/image/mipmap payloads keeps the original
    tiling, swizzle, hardware registers, lossy base blocks and mip levels when
    the user did not edit the texture. Edited/new textures are re-encoded.
    """
    if cache is None or texture.rgba is None:
        return None
    pixels = _texture_gtx_pixels(texture)
    float_pixels = getattr(texture, "rgba_float", None)
    if float_pixels is not None:
        stored_hash = image.get("bmd_pixel_float_hash")
        if not stored_hash:
            return None
        try:
            current_hash = hashlib.sha1(np.ascontiguousarray(
                float_pixels, dtype=np.float32).tobytes()).hexdigest()
        except Exception:
            return None
    else:
        stored_hash = image.get("bmd_pixel_hash")
        if not stored_hash:
            return None
        try:
            current_hash = hashlib.sha1(
                np.ascontiguousarray(pixels, dtype=np.uint8)).hexdigest()
        except Exception:
            return None
    if str(stored_hash) != current_hash:
        return None
    width = int(pixels.shape[1])
    height = int(pixels.shape[0])
    for source in _source_gtx_entries(image, cache):
        if (int(source.width) != width or int(source.height) != height
                or int(source.format) != int(fmt)
                or int(source.comp_map) != int(comp)
                or max(1, int(source.mip_levels)) != int(mip_count)):
            continue
        try:
            if float_pixels is not None:
                base = gx2.decode_gtx_texture_float(source, 0).astype(np.float32)
            else:
                base = gx2.decode_gtx_texture(source, 0)
        except J3DError:
            continue
        if base.shape == pixels.shape and np.array_equal(base, pixels):
            return source
    return None


def _source_gtx_entries(image, cache):
    """Candidate original GTX entries for *image* (source path + fallback)."""
    if cache is None:
        return []
    candidates = []
    for prop in ("bmd_gtx_source_path", "bmd_external_path"):
        path = image.get(prop)
        if not path or not str(path).casefold().endswith(".gtx"):
            continue
        absolute = os.path.abspath(str(path))
        if absolute not in candidates:
            candidates.append(absolute)
    try:
        index = int(image.get("bmd_gtx_source_index", 0) or 0)
    except (TypeError, ValueError):
        index = 0
    entries = []
    for path in candidates:
        if not os.path.isfile(path):
            continue
        textures = _load_source_gtx(path, cache)
        if textures and 0 <= index < len(textures):
            entries.append(textures[index])
    return entries


def _source_gtx_or_layout(image, texture, fmt, comp, mip_count, cache):
    """Return ``(raw_source, layout)`` for an image.

    ``raw_source`` is used only when the pixels are still identical to the
    imported GTX. Otherwise the original descriptor geometry is reused as a
    template (when the source entry is available) and a fresh GX2 layout with
    recomputed hardware registers is calculated if needed.
    """
    raw_source = _source_gtx_for_image(
        image, texture, fmt, comp, mip_count, cache)
    if raw_source is not None:
        return raw_source, None
    pixels = _texture_gtx_pixels(texture)
    width = int(pixels.shape[1])
    height = int(pixels.shape[0])
    for template in _source_gtx_entries(image, cache):
        if (int(template.width) == width
                and int(template.height) == height
                and int(template.format) == int(fmt)
                and max(1, int(template.mip_levels)) == int(mip_count)):
            layout = gx2.layout_from_gtx_texture(template, comp_map=comp)
            if layout is not None:
                return None, layout
            break
    template = next(iter(_source_gtx_entries(image, cache)), None)
    if template is not None:
        preferred = int(template.tile_mode)
        if preferred not in (1, 2, 3, 4, 16):
            preferred = 4
        same_base = (int(template.width) == width
                     and int(template.height) == height
                     and int(template.format) == int(fmt))
        try:
            layout = gx2.calc_gtx_layout(
                width, height, fmt, mip_count, tile_mode=preferred,
                swizzle=(template.swizzle
                         if same_base
                         and preferred == int(template.tile_mode)
                         else None),
                alignment=(max(1, int(template.alignment))
                           if int(template.alignment or 0) > 0 else None),
                comp_map=comp)
            return None, layout
        except J3DError:
            pass
    layout = gx2.calc_gtx_layout(
        width, height, fmt, mip_count, comp_map=comp)
    return None, layout


_STUB_COMPARE_FIELDS = (
    "format", "transparency", "width", "height", "wrap_s", "wrap_t",
    "pal_enabled", "pal_format", "pal_count", "min_filter", "mag_filter",
    "min_lod", "max_lod", "mip_count", "flags10", "unknown", "lod_bias",
)

# Fields that must still match the image before the original 32-byte TPHD
# stub header is reused verbatim.  Mip/LOD hints in a header-only stub can
# legitimately differ from the GTX sidecar's mip chain.
_STUB_REUSE_FIELDS = (
    "format", "transparency", "width", "height", "wrap_s", "wrap_t",
    "pal_enabled", "pal_format", "pal_count", "min_filter", "mag_filter",
    "min_lod", "lod_bias",
)


def _stub_payload_for_image(image, texture):
    """Generate the external .bti stub, preserving the original TPHD header.

    Real TPHD stubs are 32-byte headers whose mip_count/max_lod can differ
    from the GTX sidecar (often 1/0).  Reusing the imported stub verbatim
    keeps those fields and makes unchanged exports byte-identical.
    """
    generated = bti_writer.build_bti_stub(texture)
    raw = image.get("bmd_raw_bti_stub")
    if not raw:
        return generated
    try:
        original = zlib.decompress(base64.b64decode(raw))
    except Exception:
        return generated
    if len(original) != gx.TEXTURE_HEADER_SIZE:
        return generated
    try:
        old = gx.unpack_texture_header(original, 0)
        new = gx.unpack_texture_header(generated, 0)
    except Exception:
        return generated
    if old.data_offset not in (0, gx.TEXTURE_HEADER_SIZE):
        return generated
    if all(getattr(old, field) == getattr(new, field)
           for field in _STUB_REUSE_FIELDS):
        return bytes(original)
    return generated


def _stub_matches(existing, generated):
    """Whether an existing .bti is already the matching TPHD stub."""
    if existing == generated:
        return True
    if len(existing) != gx.TEXTURE_HEADER_SIZE:
        return False
    try:
        old = gx.unpack_texture_header(existing, 0)
        new = gx.unpack_texture_header(generated, 0)
    except Exception:
        return False
    if old.data_offset not in (0, gx.TEXTURE_HEADER_SIZE):
        return False
    return all(getattr(old, field) == getattr(new, field)
               for field in _STUB_COMPARE_FIELDS)


def _gtx_mip_data_matches(old_tex, new_tex, mip_count):
    """Whether the mipmap payloads describe the same levels."""
    if int(mip_count) <= 1:
        return True
    if old_tex is None or new_tex is None:
        return False
    if (max(1, int(old_tex.mip_levels)) != int(mip_count)
            or max(1, int(new_tex.mip_levels)) != int(mip_count)):
        return False
    if not old_tex.mipmaps or len(old_tex.mipmaps) < int(old_tex.mipmap_size):
        return False
    return (int(old_tex.mipmap_size) == int(new_tex.mipmap_size)
            and int(old_tex.tile_mode) == int(new_tex.tile_mode)
            and int(old_tex.swizzle) == int(new_tex.swizzle)
            and int(old_tex.alignment) == int(new_tex.alignment)
            and int(old_tex.pitch) == int(new_tex.pitch)
            and list(old_tex.mip_level_offset[:13])
            == list(new_tex.mip_level_offset[:13])
            and bytes(old_tex.mipmaps) == bytes(new_tex.mipmaps))


def _gtx_matches(existing, generated, expected_rgba, expected_format=None,
                 expected_comp=None, expected_mips=1):
    """Whether an existing .bti.gtx holds the same pixels as the image.

    Real TPHD sidecars use compressed/tiled GX2 surfaces while the exporter
    writes linear surfaces of the format selected in the image settings, so
    byte equality cannot be used to tell whether the texture was modified.
    """
    if existing == generated:
        return True
    try:
        textures = gx2.parse_gtx(existing, label="existing GTX")
    except J3DError:
        return False
    if len(textures) != 1:
        return False
    tex = textures[0]
    if (expected_format is not None
            and int(tex.format) != int(expected_format)):
        return False
    if expected_comp is not None and int(tex.comp_map) != int(expected_comp):
        return False
    expected_mips = max(1, int(expected_mips))
    height, width = expected_rgba.shape[:2]
    if (int(tex.width) != int(width) or int(tex.height) != int(height)
            or max(1, int(tex.mip_levels)) != expected_mips):
        return False
    try:
        decoded = _decode_gtx_for_compare(tex, expected_rgba)
    except J3DError:
        return False
    if decoded.shape != expected_rgba.shape:
        return False
    generated_tex = None
    try:
        generated_tex = gx2.parse_gtx(generated, label="generated GTX")[0]
    except (J3DError, IndexError):
        generated_tex = None
    if np.array_equal(decoded, expected_rgba):
        return _gtx_mip_data_matches(tex, generated_tex, expected_mips)
    # Lossy formats (BC1/BC2/...) may not round-trip the decoded pixels
    # byte-for-byte; a file matching our deterministic encoded output is
    # still up to date.
    if generated_tex is None:
        return False
    try:
        generated_decoded = _decode_gtx_for_compare(generated_tex, expected_rgba)
    except J3DError:
        return False
    return (generated_decoded.shape == decoded.shape
            and np.array_equal(decoded, generated_decoded)
            and _gtx_mip_data_matches(tex, generated_tex, expected_mips))


def bti_export_plan(images, directory, with_payload=True,
                    seen_target=None, seen_source=None,
                    profile="GC", gtx_directory=None):
    """Describe what the texture exporter will do for each image.

    Statuses: ``new``, ``update``, ``unchanged``, ``conflict``, ``error`` and
    ``no_folder``.  Duplicate instances of the same texture (same source file
    or identical content) receive the owner's status and identity; only the
    owner is written.  With profile ``WiiU`` the BTI payload is a 32-byte stub
    and the pixels are written as a ``.bti.gtx`` sidecar in *gtx_directory*.
    """
    if seen_target is None:
        seen_target = {}
    if seen_source is None:
        seen_source = {}
    profile = _normalize_profile(profile)
    wiiu = profile == "WiiU"
    plan = []
    directory = os.path.abspath(directory) if directory else ""
    gtx_directory = os.path.abspath(gtx_directory) if gtx_directory else ""
    signatures = {}
    source_cache = {}
    for image in images:
        name = bc.clean_texture_name(image)
        filename = _bti_filename(name)
        source = _source_identity_path(image)
        source_key = os.path.normcase(os.path.abspath(source)) if source else None
        entry = {
            "image": image,
            "name": name,
            "filename": filename,
            "path": None,
            "status": "error",
            "error": None,
            "payload": None,
            "source": source_key,
            "signature": None,
            "identity": None,
            "owner": True,
            "profile": profile,
            "gtx_filename": filename + ".gtx" if wiiu else None,
            "gtx_path": None,
            "gtx_payload": None,
        }

        signature = signatures.get(image.name)
        if signature is None:
            signature = _image_signature(image)
            signatures[image.name] = signature
        entry["signature"] = signature

        key = filename.casefold()
        previous = seen_target.get(key)
        source_owner = seen_source.get(source_key) if source_key is not None else None

        if source_owner is not None:
            entry["status"] = source_owner["status"]
            entry["identity"] = source_owner["identity"]
            entry["owner"] = False
            plan.append(entry)
            continue
        if previous is not None:
            same_content = signature is not None and previous.get("signature") == signature
            if same_content:
                entry["status"] = previous["status"]
                entry["identity"] = previous["identity"]
                entry["owner"] = False
            else:
                entry["status"] = "conflict"
                entry["owner"] = False
            plan.append(entry)
            continue

        entry["identity"] = (
            ("source", source_key) if source_key is not None
            else ("content", key, signature)
        )

        if not directory or (wiiu and not gtx_directory):
            entry["status"] = "no_folder"
            seen_target[key] = entry
            if source_key is not None:
                seen_source[source_key] = entry
            plan.append(entry)
            continue

        entry["path"] = os.path.join(directory, filename)
        if wiiu:
            entry["gtx_path"] = os.path.join(gtx_directory, filename + ".gtx")
        try:
            t = texture_from_image(image,
                                   sampler=bc.sampler_for_image(image))
        except (ExportError, J3DError) as exc:
            entry["error"] = str(exc)
            seen_target[key] = entry
            if source_key is not None:
                seen_source[source_key] = entry
            plan.append(entry)
            continue
        if wiiu:
            if (not with_payload and not os.path.isfile(entry["path"])
                    and not os.path.isfile(entry["gtx_path"])):
                entry["status"] = "new"
                seen_target[key] = entry
                if source_key is not None:
                    seen_source[source_key] = entry
                plan.append(entry)
                continue
            try:
                stub_payload = _stub_payload_for_image(image, t)
                fmt, comp = _image_gx2_settings(image, t)
                mips = _image_gtx_mip_count(image, t)
                source, layout = _source_gtx_or_layout(
                    image, t, fmt, comp, mips, source_cache)
                if source is not None:
                    gtx_payload = gx2.build_gtx_texture(
                        None, label=name, source=source)
                else:
                    gtx_payload = gx2.build_gtx_texture(
                        _texture_gtx_pixels(t), label=name, format_id=fmt,
                        comp_map=comp, mip_count=mips, layout=layout)
            except (ExportError, J3DError) as exc:
                entry["error"] = str(exc)
                seen_target[key] = entry
                if source_key is not None:
                    seen_source[source_key] = entry
                plan.append(entry)
                continue
            entry["payload"] = stub_payload
            entry["gtx_payload"] = gtx_payload
            bti_exists = os.path.isfile(entry["path"])
            gtx_exists = os.path.isfile(entry["gtx_path"])
            existing_bti = (_read_bytes(entry["path"])
                            if bti_exists else None)
            existing_gtx = (_read_bytes(entry["gtx_path"])
                            if gtx_exists else None)
            bti_same = (existing_bti is not None
                        and _stub_matches(existing_bti, stub_payload))
            gtx_same = (existing_gtx is not None
                        and _gtx_matches(existing_gtx, gtx_payload,
                                         _texture_gtx_pixels(t), fmt, comp,
                                         mips))
            if bti_same and gtx_same:
                entry["status"] = "unchanged"
            elif bti_exists or gtx_exists:
                entry["status"] = "update"
            else:
                entry["status"] = "new"
            seen_target[key] = entry
            if source_key is not None:
                seen_source[source_key] = entry
            plan.append(entry)
            continue
        if not with_payload and not os.path.isfile(entry["path"]):
            entry["status"] = "new"
            seen_target[key] = entry
            if source_key is not None:
                seen_source[source_key] = entry
            plan.append(entry)
            continue
        try:
            payload = bti_writer.build_bti(t)
        except J3DError as exc:
            entry["error"] = str(exc)
            seen_target[key] = entry
            if source_key is not None:
                seen_source[source_key] = entry
            plan.append(entry)
            continue
        entry["payload"] = payload
        if os.path.isfile(entry["path"]):
            try:
                with open(entry["path"], "rb") as f:
                    same = f.read() == payload
            except OSError:
                same = False
            entry["status"] = "unchanged" if same else "update"
        else:
            entry["status"] = "new"
        seen_target[key] = entry
        if source_key is not None:
            seen_source[source_key] = entry
        plan.append(entry)
    return plan


def bti_scene_plan(groups, directory, with_payload=True, profile="GC",
                   gtx_directory=None):
    """Run :func:`bti_export_plan` across scene groups with global dedup."""
    seen_target = {}
    seen_source = {}
    return [bti_export_plan(group["images"], directory, with_payload,
                            seen_target, seen_source,
                            profile=profile, gtx_directory=gtx_directory)
            for group in groups]


def _group_key(group):
    arm = group.get("arm")
    if arm is not None:
        return arm.name
    return str(group.get("label") or "")


def _image_gx2_settings(image, texture):
    """Return ``(format_id, comp_map)`` selected for *image* GX2 export."""
    fmt_key = ""
    comp_key = ""
    try:
        props = image.bmd
        fmt_key = str(getattr(props, "gx2_format", "") or "")
        comp_key = str(getattr(props, "gx2_comp_map", "") or "")
    except Exception:
        pass
    fmt_id = bc.GX2_FORMAT_ID_BY_KEY.get(fmt_key)
    comp_map = bc.GX2_COMP_MAP_RAW.get(comp_key)
    if comp_key == "CUSTOM":
        try:
            comp_map = int(image.get("bmd_gx2_comp_map_raw",
                                      0x00010203) or 0x00010203)
        except (TypeError, ValueError):
            comp_map = 0x00010203
    if fmt_id is None:
        raw_fmt = getattr(texture, "gx2_format_raw", None)
        raw_comp = getattr(texture, "gx2_comp_map_raw", None)
        if raw_fmt is not None:
            fmt_id = int(raw_fmt) & 0xFF
            if comp_map is None:
                comp_map = (int(raw_comp) if raw_comp is not None
                            else 0x00010203)
        else:
            fmt_id, default_comp = bc.gx2_settings_for_gx_format(
                getattr(texture, "format", 0))
            if comp_map is None:
                comp_map = default_comp
    if comp_map is None:
        comp_map = 0x00010203
    return int(fmt_id), int(comp_map)


def _image_payload_texture(image, cache):
    key = image.name
    if key in cache:
        return cache[key]
    try:
        texture = texture_from_image(image,
                                     sampler=bc.sampler_for_image(image))
    except (ExportError, J3DError) as exc:
        cache[key] = exc
        raise
    cache[key] = texture
    return texture


def build_exported_bmd_gtx(texture_sources, filename,
                            source_cache=None):
    """Build the ``.bmd.gtx`` payload for an exported BMD model.

    *texture_sources* is a list of ``(image, texture)`` pairs aligned 1:1 with
    the BMD's exported ``TEX1`` entries.  ``image=None`` (expanded placeholder
    / missing image) and ``texture.external`` (external BTI slot) are written
    as the canonical placeholder entry so index pairing stays valid.  Returns
    ``None`` when the model has no GTX-backed textures at all.
    """
    pairs = list(texture_sources or ())
    has_gtx = any(
        texture is not None
        and not bool(getattr(texture, "external", False))
        for _image, texture in pairs)
    if not has_gtx:
        return None
    cache = source_cache if source_cache is not None else {}
    entries = []
    for image, texture in pairs:
        if (image is not None and texture is not None
                and not bool(getattr(texture, "external", False))):
            fmt, comp = _image_gx2_settings(image, texture)
            rgba = _texture_gtx_pixels(texture)
            mips = _image_gtx_mip_count(image, texture)
            source, layout = _source_gtx_or_layout(
                image, texture, fmt, comp, mips, cache)
            if source is not None:
                entries.append({"source": source})
            else:
                entries.append({
                    "rgba": rgba,
                    "format": fmt,
                    "comp_map": comp,
                    "mip_count": mips,
                    "layout": layout,
                })
        else:
            entries.append({"placeholder": True})
    return gx2.build_gtx_textures(entries, label=filename)


def _plan_external_artifacts(group, bti_directory, bti_gtx_directory,
                             with_payload, texture_cache, source_cache=None):
    stubs = []
    external = []
    for image in group.get("images") or ():
        if not _image_external(image):
            continue
        name = bc.clean_texture_name(image)
        filename = _bti_filename(name)
        stub_entry = {
            "kind": "bti_stub",
            "group_key": _group_key(group),
            "image": image,
            "name": name,
            "filename": filename,
            "path": (os.path.join(bti_directory, filename)
                     if bti_directory else None),
            "status": "no_folder" if not bti_directory else "new",
            "error": None,
            "payload": None,
        }
        gtx_entry = {
            "kind": "bti_gtx",
            "group_key": _group_key(group),
            "image": image,
            "name": name,
            "filename": filename + ".gtx",
            "path": (os.path.join(bti_gtx_directory, filename + ".gtx")
                     if bti_gtx_directory else None),
            "status": "no_folder" if not bti_gtx_directory else "new",
            "error": None,
            "payload": None,
        }
        stubs.append(stub_entry)
        external.append(gtx_entry)
        stub_exists = (stub_entry["path"] is not None
                       and os.path.isfile(stub_entry["path"]))
        gtx_exists = (gtx_entry["path"] is not None
                      and os.path.isfile(gtx_entry["path"]))
        need_stub_payload = with_payload or stub_exists
        need_gtx_payload = with_payload or gtx_exists
        if not need_stub_payload and not need_gtx_payload:
            continue
        try:
            texture = _image_payload_texture(image, texture_cache)
        except (ExportError, J3DError) as exc:
            for item in (stub_entry, gtx_entry):
                if item["status"] != "no_folder":
                    item["status"] = "error"
                    item["error"] = str(exc)
            continue
        if need_stub_payload and stub_entry["status"] != "no_folder":
            try:
                stub_payload = _stub_payload_for_image(image, texture)
            except J3DError as exc:
                stub_entry["status"] = "error"
                stub_entry["error"] = str(exc)
            else:
                stub_entry["payload"] = stub_payload
                if stub_exists:
                    existing = _read_bytes(stub_entry["path"])
                    stub_entry["status"] = (
                        "unchanged"
                        if existing is not None
                        and _stub_matches(existing, stub_payload)
                        else "update")
                else:
                    stub_entry["status"] = "new"
        if need_gtx_payload and gtx_entry["status"] != "no_folder":
            try:
                fmt, comp = _image_gx2_settings(image, texture)
                mips = _image_gtx_mip_count(image, texture)
                source, layout = _source_gtx_or_layout(
                    image, texture, fmt, comp, mips, source_cache)
                if source is not None:
                    gtx_payload = gx2.build_gtx_texture(
                        None, label=name, source=source)
                else:
                    gtx_payload = gx2.build_gtx_texture(
                        _texture_gtx_pixels(texture), label=name, format_id=fmt,
                        comp_map=comp, mip_count=mips, layout=layout)
            except (ExportError, J3DError) as exc:
                gtx_entry["status"] = "error"
                gtx_entry["error"] = str(exc)
            else:
                gtx_entry["payload"] = gtx_payload
                gtx_entry["format"] = fmt
                gtx_entry["comp_map"] = comp
                gtx_entry["mip_count"] = mips
                if gtx_exists:
                    existing = _read_bytes(gtx_entry["path"])
                    gtx_entry["status"] = (
                        "unchanged"
                        if existing is not None
                        and _gtx_matches(existing, gtx_payload,
                                         _texture_gtx_pixels(texture), fmt,
                                         comp, mips)
                        else "update")
                else:
                    gtx_entry["status"] = "new"
    return stubs, external


def wiiu_scene_plan(groups, bti_directory, bti_gtx_directory,
                    with_payload=False):
    """Plan the WiiU texture export hierarchy for every model group."""
    return wiiu_groups_plan(groups, bti_directory, bti_gtx_directory,
                            with_payload=with_payload)


def wiiu_groups_plan(groups, bti_directory, bti_gtx_directory,
                     with_payload=False):
    """Plan the external BTI stub and .bti.gtx artifacts per model group."""
    plans = []
    texture_cache = {}
    source_cache = {}
    for group in groups:
        stubs, external = _plan_external_artifacts(
            group, bti_directory, bti_gtx_directory, with_payload,
            texture_cache, source_cache=source_cache)
        plans.append({
            "group": group,
            "bti_stubs": stubs,
            "external_textures": external,
        })
    return plans


def _remember_export_directories(groups, profile, bti_dir, bti_gtx_dir=None):
    for group in groups:
        arm = group.get("arm")
        if arm is not None:
            if profile == "WiiU":
                bc.store_bmd_model_metadata(
                    arm, bti_dir=bti_dir, bti_gtx_dir=bti_gtx_dir)
            else:
                bc.store_bmd_model_metadata(arm, bti_dir=bti_dir)
        for image in group.get("images") or ():
            name = bc.clean_texture_name(image)
            filename = _bti_filename(name)
            if profile == "WiiU":
                if _image_external(image):
                    if bti_dir:
                        image["bmd_bti_path"] = os.path.join(
                            bti_dir, filename)
                    if bti_gtx_dir:
                        image["bmd_external_path"] = os.path.join(
                            bti_gtx_dir, filename + ".gtx")
            elif _image_external(image) and bti_dir:
                path = os.path.join(bti_dir, filename)
                image["bmd_bti_path"] = path
                image["bmd_external_path"] = path


def _select_artifact(name, selected_specific, selected_legacy):
    if selected_specific is not None:
        return name in selected_specific
    if selected_legacy is not None:
        return name in selected_legacy
    return True


def _export_wiiu_textures(context, directory, report, selected,
                          external_only, gtx_directory,
                          selected_stubs, selected_external):
    groups = scene_bti_groups(True)
    if not groups:
        raise ExportError("No textures found in the scene")
    fallback = export_path_fallback(context)
    if not directory:
        directory = fallback
    if not gtx_directory:
        gtx_directory = fallback
    if not directory or not gtx_directory:
        raise ExportError("Select the .bti and .bti.gtx export paths")
    bti_dir = os.path.abspath(directory) if directory else ""
    bti_gtx_dir = os.path.abspath(gtx_directory) if gtx_directory else ""
    for folder in (bti_dir, bti_gtx_dir):
        if not folder:
            continue
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            raise ExportError(
                f"Cannot create the texture folder: {exc}") from exc
    plans = wiiu_groups_plan(groups, bti_dir, bti_gtx_dir,
                             with_payload=True)
    written = unchanged = conflicts = errors = 0

    def write_entry(entry, chosen, label):
        nonlocal written, unchanged, conflicts, errors
        if not chosen:
            return
        status = entry["status"]
        if status in ("new", "update"):
            try:
                with open(entry["path"], "wb") as handle:
                    handle.write(entry["payload"])
            except OSError as exc:
                raise ExportError(
                    f"Cannot write '{entry['path']}': {exc}") from exc
            written += 1
        elif status == "unchanged":
            unchanged += 1
        elif status == "error":
            errors += 1
            if report:
                report({"WARNING"},
                       f"Cannot export {label} '{entry['filename']}': "
                       f"{entry['error']}")
        elif status == "conflict":
            conflicts += 1

    for group, plan in zip(groups, plans):
        for entry in plan.get("bti_stubs") or ():
            write_entry(
                entry,
                _select_artifact(entry["image"].name, selected_stubs,
                                 selected),
                "BTI stub")
        for entry in plan.get("external_textures") or ():
            write_entry(
                entry,
                _select_artifact(entry["image"].name, selected_external,
                                 selected),
                ".bti.gtx")
    _remember_export_directories(
        groups, "WiiU", bti_dir, bti_gtx_dir=bti_gtx_dir)
    if report:
        parts = [f"{written} written"]
        if unchanged:
            parts.append(f"{unchanged} up to date")
        if conflicts:
            parts.append(f"{conflicts} conflicts")
        if errors:
            parts.append(f"{errors} failed")
        report({"INFO"},
               "; ".join(parts)
               + f" (.bti: {bti_dir}; .bti.gtx: {bti_gtx_dir})")
    return written, unchanged


def _armature_for_object(obj):
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj if bc.is_bmd_object(obj) else None
    if obj.type == "MESH":
        arm = bc.target_armature(obj)
        if arm is not None and bc.is_bmd_object(arm):
            return arm
        return obj if bc.is_bmd_object(obj) else None
    return None


def _context_bmd_armatures(context=None):
    context = context if context is not None else bpy.context
    arms = []
    seen = set()

    def add(obj):
        arm = _armature_for_object(obj)
        if arm is not None and arm.name not in seen:
            seen.add(arm.name)
            arms.append(arm)

    add(getattr(context, "active_object", None))
    for obj in getattr(context, "selected_objects", ()) or ():
        add(obj)
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and bc.is_bmd_object(obj):
            add(obj)
    return arms


def imported_bmd_directory(context=None):
    """Folder containing the imported/selected BMD (file-browser fallback)."""
    context = context if context is not None else bpy.context
    candidates = []
    arm = _armature_for_object(getattr(context, "active_object", None))
    if arm is not None:
        candidates.append(arm)
    for obj in getattr(context, "selected_objects", ()) or ():
        arm = _armature_for_object(obj)
        if arm is not None and arm not in candidates:
            candidates.append(arm)
    candidates.extend(_context_bmd_armatures(context))
    seen = set()
    for arm in candidates:
        if arm is None or arm.name in seen:
            continue
        seen.add(arm.name)
        source = str(arm.get("bmd_source", "") or "")
        if not source:
            continue
        folder = os.path.dirname(os.path.abspath(source))
        if folder and os.path.isdir(folder):
            return folder
    return ""


def export_path_fallback(context=None):
    """Fallback folder for Export Textures when no path was specified.

    Priority: folder of the last exported BMD/KCL (``bmd_last_export`` in
    ``bmd_settings``), then the folder the BMD was imported from
    (``bmd_source``).  Returns ``""`` when neither exists.
    """
    context = context if context is not None else bpy.context
    owners = _context_bmd_armatures(context)
    for owner in owners:
        last = str(bc.last_export_path(owner, "bmd") or "").strip()
        if not last:
            continue
        path = os.path.abspath(os.path.expanduser(last))
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if folder:
            return folder
    for owner in owners:
        source = str(owner.get("bmd_source", "") or "").strip()
        if not source:
            continue
        folder = os.path.dirname(os.path.abspath(os.path.expanduser(source)))
        if folder:
            return folder
    return ""


def export_profile_for_context(context=None):
    """Return the texture profile (``GC`` or ``WiiU``) of the target model."""
    context = context if context is not None else bpy.context
    arm = _armature_for_object(getattr(context, "active_object", None))
    if arm is not None:
        return bc.bmd_profile_value(arm)
    for obj in getattr(context, "selected_objects", ()) or ():
        arm = _armature_for_object(obj)
        if arm is not None:
            return bc.bmd_profile_value(arm)
    profiles = {bc.bmd_profile_value(arm)
                for arm in _context_bmd_armatures(context)}
    return "WiiU" if "WiiU" in profiles else "GC"


def export_bti_textures(context, directory, report=None, selected=None,
                        external_only=True, gtx_directory=None, profile=None,
                        selected_stubs=None, selected_external=None):
    """Write the selected textures of the scene.

    GC profile writes full ``.bti`` files into *directory*.  WiiU profile
    writes external BTI stubs into *directory* (``.bti``) and their
    ``.bti.gtx`` sidecars into *gtx_directory* (``.bti.gtx``).  The model
    ``.bmd.gtx`` is written with the BMD export, not here.
    """
    if profile is None:
        profile = export_profile_for_context(context)
    profile = _normalize_profile(profile)
    if profile == "WiiU":
        return _export_wiiu_textures(
            context, directory, report, selected, external_only,
            gtx_directory, selected_stubs, selected_external)
    # GC export is always external-only; the old toggle is intentionally gone.
    groups = scene_bti_groups(True)
    if not groups:
        raise ExportError("No textures found in the scene")

    if not directory:
        directory = export_path_fallback(context)
    if not directory:
        raise ExportError("Select a .bti export path")
    directory = os.path.abspath(directory)
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Cannot create the texture folder: {exc}") from exc

    plans = bti_scene_plan(groups, directory, with_payload=True,
                           profile="GC", gtx_directory=None)
    selected_identities = set()
    if selected is not None:
        for entries in plans:
            for entry in entries:
                if entry["image"].name in selected and entry.get("identity") is not None:
                    selected_identities.add(entry["identity"])

    written = unchanged = conflicts = errors = 0
    for group, entries in zip(groups, plans):
        for entry in entries:
            status = entry["status"]
            if status in ("new", "update") and entry.get("owner"):
                if selected is not None and entry.get("identity") not in selected_identities:
                    continue
                try:
                    with open(entry["path"], "wb") as f:
                        f.write(entry["payload"])
                except OSError as exc:
                    raise ExportError(f"Cannot write '{entry['path']}': {exc}") from exc
                written += 1
            elif status == "unchanged" and entry.get("owner"):
                unchanged += 1
            elif status == "conflict":
                conflicts += 1
                if report:
                    report({"WARNING"},
                           f"Skipping '{entry['name']}' from {group['label']}: another "
                           "texture with the same .bti file name is different")
            elif status == "error" and entry.get("owner"):
                errors += 1
                if report:
                    report({"WARNING"},
                           f"Cannot export external texture '{entry['name']}': {entry['error']}")

    _remember_export_directories(groups, "GC", directory)
    if report:
        parts = [f"{written} written"]
        if unchanged:
            parts.append(f"{unchanged} up to date")
        if conflicts:
            parts.append(f"{conflicts} conflicts")
        if errors:
            parts.append(f"{errors} failed")
        report({"INFO"}, "; ".join(parts) + f" in {directory}")
    return written, unchanged


def _write_gc_group(context, group, directory, selected, report):
    # GC profile exports external textures only, regardless of the caller.
    images = [image for image in (group.get("images") or ())
              if _image_external(image)]
    if not directory:
        raise ExportError("Select a .bti export path")
    directory = os.path.abspath(directory)
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Cannot create the texture folder: {exc}") from exc

    plans = bti_export_plan(images, directory, with_payload=True,
                            profile="GC", gtx_directory=None)
    selected_identities = set()
    if selected is not None:
        for entry in plans:
            if (entry["image"].name in selected
                    and entry.get("identity") is not None):
                selected_identities.add(entry["identity"])

    written = unchanged = conflicts = errors = 0
    for entry in plans:
        status = entry["status"]
        if status in ("new", "update") and entry.get("owner"):
            if (selected is not None
                    and entry.get("identity") not in selected_identities):
                continue
            try:
                with open(entry["path"], "wb") as handle:
                    handle.write(entry["payload"])
            except OSError as exc:
                raise ExportError(
                    f"Cannot write '{entry['path']}': {exc}") from exc
            written += 1
        elif status == "unchanged" and entry.get("owner"):
            unchanged += 1
        elif status == "conflict":
            conflicts += 1
            if report:
                report({"WARNING"},
                       f"Skipping '{entry['name']}': another texture with "
                       "the same .bti file name is different")
        elif status == "error" and entry.get("owner"):
            errors += 1
            if report:
                report({"WARNING"},
                       f"Cannot export '{entry['name']}': {entry['error']}")

    _remember_export_directories([group], "GC", directory)
    return written, unchanged, conflicts, errors


def _write_wiiu_group(context, group, directory, gtx_directory,
                      selected_stubs, selected_external, report):
    bti_dir = os.path.abspath(directory) if directory else ""
    bti_gtx_dir = os.path.abspath(gtx_directory) if gtx_directory else ""
    for folder in (bti_dir, bti_gtx_dir):
        if not folder:
            continue
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            raise ExportError(
                f"Cannot create the texture folder: {exc}") from exc

    plan = wiiu_groups_plan(
        [group], bti_dir, bti_gtx_dir, with_payload=True)[0]
    written = unchanged = conflicts = errors = 0

    def write_entry(entry, chosen, label):
        nonlocal written, unchanged, conflicts, errors
        if not chosen:
            return
        status = entry["status"]
        if status in ("new", "update"):
            try:
                with open(entry["path"], "wb") as handle:
                    handle.write(entry["payload"])
            except OSError as exc:
                raise ExportError(
                    f"Cannot write '{entry['path']}': {exc}") from exc
            written += 1
        elif status == "unchanged":
            unchanged += 1
        elif status == "error":
            errors += 1
            if report:
                report({"WARNING"},
                       f"Cannot export {label} '{entry['filename']}': "
                       f"{entry['error']}")
        elif status == "conflict":
            conflicts += 1

    for entry in plan.get("bti_stubs") or ():
        write_entry(entry, _select_artifact(
            entry["image"].name, selected_stubs, None), "BTI stub")
    for entry in plan.get("external_textures") or ():
        write_entry(entry, _select_artifact(
            entry["image"].name, selected_external, None), ".bti.gtx")

    _remember_export_directories(
        [group], "WiiU", bti_dir, bti_gtx_dir=bti_gtx_dir)
    return (written, unchanged, conflicts, errors,
            bti_dir, bti_gtx_dir)


def export_bti_group_jobs(context, jobs, report=None):
    """Export texture jobs with per-model profiles and export folders.

    Each job is a dict with ``group`` and ``profile`` plus the relevant path
    keys (``directory``, ``gtx_directory``) and optional selection sets
    (``selected``, ``selected_stubs``, ``selected_external``).  Returns
    ``(written, unchanged)``.
    """
    written = unchanged = conflicts = errors = 0
    locations = []
    for job in jobs or ():
        group = job.get("group")
        if group is None:
            continue
        profile = _normalize_profile(job.get("profile") or "GC")
        if profile == "WiiU":
            (w, u, c, e, bti_dir,
             bti_gtx_dir) = _write_wiiu_group(
                context, group,
                job.get("directory", ""),
                job.get("gtx_directory", ""),
                job.get("selected_stubs"),
                job.get("selected_external"),
                report)
            written += w; unchanged += u; conflicts += c; errors += e
            if any((bti_dir, bti_gtx_dir)):
                locations.append(
                    f".bti: {bti_dir}; .bti.gtx: {bti_gtx_dir}")
        else:
            directory = job.get("directory", "")
            w, u, c, e = _write_gc_group(
                context, group, directory, job.get("selected"), report)
            written += w; unchanged += u; conflicts += c; errors += e
            if directory:
                locations.append(
                    f".bti: {os.path.abspath(str(directory))}")

    if report:
        parts = [f"{written} written"]
        if unchanged:
            parts.append(f"{unchanged} up to date")
        if conflicts:
            parts.append(f"{conflicts} conflicts")
        if errors:
            parts.append(f"{errors} failed")
        suffix = f" ({'; '.join(locations)})" if locations else ""
        report({"INFO"}, "; ".join(parts) + suffix)
    return written, unchanged


def default_bti_directory(context=None, profile=None):
    """Suggested BTI output folder: the folder used for .bti files at import."""
    for arm in _context_bmd_armatures(context):
        folder = bc.bmd_import_bti_dir(arm)
        if folder:
            return folder
    for group in scene_bti_groups(False):
        for image in group["images"]:
            bti_path = image.get("bmd_bti_path")
            if bti_path:
                return os.path.dirname(os.path.abspath(str(bti_path)))
            path = image.get("bmd_external_path")
            if path and not str(path).casefold().endswith(".gtx"):
                return os.path.dirname(str(path))
    return export_path_fallback(context)


def default_gtx_directory(context=None, profile=None):
    """Suggested .bti.gtx output folder: folder used for .bti.gtx at import."""
    if profile is not None and _normalize_profile(profile) != "WiiU":
        return ""
    for arm in _context_bmd_armatures(context):
        folder = bc.bmd_import_gtx_dir(arm)
        if folder:
            return folder
    for group in scene_bti_groups(True):
        for image in group["images"]:
            path = image.get("bmd_external_path")
            if path and str(path).casefold().endswith(".bti.gtx"):
                return os.path.dirname(str(path))
    return export_path_fallback(context)
