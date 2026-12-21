"""SuperBMD material presets (``materials.json``) <-> MAT3 data.

SuperBMD (RenolY2/LagoLunatic forks) dumps the material block of a BMD as a
plain JSON array of ``Material`` objects (Newtonsoft serialisation of
``SuperBMDLib.Materials.Material``) and loads the same shape back with
``--mat``.  The objects are the MAT3 struct itself: typed enums, floats 0..1 for
colours, 4x4/2x3 matrices, and textures referenced **by name** instead of by
TEX1 index.

This module converts between that shape and the dict the add-on keeps in
``material["bmd_material"]`` (the same MAT3 data with the raw file bytes).  No
Blender dependency: the UI layer passes plain dicts.

Exports write SuperBMD's canonical JSON: enum member names (undefined values
stay numeric) and texture references as ``name:occurrence`` instance names.
Imports accept that canonical format only; the abandoned old numeric-enum
format is rejected.
"""

from __future__ import annotations

from . import material as mat3

TEXTURE_SLOTS = 8
TEV_STAGES = 16
TEV_ORDERS = 16
TEX_COORDS = 8
TEX_MATRICES = 10
POST_TEX_MATRICES = 20
KONST_COLORS = 4
SWAP_MODES = 16
SWAP_TABLES = 4

# Indirect texturing block, as laid out by SuperBMD (0x138 bytes per material).
IND_HEADER = 4
IND_ORDER = 4
IND_MATRIX = 28            # six floats + exponent + 3 pad bytes
IND_SCALE = 4
IND_STAGE = 12
IND_ORDERS = 4
IND_MATRICES = 3
IND_SCALES = 4
IND_STAGES = 16
IND_SIZE = (IND_HEADER + IND_ORDERS * IND_ORDER
            + IND_MATRICES * IND_MATRIX + IND_SCALES * IND_SCALE
            + IND_STAGES * IND_STAGE)


# --------------------------------------------------------------------------
# small value converters
# --------------------------------------------------------------------------

def _color_out(values):
    """``[r, g, b, a]`` file bytes -> ``{"R", "G", "B", "A"}`` floats."""
    if values is None:
        return None
    r, g, b, a = (int(v) for v in list(values)[:4])
    return {"R": r / 255.0, "G": g / 255.0, "B": b / 255.0, "A": a / 255.0}


def _color_in(value, default=(0, 0, 0, 255)):
    if value is None:
        return list(default)
    r = int(round(float(value.get("R", 0)) * 255))
    g = int(round(float(value.get("G", 0)) * 255))
    b = int(round(float(value.get("B", 0)) * 255))
    a = int(round(float(value.get("A", 1)) * 255))
    return [r, g, b, a]


def _colors_out(values, count):
    values = list(values or [])
    return [_color_out(values[i]) if i < len(values) else None
            for i in range(count)]


def _colors_in(values, count, default=None):
    values = list(values or [])
    result = []
    for i in range(count):
        if i < len(values) and values[i] is not None:
            result.append(_color_in(values[i], default or (0, 0, 0, 255)))
        else:
            result.append(None)
    return result


def _light_colors_out(values, count):
    """MAT3 light objects (52-byte hex) -> SuperBMD ``LightingColors``."""
    values = list(values or [])
    result = []
    for i in range(count):
        entry = values[i] if i < len(values) else None
        if not entry:
            result.append(None)
            continue
        if isinstance(entry, str):
            try:
                entry = bytes.fromhex(entry)
            except ValueError:
                result.append(None)
                continue
        result.append(_color_out(list(entry)[:4]))
    return result


def _lights_in(values, count):
    """SuperBMD ``LightingColors`` -> MAT3 light objects (52-byte hex)."""
    values = list(values or [])
    result = []
    for i in range(count):
        entry = values[i] if i < len(values) else None
        if entry is None:
            result.append(None)
            continue
        result.append(mat3.default_light(_color_in(entry)))
    return result


def _bool(value):
    return bool(int(value)) if value is not None else False


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# SuperBMD StringEnumConverter writes the C# enum member names.  Names are the
# canonical JSON form; their numeric values are the packed MAT3 enum values.
_ENUM_MAPS = {
    "cull": {"None": 0, "Front": 1, "Back": 2, "All": 3},
    "texgen_type": {
        "Matrix3x4": 0, "Matrix2x4": 1, "Bump0": 2, "Bump1": 3,
        "Bump2": 4, "Bump3": 5, "Bump4": 6, "Bump5": 7,
        "Bump6": 8, "Bump7": 9, "SRTG": 10,
    },
    "texgen_src": {
        "Position": 0, "Normal": 1, "Binormal": 2, "Tangent": 3,
        "Tex0": 4, "Tex1": 5, "Tex2": 6, "Tex3": 7, "Tex4": 8,
        "Tex5": 9, "Tex6": 10, "Tex7": 11,
        "TexCoord0": 12, "TexCoord1": 13, "TexCoord2": 14,
        "TexCoord3": 15, "TexCoord4": 16, "TexCoord5": 17,
        "TexCoord6": 18, "Color0": 19, "Color1": 20,
    },
    "tex_matrix_source": {
        "TexMtx0": 30, "TexMtx1": 33, "TexMtx2": 36, "TexMtx3": 39,
        "TexMtx4": 42, "TexMtx5": 45, "TexMtx6": 48, "TexMtx7": 51,
        "TexMtx8": 54, "TexMtx9": 57, "Identity": 60,
    },
    "texcoord_id": {
        "TexCoord0": 0, "TexCoord1": 1, "TexCoord2": 2, "TexCoord3": 3,
        "TexCoord4": 4, "TexCoord5": 5, "TexCoord6": 6, "TexCoord7": 7,
        "Null": 0xFF,
    },
    "texmap_id": {
        "TexMap0": 0, "TexMap1": 1, "TexMap2": 2, "TexMap3": 3,
        "TexMap4": 4, "TexMap5": 5, "TexMap6": 6, "TexMap7": 7,
        "Null": 0xFF, "Disable": 0x100,
    },
    "color_channel_id": {
        "Color0": 0, "Color1": 1, "Alpha0": 2, "Alpha1": 3,
        "Color0A0": 4, "Color1A1": 5, "ColorZero": 6,
        "AlphaBump": 7, "AlphaBumpN": 8, "ColorNull": 0xFF,
    },
    "combine_color": {
        "ColorPrev": 0, "AlphaPrev": 1, "C0": 2, "A0": 3,
        "C1": 4, "A1": 5, "C2": 6, "A2": 7, "TexColor": 8,
        "TexAlpha": 9, "RasColor": 10, "RasAlpha": 11,
        "One": 12, "Half": 13, "Konst": 14, "Zero": 15,
    },
    "combine_alpha": {
        "AlphaPrev": 0, "A0": 1, "A1": 2, "A2": 3, "TexAlpha": 4,
        "RasAlpha": 5, "Konst": 6, "Zero": 7,
    },
    "tev_op": {
        "Add": 0, "Sub": 1, "Comp_R8_GT": 8, "Comp_R8_EQ": 9,
        "Comp_GR16_GT": 10, "Comp_GR16_EQ": 11,
        "Comp_BGR24_GT": 12, "Comp_BGR24_EQ": 13,
        "Comp_RGB8_GT": 14, "Comp_RGB8_EQ": 15,
        "Comp_A8_GT": 14, "Comp_A8_EQ": 15,
    },
    "tev_bias": {"Zero": 0, "AddHalf": 1, "SubHalf": 2},
    "tev_scale": {"Scale_1": 0, "Scale_2": 1, "Scale_4": 2, "Divide_2": 3},
    "tev_register": {"TevPrev": 0, "TevReg0": 1, "TevReg1": 2, "TevReg2": 3},
    "color_src": {"Register": 0, "Vertex": 1},
    "diffuse_fn": {"None": 0, "Signed": 1, "Clamp": 2},
    "j3d_attenuation": {
        "None_0": 0, "Spec": 1, "None_2": 2, "Spot": 3,
    },
    "light_id": {
        "None": 0, "Light0": 1, "Light1": 2, "Light2": 4, "Light3": 8,
        "Light4": 16, "Light5": 32, "Light6": 64, "Light7": 128,
    },
    "const_color_sel": {
        "KCSel_1": 0x00, "KCSel_7_8": 0x01, "KCSel_3_4": 0x02,
        "KCSel_5_8": 0x03, "KCSel_1_2": 0x04, "KCSel_3_8": 0x05,
        "KCSel_1_4": 0x06, "KCSel_1_8": 0x07,
        "KCSel_K0": 0x0C, "KCSel_K1": 0x0D, "KCSel_K2": 0x0E,
        "KCSel_K3": 0x0F, "KCSel_K0_R": 0x10, "KCSel_K1_R": 0x11,
        "KCSel_K2_R": 0x12, "KCSel_K3_R": 0x13, "KCSel_K0_G": 0x14,
        "KCSel_K1_G": 0x15, "KCSel_K2_G": 0x16, "KCSel_K3_G": 0x17,
        "KCSel_K0_B": 0x18, "KCSel_K1_B": 0x19, "KCSel_K2_B": 0x1A,
        "KCSel_K3_B": 0x1B, "KCSel_K0_A": 0x1C, "KCSel_K1_A": 0x1D,
        "KCSel_K2_A": 0x1E, "KCSel_K3_A": 0x1F,
    },
    "const_alpha_sel": {
        "KASel_1": 0x00, "KASel_7_8": 0x01, "KASel_3_4": 0x02,
        "KASel_5_8": 0x03, "KASel_1_2": 0x04, "KASel_3_8": 0x05,
        "KASel_1_4": 0x06, "KASel_1_8": 0x07,
        "KASel_K0_R": 0x10, "KASel_K1_R": 0x11, "KASel_K2_R": 0x12,
        "KASel_K3_R": 0x13, "KASel_K0_G": 0x14, "KASel_K1_G": 0x15,
        "KASel_K2_G": 0x16, "KASel_K3_G": 0x17, "KASel_K0_B": 0x18,
        "KASel_K1_B": 0x19, "KASel_K2_B": 0x1A, "KASel_K3_B": 0x1B,
        "KASel_K0_A": 0x1C, "KASel_K1_A": 0x1D, "KASel_K2_A": 0x1E,
        "KASel_K3_A": 0x1F,
    },
    "alpha_op": {"And": 0, "Or": 1, "XOR": 2, "XNOR": 3},
    "compare_type": {
        "Never": 0, "Less": 1, "Equal": 2, "LEqual": 3,
        "Greater": 4, "NEqual": 5, "GEqual": 6, "Always": 7,
    },
    "blend_mode": {"None": 0, "Blend": 1, "Logic": 2, "Subtract": 3},
    "blend_control": {
        "Zero": 0, "One": 1, "SrcColor": 2, "InverseSrcColor": 3,
        "SrcAlpha": 4, "InverseSrcAlpha": 5, "DstAlpha": 6,
        "InverseDstAlpha": 7,
    },
    "logic_op": {
        "Clear": 0, "And": 1, "Copy": 3, "Equiv": 9, "Inv": 10,
        "InvAnd": 4, "InvCopy": 12, "InvOr": 13, "NAnd": 14,
        "NoOp": 5, "NOr": 8, "Or": 7, "RevAnd": 2, "RevOr": 11,
        "Set": 15, "XOr": 6,
    },
    "indirect_format": {"ITF_8": 0, "ITF_5": 1, "ITF_4": 2, "ITF_3": 3},
    "indirect_bias": {
        "None": 0, "ITB_S": 1, "ITB_T": 2, "ITB_ST": 3, "ITB_U": 4,
        "ITB_SU": 5, "ITB_TU": 6, "ITB_STU": 7,
    },
    "indirect_alpha": {
        "ITBA_OFF": 0, "ITBA_S": 1, "ITBA_T": 2, "ITBA_U": 3,
    },
    "indirect_matrix": {
        "ITM_OFF": 0, "ITM_0": 1, "ITM_1": 2, "ITM_2": 3,
        "ITM_S0": 5, "ITM_S1": 6, "ITM_S2": 7,
        "ITM_T0": 9, "ITM_T1": 10, "ITM_T2": 11,
    },
    "indirect_wrap": {
        "ITW_OFF": 0, "ITW_256": 1, "ITW_128": 2, "ITW_64": 3,
        "ITW_32": 4, "ITW_16": 5, "ITW_0": 6,
    },
    "indirect_scale": {
        "ITS_1": 0, "ITS_2": 1, "ITS_4": 2, "ITS_8": 3,
        "ITS_16": 4, "ITS_32": 5, "ITS_64": 6, "ITS_128": 7,
        "ITS_256": 8,
    },
    "tev_stage_id": {f"TevStage{i}": i for i in range(16)},
}


def _enum(value, kind, default=0, strict=True, allow_integer=False):
    """Resolve a SuperBMD enum member name (or an undefined numeric value).

    SuperBMD's ``StringEnumConverter`` writes enum member names and only keeps
    an integer when the value is not a defined enum member.  With *strict*
    (the JSON import path), a numeric value that matches a defined member is
    rejected: that form belongs to the abandoned old numeric JSON format.
    """
    mapping = _ENUM_MAPS[kind]
    if isinstance(value, str):
        key = value.strip()
        if key in mapping:
            return int(mapping[key])
        folded = key.casefold()
        for name, number in mapping.items():
            if name.casefold() == folded:
                return int(number)
        if strict:
            raise ValueError(f"Unknown SuperBMD {kind} enum value: {value!r}")
        try:
            return int(key, 0)
        except ValueError:
            return int(default)
    if value is None:
        return int(default)
    if isinstance(value, bool):
        if strict:
            raise ValueError(
                f"Numeric value {value!r} for {kind} is not a SuperBMD enum name")
        return int(value)
    try:
        number = int(value)
    except (TypeError, ValueError):
        if strict:
            raise ValueError(f"Unknown SuperBMD {kind} enum value: {value!r}")
        return int(default)
    if strict and not allow_integer:
        defined = {int(member) for member in mapping.values()}
        if number in defined:
            canonical = next(
                name for name, member in mapping.items()
                if int(member) == number)
            raise ValueError(
                f"Numeric {kind} value {number} is not supported; "
                f"use the SuperBMD enum name {canonical!r}")
    return number


def _flag_enum(value, kind, default=0, strict=True):
    if isinstance(value, str) and "," in value:
        if strict:
            raise ValueError(
                f"Combined enum name {value!r} for {kind} is not supported; "
                "use a numeric mask")
        result = 0
        for part in value.split(","):
            if part.strip():
                result |= _enum(part, kind, 0, strict=False)
        return result
    return _enum(value, kind, default, strict=strict)


def _enum_name(value, kind, default=0):
    """Numeric MAT3 enum value -> SuperBMD enum member name (or number)."""
    mapping = _ENUM_MAPS[kind]
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = int(default)
    for name, member in mapping.items():
        if int(member) == number:
            return name
    return number


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _rotation_out(raw):
    return _int(raw) * (180.0 / 32768.0)


def _rotation_in(degrees):
    return int(round(_float(degrees) * (32768.0 / 180.0)))


def _matrix_out(values):
    values = [_float(v) for v in list(values or [])][:16]
    values += [0.0] * (16 - len(values))
    return [values[i * 4:i * 4 + 4] for i in range(4)]


def _matrix_in(rows):
    flat = []
    for row in list(rows or [])[:4]:
        flat.extend(_float(v) for v in list(row or [])[:4])
    flat += [0.0] * (16 - len(flat))
    return flat[:16]


# --------------------------------------------------------------------------
# indirect texturing
# --------------------------------------------------------------------------

def _indirect_out(block):
    """Raw 0x138 block -> SuperBMD ``IndTextEntry`` structure."""
    data = bytearray(block or b"")
    if len(data) < IND_SIZE:
        data.extend(b"\0" * (IND_SIZE - len(data)))
    offset = 0
    result = {
        "HasLookup": bool(data[0]),
        "IndTexStageNum": int(data[1]),
    }
    offset = IND_HEADER
    orders = []
    for _ in range(IND_ORDERS):
        orders.append({"TexCoord": int(data[offset]),
                       "TexMap": int(data[offset + 1])})
        offset += IND_ORDER
    result["TevOrders"] = orders

    matrices = []
    for _ in range(IND_MATRICES):
        rows = []
        for row in range(2):
            start = offset + row * 12
            rows.append([_float(v) for v in _unpack_floats(data, start, 3)])
        raw_exponent = int(data[offset + 24]) & 0x1F
        exponent = raw_exponent - 32 if raw_exponent >= 16 else raw_exponent
        matrices.append({"Matrix": rows, "Exponent": exponent})
        offset += IND_MATRIX
    result["Matrices"] = matrices

    scales = []
    for _ in range(IND_SCALES):
        scales.append({"ScaleS": int(data[offset]),
                       "ScaleT": int(data[offset + 1])})
        offset += IND_SCALE
    result["Scales"] = scales

    stages = []
    for _ in range(IND_STAGES):
        stages.append({
            "TevStage": int(data[offset]),
            "IndTexFormat": int(data[offset + 1]),
            "IndTexBiasSel": int(data[offset + 2]),
            "IndTexMtxId": int(data[offset + 3]),
            "IndTexWrapS": int(data[offset + 4]),
            "IndTexWrapT": int(data[offset + 5]),
            "AddPrev": bool(data[offset + 6]),
            "UtcLod": bool(data[offset + 7]),
            "AlphaSel": int(data[offset + 8]),
        })
        offset += IND_STAGE
    result["TevStages"] = stages
    return result


def _indirect_in(entry, strict=True):
    """SuperBMD ``IndTexEntry`` structure -> raw 0x138 block."""
    import struct

    entry = entry or {}
    data = bytearray(IND_SIZE)
    data[0] = 1 if entry.get("HasLookup") else 0
    data[1] = _int(entry.get("IndTexStageNum")) & 0xFF
    data[2:4] = b"\xff\xff"

    offset = IND_HEADER
    for order in list(entry.get("TevOrders") or [])[:IND_ORDERS]:
        order = order or {}
        data[offset] = _enum(order.get("TexCoord"), "texcoord_id", 0xFF,
                             strict=strict) & 0xFF
        data[offset + 1] = _enum(order.get("TexMap"), "texmap_id", 0xFF,
                                 strict=strict) & 0xFF
        data[offset + 2:offset + 4] = b"\xff\xff"
        offset += IND_ORDER
    for _ in range(max(0, IND_ORDERS - len(list(entry.get("TevOrders") or [])))):
        data[offset:offset + 4] = b"\xff\xff\xff\xff"
        offset += IND_ORDER

    matrices = list(entry.get("Matrices") or [])
    for index in range(IND_MATRICES):
        matrix = matrices[index] if index < len(matrices) else {}
        matrix = matrix or {}
        rows = list(matrix.get("Matrix") or [])
        values = []
        for row in range(2):
            row_values = list(rows[row]) if row < len(rows) else []
            row_values = [_float(v) for v in row_values][:3]
            row_values += [0.0] * (3 - len(row_values))
            values.extend(row_values)
        data[offset:offset + 24] = struct.pack(">6f", *values)
        data[offset + 24] = _int(matrix.get("Exponent"), 1) & 0x1F
        data[offset + 25:offset + 28] = b"\xff\xff\xff"
        offset += IND_MATRIX

    scales = list(entry.get("Scales") or [])
    for index in range(IND_SCALES):
        scale = (scales[index] if index < len(scales) else {}) or {}
        data[offset] = _enum(scale.get("ScaleS"), "indirect_scale", 0,
                             strict=strict) & 0xFF
        data[offset + 1] = _enum(scale.get("ScaleT"), "indirect_scale", 0,
                                 strict=strict) & 0xFF
        data[offset + 2:offset + 4] = b"\xff\xff"
        offset += IND_SCALE

    stages = list(entry.get("TevStages") or [])
    for index in range(IND_STAGES):
        stage = (stages[index] if index < len(stages) else {}) or {}
        data[offset] = _enum(stage.get("TevStage"), "tev_stage_id", index,
                             strict=strict) & 0xFF
        data[offset + 1] = _enum(stage.get("IndTexFormat"), "indirect_format", 0,
                                 strict=strict) & 0xFF
        data[offset + 2] = _enum(stage.get("IndTexBiasSel"), "indirect_bias", 0,
                                 strict=strict) & 0xFF
        data[offset + 3] = _enum(stage.get("IndTexMtxId"), "indirect_matrix", 0,
                                 strict=strict) & 0xFF
        data[offset + 4] = _enum(stage.get("IndTexWrapS"), "indirect_wrap", 0,
                                 strict=strict) & 0xFF
        data[offset + 5] = _enum(stage.get("IndTexWrapT"), "indirect_wrap", 0,
                                 strict=strict) & 0xFF
        data[offset + 6] = 1 if stage.get("AddPrev") else 0
        data[offset + 7] = 1 if stage.get("UtcLod") else 0
        data[offset + 8] = _enum(stage.get("AlphaSel"), "indirect_alpha", 0,
                                 strict=strict) & 0xFF
        data[offset + 9:offset + 12] = b"\xff\xff\xff"
        offset += IND_STAGE

    return bytes(data)


def _unpack_floats(data, offset, count):
    import struct

    return struct.unpack_from(">%df" % count, data, offset)


# --------------------------------------------------------------------------
# MAT3 -> SuperBMD JSON
# --------------------------------------------------------------------------

def _indirect_to_superbmd(block):
    """Raw 0x138 indirect block -> SuperBMD JSON object with named enums."""
    info = _indirect_out(block)
    for order in info["TevOrders"]:
        order["TexCoord"] = _enum_name(order["TexCoord"], "texcoord_id")
        order["TexMap"] = _enum_name(order["TexMap"], "texmap_id")
    for scale in info["Scales"]:
        scale["ScaleS"] = _enum_name(scale["ScaleS"], "indirect_scale")
        scale["ScaleT"] = _enum_name(scale["ScaleT"], "indirect_scale")
    for stage in info["TevStages"]:
        stage["TevStage"] = _enum_name(stage["TevStage"], "tev_stage_id")
        stage["IndTexFormat"] = _enum_name(
            stage["IndTexFormat"], "indirect_format")
        stage["IndTexBiasSel"] = _enum_name(
            stage["IndTexBiasSel"], "indirect_bias")
        stage["IndTexMtxId"] = _enum_name(
            stage["IndTexMtxId"], "indirect_matrix")
        stage["IndTexWrapS"] = _enum_name(
            stage["IndTexWrapS"], "indirect_wrap")
        stage["IndTexWrapT"] = _enum_name(
            stage["IndTexWrapT"], "indirect_wrap")
        stage["AlphaSel"] = _enum_name(stage["AlphaSel"], "indirect_alpha")
    return info


def _texture_instance_names(values):
    """Format texture references like SuperBMD: ``name:occurrence`` or ``""``."""
    values = list(values or [])
    result = []
    counts = {}
    for index in range(TEXTURE_SLOTS):
        value = values[index] if index < len(values) else None
        if value in (None, ""):
            result.append("")
            continue
        text = str(value)
        base, sep, suffix = text.rpartition(":")
        if sep and base and suffix.isdigit():
            result.append(text)
            continue
        number = counts.get(text, 0)
        counts[text] = number + 1
        result.append(f"{text}:{number}")
    return result


def to_superbmd(data, name=None, texture_names=None):
    """One ``bmd_material`` dict -> a SuperBMD material JSON object.

    Enums and texture references are written in the same form SuperBMD's
    ``StringEnumConverter`` produces: enum member names (or a number for an
    undefined enum value) and ``texture:instance`` names.  The result is plain
    SuperBMD data with no preview-only keys, so the file can be used directly
    with SuperBMD and re-imported without restoring preview state.
    """
    data = data or {}

    if texture_names is None:
        texture_names = data.get("texNames")
    tex_names = _texture_instance_names(texture_names)

    coords = list(data.get("texCoord") or [])
    coords2 = list(data.get("texCoord2") or [])
    matrices = list(data.get("texMtx") or [])
    post_matrices = list(data.get("postTexMtx") or [])
    orders = list(data.get("tevOrder") or [])
    stages = list(data.get("tevStage") or [])
    swap_modes = list(data.get("tevSwapMode") or [])
    swap_tables = list(data.get("tevSwapTable") or [])
    color_chans = list(data.get("colorChan") or [])
    k_color_sel = [_int(v) for v in (data.get("kColorSel") or [])]
    k_alpha_sel = [_int(v) for v in (data.get("kAlphaSel") or [])]
    alpha_comp = [_int(v) for v in (data.get("alphaComp") or [])][:8]
    blend = [_int(v) for v in (data.get("blend") or [])][:4]
    z_mode = [_int(v) for v in (data.get("zMode") or [])][:4]
    fog = data.get("fog") or {}
    nbt = data.get("nbtScale") or {}

    indirect = data.get("indirect")
    if isinstance(indirect, str):
        indirect = bytes.fromhex(indirect)
    elif indirect is None:
        indirect = mat3.default_indirect()

    def tex_coord(entry):
        if not entry:
            return None
        entry = list(entry)
        return {
            "Type": _enum_name(entry[0], "texgen_type"),
            "Source": _enum_name(entry[1] if len(entry) > 1 else 0, "texgen_src"),
            "TexMatrixSource": _enum_name(
                entry[2] if len(entry) > 2 else 0, "tex_matrix_source"),
        }

    def tex_matrix(entry):
        if not entry:
            return None
        return {
            "Projection": _enum_name(entry.get("projection"), "texgen_type"),
            "Type": _int(entry.get("type")),
            "EffectTranslation": [_float(v) for v in (entry.get("center") or [0, 0, 0])],
            "Scale": [_float(v) for v in (entry.get("scale") or [1, 1])],
            "Rotation": _rotation_out(entry.get("rotation")),
            "Translation": [_float(v) for v in (entry.get("translation") or [0, 0])],
            "ProjectionMatrix": _matrix_out(entry.get("matrix")),
        }

    def tev_order(entry):
        if not entry:
            return None
        entry = list(entry)
        return {
            "TexCoord": _enum_name(entry[0], "texcoord_id"),
            "TexMap": _enum_name(entry[1] if len(entry) > 1 else 0, "texmap_id"),
            "ChannelId": _enum_name(
                entry[2] if len(entry) > 2 else 0, "color_channel_id"),
        }

    def tev_stage(entry):
        if not entry:
            return None
        color_in = [_int(v) for v in (entry.get("colorIn") or [0, 0, 0, 0])]
        alpha_in = [_int(v) for v in (entry.get("alphaIn") or [0, 0, 0, 0])]
        color_in += [0] * (4 - len(color_in))
        alpha_in += [0] * (4 - len(alpha_in))
        return {
            "ColorInA": _enum_name(color_in[0], "combine_color"),
            "ColorInB": _enum_name(color_in[1], "combine_color"),
            "ColorInC": _enum_name(color_in[2], "combine_color"),
            "ColorInD": _enum_name(color_in[3], "combine_color"),
            "ColorOp": _enum_name(entry.get("colorOp"), "tev_op"),
            "ColorBias": _enum_name(entry.get("colorBias"), "tev_bias"),
            "ColorScale": _enum_name(entry.get("colorScale"), "tev_scale"),
            "ColorClamp": _bool(entry.get("colorClamp")),
            "ColorRegId": _enum_name(entry.get("colorReg"), "tev_register"),
            "AlphaInA": _enum_name(alpha_in[0], "combine_alpha"),
            "AlphaInB": _enum_name(alpha_in[1], "combine_alpha"),
            "AlphaInC": _enum_name(alpha_in[2], "combine_alpha"),
            "AlphaInD": _enum_name(alpha_in[3], "combine_alpha"),
            "AlphaOp": _enum_name(entry.get("alphaOp"), "tev_op"),
            "AlphaBias": _enum_name(entry.get("alphaBias"), "tev_bias"),
            "AlphaScale": _enum_name(entry.get("alphaScale"), "tev_scale"),
            "AlphaClamp": _bool(entry.get("alphaClamp")),
            "AlphaRegId": _enum_name(entry.get("alphaReg"), "tev_register"),
        }

    def channel(entry):
        if not entry:
            return None
        entry = [_int(v) for v in entry]
        entry += [0] * (8 - len(entry))
        return {
            "Enable": bool(entry[0]),
            "MaterialSrcColor": _enum_name(entry[1], "color_src"),
            "LitMask": _enum_name(entry[2], "light_id"),
            "DiffuseFunction": _enum_name(entry[3], "diffuse_fn"),
            "AttenuationFunction": _enum_name(entry[4], "j3d_attenuation"),
            "AmbientSrcColor": _enum_name(entry[5], "color_src"),
        }

    def swap_mode(entry):
        if not entry:
            return None
        entry = [_int(v) for v in entry]
        entry += [0] * (2 - len(entry))
        return {"RasSel": entry[0], "TexSel": entry[1]}

    def swap_table(entry):
        if not entry:
            return None
        entry = [_int(v) for v in entry]
        entry += [0] * (4 - len(entry))
        return {"R": entry[0], "G": entry[1], "B": entry[2], "A": entry[3]}

    result = {
        "Name": str(name or data.get("name") or "material"),
        "Flag": _int(data.get("flags")),
        "CullMode": _enum_name(data.get("cull"), "cull"),
        "ZCompLoc": _bool(data.get("zCompLoc")),
        "Dither": _bool(data.get("dither")),
        "TextureNames": tex_names,
        "IndTexEntry": _indirect_to_superbmd(indirect),
        "MaterialColors": _colors_out(data.get("matColor"), 2),
        "ChannelControls": [channel(color_chans[i]) if i < len(color_chans) else None
                            for i in range(4)],
        "AmbientColors": _colors_out(data.get("ambColor"), 2),
        "LightingColors": _light_colors_out(data.get("light"), 8),
        "TexCoord1Gens": [tex_coord(coords[i]) if i < len(coords) else None
                          for i in range(TEX_COORDS)],
        "PostTexCoordGens": [tex_coord(coords2[i]) if i < len(coords2) else None
                             for i in range(TEX_COORDS)],
        "TexMatrix1": [tex_matrix(matrices[i]) if i < len(matrices) else None
                       for i in range(TEX_MATRICES)],
        "PostTexMatrix": [tex_matrix(post_matrices[i]) if i < len(post_matrices) else None
                          for i in range(POST_TEX_MATRICES)],
        "TevOrders": [tev_order(orders[i]) if i < len(orders) else None
                      for i in range(TEV_ORDERS)],
        "ColorSels": [_enum_name(k_color_sel[i], "const_color_sel")
                      if i < len(k_color_sel) else "KCSel_1"
                      for i in range(TEV_STAGES)],
        "AlphaSels": [_enum_name(k_alpha_sel[i], "const_alpha_sel")
                      if i < len(k_alpha_sel) else "KASel_1"
                      for i in range(TEV_STAGES)],
        "TevColors": _colors_out(data.get("tevColor"), 4),
        "KonstColors": _colors_out(data.get("kColor"), KONST_COLORS),
        "TevStages": [tev_stage(stages[i]) if i < len(stages) else None
                      for i in range(TEV_STAGES)],
        "SwapModes": [swap_mode(swap_modes[i]) if i < len(swap_modes) else None
                      for i in range(SWAP_MODES)],
        "SwapTables": [swap_table(swap_tables[i]) if i < len(swap_tables) else None
                       for i in range(16)],
        "FogInfo": {
            "Type": _int(fog.get("type")),
            "Enable": _bool(fog.get("enable")),
            "Center": _int(fog.get("center")),
            "StartZ": _float(fog.get("startZ")),
            "EndZ": _float(fog.get("endZ")),
            "NearZ": _float(fog.get("nearZ")),
            "FarZ": _float(fog.get("farZ")),
            "Color": _color_out(fog.get("color") or [0, 0, 0, 0]),
            "RangeAdjustmentTable": [_float(v) / 256.0
                                     for v in (fog.get("adjTable") or [0] * 10)][:10],
        },
        "AlphCompare": {
            "Comp0": _enum_name(
                alpha_comp[0] if len(alpha_comp) > 0 else 7, "compare_type"),
            "Reference0": alpha_comp[1] if len(alpha_comp) > 1 else 0,
            "Operation": _enum_name(
                alpha_comp[2] if len(alpha_comp) > 2 else 1, "alpha_op"),
            "Comp1": _enum_name(
                alpha_comp[3] if len(alpha_comp) > 3 else 7, "compare_type"),
            "Reference1": alpha_comp[4] if len(alpha_comp) > 4 else 0,
        },
        "BMode": {
            "Type": _enum_name(
                blend[0] if len(blend) > 0 else 0, "blend_mode"),
            "SourceFact": _enum_name(
                blend[1] if len(blend) > 1 else 1, "blend_control"),
            "DestinationFact": _enum_name(
                blend[2] if len(blend) > 2 else 0, "blend_control"),
            "Operation": _enum_name(
                blend[3] if len(blend) > 3 else 3, "logic_op"),
        },
        "ZMode": {
            "Enable": bool(z_mode[0]) if len(z_mode) > 0 else True,
            "Function": _enum_name(
                z_mode[1] if len(z_mode) > 1 else 3, "compare_type"),
            "UpdateEnable": bool(z_mode[2]) if len(z_mode) > 2 else True,
        },
        "NBTScale": {
            "Unknown1": _int(nbt.get("enable")),
            "Scale": [_float(v) for v in (nbt.get("scale") or [1, 1, 1])][:3],
        },
    }
    return result


# --------------------------------------------------------------------------
# SuperBMD JSON -> MAT3
# --------------------------------------------------------------------------

def from_superbmd(obj, texture_indices=None):
    """A SuperBMD material JSON object -> ``(bmd_material, texture_indices)``.

    *texture_indices* maps the preset's ``TextureNames`` entries to TEX1
    indices of the target model; names that are not in the map stay ``None``.
    The second return value is the per-slot TEX1 index list for the material's
    texture slots.
    """
    obj = obj or {}
    tex_names = list(obj.get("TextureNames") or [])
    tex_names = [tex_names[i] if i < len(tex_names) else None
                 for i in range(TEXTURE_SLOTS)]
    resolved = []
    for i, name in enumerate(tex_names):
        index = None
        if name not in (None, "") and texture_indices:
            index = texture_indices.get(str(name))
        resolved.append(index)

    def tex_coord(entry):
        if not entry:
            return None
        return [_enum(entry.get("Type"), "texgen_type", 0),
                _enum(entry.get("Source"), "texgen_src", 0),
                _enum(entry.get("TexMatrixSource"), "tex_matrix_source", 0),
                0xFF]

    def tex_matrix(entry):
        if not entry:
            return None
        return {
            "projection": _enum(entry.get("Projection"), "texgen_type", 0),
            "type": _int(entry.get("Type")),
            "center": [_float(v) for v in (entry.get("EffectTranslation") or [0, 0, 0])][:3],
            "scale": [_float(v) for v in (entry.get("Scale") or [1, 1])][:2],
            "rotation": _rotation_in(entry.get("Rotation")),
            "translation": [_float(v) for v in (entry.get("Translation") or [0, 0])][:2],
            "matrix": _matrix_in(entry.get("ProjectionMatrix")),
        }

    def tev_order(entry):
        if not entry:
            return None
        return [_enum(entry.get("TexCoord"), "texcoord_id", 0),
                _enum(entry.get("TexMap"), "texmap_id", 0),
                _enum(entry.get("ChannelId"), "color_channel_id", 4),
                0xFF]

    def tev_stage(entry):
        if not entry:
            return None
        return {
            "u0": 0xFF,
            "colorIn": [_enum(entry.get("ColorInA"), "combine_color", 0),
                        _enum(entry.get("ColorInB"), "combine_color", 0),
                        _enum(entry.get("ColorInC"), "combine_color", 0),
                        _enum(entry.get("ColorInD"), "combine_color", 0)],
            "colorOp": _enum(entry.get("ColorOp"), "tev_op", 0),
            "colorBias": _enum(entry.get("ColorBias"), "tev_bias", 0),
            "colorScale": _enum(entry.get("ColorScale"), "tev_scale", 0),
            "colorClamp": 1 if entry.get("ColorClamp") else 0,
            "colorReg": _enum(entry.get("ColorRegId"), "tev_register", 0),
            "alphaIn": [_enum(entry.get("AlphaInA"), "combine_alpha", 0),
                        _enum(entry.get("AlphaInB"), "combine_alpha", 0),
                        _enum(entry.get("AlphaInC"), "combine_alpha", 0),
                        _enum(entry.get("AlphaInD"), "combine_alpha", 0)],
            "alphaOp": _enum(entry.get("AlphaOp"), "tev_op", 0),
            "alphaBias": _enum(entry.get("AlphaBias"), "tev_bias", 0),
            "alphaScale": _enum(entry.get("AlphaScale"), "tev_scale", 0),
            "alphaClamp": 1 if entry.get("AlphaClamp") else 0,
            "alphaReg": _enum(entry.get("AlphaRegId"), "tev_register", 0),
            "u19": 0xFF,
        }

    def channel(entry):
        if not entry:
            return None
        return [1 if entry.get("Enable") else 0,
                _enum(entry.get("MaterialSrcColor"), "color_src", 0),
                _flag_enum(entry.get("LitMask"), "light_id", 0),
                _enum(entry.get("DiffuseFunction"), "diffuse_fn", 0),
                _enum(entry.get("AttenuationFunction"), "j3d_attenuation", 0),
                _enum(entry.get("AmbientSrcColor"), "color_src", 0),
                0xFF, 0xFF]

    def swap_mode(entry):
        if not entry:
            return None
        return [_int(entry.get("RasSel")), _int(entry.get("TexSel")), 0xFF, 0xFF]

    def swap_table(entry):
        if not entry:
            return None
        return [_int(entry.get("R")), _int(entry.get("G")),
                _int(entry.get("B")), _int(entry.get("A"))]

    coords = list(obj.get("TexCoord1Gens") or [])
    coords2 = list(obj.get("PostTexCoordGens") or [])
    matrices = list(obj.get("TexMatrix1") or [])
    post_matrices = list(obj.get("PostTexMatrix") or [])
    orders = list(obj.get("TevOrders") or [])
    stages = list(obj.get("TevStages") or [])
    channels = list(obj.get("ChannelControls") or [])
    uses_channel_1 = False
    for index, order in enumerate(orders):
        if index < len(stages) and not stages[index]:
            continue
        if not order:
            continue
        try:
            channel_id = int(order.get("ChannelId", 4))
        except (TypeError, ValueError):
            channel_id = 4
        if channel_id in (1, 5):
            uses_channel_1 = True
            break
    swap_modes = list(obj.get("SwapModes") or [])
    swap_tables = list(obj.get("SwapTables") or [])
    color_sels = list(obj.get("ColorSels") or [])
    alpha_sels = list(obj.get("AlphaSels") or [])
    fog = obj.get("FogInfo") or {}
    alpha_comp = obj.get("AlphCompare") or {}
    blend = obj.get("BMode") or {}
    z_mode = obj.get("ZMode") or {}
    nbt = obj.get("NBTScale") or {}

    result = {
        "flags": _int(obj.get("Flag")),
        "cull": _enum(obj.get("CullMode"), "cull", 0),
        "colorChanCount": 2 if uses_channel_1 else 1,
        "matColor": _colors_in(obj.get("MaterialColors"), 2),
        "colorChan": [channel(channels[i]) if i < len(channels) else None
                      for i in range(4)],
        "ambColor": _colors_in(obj.get("AmbientColors"), 2),
        "light": _lights_in(obj.get("LightingColors"), 8),
        "texGenCount": sum(1 for entry in coords[:TEX_COORDS] if entry),
        "texCoord": [tex_coord(coords[i]) if i < len(coords) else None
                     for i in range(TEX_COORDS)],
        "texCoord2": [tex_coord(coords2[i]) if i < len(coords2) else None
                      for i in range(TEX_COORDS)],
        "texMtx": [tex_matrix(matrices[i]) if i < len(matrices) else None
                   for i in range(TEX_MATRICES)],
        "postTexMtx": [tex_matrix(post_matrices[i]) if i < len(post_matrices) else None
                       for i in range(POST_TEX_MATRICES)],
        "texNames": [None if name in (None, "") else str(name)
                     for name in tex_names],
        "kColor": _colors_in(obj.get("KonstColors"), KONST_COLORS),
        "kColorSel": [_enum(color_sels[i], "const_color_sel", 0)
                      if i < len(color_sels) else 0
                      for i in range(TEV_STAGES)],
        "kAlphaSel": [_enum(alpha_sels[i], "const_alpha_sel", 0)
                      if i < len(alpha_sels) else 0
                      for i in range(TEV_STAGES)],
        "tevOrder": [tev_order(orders[i]) if i < len(orders) else None
                     for i in range(TEV_ORDERS)],
        "tevColor": _colors_in(obj.get("TevColors"), 4),
        "tevStageCount": sum(1 for entry in stages[:TEV_STAGES] if entry),
        "tevStage": [tev_stage(stages[i]) if i < len(stages) else None
                     for i in range(TEV_STAGES)],
        "tevSwapMode": [swap_mode(swap_modes[i]) if i < len(swap_modes) else None
                        for i in range(SWAP_MODES)],
        "tevSwapTable": [
            swap_table(swap_tables[i])
            if i < len(swap_tables) and swap_tables[i] is not None
            else [0, 1, 2, 3]
            for i in range(SWAP_TABLES)
        ],
        "fog": {
            "type": _int(fog.get("Type")),
            "enable": 1 if fog.get("Enable") else 0,
            "center": _int(fog.get("Center")),
            "startZ": _float(fog.get("StartZ")),
            "endZ": _float(fog.get("EndZ")),
            "nearZ": _float(fog.get("NearZ")),
            "farZ": _float(fog.get("FarZ")),
            "color": _color_in(fog.get("Color"), (0, 0, 0, 0)),
            "adjTable": [int(round(_float(v) * 256)) & 0xFFFF
                         for v in (fog.get("RangeAdjustmentTable") or [0] * 10)][:10],
        },
        "unknown12": [0xFFFF] * 12,
        "dither": 1 if obj.get("Dither") else 0,
        "alphaComp": [
            _enum(alpha_comp.get("Comp0"), "compare_type", 7),
            _int(alpha_comp.get("Reference0")),
            _enum(alpha_comp.get("Operation"), "alpha_op", 1),
            _enum(alpha_comp.get("Comp1"), "compare_type", 7),
            _int(alpha_comp.get("Reference1")),
            0xFF, 0xFF, 0xFF,
        ],
        "blend": [_enum(blend.get("Type"), "blend_mode", 0),
                  _enum(blend.get("SourceFact"), "blend_control", 1),
                  _enum(blend.get("DestinationFact"), "blend_control", 0),
                  _enum(blend.get("Operation"), "logic_op", 3)],
        "zMode": [1 if z_mode.get("Enable", True) else 0,
                  _enum(z_mode.get("Function"), "compare_type", 3),
                  1 if z_mode.get("UpdateEnable", True) else 0,
                  0xFF],
        "zCompLoc": 1 if obj.get("ZCompLoc") else 0,
        "nbtScale": {
            "enable": _int(nbt.get("Unknown1")),
            "scale": [_float(v) for v in (nbt.get("Scale") or [1, 1, 1])][:3],
        },
    }
    indirect = obj.get("IndTexEntry")
    result["indirect"] = (_indirect_in(indirect).hex() if indirect else None)
    return result, resolved
