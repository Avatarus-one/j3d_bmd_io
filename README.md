# J3D BMD / BLS / BCK / BLK / BTP / BPK / BRK / BTK / BTI / KCL Import & Export for Blender (Zelda: Twilight Princess / Dusklight)

Imports and exports Nintendo J3D models (`.bmd`, `.bdl` read-only), shape keys (`.bls`), joint animations (`.bck`), shape-key animations (`.blk`), texture-pattern animations (`.btp`), material-color animations (`.bpk`),
TEV color animations (`.brk`), texture matrix animations (`.btk`), textures (`.bti`) and collision (`.kcl`).

## Features

* **Models**: BMD import/export and BDL import (read-only) with the original vertex, joint, material, shape and texture order.
* **Textures**: GX formats, external `texc` textures, BTI import/export.
* **Materials**: TEV Stage Editor, render settings, shader JSON import/export and material animation preview.
* **Shape keys**: BLS import/export.
* **Animations**: BCK, BLK, BTP, BPK, BRK and BTK import/export, copying and retargeting animations between armatures.
* **Collision**: KCL import/export.

## Installation (Blender 4.2 - 5.x)

Download this code as ZIP, then in Blender open *Edit -> Preferences -> Get Extensions -> Install from Disk...* and pick the ZIP.
The operators are under *File -> Import / Export* and in *3D View > Sidebar > J3D*.

## Documentation

See the [Wiki](https://github.com/Avatarus-one/j3d_bmd_io/wiki) for installation details and usage.

## Disclaimer

This add-on is provided "as is", without warranty of any kind (GPL-3.0-or-later). It is an unofficial fan tool, not affiliated with Nintendo
or the Dusklight / Twilit Realm project. Always keep backups of your original game files.
