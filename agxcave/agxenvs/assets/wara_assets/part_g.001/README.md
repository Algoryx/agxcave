# WARA part G visual material

The visual mesh uses one UV atlas with three material regions. The maps deliberately keep those regions explicit instead of using intermediate metallic values:

| Region | Base colour (sRGB) | Roughness | Metallic |
| --- | --- | ---: | ---: |
| Cast body | `(120, 124, 125)` | `138/255` | `1.0` |
| Moulded plastic | `(27, 29, 30)` | `120/255` | `0.0` |
| Steel fasteners | `(112, 117, 120)` | `76/255` | `1.0` |

The base-colour map is colour data. The roughness and metallic maps are linear material data. Atlas colours extend into unused UV space to prevent dark seams when mip maps are sampled.

These maps affect rendering only. The physical/contact material remains configured by the WARA task.
