import os
import sys
import bpy
import numpy as np
import PyOpenColorIO as ocio

config = ocio.Config.CreateFromFile(os.path.join(bpy.utils.system_resource("DATAFILES"), "colormanagement", "config.ocio"))
pipeline = ocio.LegacyViewingPipeline()
pipeline.setDisplayViewTransform(ocio.DisplayViewTransform(src=ocio.ROLE_SCENE_LINEAR, display="sRGB", view="AgX"))
pipeline.setLooksOverrideEnabled(True)
pipeline.setLooksOverride("AgX - Medium High Contrast")
cpu = pipeline.getProcessor(config, config.getCurrentContext()).getDefaultCPUProcessor()
steps = 2.0 ** np.linspace(-12, 7, 49)
steps[0] = 0
r, g, b = np.meshgrid(steps, steps, steps, indexing="ij")
table = np.stack([r, g, b], -1).astype(np.float32).reshape(-1, 3).copy()
cpu.applyRGB(table)
np.save(sys.argv[-1], table.reshape(49, 49, 49, 3))
print("tone", table.min(), table.max())
