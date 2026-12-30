import pathlib
import sys
import numpy as np
from PIL import Image, ImageDraw
from film import agx, load

folder, target, width, columns = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tiles = []
for f in sorted(folder.iterdir()):
    im = Image.fromarray((agx(load(f)[0]) * 255).astype(np.uint8)) if f.suffix == ".exr" else Image.open(f).convert("RGB")
    im = im.resize((width, width * im.height // im.width))
    ImageDraw.Draw(im).text((5, 3), f"{int(f.stem) / 24:.1f}s", fill=(255, 0, 0))
    tiles.append(im)
w, h = tiles[0].size
page = Image.new("RGB", (w * columns, h * -(-len(tiles) // columns)))
for i, im in enumerate(tiles):
    page.paste(im, (i % columns * w, i // columns * h))
page.save(target, quality=90)
