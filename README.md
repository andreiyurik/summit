# Summit

A 30-second first-person film of a climb along the summit ridge of Everest, as a helmet camera would see it. Built with Python and Blender Cycles; the sound is synthesized. The code was written with Claude Opus 5.6.

![One more step towards the summit](docs/frames/summit.jpg)

[Инструкция на русском](docs/README.ru.md)

## What happens

| Time | |
|---|---|
| 0 s | Heavy steps up the ridge, the summit ahead |
| 7 s | A look over the edge, down to a sea of clouds |
| 13 s | The storm hits: only hands, rope and footprints are left |
| 19 s | A slip. The rope catches, and the climber's head hangs over the drop |
| 23 s | The ice axe bites on the second swing |
| 27 s | The white tears open. One more step |

| | |
|---|---|
| ![The climb](docs/frames/climb.jpg) | ![Over the edge](docs/frames/void.jpg) |
| ![The storm](docs/frames/storm.jpg) | ![Hanging over the drop](docs/frames/edge.jpg) |
| ![The axe](docs/frames/axe.jpg) | |

## How it is made

1. **Performance.** `story.py` defines the whole film as functions of time: steps, breath, gaze, gusts, the fall. Picture, weather and sound all read it, so they stay in sync.
2. **Mountain.** `landscape.py` starts from real elevation data around Everest and adds fine relief, snow, rock, footprints and clouds in one polar mesh that is densest near the camera.
3. **Gear.** `gear.py` models gloves, down sleeves, boots, crampons and the axe as signed distance fields.
4. **Picture.** `climb.py` renders through a 122° fisheye lens with motion blur in Cycles.
5. **Weather.** `weather.py` cleans up noise using neighbouring frames, then adds the storm, spindrift, breath, ice on the lens and the camera's tone.
6. **Sound.** `sound.py` synthesizes wind, breath, steps, rope and heartbeat.

## Render it

You need [uv](https://docs.astral.sh/uv/), Blender 5.2 and, for reasonable speed, an NVIDIA RTX card. Blender must be on the `PATH`, in its default Windows folder, or named in the `BLENDER` variable.

```
uv run build.py test
uv run build.py film
```

`test` downloads the elevation data (about 160 MB), renders five frames and estimates the time for the whole film. `film` writes `renders/summit.mp4`; it can be stopped and started again. Add `--cpu` to render without a graphics card, `--quality 0.6` if video memory runs out.

## What is real and what is not

The ridge direction, the summit and the surrounding peaks come from elevation data with 30 m resolution. Everything finer is procedural. The face to the right of the ridge is deliberately steeper than in reality.

## Credits

- Elevation: Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- Rock texture: [Rock Face 03](https://polyhaven.com/a/rock_face_03) by Poly Haven, CC0.
- The idea of cleaning up noise along the known camera path, and of rendering in short batches, comes from [Squirrel View](https://github.com/Zambrini/squirrel-view-opus-5-6).

Code is under the [MIT License](LICENSE).
