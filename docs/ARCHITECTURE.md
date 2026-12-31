# How Summit is made

[По-русски](ARCHITECTURE.ru.md) · [Watch the film](https://github.com/andreiyurik/summit/releases/latest)

The whole film comes out of about 2,200 lines of Python. There is no `.blend` file, no hand-made model and no recorded sound. The only outside material is elevation data around Everest and one scanned rock texture.

![One frame at four stages](stages.jpg)

*The same frame (12.9 s): Blender's render, its depth, the clean-up from neighbouring frames, and the finished frame with the storm.*

## Overview

```mermaid
flowchart TD
    story["story.py<br/>the script as functions of time"]
    dem["Copernicus elevation data"] --> terrain["terrain.py<br/>crop around the summit"]
    terrain --> land["landscape.py<br/>mountain, snow, footprints, clouds"]
    ridge["ridge.py<br/>shape of the ridge"] --> land
    ridge --> story
    gear["gear.py + relax.py<br/>gloves, sleeves, boots, axe"] --> climb
    land --> climb["climb.py<br/>Blender Cycles"]
    story --> climb
    climb --> exr["720 EXR frames<br/>colour + depth"]
    exr --> weather["weather.py<br/>clean-up, storm, lens, tone"]
    story --> weather
    tone["tone.py<br/>AgX colour table"] --> weather
    story --> sound["sound.py<br/>synthesized sound"]
    weather --> ffmpeg["ffmpeg"]
    sound --> ffmpeg
    ffmpeg --> film["summit.mp4"]
```

`build.py` downloads the data, runs the stages in order and assembles the video.

## The main idea: one script for everything

`story.py` stores no animation. It answers one question: what is happening at second *t*? Where the eyes are and where they look, where hands and feet are, how hard the wind blows, how far one can see, which part of a breath it is.

Picture, storm and sound all call the same functions. A gust shakes the camera, drives the snow and howls in the ears at the same moment, and steam appears exactly on the exhale. Nothing is synchronised in an edit, because there is no edit: the film is one continuous shot.

Randomness (trembling hands, uneven wind) uses fixed seeds, so the motion is the same on every run.

## Stages

### 1. Mountain: `terrain.py`, `ridge.py`, `landscape.py`

- **Base:** the 30 m Copernicus elevation model, cropped to 45 km around Everest.
- **A polar mesh** centred on the climber reaches from 10 cm to 44 km, densest at the feet and in the direction the camera looks. That way 4.1 million vertices cover both a boot print and the horizon.
- **Close by** (up to 28 m) a formula in `ridge.py` shapes the ridge. By 170 m it has blended into the real terrain.
- **Detail** is layered noise, from rock ribs hundreds of metres long to centimetres of crust. A layer is used only where the mesh is fine enough to show it.
- **Footprints** are pressed into the geometry, with a raised rim and a sole pattern.
- **The sea of clouds** is a separate surface at about 6,400 m. The curvature of the Earth is included.

### 2. Gear: `gear.py`, `relax.py`

Gloves, down sleeves, boots, crampons and the axe are signed distance fields: formulas that give the distance to the surface from any point. Shapes blend smoothly, folds are added, and marching cubes turns the result into a mesh. `relax.py` smooths the sleeves without shrinking them.

### 3. Camera work: `climb.py`, `kit.py`

- **Blender Cycles** traces paths on the graphics card. Materials are built from nodes in code.
- **The camera** is a 122° fisheye, like an action camera on a helmet.
- **The arms** are bent anew for every frame, with the elbow solved from shoulder and hand. Meshes carry vertex velocities, so the motion blur is rendered, not painted on.
- **The output** is EXR with linear colour and the depth of every pixel, which the next stage needs.

### 4. Weather and lens: `weather.py`

The storm is not rendered in Blender. It is added afterwards, but in three dimensions and using depth, so its strength can be changed without rendering again.

1. **Noise clean-up.** The camera path is known exactly, so pixels from two frames before and two after are moved to where they belong in the current frame and averaged. A neighbour is ignored where depth or colour disagree, and during fast jerks.
2. **Haze and spindrift** are summed over 14 depth layers and follow the shape of the ridge.
3. **Snowflakes:** up to 16,000 particles fly with the wind, hide behind objects and stretch into streaks.
4. **Chunks of snow** from the slip and the axe follow ballistic paths.
5. **Breath, sun glare, frost and snow on the glass.**
6. **Camera tone:** Blender's AgX curve, colour fringes, tunnel vision, grain, sharpening.

### 5. Sound: `sound.py`

Everything is synthesized, with no samples. Wind is filtered noise, different for each ear. Snow crunches with hundreds of tiny clicks. Breath, metal and heartbeat are also built from noise and sine waves. When the head hangs over the drop, the world goes dull and leaves only heart, breath and ringing ears.

### 6. Assembly: `build.py`

- Blender restarts every 48 frames so memory does not build up.
- A frame is written under a temporary name and then renamed, so a stopped render continues where it left off.
- Files are checked: a broken frame, or one of the wrong size, is rendered again.

## Numbers for this render

| | |
|---|---|
| Command | `uv run build.py film --samples 128` |
| Graphics card | GeForce RTX 3070 Ti Laptop, 8 GB |
| Frame | 1920×1080, 128 samples per pixel, typically 22 s |
| Whole film | 720 frames, about 4.5 hours with the card doing nothing else |
| Mesh | mountain 4.1 million vertices, clouds 1.1 million |
| Intermediate frames | 8 GB of EXR |
| Video | H.264, CRF 14, 92 Mbit/s, AAC sound at 320 kbit/s |

## Where things are

| File | Job |
|---|---|
| `build.py`, `render.json` | runs the stages, settings |
| `tools/story.py` | motion, gaze, wind, visibility, breath |
| `tools/terrain.py`, `ridge.py`, `landscape.py` | mountain and clouds |
| `tools/gear.py`, `relax.py` | gear |
| `tools/kit.py`, `climb.py` | materials, scene and rendering in Blender |
| `tools/tone.py`, `film.py` | colour curve and EXR reading |
| `tools/weather.py` | weather, lens, tone |
| `tools/sound.py` | sound |
| `tools/noise.py` | noise shared by all stages |
| `tools/sheet.py` | contact sheet for checking frames |
| `tools/scene.py`, `gopro.py` | early single-image tools, not used by the film build |

## Simplifications

- The ridge direction, the summit and the surrounding peaks are real. Everything finer than 30 m is invented by code, and the slope on the right is deliberately steeper than in reality.
- Snow is not simulated: the footprints are made in advance and it does not give way underfoot.
- The clouds are a surface, not a volume, so the camera could not fly through them.
