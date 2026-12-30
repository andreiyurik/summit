import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kit import *

land = np.load(ROOT / "work/landscape.npz")
mountain = raw_mesh("mountain", land["verts"], land["quads"], landscape_material(), floats={"rock": land["rock"]})
raw_mesh("clouds", land["cloud_verts"], land["cloud_quads"], cloud_material(), floats={"cover": land["cover"]})
close = land["verts"][np.hypot(land["verts"][:, 0], land["verts"][:, 1]) < 90]


def ground(x, y, reach=0.10):
    d = np.hypot(close[:, 0] - x, close[:, 1] - y)
    hit = d < reach
    return float(close[hit, 2].mean()) if hit.any() else float(close[d.argmin(), 2])


for side, x, y, turn in ((1, 0.170, 0.80, -10), (-1, -0.150, 0.42, 9)):
    z = ground(x, y + 0.08) + (0.075 if side > 0 else 0.004)
    place = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(turn), 4, "Z") @ Matrix.Rotation(math.radians(20 if side > 0 else -17), 4, "X")
    gear("boot", gaiter, place)
    gear("sole", rubber, place)
    gear("crampon", steel, place)
    gear("straps", webbing, place)
    top = place @ Vector((0, -0.012, 0.30))
    knee = place @ Vector((0, -0.05, 0.57)) if side > 0 else Vector((x * 1.08, y - 0.10, top.z + 0.20))
    hip = Vector((0.105 * side, -0.10, 0.90))
    gear("shin", suit, pole(top, knee, 0.32))
    gear("knee", suit, Matrix.Translation(knee) @ Matrix.Diagonal((0.86, 0.86, 0.86, 1)))
    gear("thigh", suit, pole(knee, hip, 0.44))

right = frame((0.35, 0.60, 1.05), (-0.30, 0.93, -0.12), (0.18, 0.1, 1))
left = frame((-0.33, 0.64, 1.10), (0.52, 0.80, -0.08), (-0.12, -0.05, 1))
for tag, hand, shoulder in (("right", right, (0.24, -0.12, 1.42)), ("left", left, (-0.24, -0.12, 1.42))):
    gear("glove_" + tag, shell, hand)
    gear("sleeve_" + tag, suit, hand)
    elbow = hand @ Vector((-0.42, 0, 0))
    gear("knee", suit, Matrix.Translation(elbow) @ Matrix.Diagonal((0.72, 0.72, 0.72, 1)))
    gear("thigh", suit, pole(elbow, shoulder, 0.44) @ Matrix.Diagonal((0.78, 0.78, 1, 1)))

axe = right @ Matrix.Translation((0.055, 0, -0.030)) @ Matrix.Rotation(math.radians(9), 4, "Y")
gear("axe_head", steel, axe)
shaft = [axe @ Vector((0, 0.05 * max(0, t - 0.35) ** 2, -0.05 - 0.56 * t)) for t in np.linspace(0, 1, 40)]
tube("shaft", shaft, 0.0135, alloy, 20)
tube("spike", [shaft[-1], shaft[-1].lerp(shaft[-3], -0.5), shaft[-1].lerp(shaft[-3], -2.6)], 0.008, steel, 12)

grip = left @ Vector((0.055, 0, -0.032))
ahead = left @ Vector((0.055, 0.11, -0.036))
behind = left @ Vector((0.055, -0.11, -0.036))
anchor = Vector((-0.62, 8.2, ground(-0.62, 8.2) + 0.42))
second = Vector((-0.10, 27.0, ground(-0.10, 27.0) + 0.45))
third = Vector((1.6, 62.0, ground(1.6, 62.0) + 0.4))
back = Vector((-0.75, -2.5, ground(-0.6, -1.0) + 0.9))
tube("rope", sag(back, behind, 0.10, 60)[:-1] + [behind, grip, ahead] + sag(ahead, anchor, 0.30, 900)[1:], 0.0053, line)
tube("rope_far", sag(anchor, second, 0.55, 500) + sag(second, third, 1.1, 300)[1:], 0.0055, line)
for spot in (anchor, second, third):
    tube("picket", [spot + Vector((0.02, 0.03, 0.10)), spot - Vector((0.03, -0.12, 0.62))], 0.017, alloy, 6)
    tube("sling", [spot + Vector((math.cos(a) * 0.035, 0, math.sin(a) * 0.055)) for a in np.linspace(0, 6.4, 24)], 0.006, webbing, 8)

ring = [behind + Vector((0.013 * math.cos(a), -0.035 + 0.0 * a, -0.030 + 0.052 * math.sin(a))) for a in np.linspace(0, 2 * math.pi, 40)]
tube("carabiner", ring, 0.0050, steel, 12)
tube("leash", sag(ring[30], (-0.04, 0.02, 0.98), 0.13, 160), 0.0045, tether, 12)

def climber(y, color, lean, name):
    x = float(crest(y)) + 0.12
    z = ground(x, y, 0.25)
    cloth = gear_material(name, color, 0.6, sheen=0.2, dust=0.5)
    at = lambda a, b, c: Vector((x + a, y + b, z + c))
    pelvis = at(0, 0.0, 0.88)
    chest = at(0.02, -0.20 - lean, 1.30)
    blob = lambda p, mat, sx, sy, sz: gear("knee", mat, Matrix.Translation(p) @ Matrix.Diagonal((sx, sy, sz, 1)))
    blob(pelvis, cloth, 1.55, 1.3, 1.3)
    blob((pelvis + chest) / 2, cloth, 1.6, 1.35, 2.1)
    blob(chest, cloth, 1.85, 1.4, 1.7)
    blob(chest + Vector((0, 0.21, 0.02)), gaiter, 1.35, 1.2, 2.5)
    blob(chest + Vector((0, -0.09, 0.30)), alloy, 1.05, 1.2, 1.12)
    blob(chest + Vector((0, -0.17, 0.25)), rubber, 0.8, 0.62, 0.6)
    for side, stride in ((1, -0.30), (-1, 0.16)):
        foot = Vector((x + 0.12 * side, y + stride, ground(x + 0.12 * side, y + stride, 0.25)))
        gear("boot", gaiter, Matrix.Translation(foot) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Rotation(math.radians(17), 4, "X"))
        knee = (foot + pelvis) / 2 + Vector((0.03 * side, -0.14, 0.08))
        gear("shin", cloth, pole(foot + Vector((0, 0, 0.26)), knee, 0.32))
        gear("thigh", cloth, pole(knee, pelvis + Vector((0.09 * side, 0, 0)), 0.44))
        elbow = chest + Vector((0.31 * side, -0.10, -0.16))
        hand = chest + Vector((0.27 * side, -0.38, -0.20 - 0.12 * side))
        gear("thigh", cloth, pole(elbow, chest + Vector((0.18 * side, 0, 0.12)), 0.44) @ Matrix.Diagonal((0.72, 0.72, 1, 1)))
        gear("shin", cloth, pole(hand, elbow, 0.32) @ Matrix.Diagonal((0.68, 0.68, 1, 1)))
        blob(hand, shell, 0.55, 0.65, 0.55)


def crest(y):
    ease = lambda a, b: (lambda t: t * t * (3 - 2 * t))(min(1, max(0, (y - a) / (b - a))))
    return 0.9 * math.sin(y / 13.0) * ease(1, 14) + 2.4 * math.sin(y / 41.0) * ease(5, 60)


climber(15.0, (0.85, 0.36, 0.01, 1), 0.10, "yellow")
climber(21.0, (0.02, 0.16, 0.55, 1), 0.04, "blue")
climber(24.5, (0.60, 0.04, 0.02, 1), 0.12, "red")


snow_bits, g = material("bits")
g.finish(g.add("BsdfPrincipled", Base_Color=(0.88, 0.91, 0.94, 1), Roughness=0.7).outputs[0])
rng = np.random.default_rng(4)
count = 1500
by = rng.uniform(0.2, 1, count) ** 1.8 * 11
bx = np.array([crest(v) for v in by]) + rng.normal(0.1, 0.42, count)
size = 0.0035 + rng.pareto(3.2, count) * 0.0045
size = np.minimum(size, 0.028)
bz = np.array([ground(u, v, 0.03) for u, v in zip(bx, by)]) + size * 0.35
scatter("chunks", np.stack([bx, by, bz], -1), size, None, snow_bits, 5)

wind = (0.86, -0.42, 0.10)
flurry = 2600
direction = np.stack([rng.normal(0, 0.9, flurry), rng.uniform(0.25, 1.3, flurry), rng.normal(-0.55, 0.45, flurry)], -1)
direction /= np.linalg.norm(direction, axis=1)[:, None]
reach = rng.uniform(0.5, 9, flurry)
spots = np.array(EYE) + direction * reach[:, None]
scatter("spindrift", spots, rng.uniform(0.0005, 0.0013, flurry) * (0.6 + reach * 0.22), (wind, 5.0), snow_bits, 6)

ball = gear("knee", suit, Matrix.Translation((0, -0.16, 1.16)) @ Matrix.Diagonal((2.0, 1.35, 3.6, 1)))
ball.visible_camera = False

world = bpy.data.worlds.new("sky")
scene.world = world
world.use_nodes = True
tree = world.node_tree
tree.nodes.clear()
sky = tree.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_disc = False
sky.sun_elevation = math.radians(SUN_HEIGHT)
sky.sun_rotation = math.radians(SUN_BEARING)
sky.altitude = 8500
sky.air_density = 1.0
sky.aerosol_density = 0.6
sky.ozone_density = 1.0
background = tree.nodes.new("ShaderNodeBackground")
background.inputs[1].default_value = SET.get("sky", 0.12)
tree.links.new(sky.outputs[0], background.inputs[0])
tree.links.new(background.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs[0])

b, h = math.radians(SUN_BEARING), math.radians(SUN_HEIGHT)
toward = Vector((math.sin(b) * math.cos(h), math.cos(b) * math.cos(h), math.sin(h)))
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = SET.get("sun", 4.6)
sun.data.angle = math.radians(0.55)
sun.data.color = (1.0, 0.93, 0.83)
sun.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
scene.collection.objects.link(sun)

lens = bpy.data.cameras.new("gopro")
lens.type = "PANO"
lens.panorama_type = "FISHEYE_EQUISOLID"
lens.sensor_width = 36
lens.fisheye_fov = math.radians(200)
lens.fisheye_lens = 18 / (2 * math.sin(math.radians(SET.get("fov", 143)) / 4))
lens.clip_start = 0.01
lens.clip_end = 200000
camera = bpy.data.objects.new("gopro", lens)
camera.location = EYE
camera.rotation_euler = (math.radians(90 + SET["pitch"]), math.radians(SET.get("roll", 2.5)), math.radians(-SET["yaw"]))
scene.collection.objects.link(camera)
scene.camera = camera

scene.render.engine = "CYCLES"
scene.cycles.samples = SET["samples"]
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.transparent_max_bounces = 12
scene.cycles.sample_clamp_indirect = 6
scene.render.threads_mode = "FIXED"
scene.render.threads = SET["threads"]
scene.render.resolution_x = SET["width"]
scene.render.resolution_y = SET["height"]
if "border" in SET:
    scene.render.use_border = scene.render.use_crop_to_border = True
    scene.render.border_min_x, scene.render.border_max_x, scene.render.border_min_y, scene.render.border_max_y = SET["border"]
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = SET["exposure"]
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(ROOT / f"renders/{SET['out']}.png")
if SET["save"]:
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "summit.blend"))
bpy.ops.render.render(write_still=True)
if SET.get("exr"):
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "16"
    bpy.data.images["Render Result"].save_render(str(ROOT / f"work/{SET['out']}.exr"), scene=scene)
