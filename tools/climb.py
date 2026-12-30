import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kit import *
import story

OUT = ROOT / "work" / SET.get("shots", "climb")
OUT.mkdir(exist_ok=True)
SUN_AT = (72.0, 25.0)


def light_mountain():
    mat, g = material("light_mountain")
    at = g.add("NewGeometry").outputs["Position"]
    far = g.add("CameraData").outputs["View Distance"]
    mask = g.add("Attribute", {"attribute_name": "rock"}).outputs["Fac"]
    broken = g.mix(g.ramp(far, 30, 200), g.noise(at, 3.0, 2), g.noise(at, 0.06, 4, 0.75))
    rock = g.ramp(g.math("ADD", mask, g.math("MULTIPLY", g.math("SUBTRACT", broken, 0.5), g.ramp(far, 30, 200, 0.55, 1.8))), 0.42, 0.62)
    stone = g.mix(broken, (0.035, 0.037, 0.042, 1), (0.20, 0.19, 0.18, 1))
    bump = g.add("Bump", Height=g.noise(at, 40, 2), Distance=0.012, Strength=g.ramp(far, 12, 3, 0, 0.6)).outputs[0]
    color = g.mix(rock, (0.86, 0.885, 0.915, 1), stone)
    g.finish(hazed(g, g.add("BsdfDiffuse", Color=color, Normal=bump).outputs[0]))
    return mat


def light_cloud():
    mat, g = material("light_cloud")
    cover = g.add("Attribute", {"attribute_name": "cover"}).outputs["Fac"]
    body = g.add("AddShader", i0=g.add("BsdfDiffuse", Color=(0.80, 0.81, 0.83, 1)).outputs[0], i1=g.add("Emission", Color=(0.80, 0.88, 1.0, 1), Strength=0.42).outputs[0]).outputs[0]
    g.finish(g.add("MixShader", i0=g.ramp(cover, 0.12, 0.75), i1=g.add("BsdfTransparent").outputs[0], i2=hazed(g, body)).outputs[0])
    return mat


LIGHT = SET.get("light", True)
land = np.load(ROOT / "work/landscape_up.npz")
raw_mesh("mountain", land["verts"], land["quads"], light_mountain() if LIGHT else landscape_material(), floats={"rock": land["rock"]})
raw_mesh("clouds", land["cloud_verts"], land["cloud_quads"], light_cloud() if LIGHT else cloud_material(), floats={"cover": land["cover"]})

V = lambda p: Vector([float(c) for c in p])
UNSET = Matrix.Identity(4)
legs = {s: {p: gear(p, m, UNSET) for p, m in (("boot", gaiter), ("sole", rubber), ("crampon", steel), ("straps", webbing), ("shin", suit), ("knee", suit), ("thigh", suit))} for s in (1, -1)}
gloves = {1: gear("glove_right", shell, UNSET), -1: gear("glove_left", shell, UNSET)}


def moving_mesh(name, verts, faces, mat):
    ob = raw_mesh(name, verts, faces, mat, vectors={"velocity": np.zeros((len(verts), 3), np.float32), "rest": verts})
    return ob


def update(ob, now, soon, span):
    me = ob.data
    me.vertices.foreach_set("co", now.astype(np.float32).ravel())
    me.attributes["velocity"].data.foreach_set("vector", ((soon - now) / span).astype(np.float32).ravel())
    me.update()
    ob.update_tag()


class Arm:
    def __init__(self, part):
        data = np.load(ROOT / f"work/gear_{part}.npz")
        self.rest = data["v"].astype(np.float64)
        self.ob = moving_mesh(part, data["v"], data["f"], sleeve_cloth)
        t = np.clip((-self.rest[:, 0] - 0.42 + 0.085) / 0.17, 0, 1)
        self.bend = t * t * (3 - 2 * t)

    def place(self, m, elbow, shoulder):
        p = self.rest.copy()
        beyond = np.minimum(p[:, 0] + 0.42, 0)
        p[:, 0] += beyond * ((shoulder - elbow).length / 0.36 - 1)
        q = p @ np.array(m.to_3x3()).T + np.array(m.translation) - np.array(elbow)
        back, on = -np.array(m.col[0].to_3d()), np.array((shoulder - elbow).normalized())
        n = np.cross(back, on)
        size = np.linalg.norm(n)
        if size < 1e-6:
            return q + np.array(elbow)
        n /= size
        a = self.bend * np.arctan2(size, back @ on)
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        return q * c + np.cross(n, q) * s + n * (q @ n)[:, None] * (1 - c) + np.array(elbow)


sleeves = {1: Arm("arm_right"), -1: Arm("arm_left")}
long_shaft = [(0, 0, -0.05 - 0.78 * t) for t in np.linspace(0, 1, 30)]
axe_parts = [gear("axe_head", steel, UNSET), tube("shaft", long_shaft, 0.0135, alloy, 18), tube("spike", [(0, 0, -0.82), (0, 0, -0.85), (0, 0, -0.90)], 0.008, steel, 10)]

ANCHOR = Vector((-0.62, 8.6, story.ground(-0.62, 8.6) + 0.42))
BACK = Vector((-0.45, -2.6, story.ground(-0.45, -2.6) + 0.35))
ROPE = (24, 90)
SIDES = 10


def rope_shape(points):
    p = np.array(points)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    a = np.cross(t, (0.0, 0.0, 1.0))
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(a, t)
    w = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    return (p[:, None] + 0.0055 * (a[:, None] * np.cos(w)[None, :, None] + b[:, None] * np.sin(w)[None, :, None])).reshape(-1, 3)


grid = np.arange(sum(ROPE) * SIDES).reshape(-1, SIDES)
turned = np.roll(grid, -1, axis=1)
rope_faces = np.stack([grid[:-1], turned[:-1], turned[1:], grid[1:]], -1).reshape(-1, 4)
around = np.tile(np.linspace(0, 1, SIDES, endpoint=False), sum(ROPE))
along = np.repeat(np.concatenate([np.linspace(-2.6, 0, ROPE[0]), np.linspace(0, 8.2, ROPE[1])]), SIDES)
cord = moving_mesh("rope", np.random.default_rng(0).normal(size=(sum(ROPE) * SIDES, 3)), rope_faces, line)
cord.data.attributes.new("along", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.stack([around, along, along * 0], -1).astype(np.float32).ravel())
tube("picket", [ANCHOR + Vector((0, 0, 0.10)), ANCHOR - Vector((0, -0.08, 0.62))], 0.017, alloy, 6)
next_anchor = Vector((0.0, 27.0, story.ground(0.0, 27.0) + 0.4))
tube("rope_far", sag(ANCHOR, next_anchor, 0.5, 200), 0.0055, line)


def partner():
    root = bpy.data.objects.new("partner", None)
    scene.collection.objects.link(root)
    cloth = gear_material("partner", (0.85, 0.36, 0.01, 1), 0.6, sheen=0.2, dust=0.5)
    made = []
    put = lambda part, mat, m: made.append(gear(part, mat, m))
    blob = lambda p, mat, *s: put("knee", mat, Matrix.Translation(p) @ Matrix.Diagonal((*s, 1)))
    pelvis, chest = Vector((0, 0, 0.90)), Vector((0, 0.24, 1.32))
    blob(pelvis, cloth, 1.5, 1.3, 1.3)
    blob((pelvis + chest) / 2, cloth, 1.55, 1.35, 2.0)
    blob(chest, cloth, 1.8, 1.4, 1.7)
    blob(chest + Vector((0, -0.20, 0.0)), gaiter, 1.35, 1.2, 2.6)
    blob(chest + Vector((0, 0.10, 0.30)), alloy, 1.05, 1.2, 1.12)
    for side, stride, rise in ((1, 0.34, 0.12), (-1, -0.12, -0.04)):
        foot = Vector((0.12 * side, stride, rise))
        put("boot", gaiter, Matrix.Translation(foot) @ Matrix.Rotation(math.radians(17), 4, "X"))
        knee = (foot + pelvis) / 2 + Vector((0.03 * side, 0.13, 0.08))
        put("shin", cloth, pole(foot + Vector((0, 0, 0.26)), knee, 0.32))
        put("thigh", cloth, pole(knee, pelvis + Vector((0.09 * side, 0, 0)), 0.44))
        elbow = chest + Vector((0.27 * side, 0.12, -0.20))
        hand = chest + Vector((0.25 * side, 0.40, -0.18))
        put("thigh", cloth, pole(elbow, chest + Vector((0.18 * side, 0, 0.12)), 0.44) @ Matrix.Diagonal((0.72, 0.72, 1, 1)))
        put("shin", cloth, pole(hand, elbow, 0.32) @ Matrix.Diagonal((0.68, 0.68, 1, 1)))
    for ob in made:
        ob.parent = root
    return root


friend = partner()

snow_bits, g = material("bits")
g.finish(g.add("BsdfPrincipled", Base_Color=(0.88, 0.91, 0.94, 1), Roughness=0.7).outputs[0])
rng = np.random.default_rng(4)
crumbs = 2600
cy = rng.uniform(0.1, 1, crumbs) ** 1.5 * 9
cx = np.array([float(story.path(v)) for v in cy]) + np.where(rng.random(crumbs) < 0.6, rng.normal(0.0, 0.34, crumbs), rng.uniform(0.1, 1.35, crumbs))
grit = np.minimum(0.0022 + rng.pareto(2.8, crumbs) * 0.0036, 0.030)
cz = np.array([story.ground(u, v) for u, v in zip(cx, cy)]) + grit * 0.45 + 0.012
scatter("crumbs", np.stack([cx, cy, cz], -1), grit, None, snow_bits, 5)

world = bpy.data.worlds.new("sky")
scene.world = world
world.use_nodes = True
tree = world.node_tree
tree.nodes.clear()
sky = tree.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_disc = False
sky.sun_elevation = math.radians(SUN_AT[1])
sky.sun_rotation = math.radians(SUN_AT[0])
sky.altitude = 8500
sky.aerosol_density = 0.6
background = tree.nodes.new("ShaderNodeBackground")
background.inputs[1].default_value = 0.12
tree.links.new(sky.outputs[0], background.inputs[0])
tree.links.new(background.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs[0])
b, h = map(math.radians, SUN_AT)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 4.6
sun.data.angle = math.radians(0.55)
sun.data.color = (1.0, 0.93, 0.83)
sun.rotation_euler = Vector((math.sin(b) * math.cos(h), math.cos(b) * math.cos(h), math.sin(h))).to_track_quat("Z", "Y").to_euler()
scene.collection.objects.link(sun)

FAST = SET.get("engine", "EEVEE") == "EEVEE"
lens = bpy.data.cameras.new("gopro")
lens.sensor_width = 36
lens.clip_start = 0.02
lens.clip_end = 100000
if FAST:
    lens.lens = 18 / 2.40
else:
    lens.type = "PANO"
    lens.panorama_type = "FISHEYE_EQUISOLID"
    lens.fisheye_fov = math.radians(200)
    lens.fisheye_lens = 18 / (2 * math.sin(math.radians(122) / 4))
camera = bpy.data.objects.new("gopro", lens)
scene.collection.objects.link(camera)
scene.camera = camera


def elbow_for(shoulder, hand, side, upper=0.36, fore=0.42):
    span = hand - shoulder
    d = span.length
    if d >= (upper + fore) * 0.995:
        return hand - span.normalized() * fore
    along = (upper**2 - fore**2 + d * d) / (2 * d)
    out = math.sqrt(max(0, upper**2 - along**2))
    n = span.normalized()
    hint = Vector((0.55 * side, -0.25, -0.75))
    hint = (hint - n * hint.dot(n)).normalized()
    return shoulder + n * along + hint * out


def limbs(s):
    eye, f = V(s["eye"]), s["fallen"]
    out = {}
    for side in (1, -1):
        hand = V(s["right"] if side > 0 else s["left"])
        shoulder = eye + Vector((0.19 * side, -0.20 + 0.04 * f, -0.33 + 0.17 * f))
        shoulder += Vector((-0.26, -0.14, 0.06)) * s["over"]
        elbow = elbow_for(shoulder, hand, side)
        out[side] = frame(hand, hand - elbow, V(s["dorsal"]) if side > 0 else Vector((-0.15, 0.05, 1))), elbow, shoulder
    return out


def rope_points(t, s, m):
    held = m @ Vector((0.055, 0, -0.032))
    wind, taut = s["gust"], s["taut"]
    rope = []
    for a, b, n, drop in ((BACK, held, ROPE[0], 0.10), (held, ANCHOR, ROPE[1], 0.34 * (1 - taut) + 0.02)):
        for i in range(n):
            q = i / (n - 1) if a is BACK else (i + 0.2) / (n - 0.8)
            p = a.lerp(b, q) - Vector((0, 0, drop * 4 * q * (1 - q)))
            p += Vector((0.075 * math.sin(t * 17 - q * 15) + 0.10, 0, 0.045 * math.sin(t * 23 - q * 21))) * math.sin(math.pi * q) * wind**1.5 * (1 - 0.8 * taut)
            p.z = max(p.z, story.ground(p.x, p.y) + 0.02)
            rope.append(p[:])
    return rope


def soft_parts(t):
    span = 1 / 480
    a, b = (story.state(t + d) for d in (0, span))
    la, lb = limbs(a), limbs(b)
    for side, sleeve in sleeves.items():
        update(sleeve.ob, sleeve.place(*la[side]), sleeve.place(*lb[side]), span)
    update(cord, rope_shape(rope_points(t, a, la[-1][0])), rope_shape(rope_points(t + span, b, lb[-1][0])), span)


def rigid_parts(t):
    s = story.state(t)
    turn = Matrix([[float(c) for c in row] for row in story.camera_matrix(s)]).to_4x4()
    turn.translation = V(s["eye"])
    yield camera, turn
    held = limbs(s)
    for side, glove in gloves.items():
        yield glove, held[side][0]
    m = held[1][0]
    grip = m @ Vector((0.055, 0, -0.030))
    if s["traction"]:
        a = math.radians(s["swing"])
        out, thumb = m.col[0].to_3d(), m.col[1].to_3d()
        stem = thumb * math.cos(a) + out * math.sin(a)
        pick = out * math.cos(a) - thumb * math.sin(a)
        axes = Matrix((pick.cross(stem), pick, stem)).transposed().to_4x4()
        axes.translation = grip + stem * 0.30
    else:
        lean = Vector((0.10, -0.12, 1)).normalized()
        y = Vector((-0.75, 0.65, 0))
        y = (y - lean * y.dot(lean)).normalized()
        axes = Matrix((y.cross(lean), y, lean)).transposed().to_4x4()
        axes.translation = grip
    for ob in axe_parts:
        yield ob, axes
    for side, parts in legs.items():
        foot = V(s["feet"][side])
        lift = foot.z - story.ground(foot.x, foot.y + 0.08)
        place = Matrix.Translation(foot) @ Matrix.Rotation(math.radians(-6 * side), 4, "Z") @ Matrix.Rotation(math.radians(17 - 90 * lift), 4, "X")
        for name in ("boot", "sole", "crampon", "straps"):
            yield parts[name], place
        top = place @ Vector((0, -0.012, 0.30))
        hip = V(s["body"]) + Vector((0.10 * side, -0.10, 0.92))
        knee = (top + hip) / 2 + Vector((0.02 * side, 0.12 + 0.3 * lift, 0.02))
        yield parts["shin"], pole(top, knee, 0.32)
        yield parts["knee"], Matrix.Translation(knee) @ Matrix.Diagonal((0.86, 0.86, 0.86, 1))
        yield parts["thigh"], pole(knee, hip, 0.44)
    fy = 11.5 + 0.10 * t + 0.10 * math.sin(t * 1.9)
    fx = float(story.path(fy))
    yield friend, Matrix.Translation((fx, fy, story.ground(fx, fy)))


def bake(first, last):
    tracks = {}
    frames = range(first - 1, last + 2)
    for n in frames:
        for ob, m in rigid_parts(n / story.FPS):
            place, turn, size = m.decompose()
            line_up = tracks.setdefault(ob.name, (ob, []))[1]
            if line_up and line_up[-1][1].dot(turn) < 0:
                turn.negate()
            line_up.append((place, turn, size))
    for ob, rows in tracks.values():
        ob.rotation_mode = "QUATERNION"
        for n, (place, turn, size) in zip(frames, rows):
            ob.location, ob.rotation_quaternion, ob.scale = place, turn, size
            for path in ("location", "rotation_quaternion", "scale"):
                ob.keyframe_insert(path, frame=n)
    for n in frames:
        s = story.state(n / story.FPS)
        for ob in (sleeves[1].ob, gloves[1], *axe_parts):
            ob.hide_render = s["yaw"] > 24 and s["fallen"] < 0.01
            ob.keyframe_insert("hide_render", frame=n)
    for parts in legs.values():
        for ob in parts.values():
            for n in frames:
                ob.hide_render = story.fallen(n / story.FPS) > 0.25
                ob.keyframe_insert("hide_render", frame=n)


scene.render.engine = "BLENDER_EEVEE" if FAST else "CYCLES"
if FAST:
    scene.eevee.taa_render_samples = SET["samples"]
    scene.eevee.use_raytracing = False
    scene.eevee.use_shadows = True
else:
    scene.cycles.samples = SET["samples"]
    scene.cycles.use_denoising = SET.get("denoise", True)
    scene.cycles.denoising_quality = SET.get("clean", "BALANCED")
    scene.cycles.denoising_prefilter = "FAST"
    scene.cycles.max_bounces = SET.get("bounces", 3)
    scene.cycles.transparent_max_bounces = 6
    scene.render.use_persistent_data = True
if SET.get("device") == "GPU":
    engine = bpy.context.preferences.addons["cycles"].preferences
    engine.compute_device_type = SET.get("backend", "OPTIX")
    engine.get_devices()
    cards = [d for d in engine.devices if d.type == engine.compute_device_type]
    for d in engine.devices:
        d.use = d in cards
    if not cards:
        sys.exit("No " + engine.compute_device_type + " graphics card found")
    print("CARD", cards[0].name, flush=True)
    scene.cycles.device = "GPU"
    scene.cycles.denoising_use_gpu = True
scene.view_layers[0].use_pass_z = True
scene.render.threads_mode = "FIXED"
scene.render.threads = SET["threads"]
scene.render.resolution_x = SET["width"]
scene.render.resolution_y = SET["height"]
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.use_persistent_data = True
scene.cycles.use_light_tree = False
scene.render.fps = story.FPS
image = scene.render.image_settings
image.media_type = "MULTI_LAYER_IMAGE"
image.file_format = "OPEN_EXR_MULTILAYER"
image.color_depth = "16"
image.exr_codec = "ZIP"
scene.render.filepath = str(OUT) + "/####"
scene.render.use_motion_blur = SET.get("blur", True)
scene.render.motion_blur_shutter = SET.get("shutter", 0.42)
image.exr_codec = "DWAA"
LOT = SET.get("lot", 48)


def before(sc, *_):
    soft_parts(sc.frame_current / story.FPS)


def broken(path):
    if not path.exists() or path.stat().st_size < 50000:
        return True
    picture = bpy.data.images.load(str(path))
    size = tuple(picture.size)
    bpy.data.images.remove(picture)
    return size != (SET["width"], SET["height"]) and size != (0, 0)


bpy.app.handlers.frame_change_pre.append(before)
wanted = SET.get("frames") or list(range(SET.get("first", 0), SET.get("last", int(story.FPS * story.LENGTH) - 1) + 1, SET.get("step", 1)))
todo = [n for n in wanted if SET.get("redo") or broken(OUT / f"{n:04d}.exr")]
for n in todo[:LOT]:
    began = time.time()
    if n == todo[0] or n > baked:
        baked = min(n + 24, todo[min(LOT, len(todo)) - 1]) if len(todo) > 1 and todo[1] == n + 1 else n
        bake(n, baked)
    scene.frame_start = scene.frame_end = n
    scene.render.filepath = str(OUT / "part_####")
    bpy.ops.render.render(animation=True)
    (OUT / f"part_{n:04d}.exr").replace(OUT / f"{n:04d}.exr")
    print(f"FRAME {n} {time.time() - began:.1f}s left {len(todo)}", flush=True)
sys.exit(3 if len(todo) > LOT else 0)
