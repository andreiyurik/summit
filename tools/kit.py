import json
import math
import pathlib
import sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = pathlib.Path(__file__).resolve().parent.parent
SET = {"width": 960, "height": 540, "samples": 24, "threads": 7, "out": "draft", "pitch": -37, "yaw": 0, "exposure": 0.0, "save": False}
if "--" in sys.argv:
    SET.update(json.loads(sys.argv[sys.argv.index("--") + 1]))

EYE = Vector((0.02, 0.14, 1.80))
SUN_BEARING = -58.0
SUN_HEIGHT = 25.0
HAZE = (0.33, 0.52, 0.86, 1)
SUIT = (0.46, 0.026, 0.016, 1)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


class Graph:
    def __init__(self, tree):
        self.tree = tree
        tree.nodes.clear()

    def add(self, kind, props=None, **inputs):
        node = self.tree.nodes.new("ShaderNode" + kind)
        for key, value in (props or {}).items():
            setattr(node, key, value)
        for key, value in inputs.items():
            name = key.replace("_", " ")
            socket = node.inputs[int(key[1:])] if key[0] == "i" and key[1:].isdigit() else node.inputs[name]
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.add("Math", {"operation": op, "use_clamp": clamp}, i0=a, i1=b, i2=c).outputs[0]

    def ramp(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        return self.add("MapRange", {"interpolation_type": "SMOOTHSTEP"}, Value=x, From_Min=lo, From_Max=hi, To_Min=to_lo, To_Max=to_hi).outputs[0]

    def mix(self, f, a, b):
        node = self.add("Mix", {"data_type": "RGBA"})
        for index, value in ((0, f), (6, a), (7, b)):
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, node.inputs[index])
            else:
                node.inputs[index].default_value = value
        return node.outputs[2]

    def noise(self, at, scale, detail=4, rough=0.55):
        return self.add("TexNoise", Vector=at, Scale=scale, Detail=detail, Roughness=rough).outputs[0]

    def image(self, path, at, scale, data=False):
        img = bpy.data.images.load(str(path), check_existing=True)
        if data:
            img.colorspace_settings.name = "Non-Color"
        placed = self.add("Mapping", Vector=at, Scale=(scale,) * 3).outputs[0]
        return self.add("TexImage", {"image": img, "projection": "BOX", "projection_blend": 0.3}, Vector=placed).outputs[0]

    def finish(self, shader):
        self.tree.links.new(shader, self.add("OutputMaterial").inputs[0])


def material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.cycles.emission_sampling = "NONE"
    return mat, Graph(mat.node_tree)


def hazed(g, shader):
    where = g.add("NewGeometry").outputs["Position"]
    height = g.add("SeparateXYZ", Vector=where).outputs[2]
    far = g.add("CameraData").outputs["View Distance"]
    density = g.ramp(height, -4200, 0, 1 / 21000, 1 / 85000)
    fog = g.math("SUBTRACT", 1.0, g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", far, density), -1.0)))
    seen = g.math("MULTIPLY", fog, g.add("LightPath").outputs["Is Camera Ray"])
    air = g.add("Emission", Color=HAZE, Strength=SET.get("haze", 1.0)).outputs[0]
    return g.add("MixShader", i0=seen, i1=shader, i2=air).outputs[0]


def landscape_material():
    mat, g = material("mountain")
    at = g.add("NewGeometry").outputs["Position"]
    far = g.add("CameraData").outputs["View Distance"]
    rock_mask = g.add("Attribute", {"attribute_name": "rock"}).outputs["Fac"]
    fine = g.noise(at, 3.0, 8, 0.65)
    ledges = g.add("Mapping", Vector=at, Scale=(0.035, 0.035, 0.11)).outputs[0]
    broken = g.mix(g.ramp(far, 30, 200), fine, g.noise(ledges, 1.0, 12, 0.78))
    edge = g.math("ADD", rock_mask, g.math("MULTIPLY", g.math("SUBTRACT", broken, 0.5), g.ramp(far, 30, 200, 0.55, 2.3)))
    rock = g.ramp(edge, 0.42, 0.62)

    folder = ROOT / "assets/rock_face_03"
    close = g.image(folder / "Diffuse.jpg", at, 0.45)
    wide = g.image(folder / "Diffuse.jpg", at, 0.013)
    stone = g.mix(g.ramp(far, 15, 120), close, wide)
    tint = g.mix(g.ramp(g.noise(at, 0.004, 5), 0.35, 0.65), (0.30, 0.33, 0.38, 1), (0.50, 0.48, 0.46, 1))
    stone = g.add("Mix", {"data_type": "RGBA", "blend_type": "MULTIPLY"}, i0=0.85, i6=stone, i7=tint).outputs[2]
    layered = g.add("Mapping", Vector=at, Scale=(0.0016, 0.0016, 0.021)).outputs[0]
    bands = g.ramp(g.noise(layered, 1.0, 6, 0.7), 0.35, 0.65, 0.45, 1.25)
    stone = g.add("VectorMath", {"operation": "SCALE"}, i0=stone, Scale=g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", bands, 1.0), g.ramp(far, 100, 900)), 1.0)).outputs[0]
    crags = g.add("Bump", Height=g.noise(layered, 5.0, 10, 0.72), Distance=14.0, Strength=g.ramp(far, 200, 1200, 0, 0.8)).outputs[0]
    relief = g.image(folder / "Displacement.jpg", at, 0.45, True)
    rock_bump = g.add("Bump", Height=relief, Distance=0.05, Strength=g.ramp(far, 300, 60, 0, 0.8), Normal=crags).outputs[0]
    stone_shader = g.add("BsdfPrincipled", Base_Color=stone, Roughness=0.82, Normal=rock_bump).outputs[0]

    grain = g.noise(at, 420, 3, 0.7)
    crust = g.noise(at, 46, 6, 0.62)
    mounds = g.noise(at, 0.09, 8, 0.62)
    near = g.ramp(far, 14, 2.0)
    bump = g.add("Bump", Height=grain, Distance=0.0035, Strength=near).outputs[0]
    bump = g.add("Bump", Height=crust, Distance=0.024, Strength=0.85, Normal=bump).outputs[0]
    bump = g.add("Bump", Height=mounds, Distance=2.2, Strength=g.ramp(far, 40, 400, 0, 0.55), Normal=bump).outputs[0]
    snow_color = g.mix(g.noise(at, 1.7, 5), (0.80, 0.835, 0.875, 1), (0.90, 0.915, 0.93, 1))
    snow = g.add("BsdfPrincipled", {"subsurface_method": "RANDOM_WALK"}, Base_Color=snow_color, Roughness=g.ramp(crust, 0.35, 0.7, 0.38, 0.75),
                 Subsurface_Weight=g.ramp(far, 7, 2, 0, 0.8), Subsurface_Radius=(1.0, 1.25, 1.6), Subsurface_Scale=0.006,
                 Specular_IOR_Level=0.35, Normal=bump).outputs[0]
    g.finish(hazed(g, g.add("MixShader", i0=rock, i1=snow, i2=stone_shader).outputs[0]))
    return mat


def cloud_material():
    mat, g = material("cloud")
    at = g.add("NewGeometry").outputs["Position"]
    cover = g.add("Attribute", {"attribute_name": "cover"}).outputs["Fac"]
    wisps = g.noise(at, 0.0022, 9, 0.62)
    alpha = g.ramp(g.math("ADD", cover, g.math("MULTIPLY", g.math("SUBTRACT", wisps, 0.5), 0.9)), 0.12, 0.85)
    bump = g.add("Bump", Height=g.noise(at, 0.004, 9, 0.6), Distance=60.0, Strength=0.35).outputs[0]
    body = g.add("BsdfDiffuse", Color=(0.93, 0.94, 0.96, 1), Normal=bump).outputs[0]
    through = g.add("BsdfTranslucent", Color=(0.93, 0.94, 0.96, 1), Normal=bump).outputs[0]
    body = g.add("MixShader", i0=0.35, i1=body, i2=through).outputs[0]
    scattered = g.add("Emission", Color=(0.80, 0.88, 1.0, 1), Strength=SET.get("cloud", 0.42)).outputs[0]
    body = hazed(g, g.add("AddShader", i0=body, i1=scattered).outputs[0])
    g.finish(g.add("MixShader", i0=alpha, i1=g.add("BsdfTransparent").outputs[0], i2=body).outputs[0])
    return mat


def gear_material(name, color, rough, metal=0.0, sheen=0.0, weave=0.0, dust=0.5, wear=0.12, coat=0.0):
    mat, g = material(name)
    at = g.add("Attribute", {"attribute_name": "rest"}).outputs["Vector"] if name == "sleeve" else g.add("TexCoord").outputs["Object"]
    normal = g.add("NewGeometry").outputs["Normal"]
    up = g.add("SeparateXYZ", Vector=normal).outputs[2]
    blotch = g.noise(at, 38, 7, 0.65)
    dark = tuple(c * (1 - wear * 2.4) for c in color[:3]) + (1,)
    lit = tuple(min(1, c * (1 + wear) + wear * 0.03) for c in color[:3]) + (1,)
    base = g.mix(g.ramp(blotch, 0.3, 0.7), dark, lit)
    height = g.noise(at, 210, 5, 0.6)
    bump = g.add("Bump", Height=height, Distance=0.0006 if not metal else 0.00015, Strength=0.6).outputs[0]
    if weave:
        a = g.add("TexWave", {"bands_direction": "X"}, Vector=at, Scale=weave, Distortion=0.6).outputs[1]
        b = g.add("TexWave", {"bands_direction": "Z"}, Vector=at, Scale=weave, Distortion=0.6).outputs[1]
        bump = g.add("Bump", Height=g.math("MAXIMUM", a, b), Distance=0.0003, Strength=0.5, Normal=bump).outputs[0]
    body = g.add("BsdfPrincipled", Base_Color=base, Roughness=g.ramp(blotch, 0.25, 0.75, max(0.05, rough - 0.1), min(1, rough + 0.12)),
                 Metallic=metal, Sheen_Weight=sheen, Coat_Weight=coat, Coat_Roughness=0.3, Normal=bump).outputs[0]
    flakes = g.noise(at, 95, 8, 0.72)
    settled = g.ramp(g.math("ADD", g.math("MULTIPLY", up, 0.30 * dust), flakes), 0.72, 0.80, 0, 0.92)
    frost = g.add("BsdfPrincipled", Base_Color=(0.88, 0.91, 0.94, 1), Roughness=0.7, Normal=g.add("Bump", Height=flakes, Distance=0.004).outputs[0]).outputs[0]
    g.finish(g.add("MixShader", i0=settled, i1=body, i2=frost).outputs[0])
    return mat


def rope_material(name, base, fleck):
    mat, g = material(name)
    uv = g.add("Attribute", {"attribute_name": "along"}).outputs["Vector"]
    split = g.add("SeparateXYZ", Vector=uv)
    around, along = split.outputs[0], split.outputs[1]
    one = g.math("SINE", g.math("ADD", g.math("MULTIPLY", around, 50.27), g.math("MULTIPLY", along, 900.0)))
    two = g.math("SINE", g.math("SUBTRACT", g.math("MULTIPLY", around, 50.27), g.math("MULTIPLY", along, 900.0)))
    braid = g.math("MULTIPLY", one, two)
    color = g.mix(g.ramp(g.math("SINE", g.math("ADD", g.math("MULTIPLY", around, 12.566), g.math("MULTIPLY", along, 225.0))), 0.55, 0.75), base, fleck)
    bump = g.add("Bump", Height=braid, Distance=0.0008, Strength=0.8).outputs[0]
    at = g.add("NewGeometry").outputs["Position"]
    fuzz = g.ramp(g.noise(at, 70, 6, 0.7), 0.55, 0.68, 0, 0.75)
    color = g.mix(fuzz, color, (0.85, 0.88, 0.92, 1))
    g.finish(g.add("BsdfPrincipled", Base_Color=color, Roughness=0.75, Sheen_Weight=0.4, Normal=bump).outputs[0])
    return mat


def raw_mesh(name, verts, faces, mat, matrix=None, smooth=True, floats=None, vectors=None):
    me = bpy.data.meshes.new(name)
    faces = np.asarray(faces, np.int32)
    n, k = faces.shape
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.loops.add(n * k)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.full(n, smooth))
    for key, data in (floats or {}).items():
        me.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", data)
    for key, data in (vectors or {}).items():
        me.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(data, np.float32).ravel())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    if matrix is not None:
        ob.matrix_world = matrix
    scene.collection.objects.link(ob)
    return ob


GEAR = {}


def gear(part, mat, matrix):
    if part not in GEAR:
        data = np.load(ROOT / f"work/gear_{part}.npz")
        GEAR[part] = (data["v"], data["f"])
    v, f = GEAR[part]
    return raw_mesh(part, v, f, mat, matrix)


def frame(at, forward, up=(0, 0, 1)):
    x = Vector(forward).normalized()
    y = Vector(up).cross(x).normalized()
    z = x.cross(y)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = Vector(at)
    return m


def pole(a, b, length, front=(0, 1, 0)):
    a, b = Vector(a), Vector(b)
    z = (b - a).normalized()
    x = Vector(front).cross(z).normalized()
    y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = a
    return m @ Matrix.Diagonal((1, 1, (b - a).length / length, 1))


def tube(name, points, radius, mat, sides=14, closed=False):
    pts = [Vector(p) for p in points]
    verts, along, faces, run = [], [], [], 0.0
    side = Vector((1, 0, 0.01))
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        side = (side - t * side.dot(t)).normalized()
        other = t.cross(side)
        run += (p - pts[i - 1]).length if i else 0
        for s in range(sides):
            a = 2 * math.pi * s / sides
            verts.append(p + (side * math.cos(a) + other * math.sin(a)) * radius)
            along.append((s / sides if s <= sides / 2 else 1 - s / sides, run, 0))
        if i:
            for s in range(sides):
                n = (s + 1) % sides
                k = (i - 1) * sides
                faces.append((k + s, k + n, k + n + sides, k + s + sides))
    return raw_mesh(name, [tuple(v) for v in verts], faces, mat, vectors={"along": along})


def sag(a, b, drop, count):
    a, b = Vector(a), Vector(b)
    return [a.lerp(b, t) - Vector((0, 0, drop * 4 * t * (1 - t))) for t in np.linspace(0, 1, count)]


def scatter(name, places, sizes, stretch, mat, seed):
    rng = np.random.default_rng(seed)
    phi = (1 + 5 ** 0.5) / 2
    corners = np.array([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]) / 1.9
    sides = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    shape = corners[None] * rng.uniform(0.6, 1.3, (len(places), 12, 1)) * sizes[:, None, None]
    if stretch is not None:
        axis = np.array(Vector(stretch[0]).normalized())
        shape = shape + (shape @ axis)[..., None] * axis * (stretch[1] - 1)
    verts = (shape + places[:, None]).reshape(-1, 3)
    faces = (sides[None] + np.arange(len(places))[:, None, None] * 12).reshape(-1, 3)
    return raw_mesh(name, verts, faces, mat)


suit = gear_material("suit", SUIT, 0.66, sheen=0.15, weave=150, dust=0.6)
shell = gear_material("glove", (0.018, 0.019, 0.022, 1), 0.62, sheen=0.3, weave=120, dust=0.75)
gaiter = gear_material("gaiter", (0.025, 0.026, 0.030, 1), 0.55, sheen=0.2, weave=100, dust=0.95)
rubber = gear_material("rubber", (0.030, 0.030, 0.032, 1), 0.7, dust=0.9)
steel = gear_material("steel", (0.42, 0.43, 0.45, 1), 0.34, metal=1.0, dust=0.45, wear=0.2)
alloy = gear_material("alloy", (0.72, 0.16, 0.02, 1), 0.34, metal=0.85, dust=0.35)
webbing = gear_material("webbing", (0.70, 0.36, 0.02, 1), 0.7, weave=160, dust=0.6)
line = rope_material("rope", (0.03, 0.16, 0.52, 1), (0.80, 0.78, 0.70, 1))
tether = rope_material("tether", (0.72, 0.10, 0.02, 1), (0.05, 0.05, 0.05, 1))
sleeve_cloth = gear_material("sleeve", SUIT, 0.50, sheen=0.12, dust=0.55, wear=0.09)
