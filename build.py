# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scipy", "scikit-image", "tifffile", "imagecodecs", "openexr", "opencv-python-headless", "pillow", "imageio-ffmpeg"]
# ///
import argparse
import ctypes
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
WORK, ASSETS, RENDERS = ROOT / "work", ROOT / "assets", ROOT / "renders"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
ROCK = "https://api.polyhaven.com/files/rock_face_03"
FRAMES = 720
SAMPLE = [60, 230, 340, 500, 650]


def fetch(url, target=None):
    request = urllib.request.Request(url, headers={"User-Agent": "asset-browser"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        if target is None:
            return reply.read()
        part = target.with_suffix(".part")
        with open(part, "wb") as out:
            shutil.copyfileobj(reply, out)
    part.replace(target)


def find_blender():
    named = os.environ.get("BLENDER") or shutil.which("blender")
    if named:
        return named
    installed = sorted(pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files")).glob("Blender Foundation/Blender 5*/blender.exe"))
    if installed:
        return str(installed[-1])
    sys.exit("Blender 5.2 not found. Install it or set the BLENDER variable to blender.exe")


def tool(name, *args, **extra):
    environment = {**os.environ, **extra}
    subprocess.run([sys.executable, str(ROOT / "tools" / name), *map(str, args)], check=True, env=environment)


def blender(script, *args):
    return [find_blender(), "-b", "--factory-startup", "-P", str(ROOT / "tools" / script), "--", *map(str, args)]


def stay_awake():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def prepare(quality):
    for folder in (WORK, ASSETS / "rock_face_03", RENDERS):
        folder.mkdir(parents=True, exist_ok=True)
    for lat in (27, 28):
        for lon in (86, 87):
            target = ASSETS / f"dem_n{lat}e{lon:03d}.tif"
            if not target.exists():
                print("download", target.name, flush=True)
                fetch(DEM.format(f"Copernicus_DSM_COG_10_N{lat}_00_E{lon:03d}_00_DEM"), target)
    if not all((ASSETS / "rock_face_03" / f"{m}.jpg").exists() for m in ("Diffuse", "Displacement")):
        listing = json.loads(fetch(ROCK))
        for m in ("Diffuse", "Displacement"):
            fetch(listing[m]["2k"]["jpg"]["url"], ASSETS / "rock_face_03" / f"{m}.jpg")
    if not (WORK / "terrain.npz").exists():
        tool("terrain.py")
    if not (WORK / "gear_arm_left.npz").exists():
        tool("gear.py")
        tool("relax.py", "arm_right", "arm_left")
    if not (WORK / "tone.npy").exists():
        subprocess.run(blender("tone.py", WORK / "tone.npy"), check=True)
    built = WORK / "landscape_up.txt"
    if not built.exists() or built.read_text() != str(quality):
        print("build the mountain", flush=True)
        tool("landscape.py", quality, "up")
        built.write_text(str(quality))


def shoot(settings):
    seconds = []
    while True:
        process = subprocess.Popen(blender("climb.py", json.dumps(settings)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        tail = []
        for text in process.stdout:
            tail = (tail + [text])[-25:]
            hit = re.match(r"FRAME (\d+) ([\d.]+)s left (\d+)", text)
            if hit:
                seconds.append(float(hit[2]))
            if hit or text.startswith("CARD"):
                print(text.strip(), flush=True)
        status = process.wait()
        if status == 0:
            return seconds
        if status != 3:
            sys.exit("".join(tail) + f"\nBlender stopped with status {status}. Run the same command again to continue.")


def encode(shots, first, last, width, name):
    import imageio_ffmpeg

    workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    tool("weather.py", shots, shots + "_final", workers, *([] if os.environ.get("SUMMIT_KEEP") else ["redo"]), SUMMIT_WIDTH=str(width))
    tool("sound.py")
    target, part = RENDERS / f"{name}.mp4", RENDERS / f"{name}.part.mp4"
    count = last - first + 1
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-framerate", "24", "-start_number", str(first), "-i", str(WORK / f"{shots}_final" / "%04d.jpg"),
                    "-ss", str(first / 24), "-t", str(count / 24), "-i", str(WORK / "sound.wav"), "-frames:v", str(count),
                    "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", str(part)], check=True)
    part.replace(target)
    print("READY", target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["test", "slip", "film", "encode"])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--width", type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--quality", type=float)
    options = parser.parse_args()
    config = json.loads((ROOT / "render.json").read_text())
    width = options.width or config["width"]
    settings = {"engine": "CYCLES", "light": False, "width": width, "height": width * 9 // 16, "samples": options.samples or config["samples"],
                "clean": "HIGH", "device": "CPU" if options.cpu else "GPU", "threads": os.cpu_count() or 8}
    stay_awake()
    prepare(options.quality or config["quality"])
    if options.what == "test":
        seconds = shoot({**settings, "shots": "test", "frames": SAMPLE, "redo": True})
        tool("weather.py", "test", "test_final", 2, "redo", SUMMIT_WIDTH=str(width))
        typical = sum(seconds[1:]) / max(1, len(seconds) - 1)
        print(f"\n{typical:.0f} s per frame, the whole film takes about {typical * FRAMES / 3600:.1f} h")
        print("Look at the frames in", WORK / "test_final")
        return
    first, last = (432, 581) if options.what == "slip" else (0, FRAMES - 1)
    if options.what != "encode":
        shoot({**settings, "shots": "film", "first": first, "last": last})
    missing = [n for n in range(first, last + 1) if not (WORK / "film" / f"{n:04d}.exr").exists()]
    if missing:
        sys.exit(f"{len(missing)} frames are missing, first {missing[0]}")
    began = time.time()
    encode("film", first, last, width, "slip" if options.what == "slip" else "summit")
    print(f"finishing took {(time.time() - began) / 60:.0f} min")


if __name__ == "__main__":
    main()
