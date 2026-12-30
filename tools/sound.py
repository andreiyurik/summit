import pathlib
import wave
import numpy as np
from scipy.signal import butter, sosfilt
import story

ROOT = pathlib.Path(__file__).resolve().parent.parent
RATE = 48000
N = int(story.LENGTH * RATE)
T = np.arange(N) / RATE
rng = np.random.default_rng(2)
curve = lambda name: np.interp(T, story.CLOCK, name)
band = lambda x, lo, hi, order=2: sosfilt(butter(order, [lo, hi], "band", fs=RATE, output="sos"), x)
low = lambda x, f, order=2: sosfilt(butter(order, f, "low", fs=RATE, output="sos"), x)
gust = np.clip(curve(story.TRACKS["gust"]) * (1 + 0.22 * curve(story.FLUTTER)), 0.04, 1.3)
hush = 1 - np.interp(T, [19.93, 20.12, 21.7, 23.3], [0, 0.93, 0.88, 0], 0, 0)


def noise():
    return rng.normal(0, 1, N)


def storm(side):
    deep = band(noise(), 35, 170) * 1.6
    body = band(noise(), 180, 700)
    hiss = band(noise(), 1400, 6500)
    sweep = 480 + 260 * np.interp(T, story.CLOCK, np.roll(story.FLUTTER, 60 * side)) + 420 * gust
    howl = band(np.sin(2 * np.pi * np.cumsum(sweep) / RATE + low(noise(), 30) * 6), 200, 2000)
    buffet = np.tanh(band(noise(), 18, 75) * 7 * gust**2) * gust**2
    return 0.55 * deep * gust**1.4 + 0.42 * body * gust**1.8 + 0.30 * hiss * gust**2.6 + 0.020 * howl * gust**2 + 0.42 * buffet


def breathing():
    phase = np.interp(T, story.CLOCK, story.PHASE) % 1
    effort = curve(story.EFFORT)
    inhale = np.sin(np.pi * np.clip(phase / 0.40, 0, 1)) ** 1.2 * (phase < 0.40)
    exhale = np.sin(np.pi * np.clip((phase - 0.46) / 0.46, 0, 1)) ** 0.8 * (phase > 0.46) * np.exp(-np.clip(phase - 0.5, 0, 1) * 2.2)
    air = noise()
    mouth_in = band(air, 1100, 2600) + 0.5 * band(air, 3000, 5200)
    mouth_out = band(air, 380, 900) * 1.5 + band(air, 1000, 1800) * 0.7
    rasp = 1 + 0.35 * np.sign(np.sin(2 * np.pi * 62 * T + 3 * low(noise(), 15))) * effort**3
    return (0.55 * inhale * mouth_in + 0.95 * exhale * mouth_out * rasp) * effort**1.3


def burst(at, length, make, gain):
    out = np.zeros(N)
    i = int(at * RATE)
    n = min(int(length * RATE), N - i)
    if n > 0:
        out[i:i + n] = make(np.arange(n) / RATE, n) * gain
    return out


def crunch(length):
    def make(t, n):
        grains = np.zeros(n)
        count = int(420 * length)
        where = (rng.beta(1.4, 2.6, count) * n * 0.95).astype(int)
        np.add.at(grains, where, rng.normal(0, 1, count) * rng.pareto(2.5, count))
        env = np.sin(np.pi * np.clip(t / length, 0, 1)) ** 0.6
        return (band(grains, 500, 3800) * 2.2 + band(rng.normal(0, 1, n), 250, 1400) * 0.16) * env
    return make


def thump(freq, decay):
    return lambda t, n: np.sin(2 * np.pi * freq * t * np.exp(-t * 2.0)) * np.exp(-t * decay)


def clink(t, n):
    return sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, d in ((2310, 26), (3870, 34), (5620, 45)))


fx = np.zeros(N)
for s, d, _ in story.STEPS:
    fx += burst(s - 0.15, 0.30, crunch(0.30), 0.35) + burst(s - 0.12, 0.25, clink, 0.012)
    fx += burst(s + 0.55 * d, 0.48, crunch(0.48), 0.95) + burst(s + 0.57 * d, 0.3, thump(70, 16), 0.30)
fx += burst(story.SLIP, 0.75, crunch(0.75), 1.6) + burst(story.SLIP + 0.15, 0.85, crunch(0.85), 1.5) + burst(20.25, 1.5, crunch(1.5), 0.16) + burst(story.CATCH - 0.06, 0.5, thump(48, 8), 0.95) + burst(story.CATCH, 0.4, clink, 0.07)
fx += burst(story.CATCH, 0.35, lambda t, n: band(rng.normal(0, 1, n), 120, 420) * np.exp(-t * 14), 1.6)
for at, power in zip(story.STRIKES, (0.55, 1.0)):
    fx += burst(at, 0.22, crunch(0.22), 1.3 * power) + burst(at, 0.3, thump(120, 20), 0.55 * power) + burst(at, 0.35, clink, 0.045)
fx += burst(25.6, 1.3, crunch(1.3), 0.5)

heart = np.zeros(N)
beat = 17.2
while beat < 26.5:
    level = np.interp(beat, [17.2, 19.6, 22.8, 26.5], [0.10, 0.85, 0.65, 0.0])
    heart += burst(beat, 0.25, thump(52, 17), level) + burst(beat + 0.17, 0.25, thump(44, 20), level * 0.65)
    beat += np.interp(beat, [19, 26], [0.47, 0.60])
ring = np.sin(2 * np.pi * 5200 * T) * np.interp(T, [19.95, 20.2, 21.6, 23.2], [0, 0.012, 0.008, 0], 0, 0)

breath = breathing()
muffled = low(breath, 700)
voice = breath * hush + muffled * (1 - hush) * 1.5
channels = []
for side in (0, 1):
    wind = storm(side)
    wind = wind * hush + low(wind, 170) * (1 - hush) * 0.55
    channels.append(0.62 * wind + 0.85 * voice + 0.62 * fx + 0.75 * heart + ring)
mix = np.stack(channels, -1)
mix = np.tanh(mix / np.percentile(np.abs(mix), 99.7) * 0.95) * 0.89
mix *= np.interp(T, [0, 0.35, 29.55, 29.95], [0, 1, 1, 0])[:, None]
with wave.open(str(ROOT / "work/sound.wav"), "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(RATE)
    f.writeframes((mix * 32767).astype("<i2").tobytes())
for a in range(0, 30, 3):
    print(a, "rms", np.round(20 * np.log10(np.sqrt((mix[a * RATE:(a + 3) * RATE] ** 2).mean()) + 1e-9), 1))
