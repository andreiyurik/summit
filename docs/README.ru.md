# Summit

Тридцатисекундный ролик от первого лица: гребень Эвереста, порывы метели, срыв. Python, Blender Cycles, звук синтезирован.

## Запуск на Windows с видеокартой NVIDIA

Один раз, в PowerShell:

```powershell
winget install Git.Git
winget install astral-sh.uv
winget install BlenderFoundation.Blender --version 5.2.3
```

Проверено на Blender 5.2.6 LTS, его можно взять и с blender.org. Обновите драйвер NVIDIA и откройте PowerShell заново.

```powershell
git clone https://github.com/andreiyurik/summit.git summit
cd summit
uv run build.py test
```

`test` скачает карты высот (около 160 МБ), соберёт гору, посчитает пять кадров и скажет, сколько часов займёт весь ролик. Кадры лежат в `work/test_final`.

| Команда | Что делает |
|---|---|
| `uv run build.py test` | пять кадров и оценка времени |
| `uv run build.py slip` | только срыв, 18–24 с, `renders/slip.mp4` |
| `uv run build.py film` | весь ролик, `renders/summit.mp4` |
| `uv run build.py encode` | заново наложить погоду и звук на готовые кадры |

Рендер можно прервать через Ctrl+C и запустить той же командой: готовые кадры сохраняются. После изменения сцены или `render.json` удалите `work/film`.

Не хватает видеопамяти: `--quality 0.6`. Быстрее: `--samples 32` или `--width 1280`. Blender в необычном месте: задайте переменную `BLENDER` с путём к `blender.exe`.

## Устройство

Подробно, со схемой: [архитектура](ARCHITECTURE.ru.md).

`tools/story.py` задаёт движение, взгляд, ветер и дыхание. По нему `climb.py` рендерит кадры, `weather.py` добавляет метель и линзу, `sound.py` делает звук. `landscape.py` строит гору, `gear.py` снаряжение.

Рельеф: Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA. Текстура камня: Poly Haven, CC0.
