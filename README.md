# Real2Minecraft

Turn a photo of a building into a Minecraft build (a `.schem` file), on your own computer.

| Pagoda | Lighthouse | Barn |
| :---: | :---: | :---: |
| <img src="docs/images/pagoda-photo.jpg" alt="Photo of a red five-storey pagoda" width="180"> | <img src="docs/images/lighthouse-photo.jpg" alt="Photo of a lighthouse joined to a white house" width="252"> | <img src="docs/images/barn-photo.jpg" alt="Photo of a red barn" width="240"> |
| <img src="docs/images/pagoda-build.png" alt="The Minecraft build made from the pagoda photo" width="180"> | <img src="docs/images/lighthouse-build.png" alt="The Minecraft build made from the lighthouse photo" width="252"> | <img src="docs/images/barn-build.png" alt="The Minecraft build made from the barn photo" width="240"> |

<sub>Top: the photos. Bottom: the builds the program made from them, unedited. Photos via Wikimedia Commons: [the pagoda of Tōchō-ji, Fukuoka](https://commons.wikimedia.org/wiki/File:T%C5%8Dch%C5%8D-ji_Goj%C5%AB-no-t%C5%8D_2-4_Gokushomachi_Hakata-ku_Fukuoka_20230720.jpg) by Hirho, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0); [Point Cabrillo Lighthouse, California](https://commons.wikimedia.org/wiki/File:Point_Cabrillo_Lighthouse,_on_an_early_morning_in_February.jpg) by Frank Schulenburg, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0); [a red barn](https://commons.wikimedia.org/wiki/File:Red_Barn_in_Spring.JPG) by Tungilik, [CC0](https://creativecommons.org/publicdomain/zero/1.0).</sub>

A vision model describes the building in the photo as a list of parts (wings, towers, roofs,
windows, doors, porches, materials). Code builds those parts out of Minecraft blocks, and a
checking loop compares the build with the photo and fixes what it can. Because builds are put
together from parts, they come out clean: straight walls, roofs of stairs and slabs, and
windows where the photo has them.

## Setup

Windows, an NVIDIA GPU with 16 GB of memory, and Python 3.10. Two Python environments, both
in this folder (git ignores them):

```
py -3.10 -m venv r2m_vlm
r2m_vlm\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
r2m_vlm\Scripts\python -m pip install -r requirements-vlm.txt

py -3.10 -m venv r2m_measure
r2m_measure\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
r2m_measure\Scripts\python -m pip install -r requirements-measure.txt
```

For the larger, better vision model (recommended), also unzip llama.cpp's Windows CUDA build
into a folder named `r2m_llama` here (`requirements-vlm.txt` names the files). The models
download by themselves the first time they are used.

## Make a build

```
r2m_measure\Scripts\python -m blueprint.photo C:\path\to\house.jpg --out outputs\house --model qwen3.8-27b
```

About 7 minutes later the `--out` folder holds `build.schem` (the build, for Minecraft
1.21.11), `view_*.png` (pictures of it from four sides), `<photo name>\final.png` (the build
seen from the photo's angle; `first.png` is before the corrections) and `blueprint.json` (the
description it was built from). To place it with WorldEdit, copy `build.schem` to
`.minecraft\config\worldedit\schematics\`, then type `//schem load build` and `//paste`.

- Without `--model qwen3.8-27b`, the smaller Qwen3.5-9B reads the photo, and llama.cpp isn't
  needed.
- `--rounds 0` skips the corrections (faster); `--no-measure` uses typical sizes instead of
  measuring the photo; `--no-site` leaves out the ground, drive and planting.
- Photos work best when they show the whole building, roof and ground included, with little
  in front of it.
- Give each photo its own `--out` folder: steps already done there are skipped.

<details>
<summary>A whole folder of photos, or one step at a time</summary>

A folder of photos (PowerShell):

```
Get-ChildItem C:\path\to\photos\*.jpg | ForEach-Object { r2m_measure\Scripts\python -m blueprint.photo $_.FullName --out "outputs\$($_.BaseName)" --model qwen3.8-27b }
```

The steps one at a time, over a folder laid out as `<id>\photo.jpg`:

```
r2m_vlm\Scripts\python -m blueprint.refine prepare PHOTOS --out DIR --model qwen3.8-27b    (read, find the building)
r2m_measure\Scripts\python -m blueprint.measure PHOTOS --out DIR                          (measure)
r2m_vlm\Scripts\python -m blueprint.refine run PHOTOS --out DIR --model qwen3.8-27b        (compose, build, check)
r2m_vlm\Scripts\python -m blueprint.refine summary --out DIR                              (scores over the run)
```

</details>

## How it works

```
photo -> read -> find the building -> measure -> compose -> build -> check and correct -> .schem
```

1. **Read** (`describe.py`, `vision.py`): a local vision model (Qwen) names the kind of
   building, its style and its parts (each part's size, storeys and roof), one question at a
   time; says what each part looks like (its wall, ground floor, roof, trim and windows) and
   which features the building has; and boxes the building, its windows and doors.
   Then it traces the front (`drawing.py`): walls of one material, gables, porch roofs, posts,
   shutters, chimneys, and the drive, path, hedges and fences on the ground. Code drops outlines
   that cannot be true, looks for spots whose colour is off, and asks about those close up.
   Last it outlines the building's blocks with their roofs (`massing.py`), and each porch and
   balcony with what holds it up (`porches.py`).
   These answers sometimes contradict each other. Where they do, the model is asked again about
   that very spot, in a red box (`arbiter.py`): which way a roof runs, whether an outlined
   section is one or only a side wall, whether a porch is really there, and whether each
   outlined chimney and dormer is one. Each is asked at least twice with the choices reversed,
   and only a clear answer is acted on.
2. **Find the building** (`segment.py`): a segmentation model (EoMT) picks out the building's
   pixels, leaving out trees, cars and sky.
3. **Measure** (`measure.py`): MapAnything turns the photo into 3D points in metres, giving
   the building's size and its place in front of the camera, and which way each outlined
   roof runs.
4. **Compose** (`compose.py`, `facade.py`, `styles.py`, `materials.py`): all of that becomes a
   blueprint (parts, roofs, openings); each part's blocks are matched to the material and colour
   the model named and to the photo's own pixels; anything the builder can't do is listed as a
   conflict.
5. **Build** (`build.py`, `parts.py`, `minecraft/`): the blueprint becomes blocks and a
   `.schem` file.
6. **Check and correct** (`refine.py`, `camera.py`, `score.py`, `edits.py`): the photo's camera
   and the building's height, depth and width are fitted together to the photo's outline, for its
   parts as read and for its blocks as outlined; the better match is kept. Each
   window and door goes on the wall its box covers seen through that camera, at its place
   between that wall's outlined edges and in the photo's own rows, and the floors follow. So does what was
   traced (`front.py`): patches of brick or stone, porches, set-back entries, shutters, extra
   gables. A kind of outline the build matches the photo clearly better without is left out. The
   build is drawn through that camera and compared with the photo (outline,
   proportions, roof line, windows, colours, porches, shutters), and the vision model answers questions about the
   photo that the code checks the build against. A correction is kept only when it helps the
   measures it should change. The vision model never grades a build: shown one, it likes nearly
   all of them. Last, the ground the photo shows is laid round the build.

The code is in `blueprint/`, and `photo.py` runs the whole chain.

## Blueprints

A blueprint is a JSON description of a building, about 200 values for a house: `materials`
(the block for each role), `masses` (boxes, round or octagonal towers, fronts that curve out
and open frames, each with its own walls, storeys and a roof: gable, hip, mansard, gambrel, dome,
spire, pagoda...), `openings` (windows, doors, arches), `features` (chimneys, porches, balconies,
dormers, bay windows and more) and `site` (ground, bushes, trees). `blueprint/spec.py` is
the full reference. You can write one by hand and build it:

```
r2m_measure\Scripts\python -m blueprint blueprint\examples\cottage.json --out outputs\cottage --render
```

## How well it works

On 50 photos of all kinds of buildings, labelled by hand, the vision model reads the roofs of
138 of 157 parts right, and the parts themselves (how many, which is tallest, where they stand)
161 times in 185. Its main wall material is right on 89 of 92 photos. All 134 test photos give a
build. Their average build-to-photo score is 0.56 (1 would be a perfect match). What
the model's answers leave unsettled is not scored, and what they all get wrong scores as right, so
compare the pictures too. Windows, proportions and outlines
come closest; ornament and unusual shapes are the weakest.

## Limitations

- **One photo, one view.** The back, and any side the photo doesn't show, is guessed.
- **Builds are made from a fixed set of parts:** boxes, round, octagonal and tapering towers,
  curved fronts, and a range of roofs and features. Other shapes, like wedge-shaped towers, become
  the nearest parts, and carvings and ornament are left out.
- **Tall and distant buildings are hard to size.** When the building is small in the photo or
  seen steeply from below, its size can be far off: a skyscraper photographed from the street
  comes out squat. Photos taken from below also make the previews look up at the build from
  under the ground.
- **Colours are close, not exact.** They are matched to the nearest of a set of blocks that look
  right as walls or roofs.
- **Some things are misread:** gambrel roofs are sometimes read as plain gables and rows of
  attached houses as one house, and jettied upper floors are missed.

## What's next

- **More shapes and detail:** angled walls, wedge-shaped towers, and finer decoration.
- **Better sizes for tall and distant buildings**, so skyscrapers keep their height.

## Tests

```
r2m_measure\Scripts\python -m unittest discover -s tests
```

This repository holds code and docs, plus the example pictures above. Photos, builds and
renders stay in `outputs\`, which git ignores.
