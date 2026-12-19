# Rebuilding the Archive from CASIA-B

How to fill the website's Archive again with the 124 CASIA-B people, from the raw videos. This is how
the Archive was built in 2026-11 and again in 2026-12 (see `DATASET.md`).
The tool is `backend/scripts/casia_videos.py` (its own instructions are at the top of the file).

**Last done on 2026-12-19, on the second laptop:** 124 people, 10,909 clips, the same accuracy as the first build. This
file is for doing it again.

## 1. Put the dataset in this folder layout

The script searches everything under one folder, the **root**, but it only uses a video if:

- it sits **directly inside a folder named `video`** (any capitals). Videos anywhere else are ignored;
- its name is CASIA-B's own: `NNN-cond-NN-ANG.avi`, for example `075-cl-02-090.avi` (person 075, coat,
  recording 02, side view). Do not rename the videos.

The `DatasetB-1` / `DatasetB-2` names are how CASIA-B comes and how it was laid out last time; any name
works for those folders, as long as the videos are inside a `video` folder. The layout on the second laptop:

```
C:\path\to\Dataset\          <- the root, given as --root
  DatasetB-1\video\                       <- people 001-062: 001-nm-01-000.avi ...
  DatasetB-2\video\                       <- people 063-124
  tests\                                  <- made by the build step, do not create it
```

- The `*-bkgrd-*.avi` videos (nobody walking) are skipped by themselves; no need to delete them.
- Keep the root on a drive with free space: the build step copies 2,728 test videos into `tests\`.
- Do not put anything else named `video` under the root.

## 2. Before starting

- Stop the website (Shut Down button, or close the three `start.bat` windows). The `build` step refuses
  to run while the backend is up, because the backend would overwrite the new Archive.
- Do not change `SWALKER_PREPROCESS_MODE`, `SWALKER_TARGET_FPS` or the checkpoint in `backend\.env` while
  rebuilding. Every saved vector records them; if they change in between, `build` stops and asks for
  `embed` again.
- Needed and already set up: `backend\.venv` (Python 3.13, not 3.15: see `backend/README.md`),
  `backend\models\stage2_iter70000.pth`, and the NVIDIA GPU (the backend reports `"device":"cuda"`).

## 3. The steps, in order

Run in cmd from the `backend` folder. Replace the root with wherever the dataset really is.

```
cd C:\path\to\Swalker\backend
```

**Step 0: quick try on two people (a few minutes).** Catches a wrong folder layout before the long run.

```
.venv\Scripts\python -m scripts.casia_videos report --root C:\path\to\Dataset
.venv\Scripts\python -m scripts.casia_videos embed --root C:\path\to\Dataset --subjects 1 75
```

`report` writes `<root>\dataset_report.md`: it should list 124 people with 121 videos each (66 normal,
22 bag, 22 coat, 11 background). If `report` stops with an error (`IndexError`) or `embed` says
`no CASIA-B videos found`, no video was found: they are not directly inside a `video` folder, or were
renamed.
The two people embedded here are kept; the full run skips them.

**Step 1: `embed`, the long one.** Every clip goes through the same YOLO and GLTNet pipeline as an upload,
and its vector and small silhouettes are saved in `backend\storage\casia_cache\` (one `.npz` file per
person).

```
.venv\Scripts\python -m scripts.casia_videos embed --root C:\path\to\Dataset
```

About 5.5 hours for all 124 people on both laptops so far (about 1.5 s a clip).
It can be stopped with Ctrl+C or by closing the window; running the same command again carries on where it
stopped. Keep the laptop plugged in and stop it from sleeping.

**Step 2: `evaluate`.** Measures accuracy from the cache; only reads it.

```
.venv\Scripts\python -m scripts.casia_videos evaluate
```

Writes `backend\storage\casia_videos_results.json`. Only people 075-124 count (001-074 were in training).
For comparison, both builds so far measured (match line 8, new people, all angles): Rank-1
normal 99.82%, bag 96.55%, coat 96.91%. Big differences mean something went wrong. Put the new numbers in
`RESULTS.md`.

**Step 3: `build`.** Makes the Archive from the cache.

```
.venv\Scripts\python -m scripts.casia_videos build --root C:\path\to\Dataset
```

- Archive: `backend\storage\gallery\`, each person under a made-up first name (001 = Ahmad, 002 = Omar,
  ..., the `NAMES` list in the script). Every walk except bg-02 and cl-02: 88 clips per person, 10,909
  last time (3 videos of person 109 could not be read).
- An Archive already there goes to the Recycle Bin.
- Test videos: bg-02 and cl-02 copied to `<root>\tests\<name>\`, to upload on the website.
- Also writes the report again.

**Step 4: check it.** Start the site with the `Swalker` shortcut, then open
http://localhost:8000/api/health: `gallerySize` should be 124 and `galleryCompatible` true. Upload a video
on the Crime Scene: `<root>\tests\Dawood\075-bg-02-090.avi` should give Dawood at about 6.05. Do upload one:
the health page can look fine while analysing a video still fails.

## What is kept, and where

| What | Where | In git? |
|---|---|---|
| The videos | the root folder | no |
| Saved vectors (the long step's work) | `backend\storage\casia_cache\` | no |
| The Archive | `backend\storage\gallery\` | no |
| Measurements | `backend\storage\casia_videos_results.json` | no |
| Test videos and report | `<root>\tests\`, `<root>\dataset_report.md` and `.csv` | no |

Keep `casia_cache` after the build: with it, `evaluate` and `build` take minutes instead of hours.
