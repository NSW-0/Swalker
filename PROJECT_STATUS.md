# Swalker: project status

Last updated 2026-12-22. What has been built, and what is still left. For how the model works and
the background behind each item, see `HANDOFF.md`; for the method and the measurements,
`PROJECT_SUMMARY.md`; every measurement, `RESULTS.md`. For running the backend, see
`backend/README.md`.

## Done

### Backend (`backend/`): new, FastAPI + PyTorch
- **Models load once at startup.** GLTNet comes from a frozen copy of `combined_glfe_mstfe.py`
  pinned to `stage2_iter70000.pth`, loaded with `strict=True`, always in `eval()` and `no_grad()`.
  Only `feat` is used. YOLOv8n-seg also loads once. If loading fails, the API still starts and
  `/api/health` says why.
- **Video to silhouettes**, rebuilt from the old `silhouette_extractor.py`:
  - CASIA-B style framing by default (`casia_clip`), using the training code's
    `CCPG_MATCH_CASIA_GEOMETRY` numbers: height 50.1% of the frame, squashed narrow, bbox top at
    23.3%, centre at 51.4% (HANDOFF §6.1). One scale and position is used for the whole clip, so
    each frame keeps the size changes, bobbing and movement across the frame that the camera
    saw. Each frame is drawn the way the training loader draws CASIA-B (a binary 320×240 frame
    shrunk with PIL bilinear), which alone was worth 7 CL points. Per-frame framing (`casia`) and the old tight crop (`crop`) are
    still selectable. The Archive records the framing and its version.
  - Measured on CASIA-B (2026-10-28, `casia_eval`, pooled Rank-1 NM / BG / CL, CASIA-B's own
    masks): training-side framing 99.27 / 93.26 / 72.36, `casia_clip` 97.82 / 90.07 / 63.91,
    `casia` 96.09 / 78.05 / 35.73, `crop` 69.45 / 41.17 / 12.09.
  - Frames are fed in order and consecutive, up to 120. No more spreading 30 frames across the
    clip (§6.2).
  - **Walker tracking:** the same person is followed across frames by box overlap. Before, each
    frame took "the most confident person", so bystanders got mixed into the walk.
  - YOLO masks are taken at frame resolution (`retina_masks`), so they are no longer misaligned.
  - **Frame rate:** clips are resampled to 25 fps (CASIA-B's rate) before segmenting, so a 60 fps
    phone clip isn't fed as slow motion. The Archive records the frame rate, so Archives built
    before this change are flagged incompatible.
  - Reading stops after 450 frames, so long uploads can't take minutes.
- **Matching:** Euclidean distance, top 3 people, and a match threshold, so strangers come out as
  "Unknown" (§6.3). A person can have several clips (e.g. normal, with a bag, in a coat); every
  clip is compared and each person counts once, with their closest clip. Raw distances are always returned. "Strength" is labelled as relative only (§6.4).
- **Archive storage** (`backend/storage/gallery/`, git-ignored): per person one or more clips, each
  a 4096-d vector, ~10 small silhouette PNGs and metadata. Archives from before clips existed are
  read as one clip per person. **Videos are never stored**: uploads are deleted after
  processing. The Archive records which preprocessing and checkpoint built it, and refuses to
  match if those change.
- **API:**
  - `GET /api/health`
  - `GET /api/gallery`
  - `GET /api/gallery/{id}`
  - `POST /api/identify` starts a job and returns a `jobId` straight away;
    `GET /api/identify/{jobId}/status` reports `queued | detecting | silhouettes | embedding |
    searching | done | error` with overall progress, and the result when done (HANDOFF §7.3)
  - `POST /api/gallery` (save a walker by `queryId`, no re-upload)
  - `POST /api/gallery/from-video`
  - `POST /api/gallery/{id}/clips` (another clip by `queryId`),
    `POST /api/gallery/{id}/clips/from-video`, `DELETE /api/gallery/{id}/clips/{clipId}`
    (not the last clip)

  Errors the UI can show: no person, too few frames, wrong type, too large, model not loaded,
  name taken, expired query.
- **Filming with a phone** (2026-12-03, `app/captures.py`, `app/api/capture.py`): the PC opens a session
  and shows its address as a QR code. The phone sends small preview pictures and gets the walker's box back,
  from a second YOLO with the same weights and tracking as the analysis. The clip it sends becomes an
  ordinary identify job. Sessions end after 30 minutes or when the dialog is closed.
- **Archive editing:** `PATCH /api/gallery/{id}` renames (the vectors and silhouettes stay),
  `DELETE /api/gallery/{id}` removes the person with all their clips. In the UI: "Add Case File"
  chooses New person / Existing person, a case file lists its clips (remove each, "Add clip"),
  and the Verdict page can save a walk as another clip of someone on file. Both pick the person with a
  search box (`components/PersonPicker.tsx`): type part of a name, names starting with it come first.
- **Scripts:**
  - `casia_eval`, for Kaggle: first checks that `train` mode reproduces the known baseline
    (NM 99.27 / BG 93.26 / CL 72.36) and marks the threshold untrusted if not; then Rank-1 for each
    preprocessing mode in three protocols (with counts like 796/1100), genuine/impostor distances
    and a threshold table. Detects flat, nested and wrapped dataset layouts. Run on real CASIA-B on
    Kaggle on 2026-10-28: baseline reproduced exactly
  - `casia_videos`: raw CASIA-B videos into the Archive, held-out test clips and the measurements
    (see `DATASET.md`)
  - `embed_video` (determinism check)
  - `calibrate_threshold` (genuine vs impostor distances)
  - `import_gallery_pkl` (import an old `gallery.pkl`)
- **Quality:** ruff (lint + format) and 104 pytest tests. A new GitHub Actions job,
  `.github/workflows/backend-ci.yml`, runs them on PRs.

### Frontend (`frontend/`): wired to the real API, mock data removed
- **Mock files deleted:** `mockGallery.ts`, `mockVerdict.ts`, `archiveStore.ts`,
  `MockSilhouette.tsx`. The `?mock=` switch is gone.
- **Crime Scene:** a real video picker that shows the file name and size and checks type and size
  before uploading.
- **Film with Phone:** a QR dialog on the Crime Scene and the phone's camera page (`routes/Film.tsx`): green
  rectangle (drawn on the screen, not in the video), 15 s at most, Retry or Send. Then the PC moves to the
  Verdict by itself. The phone gets the page from its own HTTPS server on port 5174 (`npm run phone`).
- **Verdict:**
  - The loader follows the real job: its four labels track the server's stages (each shown at
    least ~0.45 s so they're readable) and the ring follows the reported progress; at least 3.5 s.
  - Error screen for failed investigations.
  - Real silhouettes.
  - "Open a case file" saves an unknown walker.
- **Verdict page redesign:**
  - verdict card with a distance scale (identical → match line → strangers) and a pin for this walk
  - a plain-language sentence, and three key numbers (distance, match line, runner-up / how far
    past the line)
  - the clue and the on-file walk playing side by side as silhouette animations
  - a compact lineup with per-suspect distance bars
  - variants for match, unknown, unknown-then-saved, empty Archive and errors
  - fits 1440×900 and 1280×720 without scrolling and stacks on phones
- **Archive:** loads from the server, with loading, empty and error states. Case file dialog shows
  silhouettes, the vector preview, L2 norm and date. **"Add Case File" works** (name + video upload).
  Case files can be **renamed** and **deleted** (delete asks to confirm inside the dialog).
- **About page** shows the corrected accuracy: NM 99.27%, BG 93.26%, CL 72.36%. Its **Shut Down** button closes the
  website and the windows `start.bat` opened (`app/shutdown.py`). It finds them by the commands they run, so
  if those change in `start.bat`, change `WINDOW_COMMANDS` too.
- `vite.config.ts` proxies `/api` to `localhost:8000`.

### Checked so far
- The real checkpoint gives a 4096-d vector, and the same clip gives an identical vector twice
  (CUDA, ~1.3 s warm).
- End-to-end through the browser (headless Edge) with real models, all without console errors:
  match, unknown, save, empty Archive and the no-person error.
- **Raw CASIA-B videos** through the real pipeline (2026-11-05), people the model never trained on:
  Rank-1 99.82 / 96.55 / 96.91 for normal / bag / coat over all angles, with the Archive as built.
  At the match line of 8 the right person is accepted 96 / 80 / 86% of the time, and 16.55 / 7.45 /
  4.18% of strangers get a name. Details in `DATASET.md`.
- **Phone recordings** (2026-10-30): 10 people, one normal walk each. The right person was closest
  for 2 of 3 bag and coat clips, but at distances (10.97-12.66) that overlap with different people
  (from 9.80). Normal against normal on phone video is not measured yet.

- **Filming with a phone** (2026-12-03): tried by the team on one phone, and it worked. Measured only in headless Edge with a fake camera playing a
  held-out CASIA-B clip (`075-bg-02-090`), real models. See `RESULTS.md` section 7.

## Left to do (in order)

0. **Try filming on more phones**, both Android and iPhone: the team has tried one so far.
1. **Record real walking clips** of the team and others: side view, whole body in frame, 3–5 s,
   2–3 clips per person (HANDOFF §7.5). Film with Phone can be used for this. The Archive now holds the 124 CASIA-B people, built with
   `scripts/casia_videos.py`; the team's clips are not in it.
2. **Check the match threshold on real video.** It is 8.0, measured on raw CASIA-B videos for
   this Archive (9.39% of strangers get a name over all angles; see `backend/README.md`). Then run
   `python -m scripts.calibrate_threshold videos\` on the team's clips to check it, set
   `SWALKER_MATCH_THRESHOLD` in `backend/.env`, and set `SWALKER_THRESHOLD_CALIBRATED=true`. Until
   then the Verdict page says the match line is provisional.

## Known issues / notes
- **Phone layout:** all in the block at the end of `frontend/src/index.css`: a navigation bar along
  the bottom, and each page fits the width and scrolls inside. Checked in headless Edge, not yet on a
  real phone. A PC window narrower than 760 px gets it too.
- Several clips per person are matched by the closest one, not averaged. On raw CASIA-B video,
  new people, all angles, adding bg-01 and cl-01 to the normal clips took coat Rank-1 from 62.18 to
  96.91 and bag from 92.91 to 96.55 (550 clips each). The test clips (bg-02, cl-02) come from the
  same CASIA-B recording setup as the added clips, so a different bag or coat may gain less. Not
  measured on phone video: it needs a second bag (or coat) clip of the same person.
- The Archive is a single process's files. Run one backend instance, not several.
- `backend/app/ml/combined_glfe_mstfe.py` must not be edited. A new architecture comes with its
  own checkpoint: replace both together.

## Notes for whoever continues

Read `HANDOFF.md` first, then this file. Update this file before a session ends; every change also
gets a line in `CHANGELOG.md`, and new measurements go in `RESULTS.md`.

**Working in this repo**
- Before saying something isn't merged, run `git fetch` and check `git log origin/main`: the user
  merges quickly. Commits pushed to a branch after its PR merged are not on `main`; they need a new
  branch.
- Claude Code may open and merge its own PRs with `gh` (logged in as NSW-0) once CI passes. Put the
  PR number in the changelog before merging.
- The backend checks run from `backend/` with `.venv\Scripts\python -m pytest` and
  `.venv\Scripts\python -m ruff check .`. The system Python has no ruff.

**Second computer (2026-12-19)**, project in `Downloads\Swalker`. It has no `gh`: open PRs on the website
- Raw videos: `Downloads\Dataset\DatasetB-{1,2}\video\`; held-out test videos in `Dataset\tests\<name>\`.
- The Archive was rebuilt there (`REBUILD_ARCHIVE.md`), with the same accuracy as before (`RESULTS.md` section 4).
- `backend\.venv` uses Python 3.13. The default Python there is 3.15, and PyTorch crashes on it in background
  threads: the tests pass, but the first upload kills the backend.

**Where things are on the first laptop** (none of it is in the repo)
- Raw CASIA-B videos: `C:\Users\nabee\Desktop\datasets\DatasetB-{1,2}\DatasetB-{1,2}\video\`. B-1 has
  001-062, B-2 has 063-124.
- Held-out test videos: `datasets\tests\<name>\`. The report is `datasets\dataset_report.md` and `.csv`.
- The CASIA-B vectors are cached in `backend/storage/casia_cache`, so `casia_videos evaluate` and
  `build` take minutes, not hours.
- Results: `backend/storage/casia_videos_results.json` (line 8.5), `casia_videos_results_line_7.2.json`
  and `casia_videos_results_line_8.json`.
- The import log `backend/storage/casia_run.log` is UTF-16 (PowerShell `Tee-Object`): read it with
  PowerShell, not grep.
- The team's phone clips: `C:\Users\nabee\Pictures\gait\` (one normal walk each) and `gait_test\`
  (bag and coat). The team's old Archive went to the Recycle Bin on 2026-11-05.

**Lessons learned (don't rediscover them)**
- **Training preprocessing** (`casia_b_loader.load_silhouette`, not in this repo): PIL `convert('L')`,
  then `resize((44, 64), Image.BILINEAR)`, then `/255`. Blank frames are kept, and an empty sequence
  becomes `zeros((1, 64, 44))`. PIL BILINEAR averages when shrinking and cv2 `INTER_LINEAR` does not;
  that difference alone broke the baseline. `CCPG_MATCH_CASIA_GEOMETRY` is False for CASIA-B.
- **The training numbers** (99.27 / 93.26 / 72.36) come from `train.py rank1_from_features` with
  `protocol='pooled'`; `casia_eval` implements it as `rank1_pooled`.
- **Drawing the silhouette matters as much as placing it.** Keep any new framing drawn through the
  PIL path in `casia_clip_frames`.
- **Eval names vs website names:** `clip_pil` in `casia_eval` = `casia_clip` version 2 on the website;
  `casia_seq_x` = version 1.
- **The Archive records the framing, its version, the checkpoint and the frame rate.** Changing any of
  them makes old Archives incompatible. Bump `PREPROCESS_VERSIONS` in `silhouettes.py` when a framing's
  output changes.
- **Kaggle's `/kaggle/input` is a network mount:** read each file whole (`path.read_bytes()`) before
  decoding; many small reads were 250× slower. A full `casia_eval` run is about 10 min of compute per
  mode, plus reading time, which ranges from seconds to over an hour.
- **The `casia_eval` cache** is ignored when `CACHE_VERSION` or the list of modes changes. Bump
  `CACHE_VERSION` whenever an existing mode's output changes. A new mode goes in `MODES` and in
  `DEFAULT_MODES` together with `train`, which the baseline check needs.
- **Vite can miss the second of two edits saved at the same moment** and keep serving the first. If a change
  doesn't show up in the browser, touch the file.
- **Comparing the PC layout before and after a CSS change:** drive headless Edge over its DevTools port
  (Node 24 has WebSocket, nothing to install) and save every element's box and styles per page and
  window size. Ignore `.verdict-tag`: the case number is random, so its width changes.

**An idea not built yet:** a "possible match" band between the match line and about 12, shown when
the closest person is clearly ahead of the second. It needs phone data to set the margin. In the
first recordings the right answers led by 1.86 and 1.06, the wrong one by 0.44.
