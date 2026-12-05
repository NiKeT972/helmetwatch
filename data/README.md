# Data

HelmetWatch trains on **public** helmet datasets only. No images are stored in this repository:
the scripts below download them and rebuild the exact same dataset (fixed seed).

## Classes

| id | class | meaning |
|---:|---|---|
| 0 | `person` | a whole worker (body box) |
| 1 | `helmet` | a head **wearing** a safety helmet / hard hat |
| 2 | `no_helmet` | a bare head, including caps, hoods and other headwear that is not a hard hat |

A helmet that is carried, hanging or lying on the floor is **not** labelled `helmet`. The decision
"is this worker wearing it?" is made by the worker-linking rules in `helmetwatch/core.py`.

## Sources

| source | used | images | licence | how it is fetched |
|---|---|---:|---|---|
| **Hard Hat Workers** (Northeastern University – China), via the Hugging Face mirror [`hf-vision/hardhat`](https://huggingface.co/datasets/hf-vision/hardhat) | **yes** | 7,063 | Public Domain (as published on [Roboflow Public Datasets](https://public.roboflow.com/object-detection/hard-hat-workers)) | `scripts/download_data.py` (no account needed) |
| **Hard Hat Detection** by andrewmvd ([Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection)) | optional | 5,000 | CC0 1.0 | `kaggle datasets download -d andrewmvd/hard-hat-detection` |
| **SHWD – Safety Helmet Wearing Dataset** ([GitHub](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)) | optional, off | 7,581 | reported as MIT by mirrors; **confirm on the GitHub page before enabling** | manual download (Google Drive / Baidu links on the GitHub page) |

Notes:

- The Hugging Face mirror has no dataset card of its own. Its 7,063 images and its train/test sizes
  (5,297 / 1,766) match the original Hard Hat Workers release, whose labels are `helmet`, `head`, `person`
  (plus 3 boxes labelled `others`, which are dropped).
- The Kaggle "Hard Hat Detection" set is a 416×416 resized **subset of Hard Hat Workers**. Adding it would mostly
  add duplicates, so it is off by default. The near-duplicate check (below) removes those copies if you enable it.
- SHWD uses `hat` for helmets and `person` for **bare heads**. `configs/data.yaml` maps them accordingly.
- Many photos in these datasets come from news and stock websites (some carry watermarks). The dataset
  licences cover the annotation sets. Use the data for research and education, and do not redistribute
  the images. HelmetWatch's demo images are chosen separately, with their own credits (`samples/CREDITS.md`).

### Citations

```bibtex
@misc{hardhatworkers,
  title        = {Hard Hat Workers Dataset},
  author       = {{Northeastern University - China}},
  howpublished = {Roboflow Public Datasets, https://public.roboflow.com/object-detection/hard-hat-workers},
  note         = {Public Domain}
}
@misc{andrewmvd_hardhat,
  title        = {Hard Hat Detection},
  author       = {andrewmvd},
  howpublished = {Kaggle, https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection},
  year         = {2020},
  note         = {CC0 1.0; images from the MakeML Hard Hat Workers set}
}
@misc{shwd,
  title        = {Safety Helmet Wearing Dataset (SHWD)},
  howpublished = {https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset}
}
```

## Rebuild the dataset

```bash
python scripts/download_data.py          # ~255 MB into data/raw/
python scripts/prepare_data.py           # ~20 s; writes data/yolo/ + report.md
python scripts/pseudo_label_persons.py   # adds person boxes (GPU recommended; the Kaggle notebook runs it)
python scripts/build_hardcase.py         # tagged hard-case subset of the test split (needs person boxes)
```

### What `prepare_data.py` checks and fixes

1. **Class mapping** to the three classes above, per source (`configs/data.yaml`). Unknown labels are counted and dropped.
2. **Images**: every file is opened. Corrupt files are dropped, and a stated size that is wrong is fixed (boxes are rescaled).
3. **Boxes**: clipped to the image. Dropped if empty, more than 50 % outside the image, thinner than 2 px, or an exact repeat.
4. **Label-free images** are capped at 10 % of the dataset.
5. **Near-duplicates**: two perceptual hashes per image, one of the whole image and one of the central 80 %
   (this ignores borders and corner watermarks). Images within 8 bits (whole) or 6 bits (centre) are grouped.
   These thresholds were checked by eye: every pair inside them was the same photo re-cropped or re-watermarked.
   A scene published by two sources is kept once. Exact byte copies are kept once.
6. **Split** (seed 42, 70 / 15 / 15 by images): a whole duplicate group always lands in one split. Test and val
   are topped up with bare-head-rich groups if they fall below **200 / 150 `no_helmet` instances**.
7. **Validation**: the written files are read back. Class ids, box ranges and image/label pairs are checked,
   and the script **fails** if any near-duplicate pair crosses a split.

### Current result (Hard Hat Workers only, before person pseudo-labels)

| split | images | person | helmet | no_helmet |
|---|---:|---:|---:|---:|
| train | 4,922 | 451 | 13,918 | 4,677 |
| val | 1,056 | 81 | 2,957 | 1,049 |
| test | 1,057 | 84 | 2,874 | **955** |

28 exact duplicates were removed, and 383 images sit in near-duplicate groups that are kept within one split.
Cross-split near-duplicate pairs: **0**. For comparison, the earlier reference model was tested on 3 bare heads.

### Person pseudo-labels

Hard Hat Workers labels heads thoroughly but people only rarely (616 person boxes in 7k images). Training `person`
on such sparse labels would teach the model that most people are background. `scripts/pseudo_label_persons.py`
adds whole-body boxes from a COCO-pretrained YOLO26m model (confidence ≥ 0.40, people at least 3 % of the image
height). Human-made person boxes always take priority. A detected box is added only where no labelled person
overlaps it (IoU ≤ 0.5). The counts are saved in `data/yolo/pseudo_persons.json`. On the test split this added
3,907 person boxes to the 84 human-labelled ones, which roughly matches the test split's 3,829 labelled heads. A spot check
by eye showed tight, complete body boxes (5.7 minutes on a 4-core CPU at 640 px; the Kaggle notebook does all splits on GPU).

**Limitation:** `person` metrics are therefore measured partly against machine-made labels. The headline metrics
are the `no_helmet` / `helmet` ones (all human-labelled) and the worker-level results.

## Hard-case set

`scripts/build_hardcase.py` builds a tagged subset of the **test** split, so it never overlaps training data.
Per-tag metrics are reported in the evaluation. The current build has **56 images**, and one image can carry several tags:

| tag | images | how it is selected |
|---|---:|---|
| `tiny_heads` | 18 | smallest head under 4.5 % of the image height (the smallest ~5 % of test images) |
| `crowd` | 18 | 10 or more labelled heads |
| `low_light` | 18 | mean brightness below 70 / 255 |
| `mixed` | 18 | helmets and bare heads in the same image |
| `odd_pose` | 22 | a head outside the top band of every person box (bending, climbing, arms raised, body hidden), where head-to-body linking is hardest |
| `back_of_head` | 13 | checked by eye: bare heads seen from behind |
| `non_helmet_headwear` | 1 | checked by eye: a cloth hood / cap labelled as a bare head |
| `helmet_off_head` | 0 | checked by eye: carried / floor helmets (none found in this test split) |

The selection (file names and tags) is committed in `data/hardcase/hardcase.csv`, and the hand-checked tags are in
`data/hardcase/manual_tags.csv`, so anyone can rebuild the same set. `python scripts/build_hardcase.py --review`
writes the contact sheets used for the by-eye checks.

### What the by-eye review found (honest limitations of the data)

All 688 bare-head crops of at least 28 px in test, and all 58 "helmet not on a person's head" candidates, were reviewed:

- **Bare heads are mostly visitors in suits** (officials touring a site), not workers in caps. Caps, hoods,
  turbans and hair nets are almost absent (1 hood found), and **no carried or floor helmets** were found.
  So the model is not tested on "headwear that is not a hard hat" or "helmet in hand". These rules are covered by
  unit tests of the worker logic (Phase 3) and listed as known limitations. To fill the gap, add images to
  `manual_tags.csv` (only images you have the right to use).
- The "helmet not on a person's head" candidates were nearly all **worn** helmets on workers bending, reaching up
  or partly hidden. That is why they became the `odd_pose` tag instead of `helmet_off_head`.
- Label noise exists. For example `hard_hat_workers__4618` appears to label a blue hard hat as a bare head.
  Test labels are kept as published, so the metrics are comparable with other work on this dataset.

## CCTV-style set (optional, not in git)

Hard Hat Workers is mostly close-up, eye-level photos. Factory cameras look down from high up, with small people,
blur and compression. To cover that look, the project owner supplied 59 AI-generated (Gemini) images of overhead
factory and warehouse camera views. They are not photos of a real site, and they are kept out of git.

`scripts/prepare_cctv.py` turns them into a small labelled set:

1. `propose`: groups near-duplicates into 39 scenes, then finds people with a pose model plus an upscaled
   detector pass for small people. It places a head box from face and shoulder keypoints and writes review sheets.
2. A person decides every head by eye in `decisions.csv`: `helmet`, `no_helmet`, `ignore` (too small to judge;
   filled grey so it is neither a positive nor a false negative) or `false`. Four multi-camera grids were dropped.
   Repeated views of the same camera are grouped, so a group never straddles the split.
3. `build`: does a seeded group-level split. Training scenes get 8 CCTV-style variants each (blur, low resolution,
   heavy JPEG, sensor noise, dusk, infrared-style grey, zoom crops). Test scenes are never augmented.

| split | images | person | helmet | no_helmet |
|-------|-------:|-------:|-------:|----------:|
| train (19 scenes × 9) | 171 | 513 | 459 | 54 |
| test (16 scenes) | 16 | 48 | 35 | 13 |

On Kaggle, the zip is attached as a private dataset. Its train part joins the training split, and its test part
is reported separately (`cctv` in `metrics.json`), so Hard Hat Workers results stay comparable.

Limitations:

- The images are synthetic, and some contain generator artefacts and invented signage.
- Head boxes come from keypoints and are not hand-drawn.
- A few very small background workers were left unlabelled.
- With 13 bare heads, the CCTV test result is an indication, not a precise measurement.
