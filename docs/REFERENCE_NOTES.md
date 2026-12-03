# Reference notes

These notes summarise, in our own words, what we learned from two private reference
items: a technical write-up of an earlier single-image helmet checker, and a Kaggle
training script that produced its model. Neither item is in this repository. No code
or text was copied; HelmetWatch is written from scratch.

## 1. What the earlier app did

**Purpose.** A user uploads one still image from a site camera. The app finds every
person, decides for each one whether a hard hat is actually being worn, and returns
an annotated image, a short PDF, and an overall verdict.

**Pipeline (single image, synchronous):**

1. **People.** A general COCO detector (person class only) is the main source of
   person boxes. The helmet model's own `person` class fills in only where the COCO
   detector found nothing (e.g. dark corners).
2. **Heads.** The custom 3-class model (`person`, `helmet`, `no_helmet`) runs on the
   whole image at two input sizes (a large one for distant heads, a smaller one for
   close-ups). Head boxes from both passes are merged and de-duplicated, and the
   most confident class wins when a helmet box and a bare-head box cover the same head.
3. **Second chance for headless people.** Any person with no head in the top band of
   their box gets a zoomed crop around where the head should be. The crop is run
   through the helmet model again with a relaxed threshold, then (optionally) through
   an open-vocabulary detector and a face detector. A visible face with no helmet
   above it is treated as a bare head. This prefers a false alarm to a missed violation.
4. **Linking.** A head belongs to a person only if its centre lies inside the person's
   horizontal span and in the upper part of the box. Candidate pairs are scored by
   distance from the top-centre of the body and matched greedily one-to-one.
5. **Deduplication.** Boxes are suppressed using both IoU and *containment*
   (intersection divided by the smaller area), which catches a small box nested in a
   big one that IoU alone misses. Extra person boxes with no head that duplicate an
   already-decided worker are dropped, so one person is one worker.
6. **Status and verdict.** Each worker is HELMET, NO HELMET, or UNKNOWN (no usable
   head). A bare head with no body still counts as a NO HELMET worker; a helmet with no
   body (floor, rack, hand) is ignored. The image verdict is checked in order: any
   NO HELMET → UNSAFE; else any UNKNOWN → CHECK NEEDED; else any HELMET → SAFE; else
   NO WORKERS FOUND.
7. **Evidence.** Coloured boxes, a verdict banner, and a two-page PDF are saved to disk.

**Training script.** The model was fine-tuned from COCO weights on Kaggle's T4 at 1280 px,
because heads are only about 25 px at 640. Two sizes (small and medium) were trained,
and the one with the best combined score of overall mAP50-95 and no_helmet mAP50-95 was
kept. The small model won. Other details: AdamW with a cosine schedule, mosaic switched
off near the end, colour jitter, dampened class weights, oversampling of training images
that contain bare heads, auto-resume from `last.pt`, and halving the batch on GPU
out-of-memory errors. Per-class thresholds were set at each class's max-F1 point on
validation, then ONNX was exported.

## 2. Weaknesses we observed

| Area | Problem | Why it matters |
|---|---|---|
| Data | ~117 images in total, **3 no_helmet test instances**, 12 in val | The headline test mAP50 (0.98) is statistically meaningless for the class that matters most. Oversampling copies were made before splitting checks, and there was no duplicate check across splits. |
| Thresholds | Picked by max F1 per class | F1 treats a missed bare head and a false alarm as equally bad, but a miss is the costly error. The chosen no_helmet threshold landed at the top clip value (0.70), which *reduces* recall. |
| Evaluation | Box mAP only | Nobody measured what the user sees: was each **worker** labelled correctly, and was each **image verdict** right? There was no hard-case set (caps, carried helmets, back of head, low light). |
| Carried-helmet risk | A helmet held at chest height falls inside the "top 45 %" band | If the real head is missed, the carried helmet gets assigned and the worker shows as compliant. |
| Speed | 4 + 2N to 4 + 3N model passes per image, three models (~135 MB) | Roughly 3–7 s per image on CPU, and unmeasured in code. |
| Scope | Single images only | No video, no tracking, no alerts, no history, no dashboard. The same worker in two uploads is counted twice. |
| Engineering | All thresholds hard-coded across files, no tests, errors not caught in the handler, report file names collide within a second, unpinned dependencies, no deployment | Hard to tune, verify or demo. |

## 3. What HelmetWatch reuses (as ideas)

- Three classes, `person` / `helmet` / `no_helmet`, with "helmet carried" **not** a positive label.
- Train at 1280 px from COCO weights, compare a small and a medium model, and select on a score that weights no_helmet.
- Auto-resume and halve the batch on OOM so a long Kaggle commit run survives.
- Head-in-top-band linking with greedy one-to-one matching, IoU **plus** containment deduplication, and a zoomed second look before declaring UNKNOWN.
- The ordered verdict rules (UNSAFE > CHECK NEEDED > SAFE > NO WORKERS FOUND).
- Evidence: annotated image with a verdict banner, plus a PDF.

## 4. What HelmetWatch does better

1. **Much more data, honest splits.** Combine large public datasets with licences recorded
   in `data/README.md`. Use perceptual-hash near-duplicate removal *before* splitting,
   and oversample only inside train after splitting. The test set must have **≥ 200
   no_helmet instances**.
2. **Hard-case test set** (50–100 images) tagged by difficulty: tiny/far heads, carried
   or floor helmets, caps/turbans/hoods, back of head, low light, crowds. Metrics are
   reported per tag.
3. **Recall-first thresholds.** The no_helmet threshold is chosen to hit a target recall
   on validation (for example ≥ 0.90) at the best precision available, not at max F1.
   Every threshold is in one commented config file.
4. **Tighter linking rule.** A head must sit in the top band *and* be roughly head-sized
   relative to the body, and its box must reach near the top of the person box. A helmet
   at chest height is rejected even when no other head is found (closes the carried-helmet gap).
5. **Worker-level and image-level metrics** (worker status accuracy, verdict accuracy,
   UNSAFE recall) in addition to box mAP, plus a reproducible CPU speed benchmark.
6. **Leaner CPU pipeline.** One trained model plus an optional light COCO person model,
   and the second look runs only for unresolved workers. Target: < 1.5 s per 1280 px
   image on CPU, measured and reported.
7. **Closes the missing features:** video/webcam/RTSP with ByteTrack IDs (each worker
   counted once), a persistence window so NO HELMET must last N seconds before it is a
   violation, a SQLite violation log, optional email alerts with cool-down, a
   dashboard, and per-run PDF reports.
8. **Engineering:** unit tests for geometry and decision rules, pinned dependencies,
   errors caught in handlers, collision-free report names, one-command start, and a free
   Hugging Face Spaces deployment that downloads weights from the Hub at start-up.

## 5. Licence note

Ultralytics YOLO is AGPL-3.0. This repository is public and open source, which keeps
that obligation simple. The project licence is recorded in `LICENSE` (added in Phase 1).
