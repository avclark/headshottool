# Headshot picker: build spec

Dec 15, 2026 · @Adam Clark

## Goal and scope

A command-line tool that takes one or more video files and returns the best headshot frames of each person for use in YouTube thumbnails. **Variety of looks is the first goal of selection:** nobody knows in advance what tone a thumbnail will need, so the picks should cover every distinct look the footage holds, each in a sharp and flattering frame. It is a fresh Python project, not a patch of the old SmileYoureOnCandidCamera2 repo.

Version 1 covers:

- **Long, large files.** Episodes run 30 to 90 minutes, in files of 10 to 30 GB or more, up to 4K. This is the normal case and every design choice assumes it.
- **Mixed sources.** Riverside exports (often variable frame rate) and local recordings from high-quality cameras (high bitrate, possibly 10-bit, H.264, HEVC, or ProRes).
- **Isolated files.** One person per file, several files per run.
- **Shared-frame files.** Two to four people in one shot, such as two people on a couch. Each person gets their own set of picks.
- A fixed number of results per person (default 24), as different from each other as the footage allows.
- Full-resolution frame, a padded head-and-shoulders crop, a contact sheet, and a metadata file.
- Runs on an Apple Silicon Mac. Local processing for everything except the optional final ranking step.

Version 1 does not cover:

- Switched multicam programs with grids or picture-in-picture as an acceptance target. The grouping method should handle them, but they are untested.
- Any web or desktop interface.
- Emotion detection. Looks get short plain names, such as "serious" or "raised brows". They describe what the face does, from measured movement, and claim nothing about what the person feels.

One design rule carries through the whole build: the unit of work is a **face track**, meaning one person's sampled faces across one video. An isolated file produces one track. A shared-frame file produces one track per person. Every stage after grouping takes tracks as input and never assumes a file holds one person.

## Command-line interface and output

The tool is invoked as `headshots` with one or more video paths. Each file is processed on its own, and the tool works out whether it holds one person or several.

```
headshots host.mp4 guest.mp4 --out ./picks --count 24
headshots couch_episode.mp4 --people 2
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--out` | `./headshots_out` | Output folder |
| `--count` | 24 | Final headshots per person. Fewer, with the reason, when the time gap or the limit per look leaves places empty |
| `--selection` | `variety` | `variety` covers as many looks as possible. `score` takes the most expressive moments, exactly as in the tag `baseline-v1` |
| `--variety-strength` | 0.5 | Variety only, 0 to 1. How much a pick loses for looking like one already chosen |
| `--people` | auto | Number of people in the file. Optional, but it makes grouping more reliable on shared-frame files |
| `--fps` | 3 | Frames analyzed per second of video |
| `--no-vlm` | off | Skip the vision-model ranking and use local scores only |
| `--candidates` | 96, or 48 for `score` | Moments per person refined at full resolution, and later sent to the vision model. Never below `--count` |
| `--format` | `png` | `png` or `jpg` |
| `--debug` | off | Also write tuning images and numbers to `<out>/<file>/debug/`, see Debug output |

Output layout:

```
picks/
  host/                          isolated file: one folder
    01_00-31-12_calm-smile_to-camera.png        full frame: order, timestamp, look, gaze
    01_00-31-12_calm-smile_to-camera_crop.png   padded head-and-shoulders crop
    ...
    contact_sheet.jpg            all picks, grouped by look under a plain label, with gaze
    picks.json                   looks and gazes counted, then per pick: rank, timestamp, look, gaze, expression, hand, head, files, face size in pixels, pose, blink, local scores, top blendshapes, vision-model note
  couch_episode/                 shared-frame file: one folder per person
    people.jpg                   one labelled face per person, to tell the folders apart
    person_1/
    person_2/
```

A re-run replaces the files listed in the folder's previous `picks.json` and touches nothing else there.

File names start with the order of selection, so the folder starts with the best frame and then the ones most unlike it, followed by the timestamp (hours-minutes-seconds) so the moment is easy to find in an editing timeline. The crop adds 60% padding around the face box and is clamped to the frame edges.

While running, show a progress bar with percent done, speed relative to real time, and time remaining. At the end, print a summary per file: source resolution and codec, analysis resolution, people found, frames analyzed, rejections by reason, candidates, final picks, distinct looks, picks per gaze direction, and elapsed time.

## Pipeline

Eight stages run in order for each input file. The source is analyzed at reduced resolution and touched at full resolution only for the short windows around final candidates. That split is what makes 30 GB, 90-minute files practical.

1. **Probe.** Read duration, resolution, frame rate, codec, bit depth, and rotation with `ffprobe`. Decode about 40 frames spread across the file at full resolution and find faces the same way stage 2 does. Record how many people appear and the typical face height in pixels. Choose an analysis scale that puts the typical face near 256 px tall, never above source resolution. A 4K close-up gets a large downscale. A 4K wide couch shot gets little or none. Then time a few seconds of decoding from the middle of the file with software and with VideoToolbox, at the analysis scale, and use the faster one for this file. Report the choice in the summary. `decoder` in `config.toml` overrides it.
2. **Analyze.** Make one sequential pass through `ffmpeg` with the decoder chosen in the probe, delivering frames at `--fps` and the analysis scale. On each frame, detect, crop, then landmark: the YuNet detector finds up to 6 faces on a copy 640 px on its long side, each face is cropped with a 50% margin, and MediaPipe Face Landmarker runs on the crop with blendshapes and the transformation matrix on. Every file takes this one path, isolated or shared. Store one record per face per frame: timestamp, face box, detector score, 52 blendshape scores, head pose, and sharpness. A face that is detected but cannot be landmarked is stored without blendshapes and pose, so grouping still knows the person was there. Append records to the cache as they are produced. Never hold more than a small batch of frames in memory.
3. **Group into tracks.** Assign every face record to a person. See the next section.
4. **Reject.** Drop records that fail a hard rule. Count rejections by reason, per track.
5. **Baseline and score.** Compute each person's neutral face for this video, then score every surviving record by how far it departs from that neutral.
6. **Find moments.** For variety, take moments of every look from all frames that pass the quality rules. For score, smooth each track's expressiveness over time and take its local peaks. Both keep a minimum time gap.
7. **Refine at full resolution.** Choose the `--candidates` moments (see Variety selection, and Peaks for score selection). For each, decode half a second each side at full resolution and full frame rate, find and measure the person's face in the region around it, apply the rejection rules again, and keep the best frame: for variety the best one that still has the look the moment was chosen for, for score the one with the best final score. For variety, then look for a hand near the face in the kept frames. See Refinement. These short windows, and the frames written out, are the only full-resolution decoding in the run. Cache the measurements, not the pixels: a saved frame is read again by its timestamp, and a re-run with other thresholds decodes no window twice.
8. **Select and write.** Choose the final picks one by one (see Variety selection), and write `--count` per person. The vision model joins in step 5.

There is never a pass/fail threshold on expressiveness. If a track has fewer usable frames than `--count`, return what exists and say so in the summary.

Frames are identified by timestamp everywhere, never by frame number, because Riverside files often have a variable frame rate.

### Why a separate face detector

The landmarker's built-in detector misses faces under roughly a fifth of the image height, whatever the analysis scale. On the 15-minute 4K couch clip, where faces are about 280 to 290 px tall, the landmarker alone found the person on the left in 34 of 2,701 sampled frames and the person on the right in none. With YuNet in front, both were detected in all 2,701 and landmarked in 2,692 and 2,568.

YuNet comes from the OpenCV model zoo under the MIT license, which permits commercial use. Use the `2026may` file: it accepts any input size, which OpenCV 5 needs. It finds faces of about 10 to 300 px, so it gets a reduced image and not the full frame. It sometimes takes a raised hand for a face; those hits are rare and nearly always fail the landmark step.

Head pose is measured in each face's own crop, so it is relative to the line from the camera to that face, not to the center of the frame.

## Grouping people into tracks

Grouping decides which face belongs to which person. It runs on every file, and on an isolated file it reduces to a single track.

- **Tracklets.** Link face boxes from one sample to the next by overlap. A tracklet ends when the face is lost or the shot changes. In a fixed couch shot each person is usually one long tracklet.
- **Embeddings.** For each tracklet, compute a face embedding on a handful of its sharpest, most frontal samples and average them.
- **Merging.** Cluster tracklet embeddings into people. `--people` fixes the number of clusters. Without it, choose the number automatically and drop clusters that cover under 2% of samples, which removes passers-by, photos on a wall, and false detections.
- **Isolated files.** When the probe finds one person, keep the dominant cluster and discard the rest. Until step 4 adds clusters: ignore detections that got no landmarks, and when a frame has more than one landmarked face, keep the one closest to the track's usual position and size.
- **Embedding model.** Use a face-embedding model whose license permits commercial use. First choice is OpenCV's SFace through `cv2.FaceRecognizerSF`, because OpenCV is already a dependency. Confirm the license at build time; several popular pretrained face models are released for non-commercial research only.
- **Labels.** People are named `person_1`, `person_2` in order of screen position, left to right. Write `people.jpg` with one clear face per label.

Embeddings are used only to group faces within one video. They are not matched against names, other videos, or any outside source, and they are not kept beyond the run's cache.

Two things differ in shared-frame footage and the scoring rules account for both: people turn toward each other instead of the camera, and faces are smaller. A face in a 4K wide shot may be 250 to 400 px tall, against 1,000 px or more in an isolated close-up. Report face height for every pick and print a warning when a track's median is under 300 px, because those headshots will be soft when enlarged.

Measured on the first real couch clip (4K, 15 minutes, 2,701 sampled frames):

| | Left person | Right person |
| --- | --- | --- |
| Typical yaw, either direction | 49 degrees | 59 degrees |
| Typical face height | 279 px | 294 px |
| Frames within 30 degrees yaw and 20 degrees pitch | 10 | 92 |
| Frames within 45 degrees yaw and 20 degrees pitch | 532 | 349 |

The 45 degree cap on relaxation stays. Most couch picks will be three-quarter views, and both people fall under the 300 px warning.

**To check in step 4:** whether blendshapes can be trusted at high yaw. Half the face is hidden from the camera there, and the values for the far side are the model's guess. On this clip, `eyeWide` was live only on one side of each face and jaw movement read far lower than on the isolated clips. Nothing has been tuned against this clip so far.

## Scoring details

All numbers below are starting values. Put them in one config file so they can be tuned against real footage without touching code.

### Hard rejection rules

| Rule | Starting threshold | Why |
| --- | --- | --- |
| Blink | either `eyeBlink` blendshape more than 0.145 above the person's resting level, or above 0.4 whatever the resting level | Closed and half-closed eyes ruin a thumbnail, and open eyes read differently from person to person |
| Head turned | yaw beyond 30 degrees, pitch beyond 20 degrees | Thumbnails need a mostly frontal face |
| Face too small | face height under 160 px at source resolution | Crop would be too soft to use |
| Blur | sharpness below 0.6 of the track's own median | Relative to the track, so it adapts to each camera and each seat, without always rejecting a fixed share |
| Cut off or covered | face box touches the frame edge or overlaps another landmarked face box | Partial faces and one person in front of another |

All rules apply per track. Sharpness is measured on the face crop: at analysis scale in stage 2 for ranking, and at source resolution in stage 7 for the final choice.

**Blink limit.** The resting level is the median, over the whole track, of the more closed eye. The margin was set so the limit lands at 0.33 on the first isolated clip (resting level 0.185), where the eyes start to look lowered. On the second clip the resting level is 0.250 and the limit lands at 0.395. `blink.jpg` marks the limit.

**Blur ratio.** A percentile rejects the same share of every file however sharp it is. At the 30th percentile it removed about 45% of the most expressive usable frames on both clips, most of them sharp. The ratio rejects 293 of 2,701 frames on the first clip and 156 of 2,673 on the second.

**Two more rules for variety only.** Score selection handles a mid-word mouth with its talking penalty. Variety does not use that score, so it needs rules:

- **Mid-word mouth:** rejected when the mouth is open with neither a smile nor raised brows, or when movement times openness (the two measures of the talking penalty below) is over 0.5. Two things excuse a moving open mouth, because they make it an excited or surprised face: a clear smile that also lifts the upper lip, and very high brows. Speech alone pushes the corners of the mouth up on some people, but leaves the upper lip down.
- **Hidden face:** rejected when the face detector's confidence is under 0.89. Checked in the sampled pass and again at full resolution. On the second clip this is a sheet of paper held over half the face, or a hand waved in front of the lens. A hand on the chin or over the mouth stays at 0.90 or more.

**Gaze and hands are never rejected.** Riverside guests look at their screen and couch guests look at each other. Published thumbnails use a hand on the chin, a finger at the temple, and eyes up or to the side on purpose. Variety selection neither penalizes nor rewards any of them, and that includes eyes to the camera. Score selection still gives frames with eyes toward the camera a higher score.

**Automatic relaxation.** If fewer than 4 times `--count` records survive for a track, widen the yaw limit in 5 degree steps up to 45 degrees and re-run rejection. Report the final limit in the summary. People on a couch spend most of the conversation turned toward each other, and a three-quarter view is acceptable when frontal frames are scarce.

### Baseline and expressiveness

- **Baseline:** the per-blendshape median across all surviving frames of the track. People spend most of a podcast near neutral, so the median is the resting face.
- **Dead channels:** a blendshape whose 5th to 95th percentile range over the whole track is under 0.02 is left out of scoring for that track, so dividing by a floored spread never amplifies noise. `--debug` lists them. On all clips so far `cheekSquint`, `noseSneer`, and `cheekPuff` are dead, and `eyeWide` is dead on both isolated clips.
- **Spread:** the per-blendshape interquartile range across the track's surviving frames, floored at 0.1. With a lower floor, a movement the person rarely makes outweighs everything else.
- **Expressiveness:** for each frame, the weighted sum of positive deviations from baseline, each divided by spread. Weight the blendshapes that read at thumbnail size higher: smile, raised upper lip, jaw open, brow raise, brow down, eye wide. Left and right blendshapes share one weight. Weight blink and gaze at zero.
- **Combinations:** two channels add nothing alone, because on their own they are speech. Both are scaled by how far another movement is above the person's baseline, from 0 at baseline to 1 at its maximum.
  - `jawOpen` counts times the larger of smile and brow raise. An open mouth with a smile is a laugh, and with raised brows it is surprise.
  - `mouthUpperUp` counts times smile. Speech pushes `mouthSmile` as high as a real smile does, but only a grin or a laugh lifts the upper lip: 0.3 to 0.7 in real grins on both isolated clips, under 0.1 in mid-word frames.
- **Talking penalty:** up to 3 points when the mouth is moving and open and not grinning, all three scaled from 0 to 1 and multiplied. Moving is the change of all mouth channels between neighbouring samples, per second, averaged over 1 second. Open is `jawOpen` from 0.05 to 0.25. Grinning is `mouthUpperUp` from 0.05 to 0.3 while smiling. Movement alone does not separate speech from expression at 3 samples per second, because a laugh moves the mouth as much as a word does. `mouthFunnel` and `mouthPucker` play no part: `mouthFunnel` never passed 0.10 on either isolated clip.
- **Known weakness, score selection only:** a scowl with narrowed eyes can outrank a smile, because `browDown` rarely moves on some people and then sits on the spread floor. Variety selection has the fix, see Looks.

### Looks

A look has four parts. Each has a measure, to say how far two frames are apart, and a plain name, to count and label looks. Put together they make the label of a look, such as "thoughtful, hand on chin, looking aside", with ordinary parts left out. Two picks have the same look when their labels are the same.

| Part | Measure | Names |
| --- | --- | --- |
| Expression | deviation of the blendshapes from the person's baseline, weighted by how visible each is | calm, serious, thoughtful, calm smile, open smile, big smile, laughing, raised brows, surprised, skeptical, pressed lips, stern, talking |
| Gaze | degrees from the camera | to camera, down, up, to the side |
| Head angle | yaw, pitch, and roll from the person's usual position | straight, head turned, head tilted, chin up, chin down |
| Hand | whether and where a hand touches the face | none, hand on chin, on cheek, at temple, on forehead, over mouth, raised |

- **Expression names** are simple rules on blendshapes, first match wins, all limits in `config.toml`. The names are only as good as those rules. "Skeptical" in particular means one brow higher than the other. "Thoughtful" is a calm or serious face with the eyes up or to the side, or with a hand resting on the face. A turned head is not named separately when the eyes are to the side as well.
- **Brow down** counts only as far as the eyes are open, from full at the resting blink level to nothing at the blink limit. Otherwise a squint reads as a scowl. Score selection does not have this, so that its picks stay as they were.
- **Gaze** is the head angle plus the eye angle (30 degrees for a full `eyeLook` reading), so eyes held on the camera while the head turns are still "to camera". Measured angles carry a constant offset per person and camera, so the direction of the lens is estimated: the median sideways, and the 80th percentile vertically, because people look at the lens or at a screen below it. On some people raised brows make the eye reading drop although the eyes stay on the camera, so the size of that effect is fitted from the person's own frames and taken out. The result is an estimate, good to about 10 degrees. Someone who never looks at the lens will have their usual direction labelled "to camera".
- **Eyes down** is rare among the picks for a reason outside selection: looking down lowers the lids, and the blink rule rejects many of those frames.
- **Hands** come from the MediaPipe Hand Landmarker, run on candidate frames only. The highest point of contact decides the name. Hands with a palm shorter than a quarter of the face are ignored; the model sees them in mouths and noses.

### Variety selection

**Frame quality** has no part that prefers a kind of look: 30% mouth at rest or grinning, 25% eyes open, 15% sharpness, 20% how clearly the frame shows its own expression, 10% face size. Clarity is a rank among the person's frames with the same expression, so the best calm face and the best laugh both get full marks.

**Candidates.** The pool is every sampled frame that passes the quality rules. First comes the best frame of every combination of expression and gaze in the video, then the frames least like those already taken, 96 in all.

**Picks.** The first pick is the frame with the highest quality. Each next one has the highest

    quality - variety_strength x similarity to the most similar pick so far

Similarity runs from 1 for the same look to 0 for a clearly different one, and combines the four measures as a distance. `variety_strength` is the dial, from 0 to 1. At 0 the best frames win whatever they show. At 1 a frame like one already chosen almost never gets in. The default is 0.5. At any setting, no more than 3 picks have the same look and no two are within 5 seconds, even if places stay empty.

### Score selection: peaks and groups

`selection = "score"` is the first version of selection, kept for comparison. It is frozen: a test holds its picks to those of the tag `baseline-v1` on a made-up video. Its candidates are peaks of expressiveness, which favors smiles, so quiet looks rarely get in.


- Smooth expressiveness with a window of about 1 second before peak finding. Rejected frames still count in the average of their neighbours, but cannot be peaks themselves. Otherwise a usable frame between two rejected ones is never smoothed, and one-frame blips win.
- Minimum 5 seconds between candidates, so one long laugh yields one candidate.
- Cluster the peaks by blendshape vector with k-means, k of 6, using only the channels that carry weight, so gaze does not form groups. Fill the candidate list round-robin across clusters, best score first within each cluster.
- Always include the 4 highest peaks as candidates, regardless of cluster.
- Final picks under `--no-vlm` go in order of score. The refined candidates are clustered again, and one cluster gets at most a third of the places as long as others can fill them, the same rule the vision model's expression tags get. Round-robin was tried here and gave a third of the sheet to near-neutral faces.
- The 5 second gap is checked again on the final picks, because refinement moves them.

### Refinement

At 3 samples per second a blink can start and end between two samples, so the eyes are checked again on every frame of the window.

- The person's blink limit, yaw limit, pitch, size, and cut-off rules apply as in the sampled pass. Blur is judged against the window's own median, which catches motion blur.
- Frames within 0.1 seconds of one past the blink limit are out too. The lids are already moving there. The window is decoded 0.1 seconds wider on each side so that a blink just outside it is seen.
- For variety, the frame with the highest quality plus similarity to the moment's own look wins, so a serious moment does not drift into the smile next to it.
- Expression is measured against the same baseline and spread. Mouth movement is taken from the sampled pass, because its thresholds are for that spacing.
- A candidate with no usable frame is dropped. So is one whose sharpness at full resolution is below 0.6 of the candidates' median.

On the two isolated clips, 60 of 96 windows held a blink, and the check changed the chosen frame in 17. In 7 the frame would have been past the limit.

The blink reading is not exact near the limit: moving the crop a few pixels around the same picture shifted it by up to 0.07.

### Local final score

Used by score selection for ordering candidates and as the full ranking under `--no-vlm`: 55% expressiveness, 20% sharpness, 15% frontality (head pose and gaze), 10% face size relative to the track's largest. Each is scaled 0 to 1 within the track. After refinement, sharpness is measured at full resolution and scaled against the candidates instead: the median candidate or sharper scores 1. Scaling it from worst to best punished good frames for differences nobody sees. The face-size term matters when framing changes during a file, so tighter shots win over wider ones of the same moment.

### Debug output

`--debug` writes these per file to `<out>/<file>/debug/`:

- `curve.png`: smoothed expressiveness over time, with peaks marked and rejected stretches shaded.
- `peaks.jpg`: the 12 highest peaks with timestamp, score, and main movements, then 6 frames from the flattest stretches for comparison.
- `blink.jpg`: 16 faces with blink values from 0.2 to 0.6 that pass every other rule, framed green or red for kept or rejected.
- `pose.png`: yaw and pitch histograms with the limits.
- `candidates.jpg`: every refined candidate, best first, with the picks marked. This is the sheet for the human quality test.
- `report.txt`: rejections by reason, distributions, excluded blendshapes, and every peak.

## Vision-model ranking

A vision model makes the final ordering because it catches what the local scores cannot: awkward mid-word mouths, unflattering angles, dead eyes, a hand crossing the face.

- **Provider:** Anthropic API through the official Python SDK, key read from `ANTHROPIC_API_KEY`. The model name lives in the config file. Check the current Anthropic docs for the model ID and image limits at build time; do not hard-code one from memory.
- **Input:** the candidate crops for one person, downsized to about 512 px on the long side, each labelled with an index number. Send them in batches of 12 to 16 images per request.
- **Ask:** for each image, a score from 1 to 10 as a YouTube thumbnail headshot, a one-line reason, a short expression tag (for example laughing, surprised, skeptical, thoughtful, intense), and a reject flag for eyes half-closed, mid-word mouth, motion blur, or obstruction.
- **Output:** strict JSON, validated. On a malformed response, retry once, then fall back to local scores for that batch.
- **Cross-batch fairness:** scores from different batches are not directly comparable. After the first pass, send the top `--count` plus the next 5 together in a final request that returns a single ranked order.
- **To settle in step 5:** how the model's scores and variety selection fit together. This section was written for a ranked list. Using the model's score as the frame quality in variety selection is the natural fit.
- **Final selection:** take the ranked order, drop rejects, and apply one variety rule: no more than a third of the final picks may share an expression tag, as long as alternatives exist.
- **Taste examples:** if a folder `./reference_thumbnails` exists, include up to 5 images from it in each request as examples of the style wanted. This is the main tuning lever when the model's picks do not match the user's taste.

If no API key is set, print one line saying ranking used local scores, and continue. The tool must work fully offline with `--no-vlm`.

Only cropped candidate frames leave the machine, never the video.

## Code structure and dependencies

Python 3.11, packaged with a `pyproject.toml` that installs a `headshots` console command.

| Module | Responsibility |
| --- | --- |
| `cli.py` | Argument parsing, per-file loop, progress display, summary output |
| `config.py` | All thresholds, weights, and the model name, loaded from `config.toml` with defaults |
| `probe.py` | `ffprobe` metadata, sample-frame face check, analysis scale and decoder choice |
| `decode.py` | `ffmpeg` pipes: the sequential analysis stream, full-resolution window reads by timestamp, and the software/VideoToolbox timing test |
| `analyze.py` | The sequential analysis pass: reads frames, measures faces, appends records to the cache, resumes |
| `models.py` | Model downloads, checked against the SHA-256 in `config.toml` |
| `landmarks.py` | YuNet face detection, then MediaPipe Face Landmarker on each face's crop; returns blendshapes, pose, face box per face |
| `grouping.py` | Tracklets, face embeddings, clustering into people |
| `tracks.py` | The `FaceTrack` and `FaceRecord` data classes and the on-disk cache |
| `quality.py` | Rejection rules, automatic relaxation, sharpness |
| `scoring.py` | Baseline, expressiveness, talking penalty, local final score |
| `looks.py` | What a frame looks like: expression, gaze, head angle, their names, and similarity |
| `hands.py` | Hand detection and where the hand touches the face |
| `variety.py` | Variety selection: quality, candidates from every look, final picks |
| `selection.py` | Score selection: peak finding, time-gap rule, clustering, candidate list, final picks |
| `refine.py` | Full-rate measurement around each candidate, blink re-check, choice of frame, final score |
| `vlm_rank.py` | Vision-model requests, JSON validation, fallback |
| `debug.py` | The `--debug` images and report |
| `output.py` | Frame and crop writing, contact sheet, `people.jpg`, `picks.json` |

Python dependencies: `mediapipe`, `opencv-contrib-python`, `numpy`, `scikit-learn` (clustering), `Pillow` (contact sheet), `matplotlib` (debug plots), `tqdm` (progress), `anthropic`. Peak finding is a few lines of our own, because `scipy` spaces peaks by sample count and samples here are unevenly spaced. No PyTorch, no Hugging Face models, no web framework. Use `opencv-contrib-python`, not `opencv-python`: MediaPipe installs the contrib build, and having both puts two copies of `cv2` in the same folder.

System dependency: `ffmpeg` and `ffprobe`, installed with Homebrew. Check for both at startup and exit with a clear message if either is missing.

Implementation rules:

- All video decoding goes through `ffmpeg`, with software or VideoToolbox decoding, whichever the probe measures as faster for that file. Software is the choice on a near tie, which also covers codecs VideoToolbox does not support. On an M2 Max, software won the full analysis pass on all three H.264 test clips by about 1.8 to 2.2 times, landmarking included. Do not use OpenCV's `VideoCapture`.
- Tried and left out, because they did not help: scaling on the GPU with `scale_vt` (4 to 14% faster than plain VideoToolbox, still far behind software) and skipping non-reference frames in software decoding (no measurable gain).
- Address frames by timestamp. Assume variable frame rate.
- Honor rotation metadata. Convert 10-bit and HDR sources to 8-bit sRGB for analysis and for output. Footage shot in a log profile is written as it is, with a note in the summary.
- Memory use stays flat regardless of file length. Stream frames, write records to the cache as they arrive, and never build a list of decoded frames.
- The analysis cache is resumable. An interrupted run picks up where it stopped, and a re-run with different thresholds skips stages 1 and 2 entirely.
- Key the cache on file path, size, and modified time, so a changed source is re-analyzed.
- No caching of model results keyed on image content.
- Download the `face_landmarker.task` and `hand_landmarker.task` models, the YuNet detector, and the embedding model on first run into a cache folder and reuse them.

## Acceptance checks

Version 1 is done when all of these hold across three real files: a Riverside isolated track, a local high-bitrate 4K isolated file of 60 minutes or more, and a shared-frame couch file.

- [ ] Each person gets exactly `--count` picks, or fewer with a stated reason.
- [ ] No pick has closed or half-closed eyes.
- [ ] No two picks for the same person are within 5 seconds of each other.
- [ ] Each person's picks include at least 3 distinct expression tags.
- [ ] No more than 3 picks for the same person have the same look.
- [ ] A 90-minute, 30 GB, 4K file completes without error, with memory under 4 GB throughout.
- [ ] The analysis pass runs at least 3 times faster than real time on Apple Silicon. If it does not, the summary states the measured speed and whether decoding or finding and measuring faces is the bottleneck.
- [ ] A run interrupted partway through analysis resumes from the cache.
- [ ] A re-run with changed thresholds skips analysis and finishes in under 2 minutes.
- [ ] For the Riverside file, each saved frame matches the video at its stated timestamp when checked in a player.
- [ ] For the couch file, each person has their own folder, `people.jpg` is correct, and no pick shows the wrong person as its subject.
- [ ] `--no-vlm` completes with no network access.
- [ ] Unit tests cover the rejection rules, relaxation, baseline scoring, time-gap rule, tracklet linking, and JSON validation, using made-up records in the cache format and no video. No real person's measurements go in the repo.

The quality test is a human one, per person: the user picks their own top 10 from the contact sheet of all candidates, and at least 6 of those appear in the tool's top 15. Below that, tune the weights and the vision prompt before adding features.

## Later versions

- **Switched multicam.** Validate on edited programs that cut between solo shots, side-by-sides, and grids. Tracklets and embeddings already cover the mechanics. The limit is resolution: a face in a 1080p grid tile has too few pixels for a good headshot, and no code change fixes that.
- **Interface.** A simple picker over the contact sheet and `picks.json`, built only after the command-line output is trusted.
- **Batch runs.** A folder of episodes processed unattended, one output folder each.

## Build order

Build in these steps and stop to review output after each one. Develop against 15-minute clips and run the full-length files at each review.

1. Project skeleton, config, CLI, probe, and the analysis pass with its cache. Store every face in every frame from the start. Deliverable: for one isolated file and the couch file, a summary showing source resolution, chosen analysis scale, people seen, and speed relative to real time.
2. Rejection rules, scoring, smoothing, and peak finding on isolated files, with `--debug` output and unit tests for rejection, relaxation, and baseline scoring. Review: do the peaks line up with real moments in the video?
3. Full-resolution refinement, variety selection, and output writing with `--no-vlm`. Review: the first contact sheet from an isolated file.
4. Grouping for shared-frame files. Review: `people.jpg` and one contact sheet per person from the couch file.
5. Vision-model ranking and the reference-thumbnails option. Review: compare ranked output against the step 3 and step 4 contact sheets.
6. Remaining tests, a timed run on a 90-minute file, and a README with install and usage.

Steps 2 and 3 decide the quality of the picks, and they come before grouping on purpose. Scoring has to be right on the simple case first, so that a bad result on the couch file can be traced to grouping and not to scoring.
