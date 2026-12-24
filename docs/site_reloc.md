# Relocalization and auto-labelling on a site that changed

The robot is switched on somewhere on a site it surveyed a week ago. Since then pallets, partition walls, scaffolding
and machines have moved. From a single head-camera image and a single standing LiDAR scan it has to say where it is,
or say that it does not know and walk a few metres before trying again. Each localized frame is then labelled
(depth and what changed) against the old map.

![relocalization examples](../figures/reloc.gif)

## Setup

- MuJoCo slab site, 40 × 24 m, columns every 6 m. Day 0 is surveyed with one 65 m walk; days 1 and 7 move, add
  and remove objects.
- Prior map: LiDAR map from the day-0 walk, plus 161 survey images whose depth comes from that map.
- Query: robot set down at a random free pose (position and heading unknown), one 512×336 image and one LiDAR scan.
- Camera hypotheses: DINOv2 retrieval, MASt3R matches to the survey images, PnP on map depth, ICP on the scan.
  LiDAR hypotheses: correlative search of the scan against the map.
- Decision: the LiDAR fit has to beat the next distinct hypothesis by a margin. The camera can confirm a close call
  (MASt3R matches to a survey frame that sees the same structure) or veto the LiDAR choice. Thresholds were picked
  on 240 queries (days 0, 1, 7) with no wrong accepts allowed, then frozen.

## Held-out result

120 new day-7 queries (two sets drawn with unseen seeds after the rules were fixed). Success: under 25 cm and 2°.

| | localized | accepted with error > 25 cm | declined |
|---|---|---|---|
| camera only, SIFT | 3 % | 0 % | 97 % |
| camera only, MASt3R | 43 % | 5.8 % | 51 % |
| LiDAR scan only | 43 % | 0.8 % | 56 % |
| **camera + LiDAR** | **49 %** [40, 58] | **0.8 %** | 50 % |

- Median error of localized queries: 0.7 cm, 0.03°.
- The true pose is among the hypotheses in 83 % of queries. Most declines are 6 m aliases that the single scan
  cannot separate; on a robot the next step would be to walk a few metres and try again, not to guess.
- The one accept above 25 cm is a 29 cm / 0.8° near miss at the correct place.
- Two earlier day-7 sets, looked at while designing the rule, give 52 % localized and one real failure: an 18 m
  camera-only hypothesis in a repeated bay with no competing LiDAR hypothesis.
- Time per query: see [Latency](#latency).

![held-out queries](../figures/reloc_topdown.png)

## Walking a few metres before deciding

Half of the declines are places the single scan cannot tell apart. Here the robot does not guess: it walks towards
a free spot about 6 m away and decides again after 1, 2, 4 and 6 m. The odometry carries every start hypothesis
along the walk, the scans gathered so far are matched against the map from each of them, and the LiDAR search is
repeated on that submap. The first frame uses the frozen single-shot rule above; the walking steps use one LiDAR
margin rule tuned on 120 walks from the tuning sets (no wrong accepts allowed). Test: the 120 held-out starts.

| odometry during the walk | start | ≤ 1 m | ≤ 2 m | ≤ 4 m | ≤ 6 m | accepted with error > 25 cm |
|---|---|---|---|---|---|---|
| IMU + legs (no LiDAR) | 49 % | 65 % | 67 % | 68 % | 69 % | 1.7 % |
| **FMCW-LIO (IMU, Doppler, legs)** | 49 % | **68 %** | **69 %** | **73 %** | **74 %** [66, 81] | **0.8 %** |

- With FMCW-LIO the walk adds no wrong accept; the one above 25 cm is the same 29 cm near miss at the start.
  Median error of localized walks: 1.3 cm.
- Over the ~6 m walks, FMCW-LIO drifts 2.4 cm and 0.3° (median); IMU + legs alone 23 cm and 2.6°. The yaw drift
  smears the submap, so with IMU + legs the gain stops after a metre or two, and it accepts one 180° flip.
- The true pose is among the hypotheses in 83 % of starts and 87–90 % after walking, which bounds what any
  decision rule can reach here. 4 of the 120 starts had no free direction to walk and count as declined.
- Camera evidence on the walking steps did not add anything beyond the LiDAR margin (70 % at 6 m).
- An earlier version re-tuned the first-frame rule on the 120 tuning walks as well. It accepted 3 wrong start poses
  on the test walks (two of them 14–20 m away), all through a looser camera confirmation. The table uses the
  single-shot rule that was fixed before any walk was recorded.

![walking](../figures/reloc_walk.png)

## Latency

GTX 1660 Ti and a 12-thread laptop CPU. The first three columns are 30 held-out queries; the last column is all
120 held-out queries, median per query.

| | first version | C++ search | + overlap, early exit | LiDAR first, one camera check |
|---|---|---|---|---|
| LiDAR sure, camera skipped | — | — | — | **0.85 s** (47 / 120) |
| camera needed | 13.0 s | 7.9 s | 4.8 s | **5.7 s** (p90 6.5 s) |
| all 120 queries, median | | | | **5.2 s** |
| correct / wrong on the test set | 49 % / 0.8 % | same | same | **51 % / 0.8 %** |

- The LiDAR search is the correlative scoring over 72 headings × 3100 cells, now an OpenMP kernel.
- LiDAR first: the search runs alone. If its margin already accepts, MASt3R is not run. On the 120 test queries
  this gave 61 correct and the same one 29 cm near miss; the full camera rule gave 59 correct. Two queries that
  the camera veto had declined are accepted, both correct.
- When the camera does run, the guided check is done only for the best mode, not the top four. Checking only
  the best mode cannot veto, so a few more poses are accepted; on this test set the wrong count stayed at one.
- Matching every 16th pixel instead of every 8th cut the median from 6.0 s to 5.2 s, but correct answers fell
  from 61 to 59. That setting was not kept.
- While walking, one update takes 1.6 s (2.2 s before). The map ICP is a native grid search; on 896 walking
  checkpoints the best-mode fit and error stayed within 0.02 and 5 cm of the Python ICP, and the walking
  accuracy table is unchanged.
- MASt3R runs in fp32: this GPU has no tensor cores, and fp16 was slower.

## Labels on the localized frames

For each accepted frame: dense depth from the live scan, filled with MASt3R depth scaled to the scan, and a change
mask that compares each LiDAR beam with the old map along the same beam (map surface in front of the return:
removed; return in space the map saw as empty: added). 60 held-out frames, compared with renderer depth:

| | coverage | depth error (median AbsRel) | on changed pixels |
|---|---|---|---|
| old map rendered at the pose | 93 % | 3.1 % | 28 % |
| live scan | 37 % | 0.7 % | 0.4 % |
| **scan + MASt3R** | **100 %** | **1.3 %** | **0.5 %** |

Change mask: precision 83 %, recall 68 %. Comparing the two depth images directly gives 26 % precision, mostly
from floor at grazing angles and the edges of columns.

![example frame](../figures/reloc_example.png)

## Limits

- Simulated site and sensors. The walks use the same physics, walking policy and FMCW-LIO as the rest of the
  repository; real images and real scans would be noisier.
- MASt3R weights are CC BY-NC-SA (non-commercial). DINOv2 is Apache-2.0.
- The code for this part is not published in this repository yet.
