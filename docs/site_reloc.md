# Relocalization and auto-labelling on a site that changed

The robot is switched on somewhere on a site it surveyed a week ago. Since then pallets, partition walls, scaffolding
and machines have moved. From a single head-camera image and a single standing LiDAR scan it has to say where it is,
or say that it does not know, and then label that frame (depth and what changed) against the old map.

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
- Time per query on a GTX 1660 Ti: about 13 s (MASt3R 3.3 s, Python LiDAR search 5.6 s, camera check 2.8 s).

![held-out queries](../figures/reloc_topdown.png)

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

- Simulated site, simulated sensors, a static robot. Real images and a real scan would be noisier.
- MASt3R weights are CC BY-NC-SA (non-commercial). DINOv2 is Apache-2.0.
- The code for this part is not published in this repository yet.
