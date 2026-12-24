# Humanoid localization & mapping on construction sites

**A Unitree G1 humanoid walks simulated construction and energy sites using only its own sensors: a head-mounted
FMCW LiDAR with per-point Doppler, an IMU and joint encoders. This project measures how well it localizes, how
localization errors become map errors, and how those map errors make the robot stop or fall, and fixes the chain
end to end.**

![demo](figures/highlight.gif)

*Left: chase camera. Right: the robot's own map (LiDAR + Doppler only), tracked people with predicted motion, MPPI
samples and the selected trajectory. First the previous reactive method gets trapped in a U-shaped obstacle, then this
work completes the mission. Full video: [`figures/map_nav_demo.mp4`](figures/map_nav_demo.mp4).*

> **Simulation study.** MuJoCo physics, a pretrained Unitree walking policy (not trained here), simulated sensors.
> Absolute numbers are optimistic; the rankings and failure mechanisms are the point. 

---

## Results in one screen

**Localization** (9 scenes × 3 seeds; ATE in metres, lower is better)

| | building floor | with workers & machines | long corridor | empty roof | open site |
|---|---|---|---|---|---|
| FAST-LIO2 (geometry only) | 0.030 | 0.694 | 0.298 | 5.86 | 0.660 |
| FMCW-LIO with Doppler | 0.030 | 0.035 | 0.147 | 3.25 | 0.039 |
| **+ leg kinematics + Doppler slip gate (this work)** | **0.027** | **0.033** | **0.066** | **0.72** | **0.031** |

- A Doppler-vs-leg-velocity χ² test detects feet slipping on loose sheets with 88–97 % precision and 79–84 % recall.
- Root cause of the 6–8 m drift of geometric LIO on the open site: a 0.4 s "stationary" IMU initialization while the
  humanoid steps in place gives a 1.5° gravity error (½·0.25 m/s²·(8 s)² = 8 m).
- Prior-map localization on a site that changed for a week: 1.3 cm; global relocalization 10/10 (particle filter 7/10).

**Mapping for navigation** (obstacle-map F1 with 0.3 m tolerance against a ground-truth map)

| | building with workers & telehandlers | open site with trucks & workers |
|---|---|---|
| classic stack: FAST-LIO2 pose + raycast clearing | 0.24 | 0.19 |
| perfect pose, no moving-object handling | 0.58 | 0.57 |
| **4D + legs pose, Doppler + guarded raycast (this work)** | **0.98** | **0.93** |

- FMCW Doppler removes walking people and moving vehicles from the map **in the same scan** (point precision 0.93–0.95,
  recall 0.83–0.88). Raycast clearing alone erases thin real structure; temporal persistence fails for people who keep
  crossing the same line.
- Doppler cannot see motion across the beam (radial velocity only), so the online map combines Doppler, guarded raycast
  clearing and a 0.35 s "recent observations" layer: **removing people from the map never removes them from
  collision checking.**

**Navigation** (U-trap, 1 m gap, pallets, people crossing and walking head-on; 5 seeds)

| | success | robot-caused person contacts (5 runs) |
|---|---|---|
| previous: reactive steering on a ground-truth costmap | 1 / 5 | 0 |
| own LiDAR map + MPPI, raycast clearing (classic) | 5 / 5 | 4 (closest 0.12 m) |
| **own LiDAR map + MPPI, Doppler + guarded raycast (this work)** | **5 / 5** | **0** (closest 0.52 m) |

Raycast clearing removes people from the map and, without Doppler, from the robot's awareness; with Doppler they leave
the map but stay tracked and predicted.

**End to end, closed loop on the open site** (the robot walks on its own estimate and its own map):


| open site, 3 seeds | completed | falls | max pose error |
|---|---|---|---|
| geometry-only LiDAR odometry (FMCW-LIO 3D), no moving-object handling | **0 / 3** | 1 | 3.1 m |
| **Doppler + legs, Doppler + guarded raycast map (this work)** | **3 / 3** | 0 | **0.20 m** |

The start-up gravity error turns into a 2–3 m pose error, the map built with that pose has shifted structure and
phantom walls, and the robot stops or falls. On the feature-rich building floor both configurations complete 5 / 5:
the difference appears exactly where sensing is weak.

**Relocalization on a changed site** (one image + one standing scan, robot set down anywhere on day 7, day-0 map;
120 held-out queries)

| | localized (< 25 cm, 2°) | accepted with error > 25 cm |
|---|---|---|
| camera only (MASt3R) | 43 % | 5.8 % |
| LiDAR scan only | 43 % | 0.8 % |
| **camera + LiDAR** | **49 %** | **0.8 %** (one 29 cm near miss) |

The rest are declined, mostly 6 m column-grid aliases. Walking on and deciding again with FMCW-LIO odometry
(IMU, Doppler, legs) raises this to 68 % within 1 m and 74 % within 6 m, with no extra wrong accept; with IMU + leg
odometry alone the yaw drift limits it to 69 %. Each localized frame is then labelled against the old map: depth
error on changed pixels drops from 28 % (old map) to 0.5 %, and the change mask reaches 83 % precision. When LiDAR is already sure the camera is skipped and the query takes 0.85 s; when the camera is needed the
median is 5.7 s (13 s in the first version). Details: [`docs/site_reloc.md`](docs/site_reloc.md).

![relocalization](figures/reloc.gif)

---

## What is in here

| Path | What |
|---|---|
| `sim/` | MuJoCo scenes (building floor, corridor, roof, open energy site, navigation benchmark), sensor models (FMCW LiDAR with Doppler, IMU, encoders), recorder, closed loop, **online map + MPPI navigator** (`nav.py`) |
| `tools/` | leg odometry, prior-map localizer, loop closure, **map evaluation** (`elevmap.py`), MSCKF / VIO (`msckf.py`, `vio_*.py`), navigation benchmark, plots, ROS 2 bag export / live publishing |
| `fmcw_lio_standalone/` | ROS-free build of FMCW-LIO; our additions (leg velocity update, Doppler slip gate) as **patches** |
| `fast_lio_standalone/` | ROS-free build of FAST-LIO2 (GPL-2.0, see its LICENSE) |
| `figures/` | Key figures and the demo video |

## What was ready-made, what was written

| Ready-made, unmodified | Written in this project |
|---|---|
| Unitree G1 model and **pretrained walking policy** | simulation scenes, terrain, sensor models, recorder, closed loop |
| MuJoCo | ROS-free ports of FMCW-LIO and FAST-LIO2 (I/O only) |
| FMCW-LIO and FAST-LIO2 algorithm cores | leg odometry, leg velocity update + Doppler slip gate (+114 lines in FMCW-LIO) |
| GTSAM, Open3D, gsplat | prior-map localizer, loop-closure front end, online map, Doppler moving-object removal, MPPI navigator, all evaluation |

## Reproduce

```bash
pip install mujoco torch numpy scipy matplotlib open3d gtsam
./scripts/setup_third_party.sh            # clones FMCW-LIO / FAST-LIO / unitree_rl_gym at the pinned commits, applies patches
(cd fmcw_lio_standalone && mkdir -p build && cd build && cmake .. && make -j)
(cd fast_lio_standalone && mkdir -p build && cd build && cmake .. && make -j)

python3 -m sim.record --scene dynamic --out data/dynamic            # record a sequence
python3 tools/run_all.py --scenes dynamic                           # every estimator on it
python3 tools/elevmap.py --scene dynamic                            # maps vs. ground truth
python3 tools/nav_bench.py --scene nav_clutter --seeds 0 1 2 3 4    # navigation benchmark
python3 -m sim.closed_loop --scene outdoor --est 4d_leg --nav mppi --nav-dyn doppler+raycast --out results/x
python3 tools/vio_bench.py --seeds 0 --duration 20 --out results/vio_short
MUJOCO_GL=egl python3 tools/vio_mujoco.py --seq data/slab --out results/slab/msckf
./scripts/build_openvins.sh
OMP_NUM_THREADS=1 python3 tools/openvins/run_compare.py --seeds 0 --duration 20 --out results/vio_openvins
MUJOCO_GL=egl python3 tools/lvk_fuse.py --seq data/slab --lio results/slab/fmcw4d_leg/poses_tum.txt --out results/slab/lvk
python3 tools/abs_fuse.py --seq data/roof_boards --lio results/roof_boards/fmcw4d_leg/poses_tum.txt --out results/roof_boards/abs_fuse
MUJOCO_GL=egl python3 tools/run_lvk_tight.py --seq data/slab --out results/slab/lvk_tight
OMP_NUM_THREADS=1 python3 tools/cam_extrinsic_calib.py --duration 12 --rot-deg 2 --trans 0.03
python3 tools/eval_real_g1.py --clip /path/to/g1_clip --out results/real_g1
```

![MuJoCo G1 on the dynamic building floor](figures/mujoco_dynamic.gif)

## Follow-up measurements

MuJoCo and synthetic numbers are simulated. The real clip below is a public Unitree G1 recording with pelvis IMU, joint states and a SuperOdom pose. It has no FMCW LiDAR.

- **OpenVINS**, same synthetic trajectory, own simulator measurements, 20 s: ATE 0.235 m (seed 0) and 0.264 m (seed 1). Our MSCKF on the matched 20 s walk is 0.028 m rich / 0.263 m sparse; MSCKF+leg is 0.039 / 0.054 m. OpenVINS `num_pts` 20 vs 150 did not change the dumped poses in this build.
- **MuJoCo head camera**, ATE [m]: `slab` 22 s MSCKF 0.125, MSCKF+leg 0.047; `roof_boards` 22 s MSCKF 0.096, MSCKF+leg 0.110 (sliding sheets); `slab` 40 s MSCKF 0.181, MSCKF+leg 0.097.
- **MSCKF side-car on the FMCW-LIO state** (`tools/run_lvk_tight.py`): camera tracks update the same iterated ESKF that runs the scan match. ATE [m]: `slab` 22 s 0.0130, `roof_boards` 0.0177, `slab` 40 s 0.0226. FMCW-LIO + legs on the same sequences: 0.0130, 0.0169, 0.0227.
- **Pose-level fusion** (`tools/lvk_fuse.py`), ATE [m]: `slab` 22 s 0.014, `roof_boards` 0.016–0.019, `slab` 40 s 0.023.
- **Camera delay**: injecting 10 ms is recovered as −10 ms; ATE falls from 0.453 m to 0.025 m. LiDAR-vs-GT clock search on the 22 s roof is flat within 1 mm from −10 to 0 ms.
- **Camera extrinsic**, synthetic 12 s walk: injected 2° and 3 cm. End-error search recovers 2° and 4 cm; end error falls from 0.195 m to 0.029 m. The exact 3 cm correction ends at 0.044 m, the same as the zero-error run.
- **Five seeds**, MSCKF+leg, raw RMSE [m]: rich 20 s 0.059 [0.033, 0.108], sparse 20 s 0.218 [0.036, 0.569] (seed 4 diverged), blackout 40 s 0.069 [0.041, 0.104].
- **Huber / adaptive leg gate**, ATE [m]: 40 s `slab` default/Huber/adaptive = 0.0227 / 0.0224 / 0.0227; seed-1 22 s `slab` default/Huber/adaptive = 0.0131 / 0.0132 / 0.0131.
- **Baro / RTK / UWB on the roof** (`tools/abs_fuse.py`): the 22 s LIO is already 0.017 m, so the absolute updates stay disarmed and ATE stays 0.017 m. With 0.04 m/s injected LIO drift, ATE falls from 0.252 m to 0.040 m.
- **Real G1 clip**, 220 s, 122 m, `tools/eval_real_g1.py`: leg velocity with the reference attitude has RMSE 0.013 m at 5 s, 0.045 m at 20 s, and ATE 0.917 m over the full clip. Unaided IMU end error is 8.4 m at 10 s. No public recording combines this robot with an FMCW LiDAR.


## Licenses

Code written in this project: MIT (`LICENSE`). `fast_lio_standalone/` is a derivative of FAST-LIO2 and is GPL-2.0.
FMCW-LIO has no upstream license, so none of its code is included; `fmcw_lio_standalone/patches/` contains only our
changes, applied to a clone of the original repository by `scripts/setup_third_party.sh`.
