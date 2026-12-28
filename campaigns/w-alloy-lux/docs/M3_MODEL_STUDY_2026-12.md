# m3 model study, 2026-12-21 to 2026-12-24

How the HydraGNN model for W-Ta-Cr-V-Hf-Mo-Ti alloys was improved, including what did not work. Run: `walloy-20261218-r8` on Lux.

**Status on 2026-12-24, 19:00:** setup chosen, final training queued (job 505068), no model qualified yet.

| | Before (`full-lr3e-5-w020-s4`) | Chosen setup (seeds 3 / 4) |
|---|---|---|
| Validation force MAE, limit 0.10 eV/A | 0.114 | **0.080 / 0.077** |
| Validation energy MAE after mean shift, meV/atom | 9.5 | 5.9 / 5.7 |
| Force error on unseen hot alloys (monitoring) | 21.8 % | 15.8 / 15.2 % |

**Chosen setup:** the pretrained foundation model (branch-7, OMat24) with a 6 A cutoff and 16 radial functions instead of 5 A and 4,
fine-tuned with batch 2, learning rate 3e-5 and 150 epochs, every frame once per epoch.

## Files

| What | Where |
|---|---|
| Every scored model, one row each, with settings, errors and checkpoint sha256 | [m3-model-study-2026-12/results.csv](m3-model-study-2026-12/results.csv) |
| Slurm jobs, states and node-hours | [m3-model-study-2026-12/jobs.csv](m3-model-study-2026-12/jobs.csv) |
| Training sets: size, repetition, sha256 | [m3-model-study-2026-12/training-sets.csv](m3-model-study-2026-12/training-sets.csv) |
| Scripts exactly as they were run (absolute paths, archive only, `.txt` added to each name) | [m3-model-study-2026-12/run-scripts/](m3-model-study-2026-12/run-scripts/) |
| Local patches the models depend on | [m3-model-study-2026-12/patches/](m3-model-study-2026-12/patches/) |
| Tools to repeat the chosen setup | [deployments-lux/campaigns/model-tests/](../deployments-lux/campaigns/model-tests/) |
| DFT rounds and the DFT record | [deployments-lux/campaigns/dft-rounds/](../deployments-lux/campaigns/dft-rounds/) |

Models, DFT outputs and training sets are too large for the repo. They stay under `runs/walloy-20261218-r8` and
`runs/hydragnn-finetune-WTaCrVHfMo-k666-e180` in the project's Lustre space; the csv files identify them by path and hash.

## Decisions by the campaign owner

| Date | Decision |
|---|---|
| 12-21 | Work on m3 only. Keep 4 displacements per relaxed structure; hot frames come on top. |
| 12-21 | Limits: hot-frame force MAE 0.02 eV/A, pressure 1 GPa, lattice 0.5 %, MD stable. |
| 12-22 | Smooth the PaiNN vector norm in a separate HydraGNN copy. DFT node-hour limit lifted. |
| 12-23 | No induced memorization: entries x epochs below 200 per frame for a deployable model. |
| 12-24 | Hot-frame limit changed to 10 % of the DFT force (engine #214). |
| 12-24 | Test batch size, output MLP, network size and cutoff, also with the pretrained model. |
| 12-24 | Add defects, Re/Os, He, H, and hydrogen and interstitials in alloys to the DFT data. |
| 12-24 | All DFT data stays tracked, relaxation steps included. |
| 12-24 | **Final rule:** validation force MAE at most 0.10 eV/A. Hot frames are monitored only. No further side tests. |

## How the numbers are measured

- **Validation:** 151 frames, none with the geometry of a training frame. MAE over all force components; the mean DFT component is 0.445 eV/A.
- **Hot (monitoring):** 12 MD snapshots of W34Ta10V10, W36Ta18 and W32Mo11Ti11 at 1000 and 2000 K, compositions never trained on. Force MAE
  divided by the mean DFT force, per alloy and temperature, then averaged. In `results.csv`: `hot_rel_mean`.
- **Displaced:** 16 frames of 4 relaxed dilute cells with one atom moved by 0.01 or 0.03 A.
- All 64 models were scored again on 12-24 with one script (`score_models.py`), so rows are comparable. Values printed in older logs can differ:
  before 12-23 the validation set had 256 frames, 105 of which shared a geometry with training.
- Validation also selects the best epoch, steers the learning rate and was used to choose among these setups, so it is somewhat optimistic.
- Two seeds per setup. Differences below about 0.005 eV/A on validation are within the seed scatter.

## What was tried

Force MAE in eV/A for seeds 3 / 4 unless noted. "Hot" is the mean of both seeds.

### 1. Kink in the vector norm (12-22, `m3-smooth`)

Forces were not linear in small displacements, so phonon checks failed. PaiNN's update uses |Vv|, which has a kink at symmetric sites.
Replaced by `sqrt(|Vv|^2 + 0.1^2) - 0.1`. This greatly reduced the non-linearity and is used by every model below. V and Cr still failed phonon linearity.

### 2. Repeating frames (12-21 to 12-22, `m3-full-*`, `m3-smooth`, `m3-strain`, `m3-hot`): withdrawn

Displaced frames were repeated 75-150 times per epoch, hot frames up to 40 times. Best physics result of the study so far: `hot-h10e10-s3`, 79 of 89 checks.
But a frame was passed up to 45,000 times, so none of these models may be deployed. Repeating strained cells made forces clearly worse
(validation 0.16-0.20).

### 3. Learning rate without repetition (12-23, `m3-unique`, 2,392 frames, batch 8)

| Rate | Validation | Hot |
|---|---|---|
| 1e-5 | 0.131 / 0.148 | 26.2 % |
| **3e-5** | **0.117 / 0.116** | **24.7 %** |
| 1e-4 | 0.446 / 0.444 | collapsed: predicts zero force |
| 3e-4 | 0.448 / 0.444 | collapsed |

A capacity test on 40 hot frames alone (`m3-capacity`) had suggested high rates: force RMSE 0.123 at 1e-5 and 0.011 at 3e-4. That did not carry over to the full data.

### 4. More data and warm-up (12-23, `m3-full-once`, 2,657 frames)

160 more hot and 116 more displaced frames. 5 % warm-up 0.127 / 0.114, 20 % warm-up 0.125 / 0.114: no difference. Hot 23.0 %.

### 5. Faster learning-rate decay (12-24, `m3-recipe`): dropped

Plateau factor 0.25 and patience 8 stopped learning too early: 0.202 / 0.155, hot 32.5 %.

### 6. Batch size (12-24, `m3-batch`)

| Batch | Validation | Hot | Training hours |
|---|---|---|---|
| 8 | 0.127 / 0.114 | 23.0 % | 0.5 |
| 4 | 0.103 / 0.108 | 21.6 % | 0.8 |
| **2** | **0.101 / 0.104** | **20.9 %** | 1.5 |
| 1 | 0.120 / 0.107 | 23.1 % | 2.4-2.8 |

Batch 2 is the baseline of the tests below.

### 7. Output MLP (12-24, `m3-size`)

| Pretrained model | Validation | Hot |
|---|---|---|
| Baseline, 2 x 128 | 0.101 / 0.104 | 20.9 % |
| 3 x 1024, all layers tuned | 0.095 / 0.102 | 20.7 % |
| 3 x 1024, message passing frozen | 0.165 / 0.163 | 31.1 % |
| 2 x 128, message passing frozen | 0.176 / 0.187 | 33.9 % |

A larger output MLP hardly helps. Errors on hot frames the models were trained on were as large as on unseen ones (24 %), so the limit
was in the message-passing part, not in the amount of hot data.

### 8. Untrained networks (12-24, `m3-size`, diagnostic only)

| Shape | Rate | Validation | Hot |
|---|---|---|---|
| Current: 2 layers, width 337, 5 A | 1e-4 | 0.195 / 0.115 | 27.5 % |
| Current | 3e-5 | 0.254 / 0.129 | 30.4 % |
| Width 512 | 1e-4 | 0.197 / 0.119 | 27.0 % |
| 4 layers, 8 radial | 1e-4 | 0.215 / 0.197 | 28.4 % |
| 4 layers, 8 radial | 3e-5 | 0.194 / 0.200 | 27.2 % |
| 7 A, 8 radial | 1e-4 | 0.185 / 0.196 | 28.1 % |
| 7 A, 4 layers, 8 radial | 1e-4 | 0.247 / 0.290 | 36.8 % |

Seeds differ by up to a factor of two, so these runs do not rank the shapes. None beats the pretrained baseline.
A run with 7 A, 4 layers and width 512 was still training when this was written.

### 9. Pretrained model with another cutoff (12-24, `m3-size`, `ft-*`): chosen

PaiNN describes a distance with `num_radial` functions sin(n pi d / rc) / d. With 4 functions and a 5 A cutoff the finest detail is about 1.25 A, while the
first two bcc shells are 0.4 A apart. The cutoff function also gives the third shell (4.5 A) a weight of only 0.03.

Only the distance filter depends on the cutoff, so it was refitted to the pretrained filter by least squares (`refit_cutoff.py`). At 5 A the refitted model is
identical to the pretrained one; at 6 and 7 A its forces start within about 3 %.

| Cutoff, radial functions, output MLP | Validation | Hot | Neighbours |
|---|---|---|---|
| 5 A, 4, 2 x 128 (baseline) | 0.101 / 0.104 | 20.9 % | 30 |
| 5 A, 16, 2 x 128 | 0.085 / 0.084 | 16.6 % | 30 |
| **6 A, 16, 2 x 128** | **0.080 / 0.077** | **15.5 %** | 58 |
| 7 A, 16, 2 x 128 | 0.079 / 0.077 | 15.3 % | 87 |
| 7 A, 16, 3 x 1024 | 0.079 / 0.081 | 15.2 % | 87 |

About three quarters of the gain comes from the finer distance resolution, one quarter from the longer cutoff. 7 A is not better than 6 A within the scatter and has
50 % more neighbours, so 6 A was chosen.

## Why the validation loss jumps

Analysed on 15 epoch checkpoints of `decoder-tuned` (`run-scripts/m3-size-20261224/jump_report.py.txt`).

- **Forces:** a few frames dominate, hydrogen in six-element alloys and unrelaxed interstitials. In one jump 3 of 151 frames made 58 % of the squared error.
  Training held 19 H atoms among 151,096. Without the three worst frames the RMSE stayed at 0.17-0.20 instead of 0.20-0.30.
- **Energies:** small per-atom shifts add up over a cell; one epoch moved all energies by about 40 meV/atom and the next moved them back.
- With message passing frozen the force jumps nearly vanish.

This led to 120 new frames with hydrogen and interstitials in alloys. Averaging weights over recent steps was proposed and not tested.

## DFT data

QE, PBE, pslibrary 1.0.0 PAW, 180/2160 Ry, 6x6x6 k-points for 54 sites, Marzari-Vanderbilt 0.01 Ry, conv_thr 1e-9.

| Round | Frames | Finished 12-24 19:00 | Content |
|---|---|---|---|
| `round-2-phonon-volumes` | 78 | 78 | pure elements, one displaced atom, -2 to +2 % strain |
| `round-2-equil` | 128 cells | 79 | cell relaxations: dilute, binary, ternary, defect cells; no Cr |
| `round-2-hot`, `-hot2` | 54, 160 | all | zero-pressure MD snapshots, 300-2500 K |
| `round-2-disp1`, `-disp2`, `-disp3` | 88, 116, 88 | 88, 116, 51 | 4 displaced frames per relaxed cell |
| `defect-gas-20261224/round-expanded` | 377 | 327 | Re/Os, vacancies, H paths, He and mixed bubbles in W |
| `round-2-alloydef` | 120 | 0 | hydrogen and interstitials in 10 alloys |
| `round-2-diverse` | 200 | running since 12-24 22:28 | thin spots of the corpus, see below |
| `round-2-magnetic` | about 80 | queued behind `round-2-diverse` | magnetic Cr, see below |

**Thin spots (owner, 12-24).** Of 3,625 training frames, 17 were hot frames with 4 or more metals, none of them with Cr; Cr's only MD data was Cr-W; no
metal atom was between two lattice sites; 5 frames had metal atoms closer than 1.8 A. `round-2-diverse` (`build_diverse.py`) adds 100 MD snapshots of W with 3-6 other
metals chosen by the disagreement of the 6 and 7 A models, 60 vacancy jumps and 40 close pairs (1.75-2.15 A). About a fifth is held out by element set or host.
Cells with Cr and Hf, Ti or Ta start ferromagnetic, the others are non-magnetic: in the corpus Cr keeps up to 3.4 muB next to Hf, 2.8 next to Ti and 2.0 next to Ta
even at 1 Cr in 54, and nothing next to W, V or Mo. The hydrogen and interstitial frames with Cr in `round-2-alloydef` (24 of 120, with Ta and Ti) were run
non-magnetic before this was known. These frames are for the training after `m3-final`.

**Magnetic Cr (owner, 12-24).** In the corpus the non-magnetic state of Cr-Hf cells lies a median of 31 meV/atom above the lowest state and its forces differ by
0.12 eV/A; Cr-Ti 14 meV/atom and 0.07 eV/A; Cr-Mo 4 meV/atom; W, V and Ta about 0. In Cr-Hf the ferromagnetic state is still about 15 meV/atom above the antiferromagnetic one.
`round-2-magnetic` (`build_magnetic.py`) therefore adds up to 50 antiferromagnetic starts of `round-2-diverse` frames with Cr and Hf or Ti, only where the finished
ferromagnetic run kept more than 0.3 muB on a Cr atom, and up to 15 MD snapshots of Cr-Hf, Cr-Ti, Cr-Mo and Cr at 300-1200 K, each started both ways. A twin has the split of its
partner; Cr27Ti27 and Cr14Mo40 are held out.

**Failed start.** The first 50 `round-2-diverse` jobs (12-24 22:20) all ended within 20 s without a calculation: they had been submitted with `env -i`, and without the
login environment the cluster profile cannot be loaded. Resubmitted with the normal environment at 22:26-22:28. No data was lost. Spin-polarised cells need `SILENT_MIN=300`:
a stress step can be silent for about twice as long as the hour of a non-magnetic one.

**One record for all DFT data.** An audit on 12-24 found 97 finished frames that the training set in use had left out: 43 from round 1 never used, 43 dropped from
older sets, 11 finished after a set was built. Since then every label is in `dft-corpus/` with its role and reason, and training sets are only exported from it
(`dft_corpus.py`). First exports: 2,976 frames (`sets/20261224`), 3,459 with 475 relaxation steps (`sets/20261224b`).

**Final training, owner decision 12-28:** train on the DFT finished by then and continue r8; the unfinished `round-2-magnetic` frames go
into the next training. At submission the record held 3,944 training frames (485 more than `sets/20261224b`), the same 151 validation
frames and 238 test frames; the exact count is the one exported when job `walloy-m3-final` starts.

**Finding a training set later.** `runs/walloy-20261218-r8/dft-corpus/` keeps every set:
- `exports.json`: one entry per export with its folder and `export-<time>.json`, the ids of its training frames.
- `dft_corpus.py sets <corpus>`: lists them with the frames per split.
- `sets/latest`: the set of the newest model, read-only. `campaign.yaml` `MATSIM_FT_DATA` names it, so every r8 stage uses it.
- `sets/20261228-m3-final`: the same set under a fixed name.

**Relaxation steps:** 2,697 labelled steps recorded, 475 trained on; the rest are near copies, duplicates or close to held-out frames. The fixed plane-wave
basis of a cell relaxation costs at most 0.006 GPa, measured on 74 closing SCF runs.

## Problems and mistakes

| Problem | Effect | Fix |
|---|---|---|
| QE's GPU runtime freezes: one rank stuck in the FFT, the others waiting | 62 relaxations ran to their time limit, about 1,490 node-hours, mostly wasted | Watchdog restarts from the last geometry. Root cause not fixed |
| The label watchdog waited 45 min, about the length of a healthy stress step | 76 mostly healthy runs stopped, roughly 100 node-hours | Limit 120 min for labels |
| All ranks on one GPU, or 1 GPU per frame | out of memory or very slow | One GPU per rank, 4 or 8 per frame |
| Validation and held-out frames shared geometries with training (105 of 256, 15 of 32) | scores before 12-23 too good | Clean sets of 151 and 17 frames |
| Training sets merged by hand | 97 frames left out | `dft_corpus.py` |
| W interstitials: runaway first relaxation steps | repeated failures | Started from model-relaxed geometries |
| Hf27Ti27, W27Hf27 and the W39Hf14 vacancy | relaxations failed (cdiaghg crash, SCF not converged) | Open |

Conclusions that were later corrected: that hot data was the limit (section 7), that the larger output MLP was ahead (validation only), that
pretrained weights cannot be reused at another cutoff, and that the longer cutoff adds nothing (both section 9).

## Cost

Finished and running jobs from 12-21 13:00 to 12-24 19:00: about 4,760 node-hours, of which about 4,720 are DFT and 45 are training and scoring. Per job: `jobs.csv`.

## Repeat the chosen setup

1. HydraGNN: `81d5b883` plus `patches/hydragnn-smooth-vv-norm.patch` (local commit `659d621a`). Models trained with it need it for inference too.
2. Engine for training: matsim-agents `7b56f37e` plus `patches/matsim-agents-pin-smooth-hydragnn.patch` (local commit `c6fdc3e4`), which only
   changes the HydraGNN version the engine accepts. Qualification uses the engine pinned in `campaign.yaml`.
3. Training set: `dft_corpus.py export <corpus> <data dir>`; `dft_corpus.py sets <corpus>` lists the earlier ones.
4. Starting model: `refit_cutoff.py <foundation model> <init dir> --cutoff 6 --num-radial 16 --hydragnn <checkout>`. It reproduces the start used here to 1e-11.
5. Training: `SUBMIT=1 train_refit.sh <data dir> <init dir> <out dir> 3 4 5 6`. `SCALES` is the model whose loss scales are reused (forces 0.707 eV/A, energy
   0.1226 eV/atom, stress 4.51 GPa, shear 1.05 GPa with weight 3), so losses stay comparable between runs.
6. Scores: `score_models.py --config eval.yaml --set validation=<data dir>/validation.extxyz --set hot=... NAME=MODEL_DIR`.

The study itself used `run-scripts/m3-size-20261224/submit.sh.txt` with the argument `refit`, on 2,657 frames. GPU training is not bitwise reproducible; expect the seed scatter above.

## Still open

- Final training, after all DFT rounds have ended (`round-2-diverse` and `round-2-magnetic` included). It learns energy, forces, stress and magnetic moments.
- **Verdict (owner, 12-24):** the campaign continues when the validation force MAE is at most 0.10 eV/A. The 0 K physics checks, the W vacancy hop and the hot
  frames are reported in the model record and do not decide. The chosen setup has not been through them yet.
- **Very small forces:** on the displaced frames every model is worse than predicting zero (0.015 eV/A at best against 0.007). Most of it is a constant
  offset per cell, which cancels in force differences: for the 6 A models the change of the forces between displaced frames is off by 10-16 % (rms) in Ta53W, HfMo53
  and VW53 and by 33-35 % in Ta53V (16 held-out frames).
- Earlier models failed phonon linearity for V and Cr, and elastic and dynamic checks for Hf.
- No Cr in the hot, displaced and relaxation data; Cr is only in rounds 0 and 1, in 2 of the 10 new defect alloys, in `round-2-diverse` and in `round-2-magnetic`.
- The smooth norm exists only as the patch here. Before deployment it needs a HydraGNN pull request, then an engine pin, then the campaign pin.
