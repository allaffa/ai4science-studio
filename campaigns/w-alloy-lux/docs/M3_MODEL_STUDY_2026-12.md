# m3: the HydraGNN model of the W-alloy campaign, 2026-12

How the model for W-Ta-Cr-V-Hf-Mo-Ti alloys was built: which DFT data were collected and why, how the fine-tune was tuned, and how the
selected model was qualified. Run: `walloy-20261218-r8` on Lux.

**Status on 2026-12-28, 17:22:** model `final-r6-s5` qualified; it is the campaign model (`current-model.env`).

| | Before the study (12-21, `full-lr3e-5-w020-s4`) | Study's choice (12-24, seeds 3 / 4) | **Selected model (12-28, `final-r6-s5`)** |
|---|---|---|---|
| Training frames | 2,392 | 2,657 | **3,944** |
| Validation force MAE, limit 0.10 eV/A | 0.114 | **0.080 / 0.077** | **0.067** |
| Validation energy MAE after mean shift, meV/atom | 9.5 | 5.9 / 5.7 | **4.8** |
| Force error on unseen hot alloys (monitoring) | 21.8 % | 15.8 / 15.2 % | **14.3 %** |

**Setup:** the pretrained foundation model (HydraGNN branch-7, OMat24), refitted to a 6 A cutoff with 16 radial functions, fine-tuned on energy,
forces, stress and Cr magnetic moments with batch 2, learning rate 3e-5, at most 195 epochs with early stopping, every frame once per epoch.

## Files

| What | Where |
|---|---|
| Every scored study model, one row each, with settings, errors and checkpoint sha256 | [m3-model-study-2026-12/results.csv](m3-model-study-2026-12/results.csv) |
| Slurm jobs, states and node-hours of the study | [m3-model-study-2026-12/jobs.csv](m3-model-study-2026-12/jobs.csv) |
| Study training sets: size, repetition, sha256 | [m3-model-study-2026-12/training-sets.csv](m3-model-study-2026-12/training-sets.csv) |
| Scripts exactly as they were run (absolute paths, archive only, `.txt` added to each name) | [m3-model-study-2026-12/run-scripts/](m3-model-study-2026-12/run-scripts/) |
| Local patches the models depend on | [m3-model-study-2026-12/patches/](m3-model-study-2026-12/patches/) |
| Tools to repeat the setup | [deployments-lux/campaigns/model-tests/](../deployments-lux/campaigns/model-tests/) |
| DFT rounds and the DFT record | [deployments-lux/campaigns/dft-rounds/](../deployments-lux/campaigns/dft-rounds/) |

Models, DFT outputs and training sets are too large for the repo. They stay in the project's Lustre space under `runs/walloy-20261218-r8` and
`runs/hydragnn-finetune-WTaCrVHfMo-k666-e180` (below: `r8/` and `ft/`):

| What | Where |
|---|---|
| Every DFT label, with its role and reason | `r8/dft-corpus/` (`ledger.json`, `frames.extxyz`) |
| Every exported training set | `r8/dft-corpus/exports.json`; `dft_corpus.py sets r8/dft-corpus` lists them |
| The selected model's training set (read-only) | `r8/dft-corpus/sets/20261228-m3-final`, also `sets/latest`, which `campaign.yaml` `MATSIM_FT_DATA` names |
| The four final models and their training logs | `r8/m3-final-20261224/models/` |
| Validation and test scores of the final models | `r8/m3-final-20261224/validation-scores.jsonl`, `scores/` |
| Qualification record and reports | `r8/mlip-qualification/` (`model-qualification.json`, `qualification.json`, `hot-eval.json`, `vacancy-migration.json`) |
| Running log of the work | `r8/m3-improvement-log.md` |

## Decisions by the campaign owner

| Date | Decision |
|---|---|
| 12-08 | Fine-tunes start from the pretrained branch-7 model, one head, magnetic moments on Cr (STARTING_MODEL_2026-12-08.md). |
| 12-21 | Work on m3 only. Keep 4 displacements per relaxed structure; hot frames come on top. Frames stay at 54 sites. |
| 12-22 | Smooth the PaiNN vector norm in a separate HydraGNN copy. DFT node-hour limit lifted. |
| 12-23 | No induced memorization: entries x epochs below 200 per frame for a deployable model. |
| 12-24 | Test batch size, output MLP, network size and cutoff, also with the pretrained model. |
| 12-24 | Add defects, Re/Os, He, H, and hydrogen and interstitials in alloys to the DFT data. Then the thin spots and magnetic Cr. |
| 12-24 | All DFT data stays tracked, relaxation steps included. Training sets are exported only from the DFT record. |
| 12-24 | **Acceptance rule:** validation force MAE at most 0.10 eV/A decides. Hot frames and physics checks are reported only. No further side tests. |
| 12-28 | Train now on the DFT finished so far and continue r8; unfinished frames go into the next training. |
| 12-28 | Epoch limit 195 instead of 150, with early stopping. Four seeds; the best on validation is qualified. |

## 1. Training data

### Principles

- **DFT method, fixed for every label:** QE, PBE, pslibrary 1.0.0 PAW, 180/2160 Ry, 6x6x6 k-points for 54 sites, Marzari-Vanderbilt 0.01 Ry, conv_thr 1e-9.
  Labels: energy, forces, stress, magnetic moments. A frame computed with other settings is not mixed in.
- **Small cells:** 54 sites (3x3x3 bcc), so many different environments fit the budget. No 250- or 1,024-atom DFT for training.
- **Each round answers a measured weakness** of the model of the day; the rationale is given per round below.
- **Held-out sets share no geometry with training.** Before 12-23, 105 of 256 validation frames had a training twin, so early scores were too good.
  Since then validation is 151 clean frames; each new round holds out about a fifth, by composition or host, never at random.
- **No repetition:** every frame once per epoch. Repeating frames (75-150 times per epoch, tried 12-21 to 12-22) gave the best physics scores but is
  memorization and was withdrawn (owner, 12-23).
- **One record:** an audit on 12-24 found 97 finished frames that the training set in use had left out (43 from round 1 never used, 43 dropped from
  older sets, 11 finished after a set was built). Since then every label is in `dft-corpus/` with its role and, when not trained on, the reason;
  training sets are exported only from it (`dft_corpus.py`), and an export is refused if a converged frame is missing or a frame of the last set would be dropped.
- **Relaxation steps** are labels too (owner, 12-24). A step is trained on when an atom moved 0.05 A or the cell strained 0.3 % from every
  trained step of that relaxation; the rest are recorded as near copies. The fixed plane-wave basis of a cell relaxation costs at most 0.006 GPa (74 closing SCF runs).

### Rounds in order

| Round | Frames | Why it was added |
|---|---|---|
| Round 0 and follow-ups (to 12-18) | 1,524 of round 0, plus Ti, defects, gas, HEA and elastic rounds | First labels: pure elements, binaries, high-entropy alloys, defects, H/He, elastic strains. Basis of the 12-08 starting model |
| Round 1 (`round-1-hhe-demo`, `-he-clusters`) | 43 | H and He clusters in W |
| `round-2-phonon-volumes` | 78 | Phonons and elastic constants failed: pure elements with one displaced atom at -2 to +2 % strain |
| `round-2-equil` | 128 cells, 123 ended (109 converged) | Relaxed dilute, binary, ternary and defect cells, so the model knows equilibrium; their steps feed the corpus |
| `round-2-disp1`, `-disp2`, `-disp3` | 88, 116, 88 | 4 displaced frames per relaxed cell (owner): small forces around equilibrium, which phonons need |
| `round-2-hot`, `-hot2` | 54, 160 | Unseen hot alloys were off by 20-30 %: zero-pressure MD snapshots, 300-2500 K; `hot2` chosen by the disagreement of a model committee |
| `defect-gas-20261224/round-expanded` | 377 | Radiation stages need Re/Os (transmutation), vacancies, H paths and He and mixed bubbles in W |
| `round-2-alloydef` | 120 | The validation loss jumped because of H in multi-metal alloys and unrelaxed interstitials (19 H atoms in 151,096): H and interstitials in 10 alloys |
| `round-2-diverse` | 200, 198 finished | Thin spots of the corpus (see below) |
| `round-2-magnetic` | 39, 14 in the final training | Magnetic Cr next to Hf, Ti and Mo (see below) |

**Thin spots (12-24).** Of 3,625 training frames then, 17 were hot frames with 4 or more metals, none with Cr; Cr's only MD data was Cr-W; no metal atom sat
between two lattice sites; 5 frames had metal atoms closer than 1.8 A. `round-2-diverse` (`build_diverse.py`) added 100 MD snapshots of W with 3-6 other metals,
chosen by the disagreement of the 6 and 7 A models, 60 vacancy jumps and 40 close pairs (1.75-2.15 A).

**Magnetic Cr (12-24).** In the corpus the non-magnetic state of Cr-Hf cells lay a median 31 meV/atom above the lowest state, with forces 0.12 eV/A apart; Cr-Ti
14 meV/atom and 0.07 eV/A; Cr-Mo 4 meV/atom; W, V and Ta about 0. Cr kept up to 3.4 muB next to Hf, 2.8 next to Ti and 2.0 next to Ta even at 1 Cr in 54.
Cells with Cr and Hf, Ti or Ta in `round-2-diverse` therefore started ferromagnetic. In 67 of the 78 finished ones the Cr moment vanished. `round-2-magnetic`
(`build_magnetic.py`) added antiferromagnetic starts of the 11 that kept a moment, and 14 MD snapshots of Cr-Hf, Cr-Ti, Cr-Mo and pure Cr at 300-1200 K, each started
both ways (one Cr27Hf27 run left bcc and was skipped). In 11 of the first 12 finished frames Cr kept 1-2 muB, and the antiferromagnetic start kept a moment where the
ferromagnetic one lost it (Cr40Mo14). So many of the non-magnetic `round-2-diverse` results probably reflect the ferromagnetic start, not the physics.

### The final training set (12-28)

Exported when job `walloy-m3-final` started: `sets/20261228-m3-final`, `train.extxyz` sha256 `ae1ec1929e7de38a…`, `validation.extxyz` `7d2cc775eabfc735…`.

| Split | Frames | Content |
|---|---|---|
| Training | 3,944 | 485 more than the 12-24 set (3,459) |
| Validation | 151 | the same 151 frames as every study model, so scores are comparable |
| Held-out tests | 238 | defects and gas 130, `round-2-diverse` 38, `round-2-alloydef` 24, pure elements 17, displaced 16, hot alloys 12, magnetic 1 |

Training frames per source: earlier set 2,657; relaxation steps 588; defects and gas 247; `round-2-diverse` 160; `round-2-alloydef` 96; displaced 91;
round 1 43; recovered and earlier rounds 48; `round-2-magnetic` 14.

Frames containing each element: W 1,875, Ta 1,260, Hf 1,106, Cr 1,093, V 1,060, Mo 929, Ti 901, He 181, H 165, Os 135, Re 134.
Metals per frame: 1 in 713, 2 in 2,316, 3 in 689, 4 or more in 222. 297 frames carry a moment above 0.3 muB. 3,232 frames have 54 sites, 409 have 53 or 55.

Not in the training: 2,855 relaxation steps that are near copies, 439 duplicates, 91 excluded with a reason (mostly close to a held-out frame), and the
25 `round-2-magnetic` and 2 `round-2-diverse` frames that had not converged (the latter two never will: their SCF stalled).

## 2. Tuning the fine-tune

### How the numbers are measured

- **Validation:** the 151 frames above. MAE over all force components; the mean DFT component is 0.445 eV/A.
- **Hot (monitoring):** 12 MD snapshots of W34Ta10V10, W36Ta18 and W32Mo11Ti11 at 1000 and 2000 K, compositions never trained on. Force MAE
  divided by the mean DFT force, per alloy and temperature, then averaged. In `results.csv`: `hot_rel_mean`.
- **Displaced:** 16 frames of 4 relaxed dilute cells with one atom moved by 0.01 or 0.03 A.
- All 64 study models were scored again on 12-24 with one script (`score_models.py`), so rows are comparable.
- Validation also selects the best epoch, steers the learning rate and chose among the setups, so it is somewhat optimistic; the held-out tests in section 3 are not.
- Two seeds per setup in the study. Differences below about 0.005 eV/A on validation are within the seed scatter.

Force MAE in eV/A for seeds 3 / 4 unless noted. "Hot" is the mean of both seeds. Study models trained on 2,392-2,657 frames.

### 1. Kink in the vector norm (12-22, `m3-smooth`)

Forces were not linear in small displacements, so phonon checks failed. PaiNN's update uses |Vv|, which has a kink at symmetric sites.
Replaced by `sqrt(|Vv|^2 + 0.1^2) - 0.1`. This greatly reduced the non-linearity and is used by every model below.

### 2. Repeating frames (12-21 to 12-22): withdrawn

Displaced frames were repeated 75-150 times per epoch, hot frames up to 40 times. Best physics result then (`hot-h10e10-s3`, 79 of 89 checks),
but a frame was passed up to 45,000 times, so none of these models may be deployed. Repeating strained cells also made forces worse (validation 0.16-0.20).

### 3. Learning rate (12-23, `m3-unique`, 2,392 frames, batch 8)

| Rate | Validation | Hot |
|---|---|---|
| 1e-5 | 0.131 / 0.148 | 26.2 % |
| **3e-5** | **0.117 / 0.116** | **24.7 %** |
| 1e-4 | 0.446 / 0.444 | collapsed: predicts zero force |
| 3e-4 | 0.448 / 0.444 | collapsed |

A capacity test on 40 hot frames alone had suggested high rates (force RMSE 0.123 at 1e-5, 0.011 at 3e-4). That did not carry over to the full data.

### 4. Warm-up (12-23, `m3-full-once`, 2,657 frames)

5 % warm-up 0.127 / 0.114, 20 % warm-up 0.125 / 0.114: no difference. 5 % kept.

### 5. Faster learning-rate decay (12-24, `m3-recipe`): dropped

Plateau factor 0.25 and patience 8 stopped learning too early: 0.202 / 0.155, hot 32.5 %. Factor 0.5 and patience 12 kept.

### 6. Batch size (12-24, `m3-batch`)

| Batch | Validation | Hot | Training hours |
|---|---|---|---|
| 8 | 0.127 / 0.114 | 23.0 % | 0.5 |
| 4 | 0.103 / 0.108 | 21.6 % | 0.8 |
| **2** | **0.101 / 0.104** | **20.9 %** | 1.5 |
| 1 | 0.120 / 0.107 | 23.1 % | 2.4-2.8 |

### 7. Output MLP (12-24, `m3-size`)

| Pretrained model | Validation | Hot |
|---|---|---|
| Baseline, 2 x 128 | 0.101 / 0.104 | 20.9 % |
| 3 x 1024, all layers tuned | 0.095 / 0.102 | 20.7 % |
| 3 x 1024, message passing frozen | 0.165 / 0.163 | 31.1 % |
| 2 x 128, message passing frozen | 0.176 / 0.187 | 33.9 % |

A larger output MLP hardly helps. Errors on hot frames the models were trained on were as large as on unseen ones (24 %), so the limit was in the
message-passing part, not in the amount of hot data.

### 8. Untrained networks (12-24, `m3-size`, diagnostic only)

Seven shapes (width 337-512, 2-4 layers, 4-8 radial functions, 5-7 A) trained from scratch reached 0.115-0.290 on validation and 27-37 % on hot frames.
Seeds differ by up to a factor of two. None beats the pretrained baseline, so the pretrained model stays.

### 9. Distance resolution and cutoff (12-24, `m3-size`, `ft-*`): chosen

PaiNN describes a distance with `num_radial` functions sin(n pi d / rc) / d. With 4 functions and a 5 A cutoff the finest detail is about 1.25 A, while the
first two bcc shells are 0.4 A apart; the cutoff function also gives the third shell (4.5 A) a weight of only 0.03. Only the distance filter depends on the cutoff,
so it was refitted to the pretrained filter by least squares (`refit_cutoff.py`): at 5 A the refitted model is identical to the pretrained one, at 6 and 7 A its
forces start within about 3 %.

| Cutoff, radial functions, output MLP | Validation | Hot | Neighbours |
|---|---|---|---|
| 5 A, 4, 2 x 128 (baseline) | 0.101 / 0.104 | 20.9 % | 30 |
| 5 A, 16, 2 x 128 | 0.085 / 0.084 | 16.6 % | 30 |
| **6 A, 16, 2 x 128** | **0.080 / 0.077** | **15.5 %** | 58 |
| 7 A, 16, 2 x 128 | 0.079 / 0.077 | 15.3 % | 87 |
| 7 A, 16, 3 x 1024 | 0.079 / 0.081 | 15.2 % | 87 |

About three quarters of the gain comes from the finer distance resolution, one quarter from the longer cutoff. 7 A is not better than 6 A within the scatter and has
50 % more neighbours, so 6 A was chosen.

### Why the validation loss jumps

On 15 epoch checkpoints of one model: a few frames dominate the force error, hydrogen in six-element alloys and unrelaxed interstitials (in one jump 3 of 151
frames made 58 % of the squared error); energies shift together by about 40 meV/atom from one epoch to the next and back. This led to `round-2-alloydef`.

### 10. Final training (12-28, `m3-final`, 3,944 frames)

The 6 A setup unchanged, with two changes for the larger data (owner):

- **Epoch limit 195 instead of 150.** Both chosen study models were still improving at epochs 147-148 of 150. 195 keeps every frame below 200 passes.
- **Early stopping:** a model stops after 25 epochs without a 1e-4 gain in validation loss (the study's 40 almost never triggered). The learning rate still halves
  after 12 epochs without gain, so a model stops only once the halved rate no longer helps.

Full settings: learning rate 3e-5, 5 % warm-up, plateau factor 0.5 and patience 12, batch 2, loss weights energy 1, forces 1, stress 1 (shear 3), moments 1,
the study's loss scales, magnetic moments on Cr (cutoff 4.5 A), induced moments on every site. Four seeds on one 8-GPU node, one GPU each.

| Seed | Epochs run | Best epoch | Stop | Hours | Validation force MAE | Energy MAE (meV/atom) | Moments RMSE (muB) |
|---|---|---|---|---|---|---|---|
| 3 | 173 | 148 | early stopping | 2.7 | 0.076 | 4.6 | 0.018 |
| 4 | 145 | 120 | early stopping | 2.3 | 0.078 | 7.4 | 0.016 |
| **5** | 195 | 193 | limit | 3.1 | **0.067** | **4.8** | **0.016** |
| 6 | 195 | 194 | limit | 3.1 | 0.072 | 4.8 | 0.017 |

Every seed beats the study's best (0.077). Seeds 5 and 6 were still improving at 195, so a longer limit might gain a little more, at the cost of the 200-pass rule.

## 3. The selected model and its qualification

**Selection:** the seed with the lowest validation force MAE, `final-r6-s5` (`ft_model.pk` sha256 `048f55f374fd5b63…`, record `model_sha256` `ceb654691938…`).

### Held-out tests (never trained on, never used for a choice)

Force MAE in eV/A, in brackets relative to the mean DFT force; energy MAE after the mean shift. The study's best model (`ft-r6-s4`) for comparison; it had
not seen the defect, gas, alloy-defect and diverse rounds, so the gain there is mostly the new data.

| Set | Frames | Selected model | Study's best |
|---|---|---|---|
| Validation | 151 | **0.067** (15 %), 4.8 meV | 0.077 (17 %), 5.7 meV |
| Hot alloys, mean over alloy and temperature | 12 | **14.3 %**, worst 17.5 % | 15.3 %, worst 21 % |
| `round-2-diverse` | 38 | **0.164** (19 %), 5.9 meV | 0.203 (24 %), 5.6 meV |
| `round-2-alloydef` | 24 | **0.149** (25 %), 7.1 meV | 0.269 (45 %), 51 meV |
| Defects and gas in W | 130 | **0.107** (26 %), 9.4 meV | 0.339 (83 %), 161 meV |
| Pure elements | 17 | 0.0025, 1.6 meV | 0.0025, 2.6 meV |
| Displaced, one atom moved 0.01-0.03 A | 16 | 0.016 (DFT mean 0.007), 1.1 meV | 0.015, 2.0 meV |
| `round-2-magnetic` | 1 | 0.286 | 0.210 (one frame: no conclusion) |

### Qualification (`stages/mlip_qualification.sh`, job 512882, 23 min)

Run with the campaign's pinned engine (`2c899961`) and the HydraGNN copy the model was trained with; Cr evaluated antiferromagnetic (0.914 muB).
**Verdict: passed** on the owner's rule, the validation force MAE 0.067 eV/A against the 0.10 limit. The record (`model-qualification.json`) holds 113 checks
tied to the model's file hashes; every MLIP stage refuses another model. The HydraGNN extensivity gate passed (energy per atom independent of cell size, zero force
on the perfect lattice).

Reported, not deciding (0 K, against PBE):

| | W | Ta | Mo | V | Cr (AFM) | Hf (hcp) |
|---|---|---|---|---|---|---|
| Lattice constant | -0.2 % | -0.2 % | 0.0 % | +0.2 % | not compared | -0.2 % |
| Bulk modulus | -0.4 % | +1.0 % | +0.4 % | +0.4 % | -2.5 % | +0.4 % |
| C11 | -4.5 % | -7.6 % | -0.6 % | -3.7 % | -4.8 % | -4.5 % |
| C12 | -2.1 % | **-15.3 %** | 0.0 % | -9.5 % | -5.4 % | **-15.6 %** |
| C44 | -4.4 % | +5.8 % | -5.5 % | **+21.6 %** | **-14.8 %** | -4.1 % |
| Phonons stable | yes | yes | yes | yes | yes | **no**: one mode at -0.3 THz |

Bold: outside the reported limits (C12 15 %, C44 20 %, or stability). Phonon linearity (W, Mo, V, Hf) and thermal expansion at 300 K (W, Ta, V, Hf) are also outside
their limits, as in every earlier model.

- **W vacancy hop:** 1.41 eV, inside the 1.4-2.0 eV window; PBE values are about 1.6-1.8 eV, so the model's barrier is low.
- **Hot alloys:** 11-17 % force error per alloy and temperature.

### What the model is good for, and what to watch

- Validation and hot-alloy forces, energies and equilibrium volumes are the best of any m3 model.
- **Very small forces:** on the displaced frames the error (0.016 eV/A) is still about twice the DFT force. Most of it is a constant offset per cell that cancels
  in force differences: for the study's 6 A models the change of the forces between displaced frames was off by 10-16 % in Ta53W, HfMo53 and VW53 and 33-35 % in
  Ta53V. Phonons should be computed around the model's own relaxed positions.
- **Hf:** a small imaginary phonon and C12 15 % low; Hf vibrations and thermal properties need caution.
- **W vacancy migration** about 0.2-0.4 eV below PBE: jump rates from the model are too fast.
- **Magnetic Cr next to Hf, Ti and Mo:** only 14 such frames in training; the other 25 come in the next training.
- **Low-energy recoils (W):** displacement thresholds 40 / 92.5 / 50 eV along <100> / <110> / <111> (mean 61 eV, window 80-120 eV); cascades
  from this model likely overcount defects.
- **bcc Ti and Hf at high temperature:** see section 4; no interstitial dynamics in these hosts.

## 4. Use in the r8 campaign (12-29 to 12-30)

Stages run with the selected model (`r8/chain/`, log `r8/m3-improvement-log.md`):

| Stage | Result |
|---|---|
| alloy_elastic | C11 426, C12 169, C44 95 GPa |
| alloy_sro_mc | cluster expansion LOO 2.55 meV/atom after adding the 7 pure elements (the first fit was rank 6 of 7) |
| md_thermal_expansion | MD 5.2e-6/K at 300 K, model QHA 1.4e-6/K; diagnostic only |
| cascade_tde (10^3 cell) | outside the W window (above) |
| defect_neb_mlip, kmc | 25 barriers: vacancy 1.2-1.5 eV, divacancy 0.75-1.5 eV, dumbbell rotation 0.28 eV; one path excluded (a lower H site) |
| cascades | the 8^3 cell (25 A) was too small: in all 16 excluded cascades the damage reached the thermostat layer or more than half the cell; rerun at 16^3 (51 A), running |

**Self-interstitial diffusion** (`model-tests/sia_diffusion_rigorous.py`; 6^3 cells, zero-pressure volume per temperature, 3 seeds x 6 temperatures,
121 ps each; the interstitial is followed through the doubly occupied Wigner-Seitz cell and its <111> axis):

| Host | T (K) | 1D glide Ea (eV) | Rotation Ea (eV) | Runs kept |
|---|---|---|---|---|
| W | 800-2400 | 0.044 +- 0.008 | 0.077 +- 0.011 | 18/18 |
| Ta | 800-2400 | 0.037 +- 0.006 | 0.108 +- 0.015 | 18/18 |
| Mo | 700-2000 | 0.055 +- 0.007 | 0.062 +- 0.010 | 18/18 |
| V | 600-1700 | 0.023 +- 0.007 | 0.007 +- 0.006 (reduced chi2 16) | 18/18 |
| Cr | 600-1700 | 0.153 +- 0.016 | 0.100 +- 0.009 | 17/18 (one 1700 K run blew up) |

- Glide is nearly barrierless in W, Ta, Mo and V (D_1D 3-9e-8 m^2/s); Cr glides more slowly and with a higher barrier.
- Rotations reach 3.6e11 per s, a mean dwell of about 3 ps against the 1 ps needed to count one; the rotation barriers are therefore lower bounds. They are pure-metal values
  and not comparable with the 0.28 eV alloy NEB rotation.
- The 3D tracer coefficient has no meaningful Arrhenius fit (negative apparent Ea in W and Ta): glide and rotation compete within the run length.
- Cell size: W at 1600 K gives D_1D 4.4e-8 m^2/s in both 4^3 and 6^3 cells.
- **Ti and Hf failed** (`Ti-combined.log`, `Hf-combined.log`): perfect bcc Hf loses bcc order at 2075-2450 K (bcc fraction 0.06-0.19); bcc Ti is stable
  at 1250-1400 K but the interstitial cell blows up (mean temperature 1e7-2e8 K), and above 1550 K the crystal melts. The rejection checks removed every run.
  Fix: DFT frames of hot bcc Ti and Hf and of Ti/Hf interstitials in the next training.

**DFT vacancy-hop NEBs** (QE, 16-atom proxy cells, 4 nodes each): 21 paths converged with barriers 1.15-2.01 eV. Ferromagnetic and antiferromagnetic
paths match the nonmagnetic one within about 1 meV, except H07 (FM 1.17, NM 1.29 eV). H14 FM and AFM needed mixing_beta 0.1 (both 1.52 eV; NM 1.54 eV).
All are 'converged, unqualified' (no climbing image).

## Problems and mistakes

| Problem | Effect | Fix |
|---|---|---|
| QE's GPU runtime freezes: one rank stuck in the FFT, the others waiting | 62 relaxations ran to their time limit (about 1,490 node-hours, mostly wasted); 15 diverse and magnetic frames hung for 5 h each | Watchdog restarts from the last state. Root cause not fixed |
| The label watchdog waited 45 min, about the length of a healthy stress step | 76 mostly healthy runs stopped, roughly 100 node-hours | 120 min for labels, 300 min for spin-polarised ones |
| Validation and held-out frames shared geometries with training | scores before 12-23 too good | Clean sets of 151 and 17 frames |
| Training sets merged by hand | 97 frames left out | `dft_corpus.py` |
| The first 50 `round-2-diverse` jobs were submitted with `env -i` | all ended in 20 s without a calculation; reported as running for a while | Normal environment; one job checked before the rest |
| Jobs that resubmit themselves at their time limit ran beside hand-made follow-ups | two jobs on the same frames; three cancelled, which stopped three frames for 2 h | Follow-ups only after checking for self-resubmission |
| The final training waited on DFT jobs by number; resubmitted jobs got new numbers | it could have started too early | A login-node helper added new DFT jobs to the wait list |
| 14 of 123 finished relaxations, all with Hf or hcp Ti (e.g. Hf27Ti27, W27Hf27, the W39Hf14 vacancy) | did not converge | Their steps are in the corpus; not restarted |
| Two hot `round-2-diverse` frames | SCF stalled at 1e-8 and 5e-5 Ry | Left out |
| Multi-node QE on Lux after the site NIC pinning (12-17) | NEBs died with `ibv_reg_mr` errors after 5-10 iterations; with pinning off they froze | Pinning kept, UCX registration cache capped (matsim-agents #217, #218; pin 16a4d1ed) |
| NEB endpoint relaxations hit their 2 h limit | 20 NEBs were never submitted | Relaxations requeue themselves from their checkpoint (`defect_migration.sh`) |
| The chain ran alloy_sro_mc without `RUN=1` | one wasted job | Rerun with `RUN=1` |
| First interstitial diffusion in a 4^3 cell | no temperature dependence: 1D glide crossed the periodic cell about 7 times | Rigorous method above |

Conclusions that were later corrected: that hot data was the limit (study section 7), that the larger output MLP was ahead (validation only), that
pretrained weights cannot be reused at another cutoff, and that the longer cutoff adds nothing (both section 9).

## Cost

From 12-21 13:00 to 12-28 17:30: about 7,520 node-hours, of which 7,470 are DFT (labels, relaxations, MD for frame selection) and 46 are training, scoring
and qualification. The final training took one node for 3.2 h, the qualification 0.4 h. Per study job: `jobs.csv`.

## Repeat the setup

1. HydraGNN: `81d5b883` plus `patches/hydragnn-smooth-vv-norm.patch`, i.e. `allaffa/HydraGNN` branch `smooth-vv-norm` (`659d621a`). Models trained with it need it for inference too;
   `current-model.env` puts that copy first on `PYTHONPATH`.
2. Engine for training: matsim-agents `7b56f37e` plus `patches/matsim-agents-pin-smooth-hydragnn.patch`, i.e. `allaffa/matsim-agents` branch
   `m3-pin-smooth-hydragnn` (`c6fdc3e4`), which only
   changes the HydraGNN version the engine accepts. Qualification uses the engine pinned in `campaign.yaml`.
3. Training set: `dft_corpus.py export <corpus> <data dir>`; `dft_corpus.py sets <corpus>` lists the earlier ones.
4. Starting model: `refit_cutoff.py <foundation model> <init dir> --cutoff 6 --num-radial 16 --hydragnn <checkout>`. It reproduces the start used here to 1e-11.
5. Training: `SUBMIT=1 train_refit.sh <data dir> <init dir> <out dir> 3 4 5 6` with `FT_EPOCHS=195 FT_EARLY_STOPPING_PATIENCE=25 FT_EARLY_STOPPING_MIN_DELTA=1e-4`
   (the final run: `r8/m3-final-20261224/train.sh`). `SCALES` is the model whose loss scales are reused (forces 0.707 eV/A, energy 0.1226 eV/atom, stress 4.51 GPa,
   shear 1.05 GPa with weight 3), so losses stay comparable between runs.
6. Scores: `score_models.py --config eval.yaml --set validation=<data dir>/validation.extxyz --set hot=... NAME=MODEL_DIR`.
7. Qualification: `stages/mlip_qualification.sh` with `RUN=1 MATSIM_HYDRAGNN_GATE=1 MATSIM_QUALIFYING_CANDIDATE=1` (the final run: `r8/m3-final-20261224/qualify.sbatch`).

GPU training is not bitwise reproducible; expect the seed scatter above.

## Still open

- The 25 unfinished `round-2-magnetic` frames and the last relaxations go into the next training, with hot bcc Ti/Hf and Ti/Hf interstitial frames.
- 16^3 cascades and the stages after them (kinetics sources, cluster dynamics, material classification).
- Low W displacement thresholds (section 3) and the competing-phase targets that do not relax in 2,000 steps.
- The smooth norm exists only as the patch here. Before deployment beyond this campaign it needs a HydraGNN pull request, then an engine pin, then the campaign pin.
- Very small forces, Hf phonons and the low W vacancy barrier (above). A training term on force differences between displaced frames of one cell is a candidate,
  not tested.
