\# Pooled-joint-token Social-Transmotion



This branch builds on the official Social-Transmotion code

(Saadatnejad, Gao, Messaoud, Alahi, ICLR 2024):

https://github.com/vita-epfl/social-transmotion



It is not affiliated with the original authors. Please cite their paper when using this work.



\## What this work changes



The original model turns each body joint of each frame into its own token, so the 3D pose alone is

9 frames x 22 joints = 198 tokens per person. Here an MLP over the 22 joints x 3 coordinates of one

frame gives \*\*one token per frame\*\*.



| Per person, local transformer | Original (all cues) | This work (trajectory + 3D pose) |

|---|---|---|

| Tokens | 435 | 30 (21 trajectory + 9 pooled pose) |

| Local / global layers | 6 / 3 | 6 / 3 (unchanged) |

| Hidden size, heads | 128, 4 | 128, 4 (unchanged) |



Boxes and 2D pose are not used in this version. Per-joint attention maps are not available.



\## Results



\### JTA (test set, ADE / FDE, 9 observed -> 12 predicted frames)



| Input | Paper | Released checkpoint, evaluated by us | This work (seed 0, 50 epochs) |

|---|---|---|---|

| Trajectory | 0.99 / 1.98 | 0.9862 / 1.9891 | 0.9692 / 1.9390 |

| Trajectory + 3D pose | 0.89 / 1.81 | 0.8874 / 1.8101 | 0.8723 / 1.7927 |



Single training run. Two identical 1-epoch runs differed by about 0.015 ADE, so read the result as

"comparable accuracy", not as an improvement. The released checkpoint was trained by the authors on all

cues; our model is trained only on trajectory + 3D pose, with the paper's masking ratios.



\### Cost (dummy batch of 4 scenes x 11 agents, RTX 4060)



| | Original | This work | Change |

|---|---|---|---|

| Forward compute | 103.0 GFLOPs | 7.5 GFLOPs | 13.7x less |

| Inference | 41.2 ms | 9.2 ms | 4.5x faster |

| Training step | 155.0 ms | 34.6 ms | 4.5x faster |

| Peak GPU memory | 1,800 MB | 217 MB | 8.3x lower |

| Parameters | 3,217,858 | 3,085,890 | 4% fewer |



The savings are in compute and memory, not in parameter count.



\### Pedestrians and Cyclists in Road Traffic (pedestrians part), ASWAEE in m/s, lower is better



25 observed -> 63 predicted frames. Model trained on fold 2, validated on fold 1, tested on the test split.



| Model | Trajectory + 3D pose | Trajectory only |

|---|---|---|

| This work, best-validation checkpoint (epoch 9) | 0.3511 | 0.3907 |

| This work, final checkpoint (epoch 49) | 0.3790 | 0.3866 |

| Paper (as reported) | 0.40 | 0.44 |



The model overfits after about epoch 10 (see `results/ped\_pooled\_v1\_metrics.csv`). The paper's code for this

dataset is not public, so the ASWAEE here is our own implementation for point forecasts and the comparison

with the paper's numbers is only approximate. Single seed. The cyclists part of the dataset is not trained yet.



\### JRDB



We evaluated the authors' released JRDB checkpoint: 0.3972 / 0.7735 (trajectory) and 0.3712 / 0.7279

(trajectory + 2D box), matching the paper (0.40 / 0.77 and 0.37 / 0.73). JRDB has no body pose, so the

pooled-pose change does not apply there.



\## Files added in this branch



| File | Purpose |

|---|---|

| `model\_pooled.py` | pooled model, sizes read from the config (JTA and pedestrians) |

| `model\_jta\_pooled.py`, `train\_jta\_pooled.py`, `evaluate\_jta\_pooled.py` | first JTA-only version, training with per-epoch checkpoints and `--resume` |

| `dataset\_jta\_compact.py`, `build\_compact\_cache.py` | compact JTA data store (6 GB instead of 39 GB) |

| `dataset\_ped.py`, `train\_ped.py`, `evaluate\_ped.py` | pedestrians data loader, ASWAEE metric, training and evaluation |

| `build\_ped\_cache.py` | copies the needed arrays out of the zarr files |

| `benchmark\_models.py` | compute, speed and memory comparison |

| `smoke\_test\_\*.py`, `check\_\*.py`, `inspect\_\*.py` | shape, metric and data checks |



\## How to run (Python 3.11, CUDA PyTorch)



```

python train\_jta\_pooled.py --cfg configs/jta\_pooled\_3dpose.yaml --exp\_name pooled\_full

python evaluate\_jta\_pooled.py --ckpt experiments/pooled\_full/checkpoints/checkpoint.pth.tar --metric ade\_fde --modality traj+3dpose



python train\_ped.py --cfg configs/ped\_pooled.yaml --exp\_name ped\_run

python evaluate\_ped.py --ckpt experiments/ped\_run/checkpoints/best\_val\_checkpoint.pth.tar --split test --modality traj+3dpose

```



The data are not in this repository. JTA and JRDB come from the original repo's release page; the pedestrians

data comes from Zenodo (Kress et al.). Check each dataset's license before using or redistributing it.



\## Known limitations



\- One seed per result; no confidence intervals yet.

\- The JTA baseline is the authors' checkpoint, not a model retrained under identical conditions.

\- Boxes and 2D pose are not supported by the pooled model.

\- `utils/trajnetplusplustools/reader.py` has a one-line change (`sorted(...)`) for Python 3.11.




## Robustness checks (evaluation only, JTA test set)

Run with `eval_robustness.py` on the final JTA checkpoint; full output in `results/robustness_jta_pooled.txt`.
The paper does not specify its masking and noise definitions exactly, so these are our own definitions
(each trajectory frame / pose joint is kept with the stated probability, otherwise zeroed; noise in meters;
"last observed pose" replaced by the last 3 pose frames). Paper numbers are for its generic model and are a
reference only, not a like-for-like comparison.

| Test | Paper (ADE / FDE) | This work (ADE / FDE) |
|---|---|---|
| 90% T + 90% pose | 0.89 / 1.81 | 0.8819 / 1.7944 |
| 50% T + 50% pose | 1.01 / 2.00 | 1.3391 / 2.5222 |
| only the primary agent's pose | 0.92 / 1.91 | 0.8899 / 1.8450 |
| only head pose | 0.98 / 1.98 | 0.9848 / 1.9688 |
| random arm + leg occlusion (50%) | 0.90 / 1.83 | 0.9086 / 1.8363 |
| whole frames missing (50%) | 0.93 / 1.89 | 0.9051 / 1.8319 |
| whole frames missing (90%) | 0.98 / 1.96 | 0.9512 / 1.9040 |

- Missing whole frames costs about the same as in the paper; missing individual joints costs more here
  (hypothesis, untested: pooling mixes all joints into one token).
- Removing one joint changes ADE by at most 0.013. Removing joint groups: elbows (+0.019), ankles (+0.017),
  hips (+0.016) matter most; the spine and the head add nothing.
- Single checkpoint, single seed.

## Pedestrians: final model and overfitting experiments

Final model: trained on folds 1 and 2 together (all three rotated copies), 12 epochs, 50% whole-pose masking,
batch 128, seed 0. The settings were fixed from the validation runs below before the single test evaluation.
Full output in `results/ped_final_test.txt`. This table supersedes the headline in the pedestrians table above.

| Model (ASWAEE m/s, test split, lower is better) | Trajectory + 3D pose | Trajectory only |
|---|---|---|
| Paper, as reported | 0.40 | 0.44 |
| **This work, final model (both folds, 12 epochs)** | **0.3478** | **0.3876** |
| This work, first run, best-validation checkpoint (epoch 9, fold 2 only) | 0.3511 | 0.3907 |
| This work, first run, final epoch 49 | 0.3790 | 0.3866 |

Pose lowers the error by 10.3% (paper: 9.1%). The final model is within 1% of the early-stopped first run,
which is inside the noise of a single seed. The paper's evaluation code for this dataset is not public, so the
ASWAEE here is our own implementation for point forecasts and the comparison with the paper is approximate.

Overfitting experiments (20 epochs, train fold 2, validate fold 1, one seed each; details in
`results/ped_overfitting_runs.txt`):

| Run | best val @ epoch | epoch 19 | mean epochs 15-19 |
|---|---|---|---|
| baseline | 0.3082 @ 9 | 0.3291 | 0.3281 |
| whole-pose masking 0.5 | 0.3083 @ 12 | 0.3196 | 0.3181 |
| joint masking 0.3 | 0.3124 @ 11 | 0.3247 | 0.3184 |
| pose noise 0.02 m | 0.3073 @ 7 | 0.3177 | 0.3240 |
| random rotation per batch | 0.3085 @ 8 | 0.3252 | 0.3257 |

Masking reduces the late-epoch degradation by about 3%; no variant clearly improved the best validation score.

## Masking vs no masking (pedestrians analog of the paper's Table 2)

Generic = trained with masking (the final model); specific = trained only on the inputs used at test, no masking.
Test split, ASWAEE m/s (lower is better), one seed each, folds 1+2, 12 epochs. Full output in `results/ped_table2_analog.txt`.

| Test input | Generic (masking 0.1/0.1/0.5) | Specific (no masking) |
|---|---|---|
| Trajectory + 3D pose | 0.3478 | 0.3402 |
| Trajectory only | 0.3876 | 0.3824 |
| Specific T + 3D pose model with the pose removed | - | 0.9518 |

The specific models are slightly better (by 0.008 and 0.005), within the noise of a single seed, so masking brought
no accuracy gain here; unlike the paper (JTA), specific models were not worse. Masking buys robustness: the
no-masking model fails when the pose is missing (0.9518, worse than standing still at 0.9271), while the masked model
falls back to its trajectory-only score. The interrupted and resumed run (ped_tonly) is not bit-identical to an
uninterrupted one.
