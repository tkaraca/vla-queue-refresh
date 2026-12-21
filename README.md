# VLA Queue Refresh

Research code for *Image-Change-Triggered Action Queue Refresh in a Frozen Vision-Language-Action Policy* by Tolga Kudret Karaca.

**Supplementary material** · [Read the PDF](Supplementary_Material.pdf) · [Download the Word document](Supplementary_Material.docx) · [Data dictionary](analysis/README.txt)

The supplement maps the paper's tables to files and output keys, lists the seeds used in each paired evaluation and works through one recorded queue decision.

The main experiment isolates one decision at control input 25. It compares two RGB camera views with those used to predict the current action queue at input 20. If the change score exceeds the calibrated cutoff, the controller requests a new sequence. Otherwise it executes the next five queued targets. Both branches replan at input 30. Section 4.8 explores repeated decisions over a full episode.

## Reproduce the numerical summaries

Download and extract the repository, or clone it with Git. From the repository root, run the following command with Python 3.9 or later. It uses only the standard library and the six CSV files in [analysis](analysis/README.txt). It needs no GPU, model download or simulator.

```sh
python analysis/reproduce.py > results.json
```

Check `bowl.image` in `results.json` first. The expected values are 16 successes in 16 pairs and a mean post-decision cost of 134.3125. The JSON output also includes model-time reductions of approximately 31.9% for the original AAC encoding implementation and 22.7% for the shared-encoding implementation. Each comparison uses its own matched episodes. The two panels use different seeds, so subtracting the percentages cannot isolate the effect of sharing.

| Input file | Records | Analysis |
| --- | ---: | --- |
| [development.csv](analysis/development.csv) | 108 pairs | Threshold calibration and out-of-fold comparisons |
| [bowl.csv](analysis/bowl.csv) | 16 pairs | Held-out bowl placement, sensitivity and matched refresh budgets |
| [drawer.csv](analysis/drawer.csv) | 8 pairs | Normal camera delivery and recovery from blackout |
| [episodes.csv](analysis/episodes.csv) | 48 episodes | Full-episode comparisons with adaptive action chunking (AAC) |
| [encoder.csv](analysis/encoder.csv) | 12 checks | Offline checks of horizon selection and shared encoding |
| [repeated.csv](analysis/repeated.csv) | 16 matched cases | Full-episode counts for the three schedules in Table 10 |

### Table 10. Exploratory evaluation of repeated refresh decisions

In `results.json`, open `table10`. Each row below summarizes the same 16 cases. Counts start at task input 0 and exclude warm-up and preparation. Cost equals control steps + 5 × policy calls + 576 × failures. The main experiment instead starts counting at input 25.

| Output key | Schedule | Successes | Total steps | Total calls | Mean cost |
| --- | --- | ---: | ---: | ---: | ---: |
| `fixed` | Fixed-interval X-VLA | 16/16 | 1,520 | 310 | 191.88 |
| `single` | Single-decision threshold | 16/16 | 1,489 | 292 | 184.31 |
| `repeated` | Action-Criticality-Aware Repeated Thresholding | 16/16 | 1,659 | 206 | 168.06 |

Relative to fixed-interval replanning, the repeated rule used 33.55% fewer policy calls and reduced mean cost by 12.41%, with 9.14% more steps. These percentages use unrounded totals. Call counts do not measure wall-clock time or energy.

The pilot reused the four bowl starting states and both continuation seeds. A failure of an earlier schedule at state 39, MINUS_Y, seed 199201 informed the gripper rule. That case appears once in the 16, flagged by `design_case=1`. Earlier outcomes on the remaining 15 cases were also known. This exploratory comparison provides no independent test of generalization.

### Random seeds in the paired evaluations

| Task | Initial states, in order | Corresponding prefix seeds | Continuation seeds per context |
| --- | --- | --- | --- |
| Bowl placement | 37, 38, 39, 40 | 199100, 199101, 199102, 199103 | 199200, 199201 |
| Drawer opening | 9, 10 | 205100, 205101 | 205200, 205201 |

In `bowl.csv` and `drawer.csv`, each prefix seed determines the shared history through the observation at input 25. Each continuation seed is applied to both branches. Table 10 uses the bowl seeds and resets the policy random generator at input 25 even if that call is skipped. The repeated rule can diverge as early as input 5. The AAC comparisons use the separate `policy_seed` column of `episodes.csv`.

## Calibrate and test

The reference environment used Python 3.10.14. Run the following in a fresh Python environment.

```sh
python -m pip install -r requirements.txt
python calibrate.py
python -m unittest -v
```

The expected calibration output is `threshold 0.04490921460092068`. Calibration uses only the 108 paired development records, grouped into 38 contexts across 20 initializations. It minimizes the weighted cost of failures, control steps and model calls, with weights of 576, 1 and 5 respectively. Initializations have equal weight, divided among their contexts and then among seeds. Ties favor fewer weighted refreshes, followed by the original candidate order.

The tests cover spatial pooling, camera weighting, the strict comparison at the cutoff, queue execution, leave-one-initialization-out decisions, recorded evaluation decisions, the static AAC case, repeated decisions, gripper timing and Table 10 totals.

## Use the controller

Pass a prediction function and create a fresh controller for every episode. The prediction function receives the full observation and returns 30 absolute, postprocessed targets of shape `(30, 7)`. The observation must expose `agentview_image` and `robot0_eye_in_hand_image` as 256 × 256 × 3 uint8 RGB arrays at inputs 20 and 25.

```python
from queue_refresh import QueueController

controller = QueueController(predict)
for obs in observations:
    target = controller.step(obs)
    execute(target)
    if task_succeeded() or controller.t == 300:
        break
```

The caller supplies the observation stream, predictor, execution and success checks. Use `rule="continue"` or `rule="refresh"` for the fixed alternatives. The control frequency in the study was 20 Hz.

### Run the repeated rule

For the exploratory controller in [repeated_refresh.py](repeated_refresh.py), replace the controller initialization above with the following and provide both camera views at input 0 and every fifth input thereafter.

```python
from repeated_refresh import RepeatedQueueController

controller = RepeatedQueueController(predict)
```

The controller calls the policy at input 0. At each subsequent five-step boundary it compares the current views with those five steps earlier, including after a skipped call. It refreshes when the score strictly exceeds the same cutoff or when two calls have already been skipped consecutively.

Once per episode, if the last gripper command was negative (open) and any of the six queued commands from input t through t + 5 has a positive gripper value (close), the controller requires five consecutive calls at t, t + 5, t + 10, t + 15 and t + 20, provided the episode continues. The usual rule resumes at t + 25. The trigger uses queued commands available before generating new actions. The caller handles seeding, task termination and the 300-step limit.

## Model and comparisons

- The study used frozen [lerobot/xvla-libero](https://huggingface.co/lerobot/xvla-libero) weights at revision `8e6aeef01f634f5d3b5be4340328f19cc2c25a65` in LIBERO-Pro2.0.
- [aac.py](aac.py) adapts [Adaptive Action Chunking](https://github.com/Adaptive-Action-Chunking/libero) by Liang et al. (CVPR 2026) to X-VLA absolute pose targets. Call `choose(controls, pos0, rot0)` with 20 sequences of 30 seven-value targets, a starting position and a 3 × 3 rotation matrix. The selector evaluates the first 16 steps and returns a horizon for the first candidate. Execute that prefix in the original absolute coordinates.
- [shared.py](shared.py) contains the optional shared-encoding wrapper for a compatible X-VLA model. It expects one preprocessed observation and the model's generation interface.

## Scope

This package supports offline analysis and calibration and provides the controller and the AAC adaptation. Running new robot episodes requires a separate simulator and policy integration. The original simulation launchers, camera streams, model weights and simulator assets are outside this package. The drawer pilot used previously observed initializations. The four locally held-out bowl initializations came from the published TRAIN split.
