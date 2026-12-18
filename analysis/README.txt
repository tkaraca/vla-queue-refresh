Image-Change-Triggered Action Queue Refresh in a Frozen Vision-Language-Action Policy
Supporting Data

Run python reproduce.py in this directory with Python 3.9 or later. The script
prints JSON to standard output. It reads only the five supplied CSV files.
The unit of comparison is a matched pair. Each initialization contributes the
same total weight, divided equally between its contexts and then their seeds.

bowl.csv
16 held-out pairs, 4 locally reserved LIBERO-Goal task 8 initializations (37-40),
2 conditions (NO_FORCE, MINUS_Y), and 2 continuation seeds. MINUS_Y applies a
lateral force at task inputs 20 and 21. Each row records both alternatives at 25.
Prefix seeds for states 37, 38, 39 and 40 are 199100, 199101, 199102 and
199103, respectively. The continuation seeds are 199200 and 199201.

drawer.csv
8 pairs from 2 previously seen task 0 initializations (9, 10), NORMAL and
BLACKOUT camera delivery, and 2 seeds. BLACKOUT sets both views to zero at
inputs 20-24, with normal delivery at 25. Both drawer conditions use the same
policy instruction, as described in the manuscript.
Prefix seeds for states 9 and 10 are 205100 and 205101, respectively.
The continuation seeds are 205200 and 205201 in both camera conditions.

development.csv
108 calibration pairs in 38 distinct decision contexts across 20 starting states.
Here condition is a context identifier. oof_ columns encode the archived
leave-one-initialization-out choices (1 refresh, 0 keep). Use those columns for
the development comparison. The decision column uses the final fixed cutoff
on all development data and is included only as a calibration check.

Columns shared by the three pair files
initial = archived starting-state index within task. seed = continuation seed.
score = mean of the two camera change scores at input 25 relative to input 20.
decision = refresh only if score > 0.04490921460092068, else continue (keep).
keep_ and refresh_ give failure indicator (1 failure, 0 success), remaining
control steps and remaining model calls for each branch. The recorded cost is
computed as 576 times the failure indicator plus steps plus 5 times calls.
Cost units are dimensionless. Neither the threshold nor the branches are refit.

episodes.csv
48 full episodes, paired by panel, initial, condition, and policy_seed.
For each panel, threshold is the one-candidate schedule, and aac samples
20 candidates per call. shared = AAC with shared visual and language encoding
(8 pairs), initial = original AAC encoding (16 pairs). success is Boolean.
task_steps, calls and candidates are totals. model_seconds excludes simulation,
conversion, preprocessing and horizon selection. refresh_at_25 is a binary
indicator for the threshold schedule and is empty for aac. The two panels
use different seeds. Do not estimate the effect of sharing by subtracting them.

encoder.csv
12 matched offline checks of original vs shared encoding. The steps fields
record the selected execution horizons. The remaining fields describe model
seconds, maximum prefix position and rotation differences, and changed
gripper commands. These checks are not additional task episodes.

Scope
Recomputes summaries of the archived measurements, not physical rollouts,
feature extraction from raw images or model training. No policy weights,
simulator assets, personal information or camera streams are bundled.
