# Statistical replay

Run `python replay.py` from this directory with NumPy 2.3.5. The script checks the
45 estimates and paired percentile intervals in intervals.csv, the three error
metrics in evidence/table_C.csv and the additional CTRPv2 V2 versus V4 contrast
in Section S7.2. It does not train models or derive group sums from raw data.

Each dataset file contains contributions by identity group on the common panel.
The bootstrap uses 5,000 multinomial draws with seed 20261123 reset for each
dataset. All models share the same group counts within a draw. The projection
on additive effects is fixed. Interaction share uses the reduction in total
squared prediction error as the denominator. The normalized R² denominator
uses the pooled mean of the drug-centered observations.

The separate CTRPv2_dual.npz file is for the expression control experiment.
The script reverses the signs and exchanges the two endpoints of the archived
contrast to report the V2 advantage over V4. Intervals condition on fixed
predictions and exclude refitting and model selection. The replay covers
selected comparisons only. Other results, including retrospective screening
and dependency controls, are distributed as summaries.
