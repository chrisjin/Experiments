# Data dictionary

Blank CSV fields indicate undefined or unavailable values. Metrics are computed from committed
post-attempt checkpoints. N counts attempted keys and age counts subsequent attempts.

| File | Grain and fields |
| --- | --- |
| per_seed.csv | Architecture, mode, seed and checkpoint or period. M is the correct count, R is recall, M_adj adjusts the count for 1/16 chance, eta_M divides M_adj by P and multiplies by 1,000. CE is current prefix cross-entropy in nats. eta_CE and eta_Fano are bits per parameter. label_budget is 4N/P. |
| recall_summary.csv | Checkpoint and period means, sample SDs, and counts across eligible seeds. Terminal rows in per_seed.csv also include C_100, C_95, right-censor flags, and M_adj per million scalar updates. |
| write_summary.csv | Per-architecture/seed counts and first miss indices, gate success rate, exhausted-but-correct fraction, update percentiles, elapsed training and evaluation, and numerical-error flags. |
| write_curves.csv | Per-seed cumulative write rates and Adam steps, plus step and time costs at each attempted key. |
| contrasts.csv | Paired left-minus-right deltas for tail and attempt 512. Summary rows give sample SD, available pairs, wins, ties, losses and missing seed IDs. |
| coefficients.csv | Learned and effective values including inverse_temperature=exp(u), a_plus_b and a_plus_b_plus_c. N=0 is initialization. |
| age_summary.csv | Per-seed and aggregate all-item and gate-passing recall, correct counts, item counts and coverage. Aggregate means give each contributing seed equal weight. |
| accounting.json | Expected and validated counts, numerical/unfinished/invalid trajectories, session wall time, throughput, concurrency and audit checks. |

In the checkpoint records, R_old includes all older keys. R_old_passed and R_old_missed split
older keys by their original gate. R_missed includes all previously or currently missed keys.
lost and recovered count old prediction transitions in opposite directions. The plateau fields
are computed independently for M and M_adj. A true right-censor flag records C as a lower bound.

Raw-score SD is the mean row-wise population SD over visible scores. Entropies are in bits and
logit_l2 averages the row L2 norm. effective_row_sum and negative_mass are sparse diagnostics of
post-softmax weights. ties counts rows with more than one maximum class logit.
