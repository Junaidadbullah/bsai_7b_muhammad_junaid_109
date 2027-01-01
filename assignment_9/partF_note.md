# Week 9 — Task F (bonus F5): bootstrap the sign flip

Method (declared): pairs bootstrap — resample the 1,400 rows of
`clinic_costs.csv` with replacement, 2,000 times (`default_rng(42)`);
refit both models by `mylib.ols_qr` on each resample; percentile
intervals. Raw draws saved in `partF_bootstraps.npy`.

| model | point β(visits) | bootstrap sd | 95% percentile CI | sign in resamples |
|---|---:|---:|---|---:|
| cost ~ visits | +1,712 | 47 | [1,618, 1,804] | 1.000 > 0 |
| cost ~ visits + severity | -573 | 55 | [-679, -461] | 1.000 < 0 |

The intervals **do not overlap** — they are separated by
2,078 PKR. Sampling variation of the ordinary row-resampling
kind cannot flip either sign: in 2,000 of 2,000 resamples the simple
slope is positive and the multiple slope is negative.

What this establishes: the sign flip is a property of the conditioning,
not of this particular draw of 1,400 patients — the memo's +1,712 is
stably estimated *and* stably the wrong answer to the Ministry's
question, because the bootstrap resamples the same confounded joint
distribution every time. What it does not establish: anything causal.
Bootstrap intervals quantify uncertainty about *this* estimator on
*this* population structure; they cannot tell us whether cutting visits
would cut costs (no intervention was resampled), nor whether severity
is the right conditioning set. It also says nothing about the
generator: resampling synthetic rows measures the estimator's variance,
not the world's. The honest sentence for the Secretary: 'the flip is
real, reproducible, and is a fact about confounding — the causal claim
needs a design, not a resample.'
