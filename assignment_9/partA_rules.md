# Week 9 — Task A notes: the dummy trap and what may enter X

## A2 · The trap, run and explained

`reglib.dependent_sets(X2, ...)` returns, from the SVD null space:

```
+1.000·intercept − 1.000·region=East − 1.000·region=North
− 1.000·region=South − 1.000·region=West  =  0
```

The four dummies sum to the intercept column exactly, so X has 14 columns
and rank 13. I ran `np.linalg.inv(X'X) @ X'y` on it without catching
anything: **no exception was raised**; it returned coefficients with
max|β| ≈ 2.26 × 10⁴ whose own fit has R² ≈ −38.2 — worse than predicting
the mean, on the very data it was handed (Task B3 repeats this with all
five solvers). Why nothing stops you: `inv()` asks LAPACK only whether
an LU factorisation completes in floating point. A singular Gram matrix
still factorises — its smallest pivot is ~10⁻²¹-scale noise, not zero —
so the routine returns the inverse of a matrix that is not invertible,
and the garbage is delivered silently, in a sensible-looking array.
Condition numbers are the only warning, and they must be printed before
solving, not discovered after (Matrix 1 cond(X′X) already consumes ~13
of float64's ~16 digits; Matrix 2's is ~10²¹, i.e. there is nothing left).

Week 8's `edalib.twin_columns()` cannot find this: it is a pairwise
check, and each pair of dummies correlates only about −0.33. A four-way
exact dependency is invisible to every pairwise correlation — only a
rank/null-space audit sees it. That is why A1's audit function exists.

Fix chosen for this submission: **drop_first=True** (drop one dummy,
keep the intercept) everywhere a full design is fitted. The alternative
fix — pinv with an explicit "coefficients not identified" warning — is
shown in B3 only to price it.

*(Matrix 2 cond(X) recomputed here: 2.139 × 10²¹ vs the brief's
2.4535 × 10²¹. The smallest singular value of a rank-deficient matrix is
rounding noise; its size is LAPACK/BLAS-dependent. Both values say the
same thing — the matrix cannot be inverted — and this run's is reported.)*

## A3 · The rule my scripts follow

> A column may enter X only if it is recorded before the target exists,
> is not part of the target, and cannot be reconstructed exactly from
> other columns already in X. Concretely: `kind` = component → never
> (it is a piece of the answer; Matrix 3 fits R² = 1.0 by addition, not
> by learning); `kind` = after → never (it is recorded after the thing
> being predicted, so at prediction time it will not exist — this is
> Task E's `meds_dispensed` leak); any column that is an exact linear
> combination of columns already present (a derived twin, a dummy set
> summing to the intercept) → keep at most one representative, chosen
> before fitting and stated. When `kind` is unwritten — the normal
> case — the tests are mechanical, not definitional: does the column
> plus others sum to the target? Is it predictable from the target
> better than the target is predictable from everything else? Is it an
> exact linear combination of its companions (SVD audit, A1)? A column
> failing any of these is excluded from X and the exclusion is written
> down before the model is fit, not after it scores too well.
