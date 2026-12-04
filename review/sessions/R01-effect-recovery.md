# R1, rerun of `effect-recovery` with the review seed

Date: 2026-12-04, in the housekeeping session after R2. Code: the clean tree of commit `7fd3612`. Session R1 left this run open, because the work on the nearest-neighbour bias was changing `scripts/zoo_validation/effects.py`. The run is kept for sessions R7 to R11, which read the rows of their own metrics.

## Scope

| Item | Value |
|---|---|
| Check | `effect-recovery`, section "Recovery of known shifts" of the validation page |
| Command | `uv run python scripts/build_validation.py --seed 20261203 --only effect-recovery --output-dir <evidence folder>` |
| Mode and seed | Full mode; the review seed 20261203 (the page: 20261117) |
| Design | Shifted Gaussians in four real parameters; shifts 0, 0.2, 0.5, 1 and 2; 1 000 samples per set with 12 replicates, and 10 000 samples with 5 replicates for KS, W1 and AD |
| Wall time | 187.5 s (the page: 188.6 s) |

The two builds share no random number, so the rerun is a replication of the page and not a repetition.

## Result

All 16 claims are consistent in the rerun, as on the page. Each claim tests the mean of the paired difference, σ_eff minus the sample shift of the same replicate, at the shifts 0.5, 1 and 2. In both builds every claim names the shift 0.5 as its worst case.

| Claim | Allowance | Page | Rerun |
|---|---|---|---|
| KS | 6% plus 3.8 standard errors | +0.0317 against ±0.061 | +0.0286 against ±0.056 |
| W1 | 3% plus 3.8 standard errors | −0.00368 against ±0.015 | −0.00369 against ±0.015 |
| AD | the same | −0.00009 against ±0.024 | −0.00227 against ±0.026 |
| JS, KDE | the same | −0.00063 against ±0.027 | −0.00224 against ±0.025 |
| Hellinger, KDE | the same | +0.00159 against ±0.027 | +0.00037 against ±0.025 |
| KL, Gaussian | the same | +0.00202 against ±0.036 | +0.00704 against ±0.034 |
| W2, Gaussian | the same | −0.00255 against ±0.023 | −0.00070 against ±0.022 |
| Hellinger, Gaussian | the same | +0.00242 against ±0.034 | +0.00186 against ±0.026 |
| Energy distance | the same | −0.00311 against ±0.023 | −0.00165 against ±0.022 |
| MMD squared | the same | −0.00373 against ±0.026 | −0.00160 against ±0.024 |
| Sliced W2, Gaussian | the same | −0.00303 against ±0.021 | −0.00204 against ±0.020 |
| Sliced W2, empirical | the same | −0.00360 against ±0.021 | −0.00131 against ±0.019 |
| Sinkhorn divergence | the same | −0.00523 against ±0.028 | −0.00013 against ±0.024 |
| KS at 10 000 samples | 6% plus 6.6 standard errors | +0.0109 against ±0.053 | +0.0055 against ±0.062 |
| W1 at 10 000 samples | 3% plus 6.6 standard errors | −0.00039 against ±0.015 | −0.00039 against ±0.015 |
| AD at 10 000 samples | the same | +0.00100 against ±0.035 | +0.00052 against ±0.022 |

## Deviations that both builds show

The claims add a tolerance of 3% of the shift (6% for KS) to the standard errors, so a deviation can be far outside its standard error and still pass. The cells of the paired-deviation tables that lie more than three standard errors from zero in a build, with the deviation as a share of the shift:

| Row | Shift | Page | Rerun |
|---|---|---|---|
| W1, 1 000 samples | 0.2 | −0.00867 ± 0.00077 (−4.3%) | −0.00796 ± 0.00078 (−4.0%) |
| W1, 1 000 samples | 0.5 | −0.00368 ± 0.00012 (−0.74%) | −0.00369 ± 0.00009 (−0.74%) |
| W1, 1 000 samples | 1 | −0.00235 ± 0.00006 (−0.23%) | −0.00221 ± 0.00003 (−0.22%) |
| W1, 1 000 samples | 2 | −0.00179 ± 0.00006 (−0.09%) | −0.00174 ± 0.00004 (−0.09%) |
| W1, 10 000 samples | 0.2 | −0.00085 ± 0.00004 (−0.42%) | −0.00073 ± 0.00007 (−0.37%) |
| W1, 10 000 samples | 0.5 | −0.00039 ± 0.00002 (−0.08%) | −0.00039 ± 0.00002 (−0.08%) |
| KS, 1 000 samples | 0.2 | +0.029 ± 0.012 (+14.7%) | +0.0245 ± 0.0067 (+12.3%) |
| KS, 1 000 samples | 0.5 | +0.0317 ± 0.0081 (+6.4%) | +0.0286 ± 0.0067 (+5.7%) |
| KS, 1 000 samples | 1 | +0.0388 ± 0.0088 (+3.9%) | +0.0078 ± 0.0080 (+0.8%) |
| JS, KDE | 0.2 | −0.0090 ± 0.0042 (−4.5%) | −0.0124 ± 0.0030 (−6.2%) |
| Hellinger, KDE | 0.2 | −0.0084 ± 0.0043 (−4.2%) | −0.0122 ± 0.0032 (−6.1%) |
| Sinkhorn divergence | 2 | −0.00498 ± 0.00046 (−0.25%) | −0.00459 ± 0.00057 (−0.23%) |
| Sliced W2, empirical | 2 | −0.00113 ± 0.00035 (−0.06%) | −0.00181 ± 0.00036 (−0.09%) |
| W2, Gaussian | 2 | −0.00051 ± 0.00033 (−0.03%) | −0.00128 ± 0.00031 (−0.06%) |
| Sliced W2, Gaussian | 2 | −0.00032 ± 0.00028 (−0.02%) | −0.00118 ± 0.00032 (−0.06%) |

What the two builds establish together:

- **W1 reads low at every shift.** The deviation is 10 to 80 standard errors from zero in both builds and about ten times smaller at 10 000 samples than at 1 000 (ratios of 9 to 11 over the four shifts), so it scales as 1/N. In units of 1/(N × shift) it is −1.7 at the shift 0.2, −1.8 at 0.5, −2.3 at 1 and −3.5 at 2. It stays inside the 3% tolerance from the shift 0.5 on and exceeds it at 0.2, where no claim tests it. The page names W1 at the shift 0.2 in its text and does not state the dependence on N.
- **KS reads high at small shifts.** At the shift 0.5 the deviation is +6.4% and +5.7% of the shift, at the edge of the 6% tolerance of its claim; the claim passes on its standard-error part. At 0.2 it is +14.7% and +12.3%. At 10 000 samples the deviation at 0.5 is +2.2% ± 0.7% and +1.1% ± 1.0%.
- **The KDE rows read low at the shift 0.2**, by 4% to 6% of the shift for the JS divergence and the Hellinger distance in both builds.
- **The Sinkhorn divergence reads 0.25% low at the shift 2** in both builds (11 and 8 standard errors). The empirical sliced W2 reads 0.06% and 0.09% low there.
- **At the shift 0.2** the tolerance of the claims is exceeded by 6 of 13 metrics on the page and by 4 of 13 in the rerun. KS, JS (KDE), Hellinger (KDE) and W1 exceed it in both; the Sinkhorn divergence and the empirical sliced W2 exceed it on the page only (−4.0 ± 2.4% and −3.9 ± 1.6%). Finding F-010 records that no claim covers this shift.

None of these is a new finding: each row belongs to the session that reviews its metric and its map. The pointers are in `REVIEW.md` under "Pointers from the rerun of `effect-recovery`".

## Evidence

`scripts/review/R01/validation/` in the developers' workspace: `run.log`, `validation.md`, `validation/results.json`, the two figures, and `compare_with_page.py`, which prints the claims of both builds side by side and the table above. The page's numbers come from `docs/validation/results.json` of the repository.

## Not done

- The check `width-recovery` of session R7 was not rerun; it belongs to that session.
- The kNN rows are not part of `effect-recovery`; session R10 reruns `knn-ranks` and `knn-kl-calibration`, and reads the check `knn-bounded-calibration`, which is not on the page yet.

## Cost

One full-mode run of 3 minutes 10 seconds of wall time on the developers' machine in High Power mode, while the session read files; the comparison script runs in under a second.
