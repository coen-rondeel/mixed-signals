# R0 Setup

Date: 2026-12-03. Baseline: commit `7884c10`, read from a frozen export, because work on the nearest-neighbour bias changed the working tree during the session.

## What the session did

1. Wrote the protocol (`REVIEW.md`) and the record files of `review/`.
2. Generated the method ledger from the parsed source: 536 rows in 21 review sessions.
3. Ran the mechanical cross-checks of the documentation chain.
4. Looked up all 161 bibliography entries in public indexes.
5. Seeded the findings register (F-001 to F-011) and the list of documented limitations (27 rows).

## Cross-checks

| Check | Result |
|---|---|
| Citation keys | 917 uses in the source, 13 in the validation scripts and 51 in the documents; 161 distinct keys. Every key has an entry, and every entry is cited in the source. |
| References to validation labels | 27 labels on the page; every reference resolves. Five labels have no reference from a docstring (F-005). |
| Decisions | 403 rows in the table; the text states 408 (F-001). No topic appears twice. |
| Design bibliography | 165 entries against 161 in the bibliography file; four sources without an entry (F-002, F-003). |
| Validation checks | 41 checks in the scripts; 27 on the page. The 14 others are the checks of reweighting (6), engines (4) and data space (4). No label of the page lacks a check. |
| Integer sites | 78 source lines that use `searchsorted`, `argsort`, `arange`, `int32` or `astype`. Most sit in `estimators/knn.py` (7), `gw/lisa/sources.py` (7), `mcmc/ess.py` (6), `sigma/pareto.py` (4) and `sigma/significance.py` (4). Each session reads the sites of its files. |
| Methods and checks | The ledger shows per method the checks that name it under "Supports". No row of sessions R1, R3, R4, R8, R20 and R21 has a supporting check, so the blind recomputation is the only numerical evidence there. |

## Bibliography

134 entries match, 19 differ in form only and 8 could not be fully confirmed from an index. None is wrong or missing. `review/bibliography.md` holds the assessment of the 27 entries and the full table.

## Ledger

| Session | Rows | Session | Rows | Session | Rows |
|---|---|---|---|---|---|
| R1 | 29 | R8 | 39 | R15 | 19 |
| R2 | 16 | R9 | 18 | R16 | 20 |
| R3 | 13 | R10 | 19 | R17 | 40 |
| R4 | 27 | R11 | 24 | R18 | 11 |
| R5 | 26 | R12 | 25 | R19 | 21 |
| R6 | 18 | R13 | 22 | R20 | 44 |
| R7 | 26 | R14 | 23 | R21 | 56 |

A row is a public definition of an in-scope file, or a private one that the plan names as a method. Rows of containers, settings and helpers stay in the ledger; their session marks them "not a method" when it reaches them.

## Deviations from the plan

- **Record staged outside the repository.** A second session changed 13 files of the working tree during the setup. The record therefore sits in the developers' workspace and moves into the repository, with the pointer lines in `CLAUDE.md` and `ROADMAP.md`, after that work is committed.
- **Frozen baseline.** The setup and the pilot read an export of commit `7884c10` and run it with the environment of the repository.
- **Ledger columns.** The ledger holds the location, the type, the cited sources, the supporting checks and the status of each method. The design rows, the tests read and the call sites of a method go into its session report, because a table of ten columns and 536 rows cannot be read.
- **Two cross-checks moved to the family sessions.** The comparison of each row of "Sources by method" with the keys of the docstrings, and the comparison of the map tables of `DESIGN.md` with the docstring of `sigma/maps.py`, need the reading of each method. They are part of check 2 of every family.
- **Vintages of recorded numbers.** Each session compares three values of a recorded number: the docstring, the committed `docs/validation/results.json`, and a rerun of its check on the code of the day. Two values agree when they lie within the tolerance that the claim of the check itself states. While the machine is shared with other work, the rerun waits and the session says so.

## Evidence

In the developers' workspace under `scripts/review/R00/`: `cross_checks.py` and its output `cross_checks.json`, `build_ledger.py`, `build_record.py`, and the four look-up tables in `bibliography/`.

## Questions for the developers

1. F-001: were six decisions of roadmap session 19 counted without a row, or is the stated count wrong?
2. F-006: which year should a software entry carry: the first release, the cited version, or the access?
