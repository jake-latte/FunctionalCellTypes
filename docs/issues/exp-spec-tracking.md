---
type: infrastructure
complexity: simple
status: done
---

# Track an experiment's spec on GitHub, keep its results local

PI policy 2026-12-05: a directory holding an exp.json outside `tmp/` goes to GitHub with only its
exp.json; results, caches, checkpoints and executed notebooks stay local.

## Acceptance

1. `fct exp init` (and the lrtune trial roots) write `ROOT/.gitignore` (`fct/spec_ignore.py`) for a ROOT
   not under a `tmp/` directory; none under `tmp/`; a different existing `.gitignore` is refused before
   anything is written. A temp-git test checks exp.json is not ignored and final.pt, setting dirs and
   data are.
2. `scripts/track_exp_specs.py REPO [--dry-run | --write]` adds the file to existing ROOTs (skipping
   tmp/, .claude/, .venv/, .git/), reports conflicts, never runs git.
3. Tracked notebooks are output-free (`tests/test_notebooks_output_free.py`). Stripped:
   `linear_variants_extensive`, `linear_variants_finite` (about 4 MB and 3.5 MB each) and
   `linear_ansatz_solutions`. Executed copies of the first two feed `scripts/linear_variants_summary.py`:
   keep them in `tmp/`.
4. `.python-version` (3.12) beside `requires-python >= 3.12`.
5. Policy documented in `docs/design.md` and `README.md`.

6. lrtune trial roots now go through `init_root`, so they also refuse a legacy sweep.json and settings
   without an exp.json, and get the `.gitignore` outside tmp/ (tests in `tests/test_lrtune.py`).
7. `summary_rows_of_notebook` says an executed copy is needed on an output-free notebook; the PI's executed
   runs are in `tmp/notebooks_executed/`. `track_exp_specs.py` warns about tracked results (`git rm --cached`).

`exp extend` rewrites the exp.json of an existing ROOT and does not touch its `.gitignore`; older ROOTs
get theirs from the script.

## Merge (2026-12-05)
Review: fix (the summary script on output-free notebooks, an honest fork test, lrtune refusal tests, nits), PM-checked.
main (toy presets) was merged in. PM full suite at 0bbbcdd: 4356 passed. Fast-forwarded to main. Executed notebooks are
kept locally in tmp/notebooks_executed/ (git-ignored).
