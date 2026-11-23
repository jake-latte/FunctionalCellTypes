---
type: infrastructure
complexity: simple
status: done
---

# Format the linear_variants notebooks through the shared cell formatter

Why: every notebook builder passes its code cells through `format_code_cells` (notebooks/formatting.py), so the committed notebooks pass `ruff format --check .` with no formatter exclude. `notebooks/build_linear_variants.py` predates the rule and its three notebooks failed the check.

Acceptance criteria:
1. `build_notebook` in build_linear_variants.py returns `format_code_cells(nb)`.
2. `notebooks.build_linear_variants` is in `BUILDERS` of tests/test_notebook_format.py (the builder has one build function, shared by all three notebooks); the test failed before the builder change and passes after.
3. notebooks/linear_variants.ipynb, linear_variants_extensive.ipynb and linear_variants_finite.ipynb are formatted in place with `ruff format` (outputs kept). Their code-cell sources equal the builder's, except the `ROOT = ...` line of the parameters cell in the two executed notebooks, which the execution step sets to the experiment root.
4. tests/test_build_linear_variants.py and the other linear_variants tests still pass.
5. `ruff check .` and `ruff format --check .` are clean on the whole repo.

Ran: tests/test_notebook_format.py (failed for the new builder before the change, 11 passed after), the linear_variants tests, and `ruff check .` / `ruff format --check .` on the whole repo.

Review (PM, 2026-11-23): the builder diff is two lines. The code cells match the builder. Saved
outputs are kept, except that re-serialising the JSON changed the last digit of some floats in
the summary table of the extensive and finite notebooks (e.g. 2.1960461276784827e-07 to ...24e-07);
no value changed beyond round-trip precision. Full suite on 9c4bf94 (linear-variants-view-3 with
main 7c3c68e merged in, plus this item): 3674 passed, EXIT 0.
