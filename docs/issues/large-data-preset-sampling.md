---
type: infrastructure
complexity: simple
status: in review
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Draw posterior samples in the large_data preset

PI brief (todo.md, 2026-11-16): the large-data study measures posterior observables and chain mixing from several samples per SGLD chain (`sgld-chain-samples`, merged a0e0f8c). The `large_data` preset (`large-data-scaling`, merged d2cbd5d) does not draw any yet.

PI decision (2026-11-18): `sample_start` = 10000, `sample_int` = 1000, so 11 samples per chain at epochs 10000, 11000, ..., 20000. `member_noise` = true, which sampling requires.
- Burn-in: the slowest prior mode relaxes in 1 / (N lr weight_lambda / beta) = 1600 epochs at N = 64, so 10000 is about 6 relaxation times at the smallest N.
- Spacing: about 0.6 relaxation times at N = 64 and about 10 at N = 1024. The mixing diagnostics measure the effective sample size.
- Disk: computed with `member_parameter_count` for each N (a member holds 2 N^2 parameters, so 2.1M at N = 1024, not the 1.05M first estimated): 67 MB per sample file at N = 1024 (B = 8, float32), 0.74 GB per setting, 0.98 GB for all five N. That is well under the 20 GB default budget.

## Acceptance criteria
- fct/presets/large_data.json sets sample_start 10000, sample_int 1000, member_noise true; the description states the schedule, the burn-in reasoning and the disk estimate (computed, not guessed: use `member_parameter_count` or equivalent for each N).
- The large_data pins in tests/fixtures/preset_hashes.json are updated; every other pin is byte-identical.
- large_data_tiny also draws samples (a short schedule that fits its n_epochs, member_noise true), so the pipeline check covers sampling. Its end-to-end test asserts that the sample files exist at the expected epochs and that `load_samples` reads them with the right member count.
- jobs/large_data.sh: sampling barely changes the run time (11 file writes). Update its header comment only if it describes the outputs. Do not submit anything.
- The full suite is green.
