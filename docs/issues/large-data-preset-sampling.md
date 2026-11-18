---
type: infrastructure
complexity: simple
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Draw posterior samples in the large_data preset

PI brief (todo.md, 2026-11-16): the large-data study measures posterior observables and chain mixing from several samples per SGLD chain (`sgld-chain-samples`, merged a0e0f8c). The `large_data` preset (`large-data-scaling`, merged d2cbd5d) does not draw any yet.

PI decision (2026-11-18, revised the same day; first `sample_int` = 1000, 11 samples): `sample_start` = 10000, `sample_int` = 100, so 101 samples per chain at epochs 10000, 10100, ..., 20000. `member_noise` = true, which sampling requires.
- Burn-in: the slowest prior mode relaxes in 1 / (N lr weight_lambda / beta) = 1600 epochs at N = 64, so 10000 is about 6 relaxation times at the smallest N.
- Spacing: fct.mixing warns when a chain has fewer than MIN_DRAWS_PER_TAU = 20 draws per autocorrelation time. 101 draws make tau estimable for N >= 256. At N = 64 the sampling window is only about 6 relaxation times, so the within-chain measures still warn there, and mixing at small N rests on the cross-chain measures.
- Disk: computed with `member_parameter_count` for each N (a member holds 2 N^2 parameters, so 2.1M at N = 1024, twice the 1.05M first estimated): 67 MB per sample file at N = 1024 (B = 8, float32), 6.8 GB per setting for 101 samples, 9.0 GB for all five N. Every N is under the 20 GB default budget.

## Acceptance criteria
- fct/presets/large_data.json sets sample_start 10000, sample_int 100, member_noise true; the description states the schedule, the burn-in reasoning and the disk estimate (computed, not guessed: use `member_parameter_count` or equivalent for each N).
- The large_data pins in tests/fixtures/preset_hashes.json are updated; every other pin is byte-identical.
- large_data_tiny also draws samples (a short schedule that fits its n_epochs, member_noise true), so the pipeline check covers sampling. Its end-to-end test asserts that the sample files exist at the expected epochs and that `load_samples` reads them with the right member count.
- jobs/large_data.sh: sampling barely changes the run time (101 file writes). Update its header comment only if it describes the outputs. Do not submit anything.
- The full suite is green.

## Review record
- Fresh reviewer (36e4537): no bugs. It verified the disk arithmetic (2N^2 per member, 9.03 GB total), the burn-in, schedule and resume safety, the pins, and the tiny run's last sample against final.pt. Findings fixed in 6aa6751: stale criteria, N = 128 and the tau definition in the spacing sentence, the last sample checked against final.pt in the e2e test, and the sample writes noted in the job header. The PM checked the fix diff.
- Full suite at 36e4537: 2987 passed; affected files at 6aa6751: 135 passed.
