---
type: infrastructure
complexity: complex
status: done
---

<!-- status: todo | in progress | in review | done | blocked |
     awaiting your confirmation -->

# Draw several parameter samples from each SGLD chain, spaced by a mixing interval

PI brief (todo.md, 2026-11-16), item 2. This reverses the 2026-11-06 decision of one sample
per ensemble member (its final state, `ensemble-extend.md`): each SGLD chain (ensemble member)
now yields several posterior samples.

## Design (PM; PI confirmed full parameters in float32, 2026-11-17)
- `TrainConfig` gets two new fields:
  - `sample_start` (epoch of the first sample, i.e. the burn-in);
  - `sample_int` (the mixing parameter: epochs between consecutive samples).
  With both at their defaults (no samples) nothing changes, and the hash rule
  `HASH_OMITTED_AT_DEFAULT` keeps every existing cache's hash.
- At each sample epoch, the parameters of every member are written to
  `train/samples/sample_<epoch>.pt`, one file per epoch with a leading member axis. They are
  stored in float32 whatever the training dtype, to halve the disk use.
  - One file per sample makes the store resumable: a resumed run rewrites only samples after
    its checkpoint.
  - It also makes ensemble extension compatible: `extend_trained` appends the new members'
    samples along the member axis.
- Readers: `load_samples(cache_dir) -> (epochs, params)`, giving params[b][s] for member b and
  sample s, lazily (a generator over files) so large N never holds every sample in memory.
- Disk budget check at run start: (number of samples) x B x (parameter count) x 4 bytes is
  logged, and the run is refused above a configurable limit (default 20 GB) with the number
  in the message.
- `ExpConfig` passes `sample_start` and `sample_int` through.

## Acceptance criteria
- A run with samples at epochs e_0, e_0 + s, ... has exactly those files, and each one equals
  the member's parameters at that epoch. Check this against a run that checkpoints at the
  same epochs.
- An interrupted and resumed run produces the same samples as an uninterrupted one, bit for bit.
- `exp extend` appends samples for the new members. The extended store equals a from-scratch
  run with B + K members (per-member noise streams).
- Existing hashes are unchanged; the full suite is green.

## Decisions taken in implementation
- Refused at config validation (not given a meaning): `sample_start > 0` with `sample_int = 0`,
  `sample_start > n_epochs` and samples under Adam. `sample_int = 0` is the default: no samples.
  `sample_int` not dividing the remaining epochs just ends the schedule at the last multiple
  <= n_epochs (epoch n_epochs itself is sampled if it falls on the schedule).
- A sample at epoch e is the state after e steps (the state a checkpoint at e holds; epoch 0 is
  the initialisation).
- Per-member noise streams are an explicit switch, `train.member_noise` (PI decision,
  2026-11-18; an earlier draft tied them to sampling being on). With it, SGLD draws each
  member's noise from its own stream (`member_noise_seed`, 32 bits), which is what makes an
  extension equal a from-scratch B + K run bit for bit, with or without samples. Sampling
  requires it (refused otherwise, with the fix in the message); under Adam it is refused. It is
  hashed only when true; without it SGLD keeps the global stream and the pinned numbers.
- `max_sample_bytes` is not hashed.
- `load_samples` returns a lazy `SampleSet` (epochs, `[i]`, iteration yielding `Sample`
  with params stacked over members) rather than a bare tuple.

## Fix round 1 (review)
- exp: a changed `max_sample_bytes` (any unhashed train field) no longer makes config.json
  "differ"; config.json is brought up to the current value, so it states the budget the next
  run is held to.
- Member noise seeds are 32 bits (a CPU generator keeps no more); `member_noise_seeds` refuses a
  run whose seeds coincide, naming the members (reviewer's case: seed 55, members 1873 and 4646
  under the 64-bit derivation). Leftover, not changed because it would change existing numbers:
  `model.member_seed` and `train.extension_seed` truncate to 32 bits the same way.
- Extension tests now include K != b0 (1->3, 2->3, 3->4) and a merge with swapped hashes is
  refused; `ExtensionHashes` is a NamedTuple.
- `SampleSet` takes slices; `open_samples` checks every file's hash at open; `members=` reads
  through a memory map (`load_artefact(mmap=True)`, which works for these files).
- `exp migrate-lr` restamps train/samples/ (recursive glob).
- The budget is per setting and covers the final store, not the extension peak (old store +
  staging + temporary file) nor a whole experiment; documented on the field and in design.md.
  Per-member noise is ~2x slower per step at B ~ 1000 on a GPU (noted, no code change).
- Style: sample/budget setup pulled out of `_train_in` and `extend_trained`
  (`_check_sample_setup`, `_write_sample_if_due`), off-schedule check shared.

## Fix round 2 (confirmation review)
- Extension exactness: the staging run of a block of one member (K = 1) is now an `EnsembleMLP`
  of one (`make_net(batched=True)`; `append_members` tracks whether a payload has a member axis,
  not just its member count), so b0 >= 2 with any K >= 1 equals a from-scratch B bit for bit,
  checked also over 2000 epochs. b0 = 1 stays equal to round-off only (a B = 1 run is an `MLP`
  and is not given a member axis): float64 ~1e-15, float32 stores may differ in the last bit;
  documented in `extend_trained`, design.md and here. Note this also changes the (round-off)
  numbers of Adam extensions with K = 1 made by the earlier code.
- Tests: exact and round-off cases split; the member-selection test compares storages (with a
  test that the check detects a view); `tests/test_presets.py` walks every key and allows only
  `member_noise`; a store part way through an extension is told to finish it, not to delete.
- `open_samples` takes `extension_pending` (train.load_samples sets it from the staging dir).
- Not done: replacing `_train_in(check_samples=...)` by caller-side checks, since the check
  currently runs only when the run is not already done and moving it would refuse a done run.

## Fix round 3 (last review)
- b0 = 1 under Adam is NOT round-off only: Adam's m / sqrt(v) amplifies the 1e-16 difference
  between an `MLP`'s forward pass and the batched one (max relative weight difference 2.8e-16
  after 100 epochs, 2.5e-8 after 1000, 1.0e-3 after 2000; final loss 0.63793 against 0.63869 in
  the measured case). There the extended ensemble does not equal a from-scratch run. Under SGLD
  b0 = 1 stays equal to round-off (~1e-15 measured to 2000 epochs). design.md and the
  `extend_trained` docstring say so; the tests assert closeness over six Adam epochs only and
  the SGLD tolerance, and no exact test was loosened.
- A K = 1 Adam extension made by the earlier code (its staging run an `MLP`) and rerun under this
  code can differ from the earlier result by about 1e-3 relative after a long run, for the same
  reason. The hash is unchanged and nothing flags it. A K = 1 staging checkpoint left by the
  earlier code is refused with a message to delete `extend_<b0>-<B>/` and rerun.
- Bit-exactness for b0 >= 2 is verified on the CPU; cuBLAS may choose different kernels by batch
  count on a GPU.
- The member-selection aliasing test now captures the tensors `SampleSet` itself maps, and a
  second test shows it fails for a `_load` that slices the mapping.
- Stale K = 1 wording and the Adam K = 1 test in tests/test_ensemble_extend.py are updated (the
  latter now asserts bit-exact equality). Nits: long lines, `is_dir()` for the staging check, the
  0-member `EnsembleMLP` message.

## Review record
- Built by two workers (the first stopped; its WIP was committed by the PM and finished by a fresh worker).
- Review 1 (fresh reviewer, 87266b9): HIGH budget change refused at the exp layer; MEDIUM 32-bit seed collisions; MEDIUM noise rule tied to sampling (PI decision 2026-11-18: explicit `train.member_noise`); plus test and reader findings. Fixed in round 1.
- Confirmation review (f77c7ae): K = 1 / b0 = 1 extension exact only by float32 rounding luck; vacuous view test; weakened preset guard. Fixed in round 2 (K = 1 staging on the batched path).
- Third review (9da3a09): b0 >= 2 exact for any K on CPU (several seeds, SGLD and Adam); Adam b0 = 1 diverges beyond round-off; view test still vacuous; stale docs. Fixed in round 3 (6676fc8), diff checked by the PM.
- Full suite at 6676fc8: 2947 passed; merged with main d2cbd5d before landing (suite result in the merge commit).
