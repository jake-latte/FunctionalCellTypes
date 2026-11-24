**setting 0 (penalty): parametrisation = penalty, lr = 3.75e-05** of `ring_tiny_e2e`

| statistic | mode | observed | bootstrap SE | predicted_spectra | z | 3 SE | pipeline | mean field | z | 3 SE | pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R(1)/R(0) | 1 | 0.882206 | 0.004379 | 0.883219 | -0.23 | no | no | 0.880788 | +0.32 | no | no |
| R(1)/R(0) | 2 | 0.884945 | 0.003761 | 0.882874 | +0.55 | no | no | 0.88253 | +0.64 | no | no |
| R(2)/R(0) | 1 | 0.605818 | 0.01423 | 0.608011 | -0.15 | no | no | 0.600383 | +0.38 | no | no |
| R(2)/R(0) | 2 | 0.611722 | 0.01228 | 0.606927 | +0.39 | no | no | 0.605845 | +0.48 | no | no |
| band share | 1 | 0.764897 | 0.01233 | 0.774814 | -0.80 | no | no | 0.768457 | -0.29 | no | no |
| band share | 2 | 0.784473 | 0.01201 | 0.773915 | +0.88 | no | no | 0.773016 | +0.95 | no | no |
| band power ratio | 1/2 | 7.0031 | 0.4987 | 7.37434 | -0.74 | no | no | 7.12595 | -0.25 | no | no |
| q = 0 share | 1 | 0.331904 | 0.02223 | 0.314479 | +0.78 | no | no | 0.307279 | +1.11 | no | no |
| q = 0 share | 2 | 0.295651 | 0.02066 | 0.31344 | -0.86 | no | no | 0.312408 | -0.81 | no | no |

256 members. z is (observed - predicted) / bootstrap SE; `3 SE` is the experiments' rule (`disagrees`: |z| > 3, a candidate falsification until it persists at 4B members); `pipeline` is the pipeline test's rule (`pipeline_fails`: |observed - predicted| beyond 3 x 1.35 delta-method SEs at that prediction, or the bootstrap SE above 1.35 of them). The q = 0 shares are secondary statistics, reported, not falsifiers.

**setting 1 (penalty): parametrisation = penalty, lr = 0.0003125** of `ring_tiny_e2e`: **Not trained** (status: missing), nothing to compare.

**setting 2 (whitened): parametrisation = whitened, lr = 3.75e-05** of `ring_tiny_e2e`

| statistic | mode | observed | bootstrap SE | predicted_spectra | z | 3 SE | pipeline | mean field | z | 3 SE | pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R(1)/R(0) | 1 | 0.879245 | 0.004806 | 0.883219 | -0.83 | no | no | 0.880788 | -0.32 | no | no |
| R(1)/R(0) | 2 | 0.88432 | 0.003397 | 0.882874 | +0.43 | no | no | 0.88253 | +0.53 | no | no |
| R(2)/R(0) | 1 | 0.596477 | 0.01588 | 0.608011 | -0.73 | no | no | 0.600383 | -0.25 | no | no |
| R(2)/R(0) | 2 | 0.609097 | 0.01098 | 0.606927 | +0.20 | no | no | 0.605845 | +0.30 | no | no |
| band share | 1 | 0.755608 | 0.01347 | 0.774814 | -1.43 | no | no | 0.768457 | -0.95 | no | no |
| band share | 2 | 0.784545 | 0.01155 | 0.773915 | +0.92 | no | no | 0.773016 | +1.00 | no | no |
| band power ratio | 1/2 | 6.49676 | 0.4761 | 7.37434 | -1.84 | no | no | 7.12595 | -1.32 | no | no |
| q = 0 share | 1 | 0.32483 | 0.02563 | 0.314479 | +0.40 | no | no | 0.307279 | +0.68 | no | no |
| q = 0 share | 2 | 0.28593 | 0.01731 | 0.31344 | -1.59 | no | no | 0.312408 | -1.53 | no | no |

256 members. z is (observed - predicted) / bootstrap SE; `3 SE` is the experiments' rule (`disagrees`: |z| > 3, a candidate falsification until it persists at 4B members); `pipeline` is the pipeline test's rule (`pipeline_fails`: |observed - predicted| beyond 3 x 1.35 delta-method SEs at that prediction, or the bootstrap SE above 1.35 of them). The q = 0 shares are secondary statistics, reported, not falsifiers.

**setting 3 (whitened): parametrisation = whitened, lr = 0.0003125** of `ring_tiny_e2e`

| statistic | mode | observed | bootstrap SE | predicted_spectra | z | 3 SE | pipeline | mean field | z | 3 SE | pipeline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R(1)/R(0) | 1 | 0.876438 | 0.003989 | 0.883219 | -1.70 | no | no | 0.880788 | -1.09 | no | no |
| R(1)/R(0) | 2 | 0.88349 | 0.003883 | 0.882874 | +0.16 | no | no | 0.88253 | +0.25 | no | no |
| R(2)/R(0) | 1 | 0.585934 | 0.01291 | 0.608011 | -1.71 | no | no | 0.600383 | -1.12 | no | no |
| R(2)/R(0) | 2 | 0.606619 | 0.01271 | 0.606927 | -0.02 | no | no | 0.605845 | +0.06 | no | no |
| band share | 1 | 0.753281 | 0.01296 | 0.774814 | -1.66 | no | no | 0.768457 | -1.17 | no | no |
| band share | 2 | 0.772234 | 0.01265 | 0.773915 | -0.13 | no | no | 0.773016 | -0.06 | no | no |
| band power ratio | 1/2 | 6.66285 | 0.4767 | 7.37434 | -1.49 | no | no | 7.12595 | -0.97 | no | no |
| q = 0 share | 1 | 0.294577 | 0.01945 | 0.314479 | -1.02 | no | no | 0.307279 | -0.65 | no | no |
| q = 0 share | 2 | 0.304997 | 0.01898 | 0.31344 | -0.44 | no | no | 0.312408 | -0.39 | no | no |

256 members. z is (observed - predicted) / bootstrap SE; `3 SE` is the experiments' rule (`disagrees`: |z| > 3, a candidate falsification until it persists at 4B members); `pipeline` is the pipeline test's rule (`pipeline_fails`: |observed - predicted| beyond 3 x 1.35 delta-method SEs at that prediction, or the bootstrap SE above 1.35 of them). The q = 0 shares are secondary statistics, reported, not falsifiers.
