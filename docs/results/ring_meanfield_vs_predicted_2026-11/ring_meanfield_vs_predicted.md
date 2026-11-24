## gamma = 0: the solve against predicted_spectra

| setting | N | P | beta | max abs(D_solve / D_pred - 1) | predicted power on q with lambda_q at round-off |
|---|---|---|---|---|---|
| linear_ring_tiny [0] penalty | 16 | 32 | 0.25 | 2.7e-11 | 0.0e+00 |
| linear_ring_tiny [1] penalty | 16 | 32 | 0.25 | 2.7e-11 | 0.0e+00 |
| linear_ring_tiny [2] whitened | 16 | 32 | 0.25 | 2.7e-11 | 0.0e+00 |
| linear_ring_tiny [3] whitened | 16 | 32 | 0.25 | 2.7e-11 | 0.0e+00 |
| linear_ring [0] whitened | 512 | 256 | 10 | 1.5e-12 | 0.0e+00 |
| linear_ring_equivalence [0] penalty | 512 | 256 | 10 | 1.5e-12 | 0.0e+00 |
| smoke N=16 [0] penalty | 16 | 32 | 10 | 1.1e-12 | 0.0e+00 |
| smoke N=16 [1] whitened | 16 | 32 | 10 | 1.1e-12 | 0.0e+00 |
| smoke N=32 [0] penalty | 32 | 32 | 10 | 5.5e-10 | 0.0e+00 |
| smoke N=32 [1] whitened | 32 | 32 | 10 | 5.5e-10 | 0.0e+00 |
| smoke N=64 [0] penalty | 64 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| smoke N=64 [1] whitened | 64 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| smoke N=128 [0] penalty | 128 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| smoke N=128 [1] whitened | 128 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| smoke N=256 [0] penalty | 256 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| smoke N=256 [1] whitened | 256 | 32 | 10 | 6.2e-10 | 0.0e+00 |
| plan beta=0.25 [0] whitened | 64 | 256 | 0.25 | 1.5e-11 | 2.7e-13 |
| plan beta=10 [0] whitened | 64 | 256 | 10 | 7.5e-14 | 2.5e-13 |

## The config's gamma = D_out / N: solve / predicted per statistic

| statistic | linear_ring_tiny [0] penalty | linear_ring_tiny [1] penalty | linear_ring_tiny [2] whitened | linear_ring_tiny [3] whitened | linear_ring [0] whitened | linear_ring_equivalence [0] penalty |
|---|---|---|---|---|---|---|
| gamma | 0.25 | 0.25 | 0.25 | 0.25 | 0.007812 | 0.007812 |
| R(1)/R(0), mode 1 | 0.9972 | 0.9972 | 0.9972 | 0.9972 | 0.9995 | 0.9995 |
| R(1)/R(0), mode 2 | 0.9996 | 0.9996 | 0.9996 | 0.9996 | 0.9995 | 0.9995 |
| R(1)/R(0), mode 3 |  |  |  |  | 0.9996 | 0.9996 |
| R(2)/R(0), mode 1 | 0.9875 | 0.9875 | 0.9875 | 0.9875 | 0.9980 | 0.9980 |
| R(2)/R(0), mode 2 | 0.9982 | 0.9982 | 0.9982 | 0.9982 | 0.9978 | 0.9978 |
| R(2)/R(0), mode 3 |  |  |  |  | 0.9982 | 0.9982 |
| band share, mode 1 | 0.9918 | 0.9918 | 0.9918 | 0.9918 | 0.9966 | 0.9966 |
| band share, mode 2 | 0.9988 | 0.9988 | 0.9988 | 0.9988 | 0.9968 | 0.9968 |
| band share, mode 3 |  |  |  |  | 0.9973 | 0.9973 |
| band power ratio, mode 1/2 | 0.9663 | 0.9663 | 0.9663 | 0.9663 | 0.9967 | 0.9967 |
| q0 power, mode 1 | 0.9466 | 0.9466 | 0.9466 | 0.9466 | 0.9836 | 0.9836 |

## N-scan, smoke geometry at beta 10: q = 0 power of mode 1

| N | gamma | mean field (penalty) | mean field (whitened) | Gibbs (exact) | 1 - MF | 1 - Gibbs | share explained | range (Gibbs +-0.005) |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.25 | 0.5975 | 0.5975 | 0.53 | 0.402 | 0.47 | 0.86 | 0.85-0.87 |
| 32 | 0.125 | 0.7590 | 0.7590 | 0.69 | 0.241 | 0.31 | 0.78 | 0.77-0.79 |
| 64 | 0.0625 | 0.8712 | 0.8712 | 0.81 | 0.129 | 0.19 | 0.68 | 0.66-0.70 |
| 128 | 0.03125 | 0.9334 | 0.9334 | 0.90 | 0.067 | 0.10 | 0.67 | 0.63-0.70 |
| 256 | 0.01562 | 0.9662 | 0.9662 | 0.94 | 0.034 | 0.06 | 0.56 | 0.52-0.62 |

## linear_ring_tiny (beta 0.25): q = 0 power of mode 1 against the prior

| setting | gamma | predicted / prior | mean field / prior | mean field / predicted |
|---|---|---|---|---|
| linear_ring_tiny [0] penalty | 0.25 | 1.0080 | 0.9542 | 0.9466 |
| linear_ring_tiny [1] penalty | 0.25 | 1.0080 | 0.9542 | 0.9466 |
| linear_ring_tiny [2] whitened | 0.25 | 1.0080 | 0.9542 | 0.9466 |
| linear_ring_tiny [3] whitened | 0.25 | 1.0080 | 0.9542 | 0.9466 |

## The plan's full geometry (N 64, n 8): q = 0 power of mode 1

| beta | gamma | predicted / prior | mean field / prior | mean field / predicted | recorded exact |
|---|---|---|---|---|---|
| 0.25 | 0.125 | 1.0081 | 0.9692 | 0.9614 | sign of data effect opposite to the prediction (~5%) |
| 10 | 0.125 | 6.0240 | 3.9231 | 0.6512 | 0.57 |
