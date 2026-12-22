# Standalone Simulation and Diagnostic Sources (`PC-001855`)

These are the exact C++17 sources used to produce the six ensembles archived in `../data/raw/` and the two-seed COM-subtracted diagnostic table in `../audited_data.json.gz`.

## Files

- `solve.cpp` — Original multi-problem driver (`pc = 1855` branch implements the NBC 2017 `n = 12`, non-additive `epsilon = 0.2`, `C^2`-smoothed `r_c = 1.25 sigma_ij`, `rho = 1.0`, `D^-3` polydisperse soft-sphere glass former with swap-MC preparation and single-particle Metropolis aging across `alg = 0, 1, 2`).
- `diag_com.cpp` — Standalone single-threaded diagnostic reproducing the exact Hamiltonian, initialization, swap annealing, and displacement step `delta = 0.12` for `N = 125` (`seed = 1855000000000`) and `N = 216` (`seed = 1855000000001`) at `T_prep = 0.065`, `T_1 = 0.085`, stage 0 (`t <= 25,268`), printing both raw and COM-subtracted MSD and `F_s(k, t)` (`k = 7, 14`).

## Compiling and Regenerating

```sh
# Short ensembles (orig_prep0..3, t_end = 25,268 sweeps/stage, 41 points/stage):
g++ -O3 -std=c++17 -fopenmp -DAGE_SWEEPS=30000 solve.cpp -o solve_orig
for sh in 0 1 2 3; do
  ./solve_orig 1855 "$sh" "results_${sh}.json"
done

# Extended ensembles (ext_prep0..1, t_end = 235,348 sweeps/stage, 51 points/stage):
g++ -O3 -std=c++17 -fopenmp -DAGE_SWEEPS=240000 solve.cpp -o solve_ext
for sh in 0 1; do
  ./solve_ext 1855 "$sh" "results_240k_s${sh}.json"
done

# Two-seed COM-subtracted diagnostic (single-threaded):
g++ -O3 -std=c++17 diag_com.cpp -o diag_com
./diag_com
```

Note: Exact floating-point reproducibility of the archived JSON files depends on compiler/libm rounding of `pow`, `log`, `sin`, and `nearbyint`; the original lossless outputs for all six ensembles (768 trajectories, 512 unique seeds) are provided directly in `../data/raw/*.json.xz` and verified by SHA-256 in `../verify.py`.
