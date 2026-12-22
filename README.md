# PC-001855: Conditions and mechanisms for thermal rejuvenation and memory in aging structural glasses (`partial_result`)

## Overview

This contribution provides four certified analytical results plus a complete, reproducible audit of 6 simulation ensembles (768 trajectories, 512 unique seeds) of the 3D polydisperse, non-additive, $C^2$-smoothed $r^{-12}$ soft-sphere glass former (Ninarello, Berthier, and Coslovich, 2017):

1. **Theorem 1 (COM-drift corruption of raw $F_s(k,t)$):** Exact orthogonal MSD decomposition, universal one-step variance bound $D_{\mathrm{CM}}^{(1\text{-step})} \le \delta^2/(24N)$, exact continuum overdamped Langevin law $D_{\mathrm{CM}} = \mu T / N$ independent of $\tau_\alpha$, exact Fubini sphere-average factorization $\mathbb{E}_{\mathrm{CM}}[F_s^{\mathrm{raw}}(k,t)] = e^{-k^2 D_{\mathrm{CM}} t} F_s^{\mathrm{rel}}(k,t)$, uncontaminated window bound, and global $\operatorname{sinc}$ negativity minimum $\in [-0.217234, -0.217233]$ with asymptotic negative-sign probability $1/2$.
2. **Theorem 2 ($t_w = 0$ harmonic initial-temperature mismatch & Jensen bound):** Exact zero-free-parameter Ornstein–Uhlenbeck ratios $R_{\mathrm{ret}} \in (0, (T_1 - T_2)/(2T_1))$ and $\operatorname{sgn}(R_{\mathrm{cool}}) = \operatorname{sgn}(T_{\mathrm{prep}} - T_1)$ with $|R_{\mathrm{cool}}| < |T_{\mathrm{prep}} - T_1|/(T_{\mathrm{prep}} + T_2)$, proving that $t_w = 0$ thermal-jump protocols inevitably create spurious "memory" and (for $T_{\mathrm{prep}} < T_1$) spurious "rejuvenation" inside a trivial harmonic well; plus the exact polydisperse Jensen inequality $F_s(\sqrt{\alpha}\,k) \ge F_s(k)^\alpha$.
3. **Theorem 3 (No-rejuvenation & memory-by-freezing in single-level trap models):** Exact single-crossing Duhamel proof that for **every** non-degenerate probability measure $\rho$ on $[0,\infty)$, every $T_1, T_2 > 0$, every $t_1 > 0$, $t_2 \ge 0$, and $\tau > 0$, aging at $T_1$ (compared specifically against a fresh quench from $T_0 = \infty$ under uniform re-entry and Arrhenius rates) strictly suppresses the subsequent hopping rate ($\Gamma_{\mathrm{cyc}} < \Gamma_{\mathrm{fresh}}$), strictly slows the two-time no-hop correlation ($C_{\mathrm{cyc}} > C_{\mathrm{fresh}}$), induces first-order stochastic dominance toward deeper traps ($F_{\mathrm{cyc}} \le F_{\mathrm{fresh}}$), increases mean depth when $\int E\,\rho(dE) < \infty$, and satisfies the unconditional TV memory-by-freezing bound $\|P_{\mathrm{cyc},t_2} - P_{T_1,t_1}\|_{\mathrm{TV}} \le 1 - e^{-\Gamma_{\mathrm{cyc}}(0)t_2} \le \Gamma_{\mathrm{cyc}}(0)t_2$. Freezing follows when $\Gamma_{\mathrm{cyc}}(0)\,t_2 \ll 1$; exponential suppression in $E_{\min}/T_2$ or $T_1/T_2$ requires additional barrier-cutoff or low-barrier-depletion assumptions (explicitly stated in `proof.md`).
4. **Theorem 4 (Two-scale separation bounds & scalar domain-growth obstruction):** Exact Arrhenius timescale-separation upper bounds on $T_2/T_1$ and $B_2/B_1$, exact single-wavevector resolution window for $\ell_2/\ell_1$ in $F_s(k)$, and scalar ODE monotonicity obstruction for single-length RFOT mosaic / frustration-limited domain coarsening.
5. **Dataset Audit (768 trajectories, raw per-replica time series archived):** Recomputes all overlap checks, `E_ref` outlier counts and moments, bootstrap CIs for all six ensembles, single-replica negativity counts, mismatch ratios, Jensen checks, harmonic fits, and paired energy uncertainties directly from the lossless original per-replica time series in `data/raw/*.json.xz` (SHA-256 verified) plus `sim/solve.cpp` and `sim/diag_com.cpp`. Ensemble fits for `ext_prep0,1` and `orig_prep0` are **consistent with** $O(1/N)$ COM-drift domination ($s_{125}/s_{216} = 2.050\ [1.542, 2.767]$ and $1.997\ [1.519, 2.722]$ vs. $1.728$; $s_{14}/s_7 \in [3.879, 4.109]$ vs. $4.000$), while quenched `orig_prep2,3` give $s_{14}/s_7 < 4$ ($3.484, 3.198$ for $N=216$), consistent with mixed COM drift and structural relaxation; **direct COM-subtraction evidence is limited to the two single-seed diagnostic runs** (`95.1%–96.5%` of $\Delta_{\mathrm{raw}}$ at $t = 25{,}268$). Short-time protocol gaps are consistent with Theorem 2's $t_w = 0$ mismatch ratios; `prep0,1` energy fits are **consistent with near-harmonic motion** ($C_V^{\mathrm{harm}} \approx 1.43\text{--}1.44$, amorphous phase **unverified**); and `orig_prep2,3` show cumulative energy aging with no rejuvenation observed in the measured observables ($E(t)$ and raw $t_w = 0$ $F_s^{\mathrm{raw}}$ at $k=7,14$; $z = +11.09$ in `orig_prep3`; no matched waiting-time aging data).

## Honest Scope

This is a **`partial_result`**. It does **not** resolve the open experimental classification of all preparations and temperature steps supporting simultaneous thermal rejuvenation and memory in molecular or colloidal structural glasses, nor does it provide large-$N$, COM-removed WCA/soft-sphere rejuvenation simulations near jamming with $t_w > 0$, structural-order verification, matched waiting-time aging curves, and displacement-PDF / susceptibility measurements.

## Files

- `proof.md` — Complete proofs of Theorems 1–4, model regularity verification, full 768-trajectory audit (revision-1 qualifications), limitations, and verified bibliography (12 Crossref DOIs + 1 arXiv-only preprint).
- `data/raw/*.json.xz` — Lossless LZMA-compressed original per-replica time series for all six ensembles (`results_0..3.json.xz`, `results_240k_s0..1.json.xz`; 768 trajectories, 512 unique seeds; `6.788 MB` total).
- `sim/solve.cpp`, `sim/diag_com.cpp`, `sim/README.md` — Exact standalone C++17 simulation and 2-seed COM-subtracted diagnostic sources with compile/run commands.
- `audited_data.json.gz` — Summary statistics, SHA-256 digests of the raw ensembles, bootstrap CIs, harmonic fits, mismatch tables, and 2-seed COM-removed diagnostic table (cross-checked directly against `data/raw/*.json.xz`).
- `verify.py` — Standalone verifier using `python-flint` (`arb`, 80-digit midpoint–radius interval arithmetic), `numpy`, and `scipy`; directly recomputes all six ensembles from `data/raw/*.json.xz` and supports `--tamper-test` (`7/7`).
- `verify.sh` — Portable POSIX wrapper executing `verify.py`.
- `check_output.txt` — Exact byte-identical stdout of `sh verify.sh`.
- `log.md` — Reproducible verification and audit log.
- `candidate.json` — Structured submission metadata.

## Reproducing Verification

```sh
chmod +x verify.sh
sh verify.sh
python3 -B verify.py --tamper-test
```

`sh verify.sh` exits `0`, emits byte-identical output to `check_output.txt`, and terminates with `SUMMARY_JSON {..., "status": "PASS"}`.

## Reproduction and provenance

Run `sh verify.sh` in this directory. The recorded output is in [check_output.txt](check_output.txt). The derivation is in [proof.md](proof.md) and the research summary in [log.md](log.md).

[Timestamped research trajectory](trace/events.jsonl) includes the recoverable research tool calls, their outputs and final verification. Each row is one pair. Timestamps are in UTC. Earlier screening results need not be part of the proof. Event names beginning with A refer to Antigravity and C to Codex. The last row records a fresh run of the packaged check. Failed attempts are retained where logged. The source harness may have truncated output. External works may be represented by their locators. Private conversation, internal reasoning, unrelated operations, local identifiers and access details are excluded or redacted. Historical commands depend on session state and should not be executed.

Original text and data are offered under CC BY 4.0 and original code under Apache-2.0. External sources remain subject to their own terms.
