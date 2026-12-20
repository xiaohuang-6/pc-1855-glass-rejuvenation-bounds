# PC-001855: Conditions and mechanisms for thermal rejuvenation and memory in aging structural glasses (`partial_result`)

## Overview

This contribution provides four certified analytical results plus a complete, reproducible audit of 6 simulation ensembles (768 trajectories, 512 unique seeds) of the 3D polydisperse, non-additive, $C^2$-smoothed $r^{-12}$ soft-sphere glass former (Ninarello, Berthier, and Coslovich, 2017):

1. **Theorem 1 (COM-drift corruption of raw $F_s(k,t)$):** Exact orthogonal MSD decomposition, universal one-step variance bound $D_{\mathrm{CM}}^{(1\text{-step})} \le \delta^2/(24N)$, exact continuum overdamped Langevin law $D_{\mathrm{CM}} = \mu T / N$ independent of $\tau_\alpha$, exact Fubini sphere-average factorization $\mathbb{E}_{\mathrm{CM}}[F_s^{\mathrm{raw}}(k,t)] = e^{-k^2 D_{\mathrm{CM}} t} F_s^{\mathrm{rel}}(k,t)$, uncontaminated window bound, and global $\operatorname{sinc}$ negativity minimum $\in [-0.217234, -0.217233]$ with asymptotic negative-sign probability $1/2$.
2. **Theorem 2 ($t_w = 0$ harmonic initial-temperature mismatch & Jensen bound):** Exact zero-free-parameter Ornstein–Uhlenbeck ratios $R_{\mathrm{ret}} \in (0, (T_1 - T_2)/(2T_1))$ and $\operatorname{sgn}(R_{\mathrm{cool}}) = \operatorname{sgn}(T_{\mathrm{prep}} - T_1)$ with $|R_{\mathrm{cool}}| < |T_{\mathrm{prep}} - T_1|/(T_{\mathrm{prep}} + T_2)$, proving that $t_w = 0$ thermal-jump protocols inevitably create spurious "memory" and (for $T_{\mathrm{prep}} < T_1$) spurious "rejuvenation" inside a trivial harmonic well; plus the exact polydisperse Jensen inequality $F_s(\sqrt{\alpha}\,k) \ge F_s(k)^\alpha$.
3. **Theorem 3 (No-rejuvenation & memory-by-freezing in single-level trap models):** Exact single-crossing Duhamel proof that for **every** non-degenerate probability measure $\rho$ on $[0,\infty)$, every $T_1, T_2 > 0$, every $t_1 > 0$, $t_2 \ge 0$, and $\tau > 0$, aging at $T_1$ strictly suppresses the subsequent hopping rate ($\Gamma_{\mathrm{cyc}} < \Gamma_{\mathrm{fresh}}$), strictly slows the two-time no-hop correlation ($C_{\mathrm{cyc}} > C_{\mathrm{fresh}}$), induces first-order stochastic dominance toward deeper traps ($F_{\mathrm{cyc}} \le F_{\mathrm{fresh}}$), and satisfies the unconditional memory-by-freezing bound $\|P_{\mathrm{cyc},t_2} - P_{T_1,t_1}\|_{\mathrm{TV}} \le 1 - e^{-\Gamma_{\mathrm{cyc}}(0)t_2}$.
4. **Theorem 4 (Two-scale separation bounds & scalar domain-growth obstruction):** Exact Arrhenius timescale-separation upper bounds on $T_2/T_1$ and $B_2/B_1$, exact single-wavevector resolution window for $\ell_2/\ell_1$ in $F_s(k)$, and scalar ODE monotonicity obstruction for single-length RFOT mosaic / frustration-limited domain coarsening.
5. **Dataset Audit (768 trajectories):** Demonstrates quantitatively that apparent long-time $F_s^{\mathrm{raw}}$ decay is pure $O(1/N)$ center-of-mass diffusion ($s_{125}/s_{216} = 2.050\ [1.542, 2.767]$ and $1.997\ [1.519, 2.722]$ vs. $1.728$; $s_{14}/s_7 \in [3.879, 4.109]$ vs. $4.000$; 95.1%–96.5% of $\Delta_{\mathrm{raw}}$ in 2-seed COM-removed reproductions), short-time protocol gaps match Theorem 2's $t_w = 0$ mismatch ratios, the two extended runs ($235{,}348$ sweeps/stage) probe harmonically frozen basins ($C_V^{\mathrm{harm}} \approx 1.43\text{--}1.44$), and the two quenched short runs (`T_prep = 0.115, 0.140`) exhibit cumulative energy aging without rejuvenation ($z = +11.09$ in `T_prep = 0.140`).

## Honest Scope

This is a **`partial_result`**. It does **not** resolve the open experimental classification of all preparations and temperature steps supporting simultaneous thermal rejuvenation and memory in molecular or colloidal structural glasses, nor does it provide large-$N$, COM-removed WCA/soft-sphere rejuvenation simulations near jamming with $t_w > 0$ and displacement-PDF / susceptibility measurements.

## Files

- `proof.md` — Complete proofs of Theorems 1–4, model verification, full 768-trajectory audit, limitations, and verified bibliography (12 Crossref DOIs + 1 arXiv-only preprint).
- `audited_data.json.gz` — Scrubbed sufficient statistics, SHA-256 digests of raw ensembles, bootstrap CIs, harmonic fits, mismatch tables, and 2-seed COM-removed diagnostic table.
- `verify.py` — Standalone verifier using `python-flint` (`arb`, 80-digit midpoint–radius interval arithmetic), `numpy`, and `scipy`; supports `--tamper-test`.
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
