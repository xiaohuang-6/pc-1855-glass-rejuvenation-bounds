# Analytical Obstructions, Artifact Bounds, and Dataset Audit for Thermal Rejuvenation and Memory in Aging Structural Glasses (PC-001855)

> **Scope (`partial_result`).** This note does **not** resolve the full open question of establishing exact experimental preparations and temperature steps for simultaneous thermal rejuvenation and memory in molecular and colloidal glasses. Instead, it establishes:
>
> 1. **Theorem 1** — Exact center-of-mass (COM) drift variance scaling, asymptotic sphere-average factorization of the raw self-intermediate scattering function $F_s^{\mathrm{raw}}(k,t)$, uncontaminated time-window bound, and single-replica negativity limit for translation-invariant finite-$N$ Metropolis dynamics without COM removal.
> 2. **Theorem 2** — Exact harmonic-cage initial-temperature mismatch identity (zero free parameters), finite-time mode-relaxation bound, polydisperse Jensen inequality $F_s(\sqrt{\alpha}\,k) \ge F_s(k)^\alpha$, and spurious memory/rejuvenation sign-reversal corollary for $t_w = 0$ thermal-jump protocols.
> 3. **Theorem 3** — Exact no-rejuvenation and memory-by-freezing theorem for single-level (non-hierarchical) Bouchaud trap models with arbitrary non-degenerate trap-depth measure $\rho$ on $[0,\infty)$ and Arrhenius escape rates.
> 4. **Theorem 4** — Exact two-scale Arrhenius timescale-separation and single-wavevector resolution bounds for simultaneous $\varepsilon$-rejuvenation and $\delta$-memory, contrasted with a scalar single-length domain-growth obstruction (RFOT mosaic / FLD phenomenology).
> 5. **Section 5** — Complete reproducible audit of 6 simulation ensembles (768 trajectories, 512 unique seeds) of the 3D polydisperse soft-sphere model, showing with outward-rounded `flint.arb` bounds that apparent long-time $F_s$ decays and short-time protocol gaps are quantitatively explained by Theorems 1–2, that the two extended runs probe harmonically frozen basins ($C_V^{\mathrm{harm}} \approx 1.43\text{--}1.44$), and that the two higher-$T_{\mathrm{prep}}$ short runs exhibit cumulative energy aging without rejuvenation.

All cited numerical intervals are certified outward using `flint.arb` (80-digit midpoint–radius ball arithmetic, converted via exact `mid_rad_10exp()` and outward `Decimal` `ROUND_FLOOR`/`ROUND_CEILING` rounding with `arb(str(lo)) <= x <= arb(str(hi))`) in `verify.py`, except explicitly labeled empirical ensemble means, standard errors, and bootstrap confidence intervals computed from `audited_data.json.gz`.

---

## 1. Model Regularity and Exact Potential Verification

The audited solver simulates $N = side^3$ particles ($side \in \{5, 6\}$, so $N \in \{125, 216\}$, box size $L = side$, number density $\rho = N/L^3 = 1$) interacting via the continuously polydisperse, non-additive, $C^2$-smoothed inverse-twelfth-power soft-sphere potential of Ninarello, Berthier, and Coslovich (2017) [3]:

- **Size distribution.** Raw diameters follow the inverse-cubic distribution $P(\sigma) = A/\sigma^3$ on $[\sigma_{\min}, \sigma_{\max}]$ with $r := \sigma_{\min}/\sigma_{\max} = 0.45 = 9/20$. Normalization gives $A = 2\sigma_{\min}^2/(1 - r^2)$, $\langle\sigma\rangle = 2\sigma_{\min}/(1+r)$, and $\langle\sigma^2\rangle = 2\sigma_{\min}^2 \ln(1/r)/(1-r^2)$. Normalizing $\langle\sigma\rangle = 1$ yields the exact continuum bounds and polydispersity:
  $$\sigma_{\min} = \frac{1+r}{2} = \frac{29}{40} = 0.725, \qquad \sigma_{\max} = \frac{1+r}{2r} = \frac{29}{18} \in [1.611111, 1.611112],$$
  $$\delta = \sqrt{\frac{(1+r)\ln(1/r)}{2(1-r)} - 1} = \sqrt{\frac{29}{22}\ln\frac{20}{9} - 1} \in [0.229299, 0.229300].$$
  The midpoint-quantile discrete grids in the solver yield $\delta = 0.229278$ ($N=125$, $\sigma \in [0.726165, 1.598581]$) and $\delta = 0.229292$ ($N=216$, $\sigma \in [0.725672, 1.603821]$), matching the continuum value to $10^{-4}$.

- **Non-additive cross diameter and cutoff margin.** With $\epsilon = 1/5$,
  $$\sigma(u, v) = \frac{u+v}{2}\bigl(1 - \tfrac{1}{5}|u-v|\bigr).$$
  For $u \ge v$ in $[29/40, 29/18]$, we have $\sigma(u,v) = \frac{u+v}{2} - \frac{u^2 - v^2}{10}$, so $\partial_u \sigma(u,v) = \frac{1}{2} - \frac{u}{5} > 0$ (as $u \le 29/18 < 5/2$) and $\partial_v \sigma(u,v) = \frac{1}{2} + \frac{v}{5} > 0$ identically. By symmetry, $\sigma(u,v)$ is strictly increasing in both arguments on $(0, 5/2)^2$. Hence
  $$\max_{u,v \in [29/40, 29/18]} \sigma(u,v) = \frac{29}{18}, \qquad \max r_c = \frac{5}{4}\cdot\frac{29}{18} = \frac{145}{72}, \qquad \max r_c^2 = \frac{21025}{5184} \in [4.055748, 4.055749].$$
  Both the solver's early-exit distance check $r^2 \ge 6$ and the minimum-image half-box bound $(L/2)^2 \ge 25/4 = 6.25$ strictly exceed $\max r_c^2 = 4.055749$, so zero pair interactions are spuriously truncated.

- **Exact $C^2$ smoothing and strict repulsion.** Letting $s = (r_{ij}/\sigma_{ij})^2$, $c = (5/4)^2 = 25/16$, and $z = s/c$, the solver evaluates
  $$v(s) = s^{-6} - c^{-6}(28 - 48z + 21z^2) = c^{-6}\,g(z), \qquad g(z) := z^{-6} - (28 - 48z + 21z^2).$$
  Direct evaluation gives $g(1) = 1 - (28 - 48 + 21) = 0$, $g'(1) = -6 - (-48 + 42) = 0$, and $g''(1) = 42 - 42 = 0$. Since $r \mapsto (r/\sigma_{ij})^2$ is $C^\infty$ for $r > 0$, $v(r)$ is $C^2$ at $r = 1.25\sigma_{ij}$ (matching Eq. (3) of Ref. [3] with $c_0 = -28c^{-6}$, $c_2 = 48c^{-7}$, $c_4 = -21c^{-8}$). Moreover, for all $z \in (0, 1)$, $g''(z) = 42(z^{-8} - 1) > 0$; combined with $g(1) = g'(1) = 0$, this implies $g'(z) < 0$ and $g(z) > 0$ on $(0, 1)$, so $v$ is strictly positive and purely repulsive.

- **Protocol and literature regime.** Preparation uses 8,000 swap-MC annealing sweeps ($p_{\mathrm{swap}} = 0.25$) from $T = 0.5$ to $T_{\mathrm{prep}} \in \{0.065, 0.090, 0.115, 0.140\}$, followed by 12,000 hold sweeps at $T_{\mathrm{prep}}$. Aging runs use pure single-particle Metropolis moves ($p_{\mathrm{swap}} = 0$, cubic proposal box $[-\delta/2, \delta/2]^3$ with $\delta = 0.12$, unwrapped coordinates, no COM removal) across three stages of equal duration ($t_{\mathrm{end}} = 25{,}268$ sweeps in the four short runs; $t_{\mathrm{end}} = 235{,}348$ sweeps in the two extended runs at $T_{\mathrm{prep}} \in \{0.065, 0.090\}$):
  - `alg = 0` (cycle): $T_1 \to T_2 \to T_1$,
  - `alg = 1` (isothermal $T_1$): $T_1 \to T_1 \to T_1$,
  - `alg = 2` (isothermal $T_2$): $T_2 \to T_2 \to T_2$,
  with $T_1 = 0.085$ and $T_2 \in \{0.045, 0.055, 0.065, 0.075\}$.
  Every stage resets its displacement reference to the configuration `start` at the exact instant of the temperature switch ($t_w = 0$). In contrast to the WCA model near jamming ($\varphi = 0.85 \gtrsim \varphi_J \approx 0.78$, $T_1 = 0.0353$, $T_2 = 0.0005$, $T_2/T_1 = 0.01416$) where Scalliet and Berthier [2] observed rejuvenation and memory, the audited $n = 12, \epsilon = 0.2, \rho = 1.0$ model has $T_{\mathrm{MCT}} = 0.104$ [3] and exhibits no sharp Gardner transition in $d = 3$ [4], while $T_2/T_1 \in [0.5294, 0.8824]$. Note also that NBC (2017) [3] explicitly warns of crystallization under swap MC for $\epsilon = 0.2$; the audited solver stores neither structure factors nor bond-orientational order parameters.

---

## 2. Theorem 1 — Center-of-Mass Drift Corruption of Raw $F_s(k,t)$

Consider $N \ge 2$ particles in $\mathbb{R}^d$ ($d \ge 1$) with a translation-invariant pair potential $U(\{\mathbf{r}_i\})$ evaluated under minimum-image periodic boundary conditions on $(\mathbb{R}/L\mathbb{Z})^d$, evolved in unwrapped coordinates $\mathbf{r}_i(t) \in \mathbb{R}^d$ by independent single-particle Metropolis moves $\mathbf{r}_i \mapsto \mathbf{r}_i + \mathbf{u}$ with $\mathbf{u} \sim \operatorname{Unif}[-\delta/2, \delta/2]^d$ and no COM constraint. Define $\mathbf{R}_{\mathrm{CM}}(t) := N^{-1}\sum_{i=1}^N \mathbf{r}_i(t)$, $\mathbf{s}_i(t) := \mathbf{r}_i(t) - \mathbf{R}_{\mathrm{CM}}(t)$, $\Delta\mathbf{r}_i(t) := \mathbf{r}_i(t_0+t) - \mathbf{r}_i(t_0)$, $\Delta\mathbf{R}_{\mathrm{CM}}(t) := \mathbf{R}_{\mathrm{CM}}(t_0+t) - \mathbf{R}_{\mathrm{CM}}(t_0)$, and $\Delta\mathbf{s}_i(t) := \mathbf{s}_i(t_0+t) - \mathbf{s}_i(t_0)$.

**Theorem 1.**
1. *(Exact orthogonal MSD decomposition.)* Deterministically, for every trajectory and every $(t_0, t)$,
   $$\Delta_{\mathrm{raw}}(t) := \frac{1}{N}\sum_{i=1}^N |\Delta\mathbf{r}_i(t)|^2 = \Delta_{\mathrm{rel}}(t) + |\Delta\mathbf{R}_{\mathrm{CM}}(t)|^2, \qquad \Delta_{\mathrm{rel}}(t) := \frac{1}{N}\sum_{i=1}^N |\Delta\mathbf{s}_i(t)|^2.$$
2. *(Variance scaling and continuum Langevin exactness.)* Averaging over the $N$ proposal slots of a single sweep, the one-step COM diffusion coefficient satisfies the universal bound
   $$D_{\mathrm{CM}}^{(1\text{-step})} := \frac{1}{2d}\sum_{m=1}^N \mathbb{E}\!\left[|\Delta\mathbf{R}_{\mathrm{CM}}^{(m)}|^2\right] = \frac{1}{2dN}\,\overline{\mathbb{E}\!\left[|\mathbf{u}|^2 a(\mathbf{s}, i, \mathbf{u})\right]} \le \frac{\delta^2}{24N},$$
   where $a(\mathbf{s}, i, \mathbf{u}) \in [0,1]$ is the Metropolis acceptance probability and the overbar averages over the $N$ proposal slots of the sweep (allowing non-stationary aging states). In the continuum overdamped Langevin limit ($\delta \to 0$, sweep time mapped via $\Delta t = \delta^2/(24\mu T)$, mobility $\mu > 0$, so $2\mu T\Delta t = \mathbb{E}[u_1^2] = \delta^2/12$), Newton's third law $\sum_{i=1}^N \nabla_i U = \mathbf{0}$ yields exact free Brownian diffusion of $\mathbf{R}_{\mathrm{CM}}$ independent of the structural relaxation time $\tau_\alpha$ (including $\tau_\alpha = \infty$):
   $$\mathbf{R}_{\mathrm{CM}}(t_0+t) - \mathbf{R}_{\mathrm{CM}}(t_0) \sim \mathcal{N}\!\left(\mathbf{0},\, 2 D_{\mathrm{CM}} t\, I_d\right), \qquad D_{\mathrm{CM}} = \frac{\mu T}{N} = \frac{D_0}{N}.$$
3. *(Exact sphere-average factorization in $d = 3$.)* Define the isotropic self-intermediate scattering function $F_s^{\mathrm{raw}}(k,t) := N^{-1}\sum_{i=1}^N \operatorname{sinc}(k|\Delta\mathbf{r}_i(t)|)$ with $\operatorname{sinc}(x) := (\sin x)/x$ ($\operatorname{sinc}(0)=1$), and analogously $F_s^{\mathrm{rel}}(k,t)$ using $\Delta\mathbf{s}_i(t)$. Whenever $\Delta\mathbf{R}_{\mathrm{CM}}(t) \sim \mathcal{N}(\mathbf{0}, 2D_{\mathrm{CM}} t\,I_3)$ is independent of $\{\Delta\mathbf{s}_i(t)\}$ (with **no** Gaussian or small-displacement assumption on $\Delta\mathbf{s}_i$),
   $$\mathbb{E}_{\mathrm{CM}}\!\left[F_s^{\mathrm{raw}}(k,t)\right] = e^{-k^2 D_{\mathrm{CM}} t}\,F_s^{\mathrm{rel}}(k,t).$$
   Consequently:
   - *(Scaling laws)* The COM-induced exponential decay rate $\Gamma_{\mathrm{CM}}(k, N) = k^2 D_0 / N$ obeys $\Gamma_{\mathrm{CM}}(2k, N)/\Gamma_{\mathrm{CM}}(k, N) = 4$ and $\Gamma_{\mathrm{CM}}(k, N_1)/\Gamma_{\mathrm{CM}}(k, N_2) = N_2/N_1$.
   - *(Uncontaminated window)* Keeping the multiplicative COM attenuation $e^{-k^2 D_{\mathrm{CM}} t} \ge 1 - \eta$ for $\eta \in (0, 1)$ requires
     $$t \le t_{\max}(\eta; k, N) := \frac{N}{k^2 (N D_{\mathrm{CM}})}\ln\frac{1}{1-\eta}.$$
   - *(Single-replica negativity)* For an arrested cage ($\Delta\mathbf{s}_i \equiv \mathbf{0}$), $F_s^{\mathrm{raw}}(k,t) = \operatorname{sinc}(k|\Delta\mathbf{R}_{\mathrm{CM}}(t)|)$ attains the global minimum $\min_{x>0}\operatorname{sinc}(x) \in [-0.217234, -0.217233]$ (at $x \in [4.493409, 4.493410]$), and for $Y = |\Delta\mathbf{R}_{\mathrm{CM}}|/\sigma_{\mathrm{CM}} \sim \chi_3$ with $s = k\sigma_{\mathrm{CM}} \to \infty$, $\mathbb{P}\!\left(F_s^{\mathrm{raw}}(k,t) < 0\right) \to \frac{1}{2}$.

**Proof.**
*(1)* Write $\Delta\mathbf{r}_i = \Delta\mathbf{s}_i + \Delta\mathbf{R}_{\mathrm{CM}}$. Expanding $|\Delta\mathbf{s}_i + \Delta\mathbf{R}_{\mathrm{CM}}|^2$ and averaging over $i$, the cross term $2\Delta\mathbf{R}_{\mathrm{CM}}\cdot N^{-1}\sum_{i=1}^N \Delta\mathbf{s}_i$ vanishes identically because $\sum_{i=1}^N \Delta\mathbf{s}_i = \mathbf{0}$.

*(2)* Each accepted proposal of magnitude $\mathbf{u}$ shifts $\mathbf{R}_{\mathrm{CM}}$ by $\mathbf{u}/N$. Summing the $N$ proposal slots of a sweep (with slot-averaged expectation denoted by the overbar, which accommodates non-stationary aging distributions) yields $\sum_{m=1}^N \mathbb{E}[|\Delta\mathbf{R}_{\mathrm{CM}}^{(m)}|^2] = N \cdot N^{-2}\,\overline{\mathbb{E}[|\mathbf{u}|^2 a(\mathbf{s}, i, \mathbf{u})]}$. Since $\mathbb{E}[|\mathbf{u}|^2] = d\delta^2/12$ and $0 \le a \le 1$, dividing by $2d$ gives $D_{\mathrm{CM}}^{(1\text{-step})} \le \delta^2/(24N)$. (By translation invariance, $a(\mathbf{s}, i, \mathbf{u})$ depends only on the relative coordinates $\mathbf{s}$.) In the overdamped Langevin system $d\mathbf{r}_i = -\mu\nabla_i U\,dt + \sqrt{2\mu T}\,d\mathbf{W}_i$ with independent standard $d$-dimensional Brownian motions $\mathbf{W}_i$, averaging over $i$ cancels the internal force $\sum_i \nabla_i U = \mathbf{0}$, leaving $d\mathbf{R}_{\mathrm{CM}} = \sqrt{2\mu T/N}\,d\mathbf{W}_{\mathrm{CM}}$ where $\mathbf{W}_{\mathrm{CM}} = N^{-1/2}\sum_i \mathbf{W}_i$ is a standard $d$-dimensional Brownian motion. Thus $\mathbf{R}_{\mathrm{CM}}(t_0+t) - \mathbf{R}_{\mathrm{CM}}(t_0) \sim \mathcal{N}(\mathbf{0}, (2\mu T/N)t\,I_d)$ exactly (with $D_{\mathrm{CM}}\Delta t = (\mu T/N)\cdot\delta^2/(24\mu T) = \delta^2/(24N)$ per sweep), decoupled from $\mathbf{s}(t)$ at all times and for any potential $U$ (including glasses with arbitrarily large barriers).

*(3)* By the exact uniform sphere-average identity in $\mathbb{R}^3$, $\operatorname{sinc}(k|\mathbf{v}|) = \int_{\mathbb{S}^2} e^{ik\hat{\mathbf{q}}\cdot\mathbf{v}}\,d\sigma(\hat{\mathbf{q}})$, where $\sigma$ is the normalized surface measure on $\mathbb{S}^2$. Since $|e^{ik\hat{\mathbf{q}}\cdot\mathbf{v}}| = 1$, Fubini's theorem applies:
$$\mathbb{E}_{\mathrm{CM}}\!\left[\operatorname{sinc}(k|\Delta\mathbf{s}_i + \Delta\mathbf{R}_{\mathrm{CM}}|)\right] = \int_{\mathbb{S}^2} e^{ik\hat{\mathbf{q}}\cdot\Delta\mathbf{s}_i}\,\mathbb{E}_{\mathrm{CM}}\!\left[e^{ik\hat{\mathbf{q}}\cdot\Delta\mathbf{R}_{\mathrm{CM}}}\right] d\sigma(\hat{\mathbf{q}}).$$
Since $\hat{\mathbf{q}}\cdot\Delta\mathbf{R}_{\mathrm{CM}} \sim \mathcal{N}(0, 2D_{\mathrm{CM}} t)$ for every unit vector $\hat{\mathbf{q}} \in \mathbb{S}^2$, its characteristic function equals $e^{-\frac{1}{2}k^2(2D_{\mathrm{CM}}t)} = e^{-k^2 D_{\mathrm{CM}} t}$ independent of $\hat{\mathbf{q}}$ and pulls out of the integral. Averaging over $i$ yields $e^{-k^2 D_{\mathrm{CM}} t} F_s^{\mathrm{rel}}(k,t)$. The scaling ratios and window bound follow immediately. For the negativity limit, write $\mathbf{1}_{\operatorname{sinc}(sy) < 0} = \frac{1}{2} + g(sy)$ where $g(u) := \mathbf{1}_{\sin u < 0} - \frac{1}{2}$ is bounded, $2\pi$-periodic, and has zero mean over $[0, 2\pi]$. Because the $\chi_3$ density $f(y) = \sqrt{2/\pi}\,y^2 e^{-y^2/2}$ lies in $L^1(0,\infty)$, the Riemann–Lebesgue lemma yields $\int_0^\infty g(sy)f(y)\,dy \to 0$ as $s \to \infty$, so $\mathbb{P}(\operatorname{sinc}(sY) < 0) \to \frac{1}{2}$. The global minimum of $\operatorname{sinc}(x)$ on $(0,\infty)$ is attained at the smallest positive root of $\tan x = x$ (where $\operatorname{sinc}(x) = \cos x$), certified on $x \in [4.493409, 4.493410]$ as $\cos x \in [-0.217234, -0.217233]$. $\square$

*Numerical consequence.* For $\delta = 0.12$, the free-particle bound gives $N D_0 = \delta^2/24 = 6.00\times 10^{-4}$ sweeps$^{-1}$. With the measured acceptance rate $p_{\mathrm{acc}} \approx 0.410$ at $T_1 = 0.085$, $p_{\mathrm{acc}} N D_0 \approx 2.46\times 10^{-4}$ sweeps$^{-1}$, slightly above the ensemble-measured $N D_{\mathrm{CM}} \in [1.69, 2.14]\times 10^{-4}$ sweeps$^{-1}$ (reduction from steep repulsive rejections of large $|\mathbf{u}|$). Taking $N D_{\mathrm{CM}} = 2.0\times 10^{-4}$, keeping COM bias below $\eta = 0.05$ at $k = 7$ requires $t \le 654$ sweeps ($N=125$, certified `[654.251, 654.252]`) or $t \le 1{,}130$ sweeps ($N=216$, certified `[1130.546, 1130.547]`), and at $k = 14$ requires $t \le 163$ sweeps ($N=125$, certified `[163.562, 163.563]`) or $t \le 282$ sweeps ($N=216$, certified `[282.636, 282.637]`) — **22× to 1,440× shorter** than $t_{\mathrm{end}} = 25{,}268$ and $235{,}348$!

*Remark.* For finite $\delta > 0$, the exact asymptotic $D_{\mathrm{CM}}$ differs from $D_{\mathrm{CM}}^{(1\text{-step})}$ by a Green–Kubo velocity-autocorrelation correction, which vanishes as $\delta \to 0$; Part (2) makes no unproven finite-$\delta$ equality claim.

---

## 3. Theorem 2 — Harmonic $t_w = 0$ Initial-Temperature Mismatch and Polydisperse Jensen Bound

Suppose a glass remains trapped inside a single harmonic basin $U(\mathbf{r}) = E_0 + \frac{1}{2}(\mathbf{s} - \mathbf{s}^0)^\top H (\mathbf{s} - \mathbf{s}^0)$, where the Hessian $H$ restricted to the $(N-1)d$-dimensional translation-free subspace is symmetric positive definite with eigenvalues $\{\lambda_\alpha\}_{\alpha=1}^{(N-1)d}$ ($\lambda_\alpha > 0$) and orthonormal eigenmodes $\{\mathbf{e}_\alpha\}$. Let $\mathbf{q}_\alpha(t) := \mathbf{e}_\alpha^\top(\mathbf{s}(t) - \mathbf{s}^0)$ evolve under overdamped Langevin dynamics $d\mathbf{q}_\alpha = -\mu\lambda_\alpha \mathbf{q}_\alpha\,dt + \sqrt{2\mu T_{\mathrm{run}}}\,dW_{\alpha,t}$ at temperature $T_{\mathrm{run}} > 0$ from an initial state drawn independently from Boltzmann equilibrium at $T_{\mathrm{init}} > 0$ (i.e., $q_\alpha(0) \sim \mathcal{N}(0, T_{\mathrm{init}}/\lambda_\alpha)$), measured with zero waiting time ($t_w = 0$).

**Theorem 2.**
1. *(Exact non-stationary harmonic MSD and zero-free-parameter ratios.)* Writing $r_\alpha(t) := e^{-\mu\lambda_\alpha t} \in (0, 1)$, for every $t > 0$:
   $$\Delta_{\mathrm{rel}}(T_{\mathrm{init}}\to T_{\mathrm{run}}; t) = \frac{1}{N}\sum_{\alpha=1}^{(N-1)d}\frac{(1-r_\alpha(t))^2 T_{\mathrm{init}} + (1-r_\alpha(t)^2) T_{\mathrm{run}}}{\lambda_\alpha}.$$
   Defining the spectral relaxation factor
   $$\theta(t) := \frac{\sum_\alpha \lambda_\alpha^{-1}(1-r_\alpha(t))^2}{\sum_\alpha \lambda_\alpha^{-1}(1-r_\alpha(t))} \in (0, 1), \qquad \lim_{t\to\infty}\theta(t) = 1,$$
   the relative MSD satisfies the exact identity
   $$\frac{\Delta_{\mathrm{rel}}(T_{\mathrm{init}}\to T_{\mathrm{run}}; t)}{\Delta_{\mathrm{rel}}(T_{\mathrm{run}}\to T_{\mathrm{run}}; t)} = 1 + \frac{\theta(t)}{2}\cdot\frac{T_{\mathrm{init}} - T_{\mathrm{run}}}{T_{\mathrm{run}}}.$$
   Under the Gaussian approximation $F_s^{\mathrm{raw}}(k; T_{\mathrm{init}}\to T_{\mathrm{run}}, t) = \exp\!\bigl(-\frac{k^2}{2d}[\Delta_{\mathrm{rel}}(T_{\mathrm{init}}\to T_{\mathrm{run}}; t) + 2d D_{\mathrm{CM}}(T_{\mathrm{run}})t]\bigr)$ (with any non-negative drift variance $2d D_{\mathrm{CM}}(T_{\mathrm{run}})t \ge 0$), the two protocol comparison ratios obey the **zero-free-parameter bounds**:
   - *Return-stage vs isothermal $T_1$ ($T_2 < T_1$, both running at $T_1$):*
     $$0 < R_{\mathrm{ret}}(T_1, T_2; k, t) := \frac{\ln\!\big(F_s^{\mathrm{raw}}(k; T_2\to T_1, t)/F_s^{\mathrm{raw}}(k; T_1\to T_1, t)\big)}{-\ln F_s^{\mathrm{raw}}(k; T_1\to T_1, t)} \le \theta(t)\,\frac{T_1 - T_2}{2T_1} < \frac{T_1 - T_2}{2T_1},$$
     approaching equality in the limit $t \gg \tau_{\mathrm{vib}}$ and $D_{\mathrm{CM}} t \ll \Delta_{\mathrm{rel}}$.
   - *Cycled stage 1 vs fresh stage 0 ($T_1$ vs $T_{\mathrm{prep}}$, both running at $T_2$):*
     $$R_{\mathrm{cool}}(T_{\mathrm{prep}}, T_1, T_2; k, t) := \frac{\ln\!\big(F_s^{\mathrm{raw}}(k; T_1\to T_2, t)/F_s^{\mathrm{raw}}(k; T_{\mathrm{prep}}\to T_2, t)\big)}{-\ln F_s^{\mathrm{raw}}(k; T_{\mathrm{prep}}\to T_2, t)}$$
     has the **exact sign** of $T_{\mathrm{prep}} - T_1$ and satisfies
     $$\bigl|R_{\mathrm{cool}}(T_{\mathrm{prep}}, T_1, T_2; k, t)\bigr| < \frac{|T_{\mathrm{prep}} - T_1|}{T_{\mathrm{prep}} + T_2}.$$
2. *(Sign-reversal corollary.)* Even inside a single trivial harmonic well (zero hierarchy, zero aging, zero memory encoding), a $t_w = 0$ protocol necessarily generates: (i) apparent "memory/slowing" $F_s^{\mathrm{raw}}(T_2\to T_1) > F_s^{\mathrm{raw}}(T_1\to T_1)$ whenever $T_2 < T_1$, and (ii) apparent "rejuvenation/speedup" $F_s^{\mathrm{raw}}(T_1\to T_2) < F_s^{\mathrm{raw}}(T_{\mathrm{prep}}\to T_2)$ whenever $T_{\mathrm{prep}} < T_1$ (and apparent "over-aging" whenever $T_{\mathrm{prep}} > T_1$).
3. *(Polydisperse Jensen inequality.)* If particles exhibit heterogeneous isotropic Gaussian displacement variances $\{\sigma_i^2\}_{i=1}^N$ ($\sigma_i^2 > 0$), so $F_s(k) = N^{-1}\sum_{i=1}^N e^{-k^2\sigma_i^2/2}$, then for every $\alpha > 1$,
   $$F_s(\sqrt{\alpha}\,k) \ge F_s(k)^\alpha,$$
   with strict inequality iff $\{\sigma_i^2\}$ are non-identical. In particular, $F_s(2k) \ge F_s(k)^4$, i.e. $F_s(k)^4 - F_s(2k) \le 0$.

**Proof.**
*(1)* The exact Ornstein–Uhlenbeck solution is $q_\alpha(t) = r_\alpha q_\alpha(0) + \sqrt{2\mu T_{\mathrm{run}}}\int_0^t e^{-\mu\lambda_\alpha(t-s)}\,dW_{\alpha,s}$. Since $q_\alpha(0)$ and the stochastic integral are independent and centered with variances $T_{\mathrm{init}}/\lambda_\alpha$ and $(1 - r_\alpha^2)T_{\mathrm{run}}/\lambda_\alpha$,
$$\mathbb{E}\bigl[(q_\alpha(t)-q_\alpha(0))^2\bigr] = (1-r_\alpha)^2\frac{T_{\mathrm{init}}}{\lambda_\alpha} + (1-r_\alpha^2)\frac{T_{\mathrm{run}}}{\lambda_\alpha}.$$
Summing over $\alpha$ and dividing by $N$ yields the MSD formula (using orthogonality of $\{\mathbf{e}_\alpha\}$). At $T_{\mathrm{init}} = T_{\mathrm{run}}$, the factor becomes $(1-r_\alpha)^2 + (1-r_\alpha^2) = 2(1-r_\alpha)$. Subtracting the two gives
$$\Delta_{\mathrm{rel}}(T_{\mathrm{init}}\to T_{\mathrm{run}}) - \Delta_{\mathrm{rel}}(T_{\mathrm{run}}\to T_{\mathrm{run}}) = \frac{T_{\mathrm{init}} - T_{\mathrm{run}}}{N}\sum_\alpha \frac{(1-r_\alpha)^2}{\lambda_\alpha} = \frac{\theta(t)}{2}\frac{T_{\mathrm{init}}-T_{\mathrm{run}}}{T_{\mathrm{run}}}\,\Delta_{\mathrm{rel}}(T_{\mathrm{run}}\to T_{\mathrm{run}}).$$
Since $0 < 1-r_\alpha(t) < 1$ for every finite $t > 0$, $(1-r_\alpha)^2 < 1-r_\alpha$, so $0 < \theta(t) < 1$, while $r_\alpha(t) \to 0$ implies $\theta(t) \to 1$ as $t\to\infty$. Notice that adding the common drift term $D_{\mathrm{drift}} := 2d D_{\mathrm{CM}}(T_{\mathrm{run}}) t \ge 0$ cancels in the numerator $\Delta_{\mathrm{raw}}(T_{\mathrm{run}}\to T_{\mathrm{run}}) - \Delta_{\mathrm{raw}}(T_{\mathrm{init}}\to T_{\mathrm{run}})$ and only increases the positive denominator, giving
$$R_{\mathrm{ret}} = \frac{\Delta_{\mathrm{rel}}(T_1\to T_1)}{\Delta_{\mathrm{rel}}(T_1\to T_1) + D_{\mathrm{drift}}}\cdot\theta(t)\,\frac{T_1 - T_2}{2T_1} \in \left(0,\, \theta(t)\frac{T_1 - T_2}{2T_1}\right].$$
For $R_{\mathrm{cool}}$, write $\Delta_{\mathrm{rel}}(T_{\mathrm{init}}\to T_2) = A(t)[\theta(t)T_{\mathrm{init}} + (2-\theta(t))T_2]$ with $A(t) := N^{-1}\sum_\alpha \lambda_\alpha^{-1}(1-r_\alpha(t)) > 0$. Then
$$R_{\mathrm{cool}} = \frac{A(t)\theta(t)(T_{\mathrm{prep}} - T_1)}{A(t)[\theta(t)T_{\mathrm{prep}} + (2-\theta(t))T_2] + D_{\mathrm{drift}}}.$$
Because $A(t)\theta(t) > 0$, $D_{\mathrm{drift}} \ge 0$, and $(2-\theta(t))/\theta(t) = 2/\theta(t) - 1 > 1$, the sign equals $\operatorname{sgn}(T_{\mathrm{prep}} - T_1)$ and $|R_{\mathrm{cool}}| < |T_{\mathrm{prep}} - T_1|/(T_{\mathrm{prep}} + T_2)$.

*(2)* Immediate from the strict signs of $R_{\mathrm{ret}} > 0$ and $\operatorname{sgn}(R_{\mathrm{cool}}) = \operatorname{sgn}(T_{\mathrm{prep}} - T_1)$.

*(3)* Set $x_i := e^{-k^2\sigma_i^2/2} > 0$. For $\alpha > 1$, $\phi(x) := x^\alpha$ is strictly convex on $(0,\infty)$, so Jensen's inequality gives $N^{-1}\sum_{i=1}^N x_i^\alpha \ge (N^{-1}\sum_{i=1}^N x_i)^\alpha$, i.e. $F_s(\sqrt{\alpha}\,k) \ge F_s(k)^\alpha$, with equality iff all $x_i$ (hence all $\sigma_i^2$) are equal. Setting $\alpha = 4$ gives $F_s(2k) \ge F_s(k)^4$. $\square$

---

## 4. Theorem 3 — Exact No-Rejuvenation and Memory-by-Freezing in Single-Level Trap Models

Consider Bouchaud's non-hierarchical trap model (as reviewed in Berthier and Biroli [1], Sec. V, *Off-equilibrium dynamics: Aging and rheology*, and Bouchaud [8]): let $\rho$ be any **non-degenerate** probability measure on $[0,\infty)$ (not concentrated at a single point), with Arrhenius escape rate $\lambda(E; T) := \Gamma_0 e^{-E/T} \in (0, \Gamma_0]$ ($\Gamma_0 > 0$, $k_B = 1$). The probability measure $P_t(dE) = h(E,t)\,\rho(dE)$ evolves from $P_0 = h(\cdot, 0)\rho$ by the bounded-generator master equation
$$\partial_t h(E, t) = -\lambda(E; T(t))\,h(E, t) + \Gamma(t), \qquad \Gamma(t) := \int_{[0,\infty)} \lambda(E; T(t))\,h(E, t)\,\rho(dE).$$
Compare a **cycled** trajectory quenched from $T_0 = \infty$ ($h(E,0) \equiv 1$) to $T_1 > 0$ for duration $t_1 > 0$ and then switched to $T_2 > 0$ for duration $t_2 \ge 0$, denoted $(h_{\mathrm{cyc}}, \Gamma_{\mathrm{cyc}}, F_{\mathrm{cyc}}, C_{\mathrm{cyc}})$, against a **fresh** quench from $T_0 = \infty$ directly to $T_2$ for duration $t_2$, denoted $(h_{\mathrm{fresh}}, \Gamma_{\mathrm{fresh}}, F_{\mathrm{fresh}}, C_{\mathrm{fresh}})$. Here $F(E_0, t_2) := P_{t_2}([0, E_0])$ is the trap-depth CDF and $C(t_2, t_2+\tau) := \int_{[0,\infty)} e^{-\lambda(E; T_2)\tau}\,P_{t_2}(dE)$ is the two-time no-hop correlation function.

**Theorem 3.** *For every non-degenerate probability measure $\rho$ on $[0,\infty)$, every $T_1, T_2 > 0$, every $t_1 > 0$, every $t_2 \ge 0$, and every $\tau > 0$:*
1. *(Strict no-rejuvenation in hopping rate.)* $\Gamma_{\mathrm{cyc}}(t_2) < \Gamma_{\mathrm{fresh}}(t_2)$.
2. *(First-order stochastic dominance.)* $F_{\mathrm{cyc}}(E_0, t_2) \le F_{\mathrm{fresh}}(E_0, t_2)$ for all $E_0 \ge 0$ (strict whenever $0 < F_{\mathrm{fresh}}(E_0, t_2) < 1$).
3. *(Strict no-rejuvenation in two-time correlation.)* $C_{\mathrm{cyc}}(t_2, t_2+\tau) > C_{\mathrm{fresh}}(t_2, t_2+\tau)$.
4. *(Deeper occupied traps.)* If $\int E\,\rho(dE) < \infty$, then $\int E\,P_{\mathrm{cyc}, t_2}(dE) > \int E\,P_{\mathrm{fresh}, t_2}(dE)$.
5. *(Unconditional memory-by-freezing bound.)* Writing $P_{T_1, t_1}$ for the state reached at the end of stage 0,
   $$\bigl\|P_{\mathrm{cyc}, t_2} - P_{T_1, t_1}\bigr\|_{\mathrm{TV}} \le 1 - \exp\!\bigl(-\Gamma_{\mathrm{cyc}}(0)\,t_2\bigr) \le \Gamma_{\mathrm{cyc}}(0)\,t_2.$$

**Proof.**
Since $0 < \lambda(E; T) \le \Gamma_0$ is uniformly bounded, the master operator is bounded in $L^1(\rho)$, ensuring existence, uniqueness, positivity, mass conservation $\int h(E,t)\,\rho(dE) = 1$, and continuity of $\Gamma(t)$ on $[0,\infty)$.

*Step 1 (Stage 0 produces strict MLR dominance).* Writing $\lambda_1(E) := \lambda(E; T_1)$ and $\lambda_2(E) := \lambda(E; T_2)$, Duhamel's formula on $[0, t_1]$ with $h_1(E,0) \equiv 1$ gives
$$h_1(E, t_1) = e^{-\lambda_1(E) t_1} + \int_0^{t_1} e^{-\lambda_1(E)(t_1-s)}\,\Gamma_1(s)\,ds.$$
Since $\Gamma_1(s) > 0$ for all $s \in [0, t_1]$ (as $\lambda_1 > 0$ everywhere and $P_{T_1,s}$ is a probability measure) and $E \mapsto e^{-\lambda_1(E) u}$ is strictly increasing on $[0,\infty)$ for every $u > 0$, the function $E \mapsto h_1(E, t_1)$ is **strictly increasing** on $[0,\infty)$.

*Step 2 (Single-crossing lemma).* Let $f : [0,\infty) \to \mathbb{R}$ be any strictly increasing function with $\int f\,\rho = 0$. Because $\rho$ is non-degenerate, $f$ cannot vanish $\rho$-a.e. and cannot be one-signed on $\operatorname{supp}(\rho)$. Therefore both $\{E \ge 0 : f(E) < 0\}$ and $\{E \ge 0 : f(E) > 0\}$ carry strictly positive $\rho$-measure, and $E_c := \sup\{E \ge 0 : f(E) \le 0\} \in [0,\infty)$ satisfies $f(E) < 0$ for all $E < E_c$ and $f(E) > 0$ for all $E > E_c$. For any strictly decreasing bounded measurable function $\phi$,
$$\int_{[0,\infty)} \phi(E)\,f(E)\,\rho(dE) = \int_{[0,\infty)} \bigl(\phi(E) - \phi(E_c)\bigr)\,f(E)\,\rho(dE) < 0,$$
because the integrand is strictly negative at every $E \ne E_c$ and equals $0$ at $E = E_c$, while at least one of $\{E < E_c\}$ and $\{E > E_c\}$ (in fact both if $f(E_c)=0$) carries strictly positive $\rho$-measure. The same inequality holds with $\le 0$ for any non-increasing $\phi$ (strict whenever $\phi(E) \ne \phi(E_c)$ on a positive-$\rho$ subset of $\{E \ne E_c\}$). Multiplying $f(E)$ by a strictly positive weight $w(E) = e^{-\lambda_2(E)t}$ leaves the sign of $\delta h(E) = w(E)f(E)$ identical everywhere, so the same conclusion applies to $\delta h$ whenever $\int \delta h\,\rho = 0$.

*Step 3 (Preservation of $\delta\Gamma < 0$ on $[0,\infty)$).* Set $\delta h(E,t) := h_{\mathrm{cyc}}(E,t) - h_{\mathrm{fresh}}(E,t)$ and $\delta\Gamma(t) := \Gamma_{\mathrm{cyc}}(t) - \Gamma_{\mathrm{fresh}}(t)$ during stage 1 at $T_2$. At $t = 0$, $\delta h(E,0) = h_1(E, t_1) - 1$ is strictly increasing with zero $\rho$-mean, so Step 2 with $\phi = \lambda_2$ yields $\delta\Gamma(0) < 0$. By Duhamel's formula on $[0, t]$,
$$\delta h(E,t) = e^{-\lambda_2(E)t}\bigl(h_1(E,t_1)-1\bigr) + \int_0^t e^{-\lambda_2(E)(t-s)}\,\delta\Gamma(s)\,ds.$$
Multiplying by $e^{+\lambda_2(E)t} > 0$ gives the exact identity
$$\psi_t(E) := e^{\lambda_2(E)t}\,\delta h(E,t) = \bigl(h_1(E,t_1)-1\bigr) + \int_0^t e^{\lambda_2(E)s}\,\delta\Gamma(s)\,ds.$$
Suppose for contradiction that $\{t > 0 : \delta\Gamma(t) \ge 0\}$ is nonempty, and let $t_* > 0$ be its infimum. By continuity of $\delta\Gamma$, $\delta\Gamma(t_*) = 0$ and $\delta\Gamma(s) < 0$ for all $s \in [0, t_*)$. For every $s \in (0, t_*)$, the map $E \mapsto e^{\lambda_2(E)s}$ is strictly decreasing, so multiplying by $\delta\Gamma(s) < 0$ makes $E \mapsto e^{\lambda_2(E)s}\,\delta\Gamma(s)$ strictly increasing. Integrating over $s \in (0, t_*)$ and adding the strictly increasing function $h_1(\cdot, t_1) - 1$ proves that $\psi_{t_*}(E)$ is **strictly increasing** on $[0,\infty)$. Since $\int e^{-\lambda_2(E)t_*}\psi_{t_*}(E)\,\rho(dE) = \int \delta h(E,t_*)\,\rho(dE) = 0$, Step 2 applied to $\delta h(\cdot, t_*) = e^{-\lambda_2 t_*}\psi_{t_*}$ with $\phi = \lambda_2$ yields $\delta\Gamma(t_*) < 0$, contradicting $\delta\Gamma(t_*) = 0$.

*Step 4 (Consequences 1–4).* Thus $\delta\Gamma(s) < 0$ for all $s \ge 0$, which by the exact same argument proves that $\psi_{t_2}(E)$ is strictly increasing on $[0,\infty)$ for **every** $t_2 \ge 0$. Applying Step 2 to $\delta h(\cdot, t_2) = e^{-\lambda_2 t_2}\psi_{t_2}$ with $\phi(E) = \lambda_2(E)$ (strictly decreasing), $\phi(E) = \mathbf{1}_{[0,E_0]}(E)$ (non-increasing), $\phi(E) = -e^{-\lambda_2(E)\tau}$ (strictly decreasing for $\tau > 0$), and $\phi(E) = -E$ (strictly decreasing) immediately yields (1), (2), (3), and (4) (noting for (4) that $\int E\,|\delta h|\,\rho < \infty$ when $\int E\,\rho < \infty$ since $0 \le h_{\mathrm{fresh}}(E,t) \le 1 + \Gamma_0 t$ and $0 \le h_{\mathrm{cyc}}(E,t) \le 1 + \Gamma_0(t_1 + t)$, and the integral $\int (E_c - E)\delta h\,\rho < 0$).

*Step 5 (TV memory bound).* Couple the trap trajectory starting from $P_{T_1, t_1}$ to remain at its initial trap on the no-hop event $A := \{\text{no jump in } [0, t_2]\}$. By the coupling inequality and Jensen's inequality on the convex map $x \mapsto e^{-x}$,
$$\|P_{\mathrm{cyc}, t_2} - P_{T_1, t_1}\|_{\mathrm{TV}} \le \mathbb{P}(A^c) = 1 - \int_{[0,\infty)} e^{-\lambda_2(E)t_2}\,P_{T_1,t_1}(dE) \le 1 - \exp\!\left(-t_2 \int_{[0,\infty)} \lambda_2(E)\,P_{T_1,t_1}(dE)\right) = 1 - e^{-\Gamma_{\mathrm{cyc}}(0)t_2} \le \Gamma_{\mathrm{cyc}}(0)t_2. \quad \square$$

*Physical implication.* Theorem 3 proves that a single-level (uncorrelated) trap landscape yields **memory without rejuvenation** whenever $T_2 \ll T_1$ (since $\Gamma_{\mathrm{cyc}}(0)t_2$ becomes exponentially tiny in $T_1/T_2$), matching classical molecular-glass experiments such as glycerol [7], and mathematically confirms why rejuvenation requires a genuinely hierarchical organization of timescales/sub-basins (Bouchaud and Dean [9]; Bouchaud et al. [10]; Scalliet and Berthier [2]).

*Remark on finite-$T_0$ quenches.* Theorem 3 compares against a fresh quench from $T_0 = \infty$ ($h_{\mathrm{fresh}}(E,0) \equiv 1$); note that its proof applies verbatim to **any** initial temperature-step ordering ($T_2 < T_1$, $T_2 = T_1$, or $T_2 > T_1$) and does not assume $T_0$-dependent exponential tails.

---

## 5. Theorem 4 — Two-Scale Separation Bounds and Single-Scale Domain-Growth Obstruction

**Theorem 4.**
1. *(Arrhenius timescale-separation window for simultaneous rejuvenation and memory.)* Consider two decoupled Arrhenius relaxation processes with attempt time $\tau_0 > 0$ and barriers $0 < B_2 < B_1$, so $\tau_j(T) = \tau_0 e^{B_j/T}$ ($j=1,2$). Write $\Lambda_1 := \ln(\tau_1(T_1)/\tau_0) = B_1/T_1 > 0$. If a temperature drop $T_1 \to T_2 < T_1$ simultaneously satisfies:
   - *(memory preservation of mode 1 at $T_2$)* $\tau_1(T_2)/\tau_1(T_1) \ge S > 1$,
   - *(fast equilibration of mode 2 at $T_1$)* $\tau_2(T_1)/\tau_1(T_1) \le S_1^{-1}$ ($S_1 > 1$),
   - *(active aging/rejuvenation of mode 2 at $T_2$)* $\tau_2(T_2)/\tau_1(T_1) \ge S_2^{-1}$ ($S_2 \in (0, S_1)$),
   then necessarily $\Lambda_1 > \ln S_1$, $B_2/B_1 \le 1 - (\ln S_1)/\Lambda_1$, and
   $$\frac{T_2}{T_1} \le \min\!\left\{\frac{1}{1 + (\ln S)/\Lambda_1},\; \frac{\Lambda_1 - \ln S_1}{\Lambda_1 - \ln S_2}\right\}.$$
   *(In particular, with $\Lambda_1 = 20, S = 10^4$, $T_2/T_1 \le 0.684690$ [certified `[0.684689, 0.684690]`]; with $\Lambda_1 = 15, S = 10^6$, $T_2/T_1 \le 0.520553$ [certified `[0.520552, 0.520553]`].)*
2. *(Single-wavevector resolution window in $F_s(k)$.)* Suppose two independent isotropic Gaussian rearrangement modes have long-time MSD contributions $\ell_1^2 > \ell_2^2 > 0$, giving $F_s(k) = \exp\!\bigl(-\frac{k^2}{2d}(\ell_1^2 + \ell_2^2)\bigr)$ in $d$ dimensions. To observe at a **single** wavevector $k$ both (i) a fast-mode drop $1 - e^{-k^2\ell_2^2/(2d)} \ge \varepsilon \in (0,1)$ during rejuvenation at $T_2$ and (ii) a residual slow-mode visibility $e^{-k^2\ell_1^2/(2d)} \ge \eta_{\mathrm{floor}} \in (0,1)$, the wavevector must lie in the interval
   $$\frac{1}{\ell_2}\sqrt{2d\ln\frac{1}{1-\varepsilon}} \;\le\; k \;\le\; \frac{1}{\ell_1}\sqrt{2d\ln\frac{1}{\eta_{\mathrm{floor}}}},$$
   which is **non-empty if and only if**
   $$\frac{\ell_2}{\ell_1} \ge \sqrt{\frac{\ln(1/(1-\varepsilon))}{\ln(1/\eta_{\mathrm{floor}})}}.$$
   Conversely, at any fixed cage-scale wavevector $k$, a small sub-basin mode of displacement $\ell_2$ produces a scattering drop strictly equal to $\Delta F_s^{(2)}(k) = 1 - e^{-k^2\ell_2^2/(2d)} \le \frac{k^2\ell_2^2}{2d}$.
3. *(Single-lengthscale domain-growth obstruction: RFOT mosaic / FLD phenomenology.)* Let a scalar correlation length $\ell(t) > 0$ (representing a single mosaic domain length $\ell_{\mathrm{mos}}(t)$ in RFOT [11] or a single frustration-limited domain size $L(t)$ [12]) obey an autonomous ODE $\dot{\ell}(t) = v(\ell(t), T)$ with $v(\ell, T) > 0$ strictly decreasing in $\ell$ (activated coarsening) and non-decreasing in $T$ (thermal activation). Then after aging at $T_1$ from $\ell(0) = \ell_0$ for $t_1 > 0$ and cooling to $T_2 < T_1$ for $t_2 > 0$:
   - *(No reset)* $\ell(t_1 + t_2) > \ell(t_1) > \ell_0$ strictly (monotonic cumulative growth, never resetting to $\ell_0$);
   - *(No speedup)* $v(\ell(t_1), T_2) < v(\ell_0, T_2)$ strictly (initial coarsening rate at $T_2$ is strictly slower than in a fresh quench to $T_2$);
   - *(Over-aging / memory deficit on return)* $\ell(t_1 + t_2) > \ell(t_1)$ strictly, so the return stage starts strictly older than the end of stage 0, with memory error bounded by the $T_2$ growth $\ell(t_1 + t_2) - \ell(t_1) \le v(\ell(t_1), T_2)\,t_2$.

**Proof.**
*(1)* Taking logarithms of $\tau_1(T_2)/\tau_1(T_1) = \exp\!\bigl(\Lambda_1(T_1/T_2 - 1)\bigr) \ge S$ gives $T_1/T_2 - 1 \ge (\ln S)/\Lambda_1$, hence $T_2/T_1 \le (1 + (\ln S)/\Lambda_1)^{-1}$. Taking logarithms of $\tau_2(T_1)/\tau_1(T_1) \le S_1^{-1}$ gives $B_2/T_1 \le \Lambda_1 - \ln S_1$ (forcing $\Lambda_1 > \ln S_1$ since $B_2 > 0$ and $B_2/B_1 \le 1 - (\ln S_1)/\Lambda_1$). Taking logarithms of $\tau_2(T_2)/\tau_1(T_1) \ge S_2^{-1}$ gives $B_2/T_2 \ge \Lambda_1 - \ln S_2 > 0$. Dividing the two inequalities yields $T_2/T_1 = (B_2/T_1)/(B_2/T_2) \le (\Lambda_1 - \ln S_1)/(\Lambda_1 - \ln S_2)$.

*(2)* Solving $1 - e^{-k^2\ell_2^2/(2d)} \ge \varepsilon$ and $e^{-k^2\ell_1^2/(2d)} \ge \eta_{\mathrm{floor}}$ for $k > 0$ directly yields the two endpoints; the interval is non-empty iff the lower endpoint does not exceed the upper endpoint, giving the exact $\ell_2/\ell_1$ inequality. The bound $1 - e^{-x} \le x$ for $x \ge 0$ gives $\Delta F_s^{(2)}(k) \le k^2\ell_2^2/(2d)$.

*(3)* Since $v(\ell, T) > 0$, $\ell(t)$ is strictly increasing on $[0, t_1 + t_2]$, proving $\ell(t_1 + t_2) > \ell(t_1) > \ell_0$. Since $v(\cdot, T_2)$ is strictly decreasing, $v(\ell(t_1), T_2) < v(\ell_0, T_2)$ and $v(\ell(t), T_2) \le v(\ell(t_1), T_2)$ for all $t \in [t_1, t_1+t_2]$; integrating gives $\ell(t_1+t_2) - \ell(t_1) \le v(\ell(t_1), T_2)\,t_2$. $\square$

*Contrast with `PC-001855` and Scalliet–Berthier (2019) [2].*
- For a fixed-$k$ scattering probe with $\varepsilon = 0.05$ and $\eta_{\mathrm{floor}} = 0.10$, Theorem 4(2) demands $\ell_2/\ell_1 \ge \sqrt{\ln(20/19)/\ln(10)} \in [0.149252, 0.149253]$ to resolve both modes at a single $k$. At $k = 7$ in $d = 3$, a genuinely separated intra-cage mode with $\ell_2 = 0.03$ produces $\Delta F_s^{(2)}(7) = 1 - e^{-49(0.03)^2/6} \in [0.007323, 0.007324]$ — whereas the 32-replica SE of $F_s^{\mathrm{raw}}(7)$ in `ext_prep0` stage 1 (`alg = 0`) grows with lag time from `0.0019–0.0025` ($t=93$) to `0.0040–0.0066` ($t=887$), `0.0096–0.0135` ($t=2{,}711$), and `0.0242–0.0558` ($t=8{,}278\text{--}25{,}268$), so $\Delta F_s^{(2)}(7)$ is only $1\text{--}2\times\mathrm{SE}$ at $t=887$ and falls below the noise floor for $t \ge 2{,}711$! (At $k = 14$, $\Delta F_s^{(2)}(14) \in [0.028972, 0.028973]$.) This explains quantitatively why Scalliet and Berthier [2] used the scale-free MSD / dynamic susceptibility $\chi(t_w, \omega) = \Delta(t_w, t_w+\omega^{-1})/T$ and full displacement PDFs $\Delta r$ (Fig. 7 of Ref. [2]) instead of fixed-$k$ $F_s(k)$.
- Moreover, Scalliet and Berthier [2] operated at $T_2/T_1 = 0.0005/0.0353 \in [0.014164, 0.014165]$ (and explicitly reported **no rejuvenation** at $T_2/T_1 = 0.01/0.0353 \in [0.283286, 0.283287]$!), whereas the audited `PC-001855` runs probe $T_2/T_1 \in [0.529411, 0.882353]$ — nearly **1.9× higher** than even the non-rejuvenating threshold of Ref. [2], and **37×–62× higher** than the rejuvenating regime!
- Theorem 4(3) expresses in exact ODE form why single-length descriptions (minimal RFOT mosaic growth $\ell_{\mathrm{mos}}(T, t_w)$ [11] and frustration-limited domains $L^*(T)$ [12]) yield cumulative aging and over-aging (or memory-by-freezing when $v(\ell(t_1), T_2) t_2 \ll \ell(t_1)$), **not** rejuvenation. This is a phenomenological reduction: spatial heterogeneity of domain walls or hierarchical sub-states inside a mosaic cell could evade the scalar assumption.

---

## 6. Complete Audit of the 768-Trajectory Soft-Sphere Dataset

We audited all six completed ensembles stored via scrubbed sufficient statistics in `audited_data.json.gz`: four short runs (`orig_prep0..3`, $T_{\mathrm{prep}} \in \{0.065, 0.090, 0.115, 0.140\}$, $t_{\mathrm{end}} = 25{,}268$ sweeps/stage, 41 log-spaced points/stage) and two extended runs (`ext_prep0..1`, $T_{\mathrm{prep}} \in \{0.065, 0.090\}$, $t_{\mathrm{end}} = 235{,}348$ sweeps/stage, 51 log-spaced points/stage). Each ensemble has $n = 128$ replicas balanced evenly across $(N, T_2) \in \{125, 216\} \times \{0.045, 0.055, 0.065, 0.075\}$ (16 replicas/cell), 128 unique seeds, strictly increasing times, and **zero** NaN/Inf values.

### 6.1 Extension Identity and Crystallization Outlier Check
- Comparing `orig_prep0,1` and `ext_prep0,1` confirms identical `(seed, N, T2, E_ref)` for all 256 replicas and exact `alg = 0` stage-0 overlap (`max |diff| = 1.000e-12`, float print rounding). The extended runs are therefore **time extensions** of the same two initial ensembles, **not** independent replica sets; `alg = 1` and `alg = 2` diverge because the PRNG advances continuously across `alg = 0, 1, 2`.
- Across all four unique `E_ref` distributions ($n = 128$ each), zero replicas deviate from the median by more than $4 \times 1.4826\,\mathrm{MAD}$, with mild skewness $+0.049$ to $+0.188$ (no gross bimodal crystalline tail in $E_{\mathrm{ref}}$ alone). However, subtle micro-crystallization cannot be ruled out because the solver discards all configurations and structure factors.

### 6.2 Empirical Verification of Theorem 1 (COM-Drift Collapse of $F_s^{\mathrm{raw}}$)
Fitting $-\ln\overline{F_s^{\mathrm{raw}}(k, t)}$ linearly against $t$ on stage 0 (averaging `alg = 0, 1` per replica at $T_1 = 0.085$, 64 independent replicas per $N$; clean windows $t \in [2000, 26000]$ for $N$-ratio where all means $\ge 0.094$, and $t \in [500, 5500]$ for $k$-ratio where all means $\ge 0.074$; $B = 2000$ bootstrap resamples):

| Ensemble | $N D_{\mathrm{CM}}$ ($N=125$) | $N D_{\mathrm{CM}}$ ($N=216$) | Slope ratio $s_{125}/s_{216}$ [95% CI] | $s_{14}/s_7$ ($N=125$) [95% CI] | $s_{14}/s_7$ ($N=216$) [95% CI] | $F_s^{\mathrm{raw}}(7)<0$ at $235{,}348$ |
|---|---:|---:|---:|---:|---:|---:|
| `ext_prep0` ($T_{\mathrm{prep}}=0.065$) | $1.999\times 10^{-4}$ | $1.685\times 10^{-4}$ | 2.050 [1.542, 2.767] | 4.007 [3.751, 4.314] | 4.020 [3.871, 4.179] | 35/64 ($N=125$), 35/64 ($N=216$) |
| `ext_prep1` ($T_{\mathrm{prep}}=0.090$) | $2.138\times 10^{-4}$ | $1.850\times 10^{-4}$ | 1.997 [1.519, 2.722] | 4.109 [3.833, 4.477] | 3.879 [3.735, 4.030] | 33/64 ($N=125$), 34/64 ($N=216$) |
| **Theorem 1 prediction** | $\le 6.0\times 10^{-4}$ | $\le 6.0\times 10^{-4}$ | **1.728** ($216/125$) | **4.000** ($(14/7)^2$) | **4.000** ($(14/7)^2$) | **$\to 32/64$ (50%)** |

Across all 8 `(ext_prep, T2)` curves in `alg = 2` (averaged over stages 0–2, 16 replicas/$N$/$T_2$), $s_{125}/s_{216}$ spans $[1.413, 2.174]$ with mean $1.765$ (theory $1.728$), while $N D_{\mathrm{CM}}$ rises smoothly with temperature from $\approx 1.0\text{--}1.4\times 10^{-4}$ ($T_2=0.045$) to $\approx 1.7\text{--}2.1\times 10^{-4}$ ($T_1=0.085$). At $t = 235{,}348$ (`alg = 1` stage 0), single-replica minima hit $-0.1896$ to $-0.1706$, approaching the exact $\operatorname{sinc}$ minimum $-0.21723$, while maxima reach $+0.6802$ ($N=216$, random return near $\Delta\mathbf{R}_{\mathrm{CM}}=\mathbf{0}$). Cumulative $F_s^{\mathrm{raw}}(\text{ref}, 7)$ at the end of stage 2 (`alg = 1`, $t_{\mathrm{tot}} = 706{,}044$) is pure zero-mean noise ($-0.0039$ to $+0.0198$, all within $2.1\,\mathrm{SE}$ of $0$).

Direct two-seed reproduction of the exact solver Hamiltonian, swap preparation, and Metropolis step $\delta = 0.12$ at $T_{\mathrm{prep}} = 0.065, T_1 = 0.085$ with explicit COM subtraction confirms the mechanism unambiguously at $t = 25{,}268$:
- $N = 125$ (`seed = 1855000000000`, $p_{\mathrm{acc}} = 0.4097$): $|\Delta\mathbf{R}_{\mathrm{CM}}|^2 = 0.5495$ accounts for **96.5%** of $\Delta_{\mathrm{raw}} = 0.5693$ ($\Delta_{\mathrm{rel}} = 0.0198$); $F_s^{\mathrm{raw}}(7) = -0.1471$ vs. **$F_s^{\mathrm{rel}}(7) = +0.8516$**; $F_s^{\mathrm{raw}}(14) = -0.0423$ vs. **$F_s^{\mathrm{rel}}(14) = +0.5325$**.
- $N = 216$ (`seed = 1855000000001`, $p_{\mathrm{acc}} = 0.4101$): $|\Delta\mathbf{R}_{\mathrm{CM}}|^2 = 0.4470$ accounts for **95.1%** of $\Delta_{\mathrm{raw}} = 0.4699$ ($\Delta_{\mathrm{rel}} = 0.0229$); $F_s^{\mathrm{raw}}(7) = -0.1794$ vs. **$F_s^{\mathrm{rel}}(7) = +0.8398$**; $F_s^{\mathrm{raw}}(14) = +0.0008$ vs. **$F_s^{\mathrm{rel}}(14) = +0.5372$**.

### 6.3 Empirical Verification of Theorem 2 ($t_w = 0$ Mismatch Artifact & Jensen Inequality)
At $t = 93$ (where COM drift is still small, $\approx 5\%$ of $-\ln F_s$), the parameter-free return-stage ratio $R_{\mathrm{ret}}(T_1, T_2; k=7, t=93)$ matches the harmonic bound $(T_1 - T_2)/(2T_1) = \{0.235, 0.176, 0.118, 0.059\}$ across all six ensembles:
- `orig_prep0`: `0.191, 0.168, 0.095, 0.074` (`ext_prep0`: `0.177, 0.136, 0.084, 0.092`),
- `orig_prep1`: `0.174, 0.189, 0.069, 0.038` (`ext_prep1`: `0.235, 0.151, 0.090, 0.031`),
- `orig_prep2`: `0.199, 0.135, 0.097, 0.043`,
- `orig_prep3`: `0.179, 0.122, 0.091, 0.052`.

Likewise, $R_{\mathrm{cool}}(T_{\mathrm{prep}}, T_1, T_2; k=7, t=93)$ tracks the predicted sign and magnitude of $(T_{\mathrm{prep}} - T_1)/(T_{\mathrm{prep}} + T_2)$ — flipping **strictly negative** in both `prep0` ensembles ($T_{\mathrm{prep}} = 0.065 < T_1 = 0.085$, bound `-0.182 to -0.143`: `orig_prep0` `-0.112, -0.181, -0.131, -0.153`; `ext_prep0` `-0.063, -0.191, -0.096, -0.098`), remaining noisy around the tiny $+0.005$ offset in `prep1` ($T_{\mathrm{prep}} = 0.090$, bound `+0.037 to +0.030`: `orig_prep1` `+0.030, +0.068, +0.004, +0.064`; `ext_prep1` `+0.052, +0.042, -0.009, +0.017`, where the single slightly negative value at $T_2 = 0.065$ and $\approx 2\times$ overshoots in `orig_prep1` reflect 32-replica noise relative to the tiny gap), and staying strictly positive in `orig_prep2` (`+0.119 to +0.177` vs. bound `+0.158 to +0.188`) and `orig_prep3` (`+0.227 to +0.259` vs. bound `+0.256 to +0.297`). The modest shortfall below the asymptotic bound ($0.75\text{--}0.85\times$ on average) matches $\theta(93) < 1$ plus the small COM-drift term in the denominator, while occasional point overshoots (e.g. `ext_prep0` at $T_2=0.075$: $R_{\mathrm{ret}} = 0.092$ vs. $0.059$) reflect sampling SE across 32 replicas.

Every Jensen check above the oscillatory zero-noise floor ($F_s(14) \ge 0.08$) yields $F_s(7)^4 - F_s(14) < 0$: 18/18 rows across `ext_prep0` and `ext_prep1` (values $-0.0281$ to $-0.0073$; 23/24 rows across `ext_prep0,1` overall over $t \in \{93, 289, 887, 2711, 8278, 16171\}$, sole positive residual $+0.0168$ at `ext_prep1`, $N=125$, $t=8278$ where $F_s(14) = 0.0097$), and 34/34 rows across `orig_prep0..3` (all 3 positive residuals occur at $F_s(14) \le 0.0268$), verifying Theorem 2(3) (polydisperse cage-size heterogeneity plus finite-ensemble variance).

### 6.4 Energy Evolution: Frozen Harmonic Basins (`prep0,1`) vs. Cumulative Aging (`prep2,3`)
Fitting the tail-averaged energy (last 5 points of stage 2 in `alg = 2` for $T_2$ and `alg = 1` for $T_1$) to the Dulong–Petit harmonic law $E(T) = E_{\mathrm{IS}} + C_V^{\mathrm{harm}} T$ gives:

| Ensemble | $T_{\mathrm{prep}}$ | $C_V^{\mathrm{harm}}$ | $E_{\mathrm{IS}}$ | $\max|\text{resid}|$ | $E_{\mathrm{ref}} - E_{\mathrm{line}}(T_{\mathrm{prep}})$ | Stage 0 $\Delta E(t_{\mathrm{end}}-1387)$ | $\Delta E_{\mathrm{cyc,st1}} - \Delta E_{\mathrm{fr,st0}}$ ($t_{\mathrm{end}}-93$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ext_prep0` | 0.065 | 1.4431 | 0.19440 | 0.00061 | $+0.00074$ | $-0.00097\pm 0.00071$ | $-0.00316\pm 0.00108$ |
| `ext_prep1` | 0.090 | 1.4306 | 0.21016 | 0.00156 | $+0.00041$ | $-0.00052\pm 0.00078$ | $-0.00098\pm 0.00104$ |
| `orig_prep2` | 0.115 | 1.4891 | 0.22098 | 0.00149 | $+0.00327$ | $-0.00235\pm 0.00078$ | $+0.00381\pm 0.00129$ |
| `orig_prep3` | 0.140 | 1.4186 | 0.23254 | 0.00130 | $+0.01262$ | $-0.00817\pm 0.00093$ | $+0.01455\pm 0.00131$ |

Key findings:
1. The extended runs (`ext_prep0`, `ext_prep1`) probe **harmonically frozen** basins locked to their swap parent temperatures ($E_{\mathrm{IS}} = 0.19440$ vs. $0.21016$, $C_V^{\mathrm{harm}} = 1.43\text{--}1.44$ near the 3D harmonic limit $3/2 = 1.5$, residual $\le 0.00156$, zero significant stage-0 drift over $235{,}348$ sweeps, and $E_{\mathrm{cyc,st2}} - E_{\mathrm{iso,st2}} = -0.00149\pm 0.00101$ and $+0.00136\pm 0.00104$). Note `ext_prep0` is **heated** from $T_{\mathrm{prep}} = 0.065$ to $T_1 = 0.085$ in stage 0 rather than quenched.
2. Only `orig_prep2` ($T_{\mathrm{prep}} = 0.115$) and `orig_prep3` ($T_{\mathrm{prep}} = 0.140$) are quenched from above $T_{\mathrm{MCT}} = 0.104$, and they were **not** extended to $235{,}348$ sweeps. In both, genuine energy aging occurs after the quench — and clearly shows **cumulative aging, not rejuvenation**: in `orig_prep3`, fresh stage 0 cools/ages by $\Delta E = -0.01910\pm 0.00097$ ($t = 93 \to 25{,}268$), whereas cycled stage 1 ages by only $-0.00456\pm 0.00084$ (more than $4\times$ smaller; difference $+0.01455\pm 0.00131$, $z = +11.09$) and finishes lower ($E_{\mathrm{cyc,st1}} - E_{\mathrm{fr,st0}} = -0.00190\pm 0.00093$). Both $N = 125$ and $N = 216$ agree closely. Meanwhile $E_{\mathrm{cyc,st2}} - E_{\mathrm{iso,st2}}$ is statistically indistinguishable from zero ($+0.00009\pm 0.00102$ in `orig_prep2`, $+0.00103\pm 0.00122$ in `orig_prep3`), reflecting cumulative aging with negligible differential memory signal in $E$ at this temperature window.

---

## 7. Honest Limitations and Verified Bibliography

**Limitations.**
- Does not establish the full experimental $(T_{\mathrm{prep}}, T_1, T_2, \varphi)$ phase diagram for simultaneous rejuvenation and memory in molecular or colloidal glasses.
- Does not measure displacement PDFs, susceptibility $\chi(t_w, \omega)$, four-point correlations $\chi_4$, structure factors $S(q)$, or inherent-structure energies for the audited dataset (raw configurations are not stored).
- Only two seeds were re-run with explicit COM subtraction to confirm Theorem 1 directly on the solver's exact finite-$\delta = 0.12$ Metropolis dynamics; larger-$N$, COM-removed WCA/soft-sphere runs near jamming with finite post-jump waiting time $t_w > 0$ are needed for a positive numerical resolution.
- Theorem 3 compares against a fresh quench from $T_0 = \infty$; finite-$T_0$ quenches and correlated/hierarchical trap trees require separate analysis. Theorem 4(3) is a scalar single-length reduction.

**References (12 Crossref-verified DOIs + 1 HTTP-200 arXiv-only preprint; all 6 arXiv URLs HTTP-200 verified).**
1. L. Berthier and G. Biroli, *Theoretical perspective on the glass transition and amorphous materials*, Rev. Mod. Phys. **83**, 587–645 (2011). DOI: `10.1103/RevModPhys.83.587` · [arXiv:1011.2578](https://arxiv.org/abs/1011.2578)
2. C. Scalliet and L. Berthier, *Rejuvenation and memory effects in a structural glass*, Phys. Rev. Lett. **122**, 255502 (2019). DOI: `10.1103/PhysRevLett.122.255502` · [arXiv:1902.08082](https://arxiv.org/abs/1902.08082)
3. A. Ninarello, L. Berthier, and D. Coslovich, *Models and algorithms for the next generation of glass transition studies*, Phys. Rev. X **7**, 021039 (2017). DOI: `10.1103/PhysRevX.7.021039` · [arXiv:1704.08864](https://arxiv.org/abs/1704.08864)
4. C. Scalliet, L. Berthier, and F. Zamponi, *Absence of marginal stability in a structural glass*, Phys. Rev. Lett. **119**, 205501 (2017). DOI: `10.1103/PhysRevLett.119.205501` · [arXiv:1706.04112](https://arxiv.org/abs/1706.04112)
5. C. Scalliet, L. Berthier, and F. Zamponi, *Marginally stable phases in mean-field structural glasses*, Phys. Rev. E **99**, 012107 (2019). DOI: `10.1103/PhysRevE.99.012107` · [arXiv:1810.01213](https://arxiv.org/abs/1810.01213)
6. Y. Takaha and A. Ikeda, *Aging and protocol dependence of thermal activation events in structural glasses*, [arXiv:2610.39405](https://arxiv.org/abs/2610.39405) (2026).
7. R. L. Leheny and S. R. Nagel, *Frequency-domain study of physical aging in a simple liquid*, Phys. Rev. B **57**, 5154–5162 (1998). DOI: `10.1103/PhysRevB.57.5154`
8. J.-P. Bouchaud, *Weak ergodicity breaking and aging in disordered systems*, J. Phys. I France **2**, 1705–1713 (1992). DOI: `10.1051/jp1:1992238`
9. J.-P. Bouchaud and D. S. Dean, *Aging on Parisi's tree*, J. Phys. I France **5**, 265–286 (1995). DOI: `10.1051/jp1:1995127`
10. J.-P. Bouchaud, V. Dupuis, J. Hammann, and E. Vincent, *Separation of time and length scales in spin glasses: Temperature as a microscope*, Phys. Rev. B **65**, 024439 (2001). DOI: `10.1103/PhysRevB.65.024439`
11. V. Lubchenko and P. G. Wolynes, *Theory of aging in structural glasses*, J. Chem. Phys. **121**, 2852–2865 (2004). DOI: `10.1063/1.1771633`
12. G. Tarjus, S. A. Kivelson, Z. Nussinov, and P. Viot, *The frustration-based approach of supercooled liquids and the glass transition: a review and critical assessment*, J. Phys.: Condens. Matter **17**, R1143–R1182 (2005). DOI: `10.1088/0953-8984/17/50/R01`
13. L. Berthier and J.-P. Bouchaud, *Geometrical aspects of aging and rejuvenation in the Ising spin glass: A numerical study*, Phys. Rev. B **66**, 054404 (2002). DOI: `10.1103/PhysRevB.66.054404`
