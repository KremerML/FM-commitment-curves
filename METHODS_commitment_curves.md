# How Commitment Curves Are Computed — First-Principles Derivation

**Status:** describes what `csp.ipynb` and `dng.ipynb` actually implement as of this
commit, not what `PLAN_commitment_curves.md` specifies. §9 lists the delta between the
two. Numbers quoted in §8 are the stored outputs of the committed notebooks.

**Companion docs:** `PLAN_commitment_curves.md` (the operational plan and the research
question), `README.md` (attribute rationale, LeMat-GenBench benchmarking).

---

## 1. The instrument: the endpoint lens

FlowMM generates by integrating an ODE on a product manifold — analog-bit species ×
flat-torus fractional coordinates × lattice parameters:

```
dx/dt = v_θ(x_t, t),    x_0 ~ base,    t : 0 (noise) → 1 (crystal)
```

Training uses the **linear/OT interpolant** `x_t = (1−t)·x_0 + t·x_1`, whose conditional
velocity is the constant `x_1 − x_0`. The marginal field the model regresses onto is
therefore

```
v(x, t) = E[X_1 − X_0 | X_t = x] = ( E[X_1 | X_t = x] − x ) / (1 − t)
```

Solving for the conditional expectation gives the **endpoint lens** — the flow-matching
analogue of Tweedie's formula, and the logit-lens analogue for generative ODEs:

```
x̂₁(t) = x_t + (1 − t) · v_θ(x_t, t)     ≈  E[X_1 | X_t]
```

Exact when `v_θ` is the true marginal field; for a trained model it is the model's own
implied endpoint. This one inversion is the entire instrument — everything downstream is
decoding and bookkeeping.

**Scope condition.** The `(1−t)` form is the endpoint map *only* for linear/OT
interpolants. A nonlinear interpolant requires its own map and this form is invalid.

---

## 2. Three correctness conditions

Each of these silently corrupts every downstream measurement if violated, so each is
enforced *and* verified rather than assumed.

**(a) State/velocity alignment.** `v_θ` must be the true integration velocity evaluated at
`(t_i, x_{t_i})` — never a finite difference of the state trajectory. `projx_integrator`
returns `xs[i]` and `vs[i]` both evaluated at `t[i]`. This is then *checked* by the
boundary assertion: at `t=1` the factor `(1−t)` vanishes, so `x̂₁(1)` must equal the
realized endpoint exactly. Any time-convention or off-by-one error surfaces here.
Recorded: **0 failures** on both the CSP and DNG runs.

**(b) `inference_anneal_slope = 0`.** FlowMM's published sampler applies inference-time
anti-annealing, rescaling velocities by `λ(t)` late in the flow. A rescaled field is not
the marginal field, the derivation in §1 fails, and `x̂₁` becomes a scaled extrapolant with
no posterior-mean meaning. The quality/sanity-gate batch may anneal (it reproduces
published sample quality); the **trajectory-recording batch asserts slope 0**. These are
deliberately two different batches.

**(c) Lens taken in the flatrep, then decoded — never the reverse.** The lattice flatrep →
`(a,b,c,α,β,γ)` map is nonlinear, and the velocity field only exists in the flatrep.
Extrapolating already-decoded lattice parameters would be wrong. So `x̂₁` is formed in the
flatrep and passed through the repo's own `flatrep_to_crystal`. Fractional coordinates are
wrapped `mod 1` *after* extrapolation (the flat-torus geodesic is the wrapped Euclidean
line — no exponential map needed); lattice and analog bits are not wrapped.

---

## 3. What is being measured: readability, not decision

The sampler is a deterministic ODE, so the flow map `x_t ↦ x_1` is a bijection and the
endpoint is already determined at `t = 0⁺`. **Nothing is decided mid-trajectory.** Three
distinct notions must be kept apart:

| Notion | Meaning | Status |
|---|---|---|
| Determination time | when the outcome is fixed | ≈ 0 for an ODE; not measurable, not the target |
| **Commitment / readability time τ** | when the cheap one-step readout, decoded through a discrete attribute, agrees with the endpoint and stays agreed | **what these curves measure** |
| Robustness time | when the decision survives perturbation | causal; out of scope |

Readability is non-trivial despite determinism because the true endpoint requires
integrating the whole ODE while the lens is a single tangent step. The exact discrepancy
is available in closed form:

```
x_1 − x̂₁(t) = (1 − t) · ( v̄ − v_t ),     v̄ = (x_1 − x_t) / (1 − t)
```

so **the lens is exact iff the trajectory is straight over `[t, 1]`, and commitment time is
gated by trajectory curvature.** Curvature is the error term of the readout, not the
signal — which is why the straightness residual is a control variable, not a result:

```
s_m(t) = ‖ x̂₁,m(t) − x_1,m ‖ / (1 − t)      per continuous channel m
```

recorded with minimum-image convention on coords, in unconstrained space for the lattice,
and NaN at `t=1` where it is 0/0. Median at `t = 0.8`: coords 0.40, lattice 1.09, bits
0.55. **Currently recorded but not yet used to condition the curves** (see §9).

---

## 4. Decoding to discrete attributes

For each sample and each stored grid time, `x̂₁(t)` is decoded to a pymatgen `Structure`
and pushed through an attribute decoder `φ_A`, producing a boolean **match track**:

```
m_j = 1[ φ_A( x̂₁(t_j) ) == φ_A( x_1 ) ]
```

The comparison target is the sample's **own realized endpoint**, not ground truth. These
curves describe self-consistency of the readout, not reconstruction accuracy.

| Axis | Decoder | Tolerance |
|---|---|---|
| Composition | `_inverse_atomic_bits`: sign of each of 7 analog bits → binary code → Z; element multiset per cell | exact |
| Number of distinct elements | `len(set(·))` — free coarsening of composition | exact |
| Space group / crystal system | one `SpacegroupAnalyzer` per step | `symprec = 0.1` |
| Lattice DOFs `a,b,c` / `α,β,γ` | continuous ⇒ thresholded: `\|lens − final\| ≤ tol` | 0.10 Å / 1.0° |

Two decoder-hygiene rules:

- **Space group and crystal system come from the *same* analyzer instance**, so they are
  always mutually consistent. This is exactly what makes the `τ_system ≤ τ_spacegroup`
  theorem check (§7) meaningful rather than vacuous.
- **spglib failures return `NaN` and are folded into the track as `False`.** An
  undecodable step can therefore never count as commitment, and never masquerade as a
  genuine P1.

**Two symmetry tracks in DNG.** Symmetry detection keys off element labels, so a
lens-species space group inherits composition's commitment. DNG decodes both:
`sg_lens` (lens species — the honest joint readout) and `sg_fixed` (endpoint species held
fixed — the purely geometric contribution). The gap between them is composition's
contribution to symmetry commitment.

---

## 5. Commitment time τ — last exit, not first arrival

```
τ_A = t_{J+1}   where   J = max{ j : m_j = 0 },     τ_A = t_1  if all m_j = 1
```

The earliest grid time after which the attribute equals its final value **for every later
step**. Also recorded per sample: `first_touch` (earliest equality, `argmax m`) and
`flicker` (count of `True → False` departures).

**Why last-exit matters empirically.** In DNG, `n_distinct` first-touches at `t = 0.10`
with **median flicker 6**, but does not settle until `τ = 0.51`. A first-arrival metric
would report it as committing at noise; in fact it wanders back off six times.
Composition itself has median flicker 0 — it snaps rather than anneals.

**Two known biases, stated rather than hidden:**

- **Grid subsampling biases τ early.** spglib is the per-decode bottleneck, so symmetry is
  decoded on 46 of 201 steps (CSP) and 50 of 1001 (DNG). An exit falling between grid
  points is missed, so reported τ is conservative-early; the bias decreases in K.
- **`m_K = 1` by construction**, so τ is always defined for a decodable endpoint. The
  "never committed" branch is effectively unreachable and returns NaN if hit.

---

## 6. The curve

```
Ĉ_A(t) = (1/N) · Σ_i  1[ τ_A^(i) ≤ t ]
```

A genuine empirical CDF over trajectories. Read as:

- **median τ** → *when* the attribute commits (RQ Q1)
- **IQR of τ** → *is the timing concentrated* (RQ Q2); curve steepness is its visual form
- **C(0)** → the born-committed fraction, reported separately because it is not a decision

---

## 7. Confound corrections

This is where the results live or die.

**P1-final degeneracy (corrected).** A structure whose final space group is P1 was P1 from
noise to endpoint — there was never a symmetry event, so its last-exit τ collapses to a
degenerate 0. Pooled into the curve this reads as "68% commit their space group at pure
noise", which is nonsense: it means "68% never acquired symmetry". CSP buckets P1-final
out of the space-group curve and triclinic-final out of the crystal-system curve; DNG
buckets P1-final out. **The correction is large**: 73.8% of CSP's low-quality subset is
P1-final, and **298 of 391 valid DNG endpoints (76%)**, leaving the DNG space-group curve
resting on n = 93.

**Endpoint validity filter (DNG only).** `safe_crystal` / `Crystal` — min interatomic
distance ≥ 0.5 Å, volume ≥ 0.1 Å³, Z ∈ [1,104], angles in [50°,130°], SMACT
charge-plausibility. 391 of 500 pass; invalid endpoints skip the expensive symmetry decode.

**Reconstruction-quality stratification (CSP only).** High vs low quality split on the
invariant `StructureMatcher.get_rms_dist` at 0.1 Å — never a naive per-atom distance, since
a crystal is defined only up to basis change, rotation, periodic image, and permutation of
equivalent atoms.

**Theorem-forced invariant — asserted, never reported as a finding.** Crystal system is a
deterministic function of space-group number, so the committed-time set of the system
contains that of the space group, giving `τ_system ≤ τ_spacegroup` on *every* trajectory.
A violation is a decoder bug, not a property of the model. Asserted and passing: 500/500
(CSP), 391/391 in both modes (DNG). Nested orderings like this are **never** reported as
empirical results — that would be circular.

---

## 8. Results as committed

**CSP** (reconstruction; high-quality subset, rms < 0.1 Å, n = 176):

| α | β | γ | a | b | c | crystal system | space group |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.090 | 0.032 | 0.400 | 0.355 | 0.523 | 0.755 | 0.780 |

(median τ; symmetry columns exclude 24 P1/triclinic-final rows, n = 152)

**DNG** (de novo; valid endpoints, n = 391):

| attribute | median τ | IQR | C(0) | n |
|---|---|---|---|---|
| composition | 0.551 | 0.143 | 0.000 | 391 |
| a | 0.694 | 0.205 | 0.008 | 391 |
| b | 0.694 | 0.204 | 0.003 | 391 |
| c | 0.837 | 0.163 | 0.000 | 391 |
| α | 0.694 | 0.520 | 0.064 | 391 |
| β | 0.714 | 0.408 | 0.069 | 391 |
| γ | 0.653 | 0.551 | 0.113 | 391 |
| space group (lens species) | 0.918 | 0.122 | 0.000 | 93 |
| space group (fixed species) | 0.918 | 0.122 | 0.000 | 93 |

Supporting DNG statistics: composition median first-touch 0.531, median flicker 0;
`n_distinct` median τ 0.510, first-touch 0.102, flicker 6; final `n_distinct` class
populations `{1:2, 2:95, 3:211, 4:141, 5:44, 6:5, 7:2}`.

**The one non-tautological reading.** Composition and symmetry are on genuinely
independent axes — neither is a coarsening of the other — so their ordering is not forced
by the attribute algebra. In DNG, composition commits at 0.55 and space group at 0.92, and
symmetry is last in both regimes. Everything else in the tables is either within-axis
(theorem-forced) or subject to the caveats below.

---

## 9. Known gaps and caveats

Ordered by how much they threaten the §8 reading.

1. **Lattice-angle curves have the P1 disease, uncorrected.** `LatticeParams` uses a
   data-fit base distribution (mean/std computed from the dataset), so `x_0` for angles
   already starts near 90°/120°. CSP reports median `τ_α = 0.00` with IQR 0.50; DNG
   reports C(0) = 0.06–0.11 for angles. This is a *starting point, not a decision* — the
   same degeneracy that P1 gets bucketed for. The DNG notebook names it in prose but
   neither notebook corrects it. **As written, the angle curves are not comparable to the
   others.**
2. **`sg_lens` and `sg_fixed` are identical to three decimals.** Consistent with
   composition committing at 0.55, long before symmetry at 0.92 — by the time spglib
   resolves anything the species are already final — but it needs a per-sample
   `tau_sg_lens != tau_sg_fixed` count before the claim "composition contributes nothing
   to symmetry commitment" is made.
3. **n = 93 for the DNG space-group curve, with no uncertainty band.** DKW half-width at
   n = 93 is ±0.14 — wide enough that the composition-vs-symmetry gap must be drawn with
   bands before it is asserted.
4. **Straightness is recorded but unused.** The residuals are in
   `artifacts/dng_traj_recording.pt`; the straightness-conditioned curves that separate
   genuine early commitment from trajectory rectification are not written. This is the
   control that the plan (§6.3) makes primary.
5. **Missing relative to `PLAN_commitment_curves.md`:**
   - the **coordination axis** (CrystalNN) entirely — the plan's third independent axis,
     and the reason the cross-axis ordering is not a coarsening tautology
   - the **symprec sweep** (only 0.1 is run), so Q1's τ-sensitivity is unanswered for
     symmetry, and the coordination-tolerance sweep does not exist
   - **DKW uniform bands** on all curves
   - the **stochastic-dominance Hasse diagram** resolved to total/partial/neither (Q3)
   - **SUN labels and the forecast curves** F(t)/V(t) with candidate t\* (Q4)
   - the controls of Phase 4 (integrator/grid resolution, lens-vs-naive, seed robustness)
6. **`flicker` is defined inconsistently.** `dng.ipynb` §C counts value changes after
   first touch; `csp.ipynb` and `dng.ipynb` §E count `True → False` departures. The §C
   composition flicker numbers are not on the same scale as the rest.
7. **Stability (S) is not computed in these notebooks.** The SUN summary in the DNG sanity
   gate reports V, U, N only, with S flagged PENDING. Stability lives in the
   LeMat-GenBench path (`lemat_genbench.ipynb`, `crystalite.ipynb`) as an MLIP proxy.

**Cheapest next steps:** items 1–4 are all pure post-processing on the existing
`artifacts/dng_traj_recording.pt` and require no resampling.

---

## 10. Implementation map

| Piece | Location |
|---|---|
| Lens for CSP reconstruction, `lens = recon + (1−t)·vs` | `flowmm/src/flowmm/model/model_pl.py` (`compute_recon_trajectory`, `return_velocities=True`) |
| State/velocity alignment guarantee | `projx_integrator`; `vs[i]` evaluated at `(t[i], xs[i])` |
| Analog-bit sign decode | `ManifoldGetter._inverse_atomic_bits` |
| Lattice base distribution (relevant to caveat 1) | `flowmm/src/flowmm/rfm/manifolds/lattice_params.py` (`LatticeParams`, `LatticeParamsStats`) |
| CSP: batch commitment analysis, `build_struct` / `decode_symmetry` / `commitment_triple` | `csp.ipynb` cells 12–17 |
| DNG: sanity gate (validity / U / N vs published) | `dng.ipynb` §A |
| DNG: trajectory recording, lens, straightness, integrity checks | `dng.ipynb` §B → `artifacts/dng_traj_recording.pt` |
| DNG: composition lens, commitment triple, margins | `dng.ipynb` §C |
| DNG: cross-axis curves, P1 bucketing, theorem assert | `dng.ipynb` §E |
| Superseded exploratory notebook | `eda.ipynb` (CSP + DNG merged; kept for history) |

**Artifact schema** (`artifacts/dng_traj_recording.pt`, git-ignored, ~33 MB for 500
samples): per-atom `raw_frac` / `lens_frac` / `raw_bits` / `lens_bits` / `vel_frac` /
`vel_bits`; per-structure `raw_lengths` / `lens_lengths` / `raw_angles` / `lens_angles` /
`vel_lattice` / `straight_bits` / `straight_frac` / `straight_lattice`; plus `t_sub`,
`num_atoms`, `offsets`, `final_Z`, and a `meta` dict recording checkpoint path, anneal
slope, seed, and the straightness/velocity space conventions.
