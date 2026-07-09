# Commitment Dynamics of Discrete Crystallographic Structure in Flow Matching Trajectories

## 0-to-1 Implementation Plan — Phase 1: Observational Commitment Curves (v2)

**Executor:** Claude Opus 4.6 via Claude Code
**Hardware:** Single RTX 4090 (24 GB VRAM), 64 GB RAM, Fedora Linux
**Operator:** Ron — stop and report at every HUMAN CHECKPOINT before proceeding
**Companion doc:** `commitment_curves_theory.md` (propositions cited below as *Prop N* / *Cor N* live there; this plan is operational, that doc is the proof).

**What changed in v2 (read once):** the research question is locked (§1); the dataset is fixed to MP-20 with a mandatory class-population audit (§3.5); the attribute set is defined as three axes with per-decoder tolerances (§5); the base model is OMatG in DNG mode with **discrete flow matching for species**, which changes the composition lens (§4.3); and Phase 1 now computes true **SUN labels** on endpoints (MLIP + hull) so the forecast target is SUN-failure, not just validity (§6.7).

---

## 1. Mission & the locked research question

Map, along the continuous generation trajectory of a flow-matching de-novo crystal generator, when the model's decoded endpoint prediction x̂₁(t) commits each discrete crystallographic attribute to its final value, and whether that timing has stable cross-trajectory structure — then measure how early eventual SUN-failure is forecastable from the same readout.

**The RQ (north star — every deliverable answers one of these).** In a flow-matching de-novo crystal generator, using the decoded endpoint prediction x̂₁(t) as the readout:

1. **When does each discrete crystallographic attribute commit** — its last-exit time, the last t at which the decoded prediction differs from the generated value beyond tolerance τ — and how sensitive is that commitment time to τ?
2. **Across trajectories, is each attribute's commitment time concentrated?**
3. **Across trajectories, is the pairwise commitment order stable** enough to form a total order, a partial order, or neither?
4. **At an early decision time chosen with reference to those curves, is the endpoint prediction predictive enough of eventual SUN-failure** to prune trajectories before completion?

Q1 → §6.1 (τ per attribute) + §6.2 (curves) + §7 (τ-sensitivity sweeps, one per decoder). Q2 → §6.1 (dispersion statistic) + §6.2 (curve steepness). Q3 → §6.3 (dominance Hasse → total/partial/neither). Q4 → §6.7 (SUN labels + SUN-forecast curve). The learned early-rejection probe is **Phase 2**; Phase 1 delivers the observational map and the placement signal.

**Framing discipline (internalize).** The ODE sampler is deterministic: the flow map x_t ↦ x₁ is a bijection, so the endpoint is *determined* at t = 0⁺ on every trajectory. We are **not** measuring "when the model decides." Distinguish:

- **determination time** — when the outcome is fixed. ≈ 0 for an ODE; not measurable, not our target.
- **commitment / readability time (τ, our target)** — when the cheap one-step endpoint readout, decoded through a discrete attribute, agrees with the true endpoint and stays agreed. This is what commitment curves measure.
- **robustness time** — when the decision survives perturbation. Causal phase, **out of scope** (§11).

The measurement is the flow-matching logit-lens analogue. At (x_t, t) the implied endpoint is

```
x̂₁(t) = x_t + (1 − t) · v_θ(x_t, t)        # linear/OT interpolant, flat-torus case (continuous channels)
```

By *Prop 1* this equals E[X₁ | X_t = x] exactly when v_θ is the true marginal field (the FM Tweedie identity), so the lens is the Bayes readout of the endpoint. Readability is non-trivial despite determinism because the true endpoint needs the whole ODE while the lens is a single tangent step; by *Prop 5* the two differ by (1−t)·(v(x_t,t) − v̄_{t→1}), the trajectory's deviation from a straight line on [t,1]. **Commitment time is gated by trajectory curvature; curvature is the error term of the readout, not the signal.** For the **discrete species channel** the endpoint readout is not a tangent step but the model's categorical endpoint posterior — see §4.3.

**Definition of done:** a reproducible pipeline that ingests the OMatG checkpoint and emits (a) a parquet of decoded attributes over (sample × time) with per-modality straightness, per-decoder-tolerance columns, and per-point validity; (b) per-attribute commitment curves with DKW bands and a **commitment-time dispersion statistic** (Q2); (c) a stochastic-dominance Hasse diagram resolved to **total / partial / neither** (Q3); (d) endpoint **SUN labels** (V·U·N·S) and the **SUN-forecast curve** F(t) plus the cheaper validity-forecast V(t), with the earliest useful decision time t* marked (Q4); (e) an auto-generated `RESULTS.md` separating theorem-forced from empirical orderings; all validated by the controls in §7.

---

## 2. Ground rules for the agent

1. **Verify before implementing.** Endpoint-map form, time convention, species representation, and data layout differ per codebase. Read the OMatG sampling code and confirm every row of the Representation Audit (§4.2) before writing the lens.
2. **Inference only by default.** No generator training. MLIP relaxation for SUN labels (§6.7) is inference-time and permitted; it is not model training.
3. **GPU frugality.** Sampling batches fit in 24 GB; all attribute decoding is CPU-side. MLIP relaxation (§6.7) is GPU but endpoint-only (~2k structures). Move recorded states to CPU immediately; never accumulate GPU tensors across batches.
4. **Everything cached, everything resumable.** Sampling, lens, decode, and labeling are stages with on-disk artifacts between them. A late-stage crash never forces a resample.
5. **Garbage in, labels out.** Early-t decoded structures are often absurd. Every decoder is wrapped in try/except + timeout and returns explicit `UNDECODABLE`.
6. **Assertions over trust.** The theory gives signed invariants (§6.4). Encode them as runtime assertions that fail loudly; a violation is our bug, never a property of the model.
7. **Log decisions.** Maintain `DECISIONS.md` for every nontrivial choice (checkpoint source, time convention, interpolant/species representation, symprec + coordination-tolerance defaults, MLIP + hull versions, deviations).
8. **Small before big.** Every stage runs on a 64-sample pilot end-to-end before the 2,000-sample run.

---

## 3. Phase 0 — Environment, model, dataset

### 3.1 Primary model: OMatG, DNG mode (the model decision)

OMatG (stochastic-interpolants framework, CSPNet backbone, **discrete flow matching for species**, configurable linear/OT interpolant). The DNG mode generates composition + lattice + coordinates jointly, so composition is a live commitment attribute. Since predicted CIFs already generate on the rig, the old checkpoint-hunt gate is closed; Phase 0 instead **confirms two things the lens depends on**:

- **Interpolant is linear/OT**, so *Prop 1*'s (1−t) endpoint map holds for the continuous channels (coords, lattice). If configured to a nonlinear interpolant, switch to linear for primary runs or use the interpolant-specific endpoint map (§4.3 scope note). Record the setting.
- **Species representation is discrete FM** (categorical state), *not* analog bits. This determines the composition lens and margin (§4.3, §5.1). The audit (§4.2) must classify it explicitly; both paths are implemented.

> Alternative model (documented, not primary): **FlowMM** — analog-bit species (k-dim ±1 codes, sign-decode, bit-margin = *Prop 7* faithfulness margin), linear/OT interpolant native. If the decision was FlowMM, the audit routes composition to the analog-bit path and the rest of the plan is unchanged.

### 3.2 Setup

1. Build the OMatG env per its README (torch / torch-geometric / pymatgen stack). Budget up to half a day of pin surgery; record exact versions in `DECISIONS.md` + `environment.lock.yml`.
2. **Fallback (Plan B) if the env is unbuildable:** vendor a minimal inference path — model definition, checkpoint loading, the ODE + discrete-species sampling loop, conversion to pymatgen `Structure` — into `vendor/` on a clean env; test numerical equivalence on one forward pass.
3. Download **MP-20** (structures + the atoms-per-cell base distribution). **Also download the MP convex-hull / competing-phase energies** — needed this phase for e_above_hull in SUN labeling (§6.7). This is the one dataset addition vs v1.

### 3.3 Smoke test

Generate 16 structures with OMatG's own sampler. Convert to pymatgen, run `SpacegroupAnalyzer`, confirm valid CIFs, plausible densities (~1–15 g/cm³), no NaNs. Save to `outputs/smoke/`.

### 3.4 Anti-annealing / velocity rescaling

If OMatG applies any inference-time velocity rescaling λ(t) (as FlowMM does), the recorded field is not the marginal field, *Prop 1* fails, and x̂₁ loses its posterior-mean meaning. **Primary runs: rescaling OFF.** Any rescaled run is a shape-robustness control only (§7). Locate and record where/if rescaling is applied.

### 3.5 MP-20 class-population audit — MANDATORY before fixing the attribute set

Sub-questions 2 and 3 are meaningless for an attribute whose MP-20 support is a few dominant classes and a long thin tail. Before committing the set, compute empirical class histograms **on MP-20 ground-truth structures** (not generated) for every candidate attribute: space group (expect heavy skew — a handful of groups dominate), crystal system (well-populated, 7 classes), number of distinct elements (well-populated, low cardinality), reduced/anonymous composition (moderate), full formula (very sparse — thousands of classes), coordination-environment multiset (measure it). Record counts in `DECISIONS.md`.

Rule: an attribute enters the **concentration/ordering analysis (Q2, Q3)** only if it has enough populated classes to support cross-trajectory statistics. Sparse-but-meaningful attributes (full composition) may still be tracked as a **per-trajectory commitment signal** (has the multiset stabilized?) without entering per-class Q2/Q3. State the split explicitly.

### 3.6 symprec convention decision

MP computes its reported space groups at a specific symprec. Decide whether the space-group decoder matches MP's convention or sets its own, and report the full symprec sweep (§5.1) either way so no ordering result is a hidden artifact of one tolerance.

> **HUMAN CHECKPOINT 1:** Report env status, interpolant type (linear/nonlinear), species representation (discrete-FM/analog-bits), rescaling presence, MP-20 class-population histograms with the Q2/Q3-eligible attribute list, and the symprec convention. Do not proceed without confirmation.

**Exit criteria for Phase 0:** working sampler, 16 valid structures, MP hull downloaded, exact model/interpolant/species/tolerance provenance recorded, eligible attribute set fixed.

---

## 4. Phase 1 — Trajectory instrumentation & the x̂₁ lens

### 4.1 Recording trajectories

Locate the OMatG ODE + discrete-species integration loop. Wrap it to record, **without altering integration**:

- continuous state x_t (coords, lattice) at every step (CPU, fp32),
- velocity v_θ for continuous channels at every step,
- **species-channel endpoint distribution / logits** at every step (the discrete-FM analogue of the endpoint readout — see §4.3),
- step times t, per-sample atoms-per-cell N, any conditioning.

Primary run: **fixed-step Euler, 250 steps** (smooth trajectories without resolution artifacts). Decode on a uniform grid of **K = 50** time points (every 5th step).

Storage: per sample ≈ 250 steps × (3N coords + 6 lattice + N × species-logits) → a few hundred KB; 2,000 samples ≈ low single-digit GB. Sharded `.pt`, one shard per sampling batch.

### 4.2 Representation audit — MANDATORY before writing the lens

Record in `DECISIONS.md`:

| Question | Expected (verify!) |
|---|---|
| Time convention: t=0 noise → t=1 data, or reversed? | t: 0 → 1, noise → data |
| Interpolant: linear/OT or nonlinear? | Linear/OT — **required** for the (1−t) lens (*Prop 1*) |
| Fractional coordinates manifold | Flat torus T^(3N): Euclidean velocity + wrap mod 1 |
| Lattice representation | (a,b,c,α,β,γ) or related Euclidean-ish param with fitted base |
| **Species representation** | **Discrete FM (categorical) — endpoint = model's categorical posterior over Z; commitment = argmax lock, margin = top1−top2 prob gap.** (Analog-bits path only if FlowMM.) |
| Is N fixed per trajectory? | Yes — sampled from the data marginal before integration; NOT a flow variable, NOT an attribute (τ ≡ 0 degenerately) |
| Velocity rescaling: where, what schedule? | Off for primary; record if present |
| Any modality on a curved manifold needing exp-map? | Torus flat (wrap suffices); check lattice |

### 4.3 The lens, per modality

Implement `endpoint_lens(state_t, t) -> x̂₁`:

- **Fractional coords (flat torus):** `x̂₁ = (x_t + (1−t)·v_t) mod 1`. Flat-torus geodesic is the wrapped Euclidean line — no exp-map.
- **Lattice params:** if Euclidean, linear extrapolation; clamp to physical bounds (lengths > 0, angles in (0°,180°)) and label out-of-bounds early-t extrapolations `UNDECODABLE` rather than silently clamping into validity.
- **Species (discrete FM — PRIMARY).** The endpoint readout is the model's **categorical endpoint posterior** p̂(Z_i = z | x_t, t) for each site i, read directly from the discrete-FM head (the denoising/endpoint distribution the sampler already computes). Decode by argmax → element Z_i. Record the **per-site probability margin** m_i = p_top1 − p_top2 as the discrete faithfulness/confidence quantity (the discrete analogue of *Prop 7*'s boundary distance; confirm the exact form against `commitment_curves_theory.md` and note any gap). Composition commitment (§6.1) is last-exit of the decoded multiset. **Do not** apply the (1−t) tangent extrapolation to species — it is a discrete channel, not a Euclidean one.
  - *Analog-bits path (FlowMM only):* linear extrapolation in bit space, sign-decode → Z; margin = min|bit|.

**Scope condition (linear interpolant).** The (1−t) form is the endpoint map only for linear/OT interpolants on the continuous channels. Nonlinear interpolants require the interpolant-specific map and *Prop 1* no longer holds in this form. State this in any writeup.

**Velocity rescaling (mandatory off for primary).** If inference rescales v by λ(t), the recorded field is not the marginal field, *Prop 1* fails, x̂₁ is a scaled extrapolant with no posterior-mean meaning. Primary runs: OFF. Rescaled run is a shape-robustness control only (§7).

### 4.4 Unit tests (must pass before Phase 2 decode)

1. **Endpoint consistency:** at the final step, x̂₁ = final sample to tolerance (continuous channels); species argmax = final species. Catches time-convention / off-by-one errors — the empirical anchor of *Prop 1*'s boundary condition.
2. **Wrap correctness:** lens on coords near the 0/1 boundary with crossing velocities produces wrapped values; pymatgen structures built from them are valid.
3. **Determinism:** same seed → identical trajectory and lens outputs.
4. **Mid-trajectory sanity (t ≈ 0.8):** x̂₁ much closer to the final structure (StructureMatcher RMS) than x_t is.
5. **Straightness sanity:** near-final segment straightness residual (§4.5) ≈ 0; early segment larger.
6. **Species-margin sanity:** at t = 1 the argmax margin is large and stable; early-t margins are smaller / flip. Confirms the discrete readout is wired to the right head.

> **HUMAN CHECKPOINT 2:** Report unit-test results + 3 "lens films" (decoded x̂₁ at t = 0.1, 0.3, 0.5, 0.7, 0.9, 1.0 for 3 trajectories, as CIFs + one-line descriptions, with per-site species margins).

### 4.5 Straightness statistic (from Prop 5, continuous channels)

At each decode point, per continuous modality m, record the straightness residual

```
s_m(t) = || v_m(x_t, t) − v̄_m ||,   v̄_m = (x₁,m − x_t,m) / (1 − t)
```

the exact lens error per *Prop 5* (v̄ uses the realized endpoint — free, since we integrate to t=1). Logged alongside attributes; the control variable separating genuine commitment from commitment induced by trajectory rectification (§6.3, §7). Report per modality (coords / lattice). For species, the analogous "rectification" control is the margin trajectory, not a straightness residual.

---

## 5. Phase 2 — Decoding to crystallographic attributes (three axes, per-decoder tolerance)

### 5.1 Decoder battery

For each (sample, t), build a pymatgen `Structure` from x̂₁ and decode. **Tolerance τ is per-decoder — this is the operationalization of RQ Q1's τ, and it is not one global number.**

**Composition axis** (decoded from species; τ degenerate — exact match):

| Attribute | Tool | Notes |
|---|---|---|
| Full composition (element multiset) | argmax of discrete-FM posterior | Per-trajectory commitment signal; too sparse for per-class Q2/Q3 (§3.5). Store mean site margin. |
| Number of distinct elements | derived from multiset | **Populated coarsening — eligible for Q2/Q3.** Binary/ternary/quaternary. |
| Reduced / anonymous formula | pymatgen `Composition` | Eligible if §3.5 shows adequate population. |

**Symmetry axis** (decoded via spglib; τ = symprec):

| Attribute | Tool | Notes |
|---|---|---|
| Space group number | `spglib` / `SpacegroupAnalyzer` | At **symprec ∈ {0.01, 0.1, 0.5}**; record all three; default angle_tolerance. τ-sensitivity for Q1. |
| Crystal system / family / Bravais | derived from space group; family ALSO from lattice params with tolerance | **Coarsenings** of space group (*Prop 9*) — ordering vs space group is theorem-forced, not empirical (§6.4). Crystal system is the populated, Q2/Q3-eligible symmetry attribute. |

**Coordination axis** (decoded via CrystalNN; τ = bond-detection cutoffs — NEW sweep):

| Attribute | Tool | Notes |
|---|---|---|
| Coordination environment | `CrystalNN` (`local_env`) | Per-site CN + environment → reduced to a sorted CN multiset (cell-level label). Independent axis. Non-convex cells → weaker *Prop 7* guarantee; note it. |
| — tolerance sweep | CrystalNN cutoff params | **Sweep the bond-detection tolerance** (e.g. `search_cutoff` / `distance_cutoffs`, or CrystalNN vs a fixed-cutoff neighbor finder) exactly as symprec is swept for symmetry. Without this, Q1's τ-sensitivity is answered for symmetry but not coordination. |

**Sanity tracks:** density, volume, min interatomic distance (< 0.5 Å ⇒ flag degenerate at that t); `UNDECODABLE` propagates to all attributes at that t.

**Attribute-set hygiene.** N (atoms per cell) is **excluded** — never flows, τ ≡ 0 degenerately, injects a fake "always-first" row. The three axes are mutually **non-nested** (composition, symmetry, coordination — none a function of another); the empirical hierarchy claim (Q3) lives *among the axes*. Within-axis coarsenings (crystal system ⊂ space group) are retained only for the theorem-forced invariant checks (§6.4), never reported as empirical orderings.

**P1 caveat.** spglib returns P1 for near-noise structures. P1 at early t is not a commitment to triclinic; the last-exit metric (§6.1) handles this since commitment requires agreement with the *final* value for all later t. Report the fraction of genuinely-P1 final structures separately.

### 5.2 Cost control

- spglib (~ms) on the full grid × 3 symprecs: manageable on multicore.
- **CrystalNN is expensive and hangs on garbage**, and is now run across a tolerance sweep. Run (a) on a 500-sample subset over the full grid per tolerance setting, (b) each call in a process-pool task with a **10 s hard timeout** → `UNDECODABLE`, `maxtasksperchild` to contain native-lib state. Budget the sweep as a multiplier on the single-tolerance cost.
- Write incrementally to parquet (`pyarrow`), keyed by (sample_id, step_idx, t, decoder_tolerance), with straightness residuals and species margins in the same rows.

**Exit criteria:** 64-sample pilot decoded end-to-end; parquet schema stable; UNDECODABLE rate at t = 1.0 below ~5% (higher ⇒ lens/construction bug — stop).

> **HUMAN CHECKPOINT 3:** Report pilot decode stats (UNDECODABLE vs t, runtime extrapolation incl. the coordination-tolerance-sweep multiplier) before the 2,000-sample run.

---

## 6. Phase 3 — Commitment analysis

### 6.1 Metrics (implement exactly)

Per sample, per attribute A, per decoder-tolerance, with decoded series A(t₁)…A(t_K):

- **Commitment time** τ_A = smallest grid time t_j with A(t_j) = A(t_K) for **all** j′ ≥ j (last-exit form), A(t_K) decodable. If A(t_K) is UNDECODABLE, exclude the sample for A (report counts). *Prop 12*: grid measurement biases τ **early** (τ_K ≤ true τ), bias decreasing in K — reported commitment is conservative-early.
- **Commitment-time dispersion (Q2 — NEW).** Per attribute, the cross-trajectory spread of τ_A: report IQR and MAD (robust to the early-bias tail), plus the coefficient of dispersion. This is the direct statistic for "is the timing concentrated?" — paired with commitment-curve steepness (§6.2) as its visual form. A tight IQR = concentrated; a wide one = diffuse.
- **Flicker count** = value changes after first agreement with the final value (mushiness proxy).
- **First-appearance time** and **indecision window** = τ − first-appearance.

### 6.2 Commitment curves (Q1, Q2)

Per attribute, plot Ĉ_A(t) = P(τ_A ≤ t) over samples, non-nested attributes overlaid, one figure per decoder-tolerance setting (so τ-sensitivity is visible as curve shift — Q1). Uncertainty: **DKW uniform bands** (half-width √(ln(2/α)/2N) ≈ 0.030 at N = 2000, α = 0.05, *Prop 10*); bootstrap cross-check. Ĉ_A is a genuine CDF (*Prop 2*). **Curve steepness is the visual reading of Q2** — annotate each curve with its dispersion statistic from §6.1.

### 6.3 Hierarchy — dominance primary, resolved to total / partial / neither (Q3)

1. **Stochastic-dominance Hasse diagram (PRIMARY).** A ⪯_st B iff Ĉ_A(t) ≥ Ĉ_B(t) for all t. **Transitive** — a safe partial order. Build over the non-nested, Q2/Q3-eligible attributes (one representative per axis at minimum: composition-via-element-count, space group, coordination), declaring an edge only where dominance holds beyond DKW-band overlap. **Map the result to the RQ trichotomy:** all three axes ordered with non-overlapping bands ⇒ **total order** (strong-form hierarchy); some ordered, some incomparable (overlapping bands) ⇒ **partial order** (Hasse with an antichain); no stable dominance ⇒ **neither**. This resolution *is* the answer to Q3.
2. **Pairwise-majority matrix (OPTIONAL — off critical path).** P(τ_A < τ_B), ties split, Wilson CI (*Prop 11*). **Can cycle** (Condorcet, *Prop 8*), so gate behind an explicit acyclicity test (all triples); ordering language only if acyclic. Skip under schedule pressure; nothing downstream depends on it. If it cycles where dominance gave a partial order, that discrepancy is itself worth a sentence (it means "before" is trajectory-dependent).

**Straightness / margin conditioning.** Recompute commitment curves stratified by per-modality straightness residual (continuous channels) and by species margin (composition). Early commitment that vanishes once conditioned on straightness is trajectory-rectification, not decision structure. Report both marginal and conditioned; the CurveFlow result (curvature ↔ generation quality) is the motivating citation.

### 6.4 Theorem-forced invariants (assert, don't discover)

By *Prop 9 / Cor 9.1*, crystal family/system/Bravais are deterministic coarsenings of space group, so on **every** trajectory:

```
assert τ_family ≤ τ_system ≤ τ_spacegroup
assert τ_Bravais ≤ τ_spacegroup
```

Theorems — encode as runtime assertions over the parquet; a violation is a decoder/grid bug and fails the run loudly. **Never report a nested ordering as an empirical finding** — it is circular. Likewise by *Cor 9.3*, coarser symprec can only move space-group commitment **earlier**; assert the direction across the symprec sweep. (The within-axis gap — how much earlier crystal system stabilizes while space group is still resolving among refinements that share it — *is* a legitimate empirical sub-analysis; report it as such, clearly separated from the cross-axis Q3 claim.)

### 6.5 Stratifications & shadow tracks

Commitment curves stratified by (a) final crystal system, (b) N binned, (c) final P1 vs non-P1, (d) number of distinct elements. Overlay continuous shadow tracks: mean species margin and per-modality straightness vs t, relating discrete commitment to continuous confidence.

### 6.6 Deliverables

- `outputs/figures/` — commitment curves with DKW bands (one panel per decoder-tolerance), dominance Hasse resolved to total/partial/neither, **SUN-forecast curve F(t) and validity-forecast V(t)**, straightness/margin-conditioned curves, symprec sweep, coordination-tolerance sweep, shadow tracks; optional pairwise heatmap (matplotlib, 150 dpi PNG + PDF).
- `outputs/commitment.parquet` — per-sample per-attribute per-tolerance τ, dispersion inputs, flicker, first-appearance; per-modality straightness; species margins; per-point validity S(x̂₁(t)); endpoint SUN label.
- `outputs/RESULTS.md` — auto-generated: median + IQR of τ per eligible attribute (Q1, Q2); dominance edges with bands and the total/partial/neither verdict (Q3); τ-sensitivity summary per decoder (Q1); exclusion rates; the earliest t where F(t) crosses the SUN-forecast threshold and the chosen candidate t* (Q4); and an explicit **"theorem-forced vs empirical"** section. Headline empirical questions: does composition commit before or after the symmetry and coordination axes, is each timing concentrated, and how early is SUN-failure forecastable.

### 6.7 SUN labels and the forecast curves (Q4 — bridge to the probe phase)

The v1 plan forecast only cheap *validity*. The RQ asks about **SUN**-failure, which needs stability, which needs energy. Phase 1 therefore computes true SUN labels on endpoints and reports how early they are forecastable — still **observational** (no probe trained; we measure the predictiveness of signals already in the parquet).

**Endpoint SUN labeling (endpoints x₁ only, ~2,000 structures):**

- **V (valid):** cheap verdict S(·) — decodability, min interatomic distance ≥ 0.5 Å, density in 1–15 g/cm³, charge-plausible composition (smact-style on the decoded multiset).
- **U (unique):** `StructureMatcher` dedup within the 2,000 generated.
- **N (novel):** `StructureMatcher` vs the MP-20 training set.
- **S (stable):** **MLIP relaxation** (MACE-MP-0 or CHGNet) + e_above_hull against the MP convex hull (downloaded §3.2), threshold e_hull < 0.1 eV/atom (metastable; state the choice). GPU, endpoint-only — minutes-to-low-hours on the 4090. **This is the one new compute cost in Phase 1.** DFT stays out (§11).
- **SUN = V ∧ U ∧ N ∧ S** per trajectory.

**Validity-forecast curve V(t)** (retained, zero extra cost): `V(t) = P( S(x̂₁(t)) = S(x₁) )` with invalid-class precision/recall vs t. The cheap partial signal.

**SUN-forecast curve F(t)** (NEW, the Q4 deliverable): at each grid time t, measure the discriminative power (AUROC and average precision) of **cheap readouts available at t** — validity flag, species margin, min-dist, coordination plausibility, decodability — for the **endpoint SUN-failure label**. Plot vs t. Report invalid/SUN-fail-class precision/recall, not just accuracy — false kills and false keeps have asymmetric downstream cost. Interpretation: F(t) is the zero-training baseline any learned probe must beat, and the earliest t where its precision crosses a usable threshold — **subject to being at or after the commitment time of the failure-driving attribute** (per the curves, likely coordination) — is the candidate decision time t*. That "chosen with reference to the curves" placement is exactly RQ Q4.

Note on lens faithfulness: for the deterministic ODE sampler, agreement of the lens label with the final label *is* the faithfulness measure — the commitment curves report it — so no separate Monte-Carlo faithfulness check is run.

> **HUMAN CHECKPOINT 4 (final):** Present `RESULTS.md`, commitment curves + dispersion (Q1/Q2), Hasse with the total/partial/neither verdict (Q3), the SUN-forecast curve with candidate t* (Q4), and the lens-vs-naive figure. Probe *training* (Phase 2), placement refinement, and causal commitment start here — all out of scope for this plan.

---

## 7. Phase 4 — Controls & robustness (do not skip)

Each control reruns on a 256-sample subset; compare median + IQR of τ per attribute vs primary (report deltas + predicted direction in `RESULTS.md`):

1. **Integrator resolution:** 100 vs 250 vs 500 Euler steps, same seeds. τ stable to decode-grid resolution; systematic drift ⇒ integrator artifact — flag.
2. **Decode-grid resolution:** K = 50 vs 100 on the 250-step run. **Predicted (Prop 12): curves shift right as K grows**; report residual early-bias, assert the sign.
3. **Lens vs naive:** decode x_t directly (no extrapolation) and compare. Expected: x̂₁ commits earlier/cleaner — the "lens reads the endpoint before it is visible in the raw state" figure.
4. **symprec sweep direction (Q1):** assert space-group curves shift **left** with coarser symprec (*Cor 9.3*).
5. **Coordination-tolerance sweep direction (Q1 — NEW):** characterize how the coordination commitment curve moves with the CrystalNN cutoff; report the direction and magnitude (this is coordination's τ-sensitivity, the analogue of control 4).
6. **Velocity rescaling on vs off:** primary is off (§3.4); this checks whether curve *shape* survives rescaling even though *Prop 1* does not.
7. **Seed robustness:** two disjoint 1,000-sample halves; curves overlay within DKW bands; dispersion statistics (Q2) stable across halves.

---

## 8. Repository layout

```
commitment-curves/
├── PLAN.md
├── commitment_curves_theory.md      # companion proofs (Props referenced above)
├── probe_phase_notes.md             # Phase-2 probe theory — reference only, off critical path
├── DECISIONS.md                     # running decision log (agent-maintained)
├── environment.lock.yml
├── vendor/                          # only if Plan B (§3.2) triggered
├── src/
│   ├── audit/mp20_class_population.py    # §3.5 histograms + eligibility
│   ├── sampling/record_trajectories.py   # stage 1: sample + record (GPU), incl. species logits
│   ├── lens/endpoint_lens.py             # stage 2: x̂₁ (continuous) + discrete-species endpoint + margins
│   ├── lens/tests/                       # §4.4 unit tests (pytest)
│   ├── decode/decoders.py                # composition / spglib / CrystalNN battery, per-tolerance
│   ├── decode/run_decode.py              # stage 3: parallel decode → parquet
│   ├── labels/sun_labels.py              # §6.7 V/U/N + MLIP relax + e_hull → SUN (endpoints)
│   ├── analysis/commitment.py            # τ, dispersion (Q2), flicker, curves, DKW bands
│   ├── analysis/hierarchy.py             # dominance Hasse → total/partial/neither (+ optional pairwise)
│   └── analysis/forecast.py              # §6.7 V(t) + SUN-forecast F(t), candidate t*
├── configs/run_primary.yaml              # n_samples, steps, K, symprecs, coord-tolerances, seeds, paths
├── data/                                 # MP-20, MP hull, checkpoint (gitignored)
└── outputs/                              # shards, parquet, figures, smoke/, RESULTS.md
```

Stages communicate only via on-disk artifacts. Every script takes `--config` and `--limit`.

---

## 9. Budget & schedule estimate

| Item | Estimate |
|---|---|
| Phase 0 env + smoke + MP-20/hull + class-population audit | 0.5–1 day |
| Phase 1 instrumentation + tests + straightness/margins | 0.5–1 day |
| Phase 2 pilot + full decode (incl. coordination-tolerance sweep) | pilot < 1 h; full: sampling ~1–2 h GPU, spglib < 1 h CPU, CrystalNN subset × tolerances ~1–2 CPU-days (16 cores, 10 s timeouts) |
| §6.7 endpoint SUN labeling (MLIP relax + hull + StructureMatcher) | ~1–3 GPU-hours + minutes CPU |
| Phase 3 analysis (curves, dispersion, hierarchy, forecasts) | 0.5–1 day |
| Phase 4 controls | 0.5 day + a few GPU-hours |

Total: roughly 1–1.5 focused weeks (the coordination-tolerance sweep and SUN labeling are the additions vs v1's one week).

---

## 10. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Discrete-FM endpoint posterior hard to extract cleanly from OMatG internals | Medium | Audit §4.2 locates the head; unit test 6 validates; fall back to per-step argmax series if posterior isn't exposed (commitment still defined, margin degrades) |
| Interpolant configured nonlinear | Low–medium | (1−t) lens invalid (*Prop 1*); detect §3.1/§4.2; set linear or use interpolant-specific map |
| MP-20 class sparsity kills Q2/Q3 for an attribute | Medium | §3.5 audit gates eligibility before analysis; sparse attributes tracked as per-trajectory signal only |
| Coordination-tolerance sweep dominates the coordination result | Medium (now measured) | Sweep is the point (Q1); report τ-sensitivity, don't hide it; keep a fixed reference tolerance for cross-axis Q3 |
| CrystalNN hangs on garbage, worse across a sweep | High | Hard per-task timeouts, process isolation, subset-only, tolerance-parallel |
| Commitment is mushy (no clean τ, high flicker) | Real | Informative null: report flicker + dispersion; pivot framing to "simultaneous relaxation vs sequential decision" |
| Early commitment is just trajectory straightness | Medium | Straightness residual / margin conditioning (§6.3); CurveFlow control |
| Pairwise hierarchy non-transitive | Medium | Dominance Hasse is primary + transitive and answers Q3; pairwise optional, acyclicity-gated |
| symprec dominates symmetry result | Medium | Three-symprec sweep mandatory + family-from-params spglib-independent track |
| MLIP stability label noisy vs DFT | Medium | State that S is an MLIP proxy (metastable threshold), not DFT-confirmed; the probe target is proxy-SUN this phase; DFT confirmation is later-phase |
| MP hull mismatch (energy corrections) | Medium | Use pymatgen-compatible entries + documented correction scheme; record versions |

---

## 11. Out of scope (do not drift)

- Causal / robustness commitment times (perturbation, trajectory splicing) — the robustness-time notion of §1.
- Conditioning surgery; activation patching inside the vector-field network.
- **Probe training of any kind.** The early-rejection probe is Phase 2; its theory lives in `probe_phase_notes.md`; its placement t* is read off F(t) here (§6.7).
- ε-robustness theorem (bounding commitment-curve error by the FM training loss ‖v_θ − u‖). Parked.
- SDE sampling arm — dropped.
- **DFT.** Stability in this phase is the MLIP proxy only (§6.7). DFT confirmation of SUN is the expensive later-phase gate, not Phase 1.

These depend on the observational map — including the SUN labels and forecast curves — this plan produces.
