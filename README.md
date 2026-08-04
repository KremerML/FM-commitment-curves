# Flow Matching De Novo Generation Commitment Curve Semantic Analysis

Crystallographic attributes:
* Composition (exact species multiset) — axis representative, exact decoder
* Number of distinct elements — coarse composition, well-populated
* Space group — symmetry apex, symprec-dependent
* Crystal system — coarse symmetry, well-populated, sibling of lattice system
* Coordination environment (aggregated) — independent geometric axis, noisiest decoder
* (Wyckoff set, N atoms — available only conditionally, as flagged)

In a flow-matching de novo crystal generator, using the decoded endpoint prediction x̂₁(t) as the readout:

1. When does each discrete crystallographic attribute commit — the last t at which the decoded prediction differs from the generated value beyond tolerance τ — and how sensitive is that commitment time to τ?
2. Across trajectories, is each attribute's commitment time concentrated?
3. Across trajectories, is the pairwise commitment order stable enough to form a total order, a partial order, or neither?
4. At an early decision time chosen with reference to those curves, is the endpoint prediction predictive enough of eventual SUN-failure to prune trajectories before completion?


A hierarchy built from attributes that are coarsenings or composites of each other is mostly measuring the attribute algebra, not the model. The reason composition and coordination environment matter isn't just coverage — it's that they're the only attributes on genuinely independent axes, so an ordering among them (composition vs symmetry vs coordination) can't be a coarsening tautology or a decode-dependency

## Documentation

- **`commitment_curves_explained.ipynb`** — an educational notebook that derives the
  method from first principles on a 2-D toy flow with a closed-form marginal velocity
  field, so every step is drawn and numerically verified: why a deterministic ODE forces
  "readability" rather than "decision", why the `(1−t)` readout is the posterior mean and
  not a heuristic, why commitment is a curvature phenomenon, which attribute orderings are
  tautologies and which are findings, and why last-exit beats first-arrival. The final
  section runs the same two functions on `artifacts/dng_traj_recording.pt` and reproduces
  the §8 numbers below. **Start here if you are new to the method.**
- **`METHODS_commitment_curves.md`** — how commitment curves are actually computed,
  derived from first principles: the endpoint lens `x̂₁(t) = x_t + (1−t)·v_t` and the
  three conditions that make it valid, the decoder battery, the last-exit definition of
  τ, the confound corrections (P1-final, validity, base-distribution artifacts), the
  results as committed, and the gaps versus the plan. **Read this first** — it describes
  what the notebooks do, whereas the plan below describes what they were meant to do.
- **`PLAN_commitment_curves.md`** — the operational 0-to-1 plan and the locked research
  question. Phase 1 is partially implemented; see §9 of the methods doc for the delta.
- `csp.ipynb` — reconstruction (CSP) trajectories: single-trajectory dissection, then
  batch commitment analysis over ~500 validation samples.
- `dng.ipynb` — de novo generation: sanity gate, trajectory recording + lens artifact,
  composition lens, cross-axis commitment curves.
- `eda.ipynb` — superseded exploratory notebook, kept for history.

## Benchmarking on LeMat-GenBench

`lemat_genbench.ipynb` benchmarks the FlowMM DNG checkpoint on
[LeMat-GenBench](https://github.com/LeMaterial/lemat-genbench) (validity, distribution,
diversity, novelty, uniqueness, HHI, SUN, stability). It generates structures in the
`flowmm` (Python 3.9) kernel, exports CIFs, then shells out to LeMat-GenBench, which runs
in its own Python-3.11 `uv` environment.

**One-time setup** (the `lemat-genbench/` clone is git-ignored, so it's not in a fresh checkout):

```bash
# git-lfs is not required; the structure-matcher config skips the LFS fingerprint files
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/LeMaterial/lemat-genbench.git
cd lemat-genbench && uv sync && cd ..
```

Then run `lemat_genbench.ipynb` top to bottom (`flowmm` kernel). Notes:
- **No HuggingFace token needed** — the LeMat-Bulk novelty/SUN reference downloads anonymously (cached under `lemat-genbench/data`).
- The MLIP ensemble for stability/SUN uses **orb + mace**; **UMA (fairchem) is currently unavailable** (an `OCPCalculator` import mismatch + gated model), so its columns are `NaN`. Enable it with `uv sync --extra fairchem` plus a HuggingFace login that has accepted the UMA license.
- Stability's per-structure MLIP relaxation is the slow step; the shipped config runs MLIPs on CPU. Outputs land in `artifacts/lemat_genbench/` (CIFs) and `lemat-genbench/results_final/` (metrics JSON + extracted CSV).

The last section of the notebook estimates **where this model would land on the
[leaderboard](https://huggingface.co/spaces/LeMaterial/LeMat-GenBench)**. The leaderboard
rows come from the *private* dataset `LeMaterial/lemat-genbench-results`, so live fetch needs
a HuggingFace token with access (`HF_TOKEN`); without it, the cell falls back to an editable
**illustrative** reference table (placeholder numbers — replace with real values before
citing a ranking). Our extracted columns match the leaderboard's exactly, so once real rows
are available the comparison is apples-to-apples.