# Flow Matching De Novo Generation Commitment Curve Semantic Analysis

Crystallographic attributes:
* Composition (exact species multiset) — axis representative, exact decoder
* Number of distinct elements — coarse composition, well-populated
* Space group — symmetry apex, symprec-dependent
* Crystal system — coarse symmetry, well-populated, sibling of lattice system
* Coordination environment (aggregated) — independent geometric axis, noisiest decoder
* (Wyckoff set, N atoms — available only conditionally, as flagged)

In a flow-matching de novo crystal generator, using the decoded endpoint prediction x̂₁(t) as the readout:

1. When does each discrete crystallographic attribute commit — its last-exit time, the last t at which the decoded prediction differs from the generated value beyond tolerance τ — and how sensitive is that commitment time to τ?
2. Across trajectories, is each attribute's commitment time concentrated?
3. Across trajectories, is the pairwise commitment order stable enough to form a total order, a partial order, or neither?
4. At an early decision time chosen with reference to those curves, is the endpoint prediction predictive enough of eventual SUN-failure to prune trajectories before completion?