# Mem4ristor V6: Doubt-Modulated Coupling Against Synchrony in FitzHugh–Nagumo Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18620596.svg)](https://doi.org/10.5281/zenodo.18620596)
[![Tests](https://github.com/cafe-virtuel/Mem4ristor/actions/workflows/test.yml/badge.svg)](https://github.com/cafe-virtuel/Mem4ristor/actions/workflows/test.yml)
[![Preprint Guardian](https://github.com/cafe-virtuel/Mem4ristor/actions/workflows/guardian.yml/badge.svg)](https://github.com/cafe-virtuel/Mem4ristor/actions/workflows/guardian.yml)

**Mem4ristor V6** is a computational implementation of extended FitzHugh-Nagumo dynamics designed to investigate emergent critical states in neuromorphic networks. The model uses "Constitutional Doubt" ($u$) and "Structural Heretics" to keep networks out of synchrony: doubt drives the coupling into a regime where synchrony does not take hold, without hand-tuning. Weak noise is part of every run (it breaks the symmetry of homogeneous initial conditions). Neither chaos nor chimera states are claimed: no Lyapunov exponent and no local order-parameter map are computed in V6 (corrected 2026-11-27 after an external review).

> **Status**: V6.0.0 — arXiv Ready. See `PROJECT_STATUS.md` for the current state, and
> [`docs/CLAIMS_REGISTER.md`](docs/CLAIMS_REGISTER.md) for the claim-by-claim register
> (value, producing script, seeds, status). For an honest ledger of what holds and what
> has **fallen** — including six refuted claims, each with its number and its source —
> see [`docs/BILAN_FORCES_FAIBLESSES.md`](docs/BILAN_FORCES_FAIBLESSES.md) *(in French)*.
> `docs/limitations.md` is **superseded** and kept for history only.
>
> **Verify the numbers yourself — you no longer have to take our word for it.** Every
> published figure is recomputed from its data on each push:
> [`tools/`](tools/README.md), and the badge above.
>
> **Publication status (re-checked against the Zenodo API on 2026-09-03).** The code in this
> repository is **V6.0.0**. The **latest deposited version is V4.0.0** (2026-05-02, version DOI
> `10.5281/zenodo.19986042`); V5 and V6 have not been deposited. The badge above is the
> **concept DOI**, which always resolves to the most recent deposit. The current preprint
> (`docs/papers/preprint/preprint.tex`) is **neither submitted nor published on Zenodo**.

---
:fire: **[CLICK HERE FOR A 5-MINUTE DEMO](REPRODUCE_IN_5_MINUTES.md)** :fire:

---

## :microscope: Key Scientific Features

*   **Constitutional Doubt ($u$):** A dynamic state variable that modulates coupling polarity based on local uncertainty, enabling repulsive social coupling when doubt is high.
*   **Structural Heretics:** A subset of nodes with inverted stimulus perception. These act as causal structural walls that prevent consensus collapse.
*   **Levitating Sigmoid Coupling:** Smooth repulsive coupling via $\tanh(\pi(0.5-u)) + \delta$, eliminating the dead zone at $u=0.5$.
*   **Degree-Normalized Coupling:** Per-node coupling $D/\deg(i)$ prevents hub strangulation on Barabási-Albert networks.
*   **Anti-synchronization by coupling regime:** pinning doubt at its low baseline locks the network (synchrony 0.002 → 0.697), pinning it at the level the dynamics reach on their own does not — the effect is the coupling regime doubt sets, reached without hand-tuning.
*   **Sparse CSR Backend:** Automatic `scipy.sparse` conversion for $N > 1000$, yielding massive memory reductions.
*   **ART (Adaptive Reset Threshold):** Per-node reset threshold modulated by doubt history, preventing fatigue collapse.
*   **Metacognitive Plasticity:** Per-node learning rate modulated by local doubt, enabling adaptive memory consolidation.
*   **Compartmentalised Dynamics:** Multiple sub-personalities coexisting within the same network.
*   **Non-Local Coupling by Doubt Similarity:** Coupling between topologically distant nodes when their doubt states are correlated.

## :rocket: Installation

```bash
git clone https://github.com/cafe-virtuel/Mem4ristor.git
cd Mem4ristor
pip install -e .
```

*Note: The `-e` flag installs in editable mode, allowing you to modify source code without reinstalling.*

## :computer: Usage

### Quick Start (Python API)

```python
from mem4ristor.core import Mem4Network

# Initialize a lattice network (N=100, 15% heretics).
# Initial state is RANDOM here: pass cold_start=True for the paper's Cold Start Protocol.
net = Mem4Network(size=10, heretic_ratio=0.15, seed=42)

# Run 1000 steps with no external stimulus (endogenous regime).
# NB: at I_stimulus=0 the heretics are INERT -- they invert a stimulus that is zero.
for step in range(1000):
    net.step(I_stimulus=0.0)

# Calculate final entropy (measure of diversity)
print(f"Final System Entropy: {net.calculate_entropy():.4f}")
# See docs/CLAIMS_REGISTER.md for expected values and binning notes
```

### Scale-Free Networks

```python
import networkx as nx

# Create a Barabási-Albert scale-free network
G = nx.barabasi_albert_graph(100, 3, seed=42)
adj = nx.to_numpy_array(G)

# Use degree-linear normalization to prevent hub strangulation
net = Mem4Network(adjacency_matrix=adj, heretic_ratio=0.15,
                  coupling_norm='degree_linear', seed=42)

for step in range(3000):
    net.step(I_stimulus=0.0)   # endogenous regime: heretics inert here too

print(f"Scale-Free Entropy: {net.calculate_entropy():.4f}")
# Expected: ~3.18 with this exact snippet (seed=42, BA m=3, 3000 steps, V6.0.0).
```

> **On these two numbers.** They are what the snippets above print *as written* — measured on
> 2026-09-03 from a fresh clone. They are **demonstrations, not claims**: a single seed, and two
> different protocols (10x10 lattice / 1000 steps vs. BA m=3 / 3000 steps), so they must **not**
> be divided by one another to obtain a "recovery ratio" — an earlier version of this README did
> exactly that. The publishable figures are elsewhere, with their seed counts and their
> verification scripts: `H_stable = 4.09 +/- 0.19 bits` over 10 seeds on the 10x10 lattice
> (claim `C01`, see [`docs/CLAIMS_REGISTER.md`](docs/CLAIMS_REGISTER.md)), checked on every push
> by [`tools/preprint_guardian.py`](tools/README.md).

> **Heretics need a drive.** A heretic receives the external stimulus with inverted polarity,
> and nothing else. At `I_stimulus=0`, as in both snippets above, a network with 15% heretics
> and the same network with its heretic mask erased follow **bit-identical** trajectories.
> Under drive they are essential: on the paper's protocol (10x10 lattice, `I_stimulus=0.5`,
> `cold_start=True`, 3000 steps, 10 seeds), pairwise synchrony is `0.036` with heretics and
> `0.656` with the mask erased (`H_stable` 4.09 vs 3.55 bits). To see the effect, measure
> synchrony or `H` averaged over a window: the entropy of a single final snapshot can point the
> wrong way (seed 42: 4.37 with heretics, 4.64 without), because a heretic-free network
> oscillates in sync and a snapshot lands anywhere in the cycle.
> Script: [`experiments/p24_heretics_drive.py`](experiments/p24_heretics_drive.py).

### Running Demos

```bash
# Visual demo (phase dispersion, heretics, graph)
python experiments/demo_chimera.py
# Produces demo_chimera_output.png

# Full applied demo (sensory pipeline, hysteresis, scale-free sparse, phase diversity)
python examples/demo_applied.py
# Produces 5 PNG files
```

## :gear: Configuration

The model is highly configurable via `src/mem4ristor/config.yaml`. You can adjust:

*   **Dynamics:** `a`, `b`, `epsilon` (FHN parameters)
*   **Coupling:** `D` (Strength), `heretic_ratio`, `coupling_norm` (`uniform`, `degree_linear`, `spectral`)
*   **Doubt:** `epsilon_u`, `u_clamp`, `alpha_surprise` (meta-doubt gain)
*   **Hysteresis (V5):** `enabled`, `theta_low`, `theta_high`, `fatigue_rate`
*   **ART (V6):** `art_enabled`, `art_threshold`, `art_window`
*   **Noise:** `sigma_v`

## :test_tube: Testing

The repository includes a comprehensive test suite using `pytest`.

```bash
# Run all tests
pytest

# Run only robustness tests
pytest tests/test_robustness.py

# Run scientific regression tests
pytest tests/test_scientific_regression.py
```

## :open_file_folder: Repository Structure

### Core source — `src/mem4ristor/`

| File | Role |
|---|---|
| `dynamics.py` | **Heart of the model** — FHN + doubt ODE, epsilon_u_adaptive, Levitating Sigmoid, heretic polarity, ART, metacognitive plasticity, sparse CSR backend |
| `core.py` | High-level `Mem4Network` API facade — wraps `dynamics.py`, exposes `step()`, `sigma_social_override` hook |
| `config.py` + `config.yaml` | Default parameters (FHN a/b/eps, coupling D, doubt tau_u/eps_u/alpha_surprise, hysteresis thresholds, ART config) |
| `topology.py` | Graph utilities — Barabási-Albert, lattice, ER generators; Laplacian; degree normalization |
| `metrics.py` | Shannon entropy H_cog (5-bin), continuous H_cont (100-bin), pairwise synchrony, spatial mutual information |
| `sensory.py` | Sensory input frontend (visual/auditory preprocessing pipeline) |
| `cortex.py` | Cortex-level abstraction (hierarchical coupling) |
| `graph_utils.py` | NetworkX helpers, community detection, NMI computation |
| `inception.py` | Cold-start protocol implementation |
| `symbiosis.py` | CreativeProjector (Phase 4) + SymbioticSwarm |
| `viz.py` | Visualization helpers (phase portraits, entropy traces) |
| `sonification.py` | Audio output from doubt dynamics |
| `benchmarks/engine.py` | Benchmark harness for throughput and reproducibility |

### Applied demos and experimental modules — `examples/`

| File | Role |
|---|---|
| `hierarchy.py` | Hierarchical chimera orchestration |
| `arena.py` | Gladiator-style network competition |
| `mem4ristor_king.py` | "Philosopher King" — martial law, metacognition |
| `demo_*.py` | Standalone demonstrations (sensory, hysteresis, arena, swarm, etc.) |

### Tests — `tests/`

| File | What it validates |
|---|---|
| `test_scientific_regression.py` | Core scientific claims — H_cog, sync, topology phase transition |
| `test_sigma_social_override.py` | `sigma_social_override` hook correctness (ablation API) |
| `test_robustness.py` | Noise tolerance, large N (N=1200), integration stability |
| `test_adversarial.py` | Adversarial parameter inputs, edge cases |
| `test_kernel.py` | Levitating Sigmoid kernel, polarity switching |
| `test_v5_hysteresis.py` | Schmitt-trigger hysteresis and fatigue mechanism |
| `test_v5_art.py` | ART adaptive reset threshold (V6 core feature) |
| `test_v5_compartments.py` | Compartmentalised dynamics |
| `test_v5_metacognitive.py` | Metacognitive plasticity |
| `test_v5_nonlocal_coupling.py` | Non-local coupling by doubt similarity |
| `test_coordination_metrics.py` | Pairwise synchrony, mutual information metrics |
| `test_manus_v2.py` | Manus v2 compatibility regression |
| `test_fuzzing.py` | Random parameter fuzzing (stability boundary) |
| `exploits/` | Adversarial stress tests — topology attacks, stiffness, chaos |

### Experiments — `experiments/`

**Note:** On 2026-08-05, **30 scripts were moved back out of `experiments/scratch/`** (a
gitignored directory) into `experiments/`. Until then, the paths listed below existed in
this README but **not in a clone** — twelve versioned scripts depended on one of them.
Everything listed here is now versioned and present after `git clone`. Since 2026-11-28,
`experiments/scratch/` is **versioned too**: it holds exploratory scripts, and its archived
outputs in `figures/scratch/` are **historical** — often produced by an earlier version of the
core. Read `experiments/scratch/README.md` before citing a number from there.

**Paper 1 experiments** (produce CSV + PNG in `figures/`):

| Script | Produces | Description |
|---|---|---|
| `experiments/p2_sigma_social_ablation.py` | `p2_sigma_social_ablation.*` | FULL / SS_NOISE / SS_STATIC / FROZEN_U ablation (n=5 seeds) |
| `experiments/p2_spatial_mutual_information.py` | `p2_spatial_mutual_information.*` | I(v_i; v_j) vs hop distance, 4 conditions |
| `experiments/p2_tau_u_bifurcation.py` | `p2_tau_u_bifurcation.*` | tau_u sweep, forced regime (n=5 seeds) |
| `experiments/p2_tau_u_bifurcation_endogenous.py` | `p2_tau_u_bifurcation_endogenous.*` | tau_u sweep, I_stim=0 |
| `experiments/p2_stochastic_resonance_topology.py` | `p2_stochastic_resonance_topology.*` | SR curve by topology |
| `experiments/p2_finite_size_scaling.py` | `p2_finite_size_scaling.*` | N=25 to 1600 scaling |
| `experiments/p2_edge_betweenness_analysis.py` | `p2_edge_betweenness.*` | Edge betweenness vs diversity |
| `experiments/p2_delta_sweep.py` | `p2_delta_sweep.*` | delta offset sweep (Levitating Sigmoid) |
| `experiments/p2_doubt_community_detection.py` | `p2_doubt_community_detection.*` | NMI between structural and u-functional partitions |
| `experiments/p2_art_benchmark.py` | `p2_art_benchmark.*` | ART benchmark under sustained cognitive load |
| `experiments/p2_v5_combination.py` | `p2_v5_combination.*` | Metacognitive plasticity + compartments combined |
| `experiments/p2_compartments.py` | `p2_compartments.*` | Compartmentalised dynamics exploration |
| `experiments/p2_nonlocal_coupling.py` | `p2_nonlocal_coupling.*` | Non-local coupling by doubt similarity |

**SPICE validation** (Paper B) — these require **ngspice** on the `PATH`, which
`requirements.txt` cannot install; without it, claim `C11` cannot be replayed.
The SPICE netlists pin doubt at baseline and apply no stimulus: they validate the FHN
core only (see `experiments/p23_spice_digital_twin.py`, which needs no ngspice):

| Script | Description |
|---|---|
| `experiments/spice_mismatch_50seeds.py` | 50-seed MC campaign, BA m=5, Cohen's d validation |
| `experiments/spice_noise_calibration.py` | Derives eta=0.5 equivalence to sigma_equiv |
| `experiments/spice_mismatch_sweep.py` | RMS error sweep vs sigma_noise |
| `experiments/spice_validation.py` | SPICE vs Python side-by-side on 4x4 lattice |
| `experiments/spice_art_kirchhoff.py` | Kirchhoff law validation of ART in SPICE |
| `experiments/spice_p420_hfo2_memristor.py` | HfO2 memristor SPICE characterization |

**Binder cumulant / Finite-size scaling** (V6):

| Script | Description |
|---|---|
| `experiments/v6_binder_cumulant_u4.py` | Binder U4 cumulant FSS for spectral phase transition |
| `experiments/run_heroic_1600.py` | Large-scale validation N=1600 |
| `experiments/run_heroic_800.py` | Medium-scale validation N=800 |

### Scientific documents — `docs/`

| File | Description |
|---|---|
| `papers/preprint/preprint.tex` / `.pdf` | **Paper 1** — "Sustained Attractor Diversity in Doubt-Modulated FHN Networks" (28 pages, V6.0.0) |
| `papers/paper_B/paper_B.tex` / `.pdf` | **Paper B** — ⚠️ superseded: central claim refuted by `experiments/p23_spice_digital_twin.py`; kept as history, do not circulate as is |
| `papers/paper_2/paper_2.tex` / `.pdf` | **Paper 2** — Draft on doubt variable as anti-synchronization filter |
| `limitations.md` | ⚠️ **Superseded** — kept for history. Use `CLAIMS_REGISTER.md` and `BILAN_FORCES_FAIBLESSES.md` |
| `academic_history.md` | Full chronological history of the project |
| `theoretical_anchoring.md` | Mathematical foundations and literature connections |
| `scientific_report_v26.md` | Full scientific documentation |
| `unified_specification_v23.md` | Unified model specification |

### Project-level files

| File | Description |
|---|---|
| `PROJECT_STATUS.md` | **Living document** — current state, all experimental results, open questions |
| `REPRODUCE_IN_5_MINUTES.md` | **5-minute visual proof** — start here |
| `CHANGELOG_V3.md` | Version history with scientific changes per release |
| `HACKER_GUIDE.md` | Deep dive into the codebase for contributors |
| `CITATION.cff` | Machine-readable citation metadata |
| `ai_contributors.json` | AI collaboration log (Kimi, Edison, Manus, Claude) |
| `docs/CLAIMS_REGISTER.md` | **Claim-by-claim register** — value, producing script, seeds, status |
| `docs/BILAN_FORCES_FAIBLESSES.md` | **What holds and what fell**, one figure per statement *(in French)* |
| `tools/` | The guardrails that verify every published figure against its data |

### Figures — `figures/`

All figures are auto-generated by their corresponding experiment script. Key files:

| Figure | Generated by |
|---|---|
| `p2_sigma_social_ablation.png` | `experiments/p2_sigma_social_ablation.py` |
| `p2_tau_u_bifurcation.png` | `experiments/p2_tau_u_bifurcation.py` |
| `fiedler_phase_diagram.png` | `experiments/fiedler_phase_diagram.py` |
| `spice_50seeds_validation.png` | `experiments/spice_mismatch_50seeds.py` |
| `p2_doubt_community_detection.png` | `experiments/p2_doubt_community_detection.py` |
| `v6_binder_cumulant.png` | `experiments/v6_binder_cumulant_u4.py` |
| `p2_art_benchmark.png` | `experiments/p2_art_benchmark.py` |
| `spice_art_kirchhoff.png` | `experiments/spice_art_kirchhoff.py` |

## :scroll: Citation

If you use this code in your research, please cite:

```bibtex
@software{mem4ristor_zenodo,
  author       = {Julien Chauvin},
  title        = {Sustained Attractor Diversity in Doubt-Modulated FitzHugh-Nagumo Networks:
                  Spectral Dead Zone and Chimera States on Scale-Free Topologies},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {V4.0.0},
  doi          = {10.5281/zenodo.18620596},
  url          = {https://doi.org/10.5281/zenodo.18620596},
  note         = {Concept DOI; resolves to the latest deposit. Latest deposited version is
                  V4.0.0 (2026-05-02, DOI 10.5281/zenodo.19986042). The code in this
                  repository is V6.0.0 and has not been deposited.}
}
```

## :page_facing_up: License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## :handshake: Let's Connect

I am an independent researcher looking for an **arXiv endorsement** (e.g., in `nlin.AO` or `cs.NE`) to publish the preprint associated with this code.

If the demo intrigues you, I would be honored to discuss the methodology with you. You can reach out directly via:
* **Email:** contact@cafevirtuel.org
* **X / Twitter:** [@Jusyl80](https://x.com/Jusyl80)

Julien Chauvin