# P5 — Applications Colonne B Ciblées & Manuscrit arXiv Concis (`p34`, `p35` & `mem4ristor_arxiv.pdf`)

**Statut :** Validé et vérifié (`2026-12-03`).  
**Règle d'hygiène & isolation :** Les expériences P5 (`p34` GNN hétérophiles et `p35` débat anti-sycophantie) appartiennent strictement à la **Colonne B exploratoire**. Aucun fichier du cœur V6 (`dynamics.py`, `topology.py`, `core.py`, `config.yaml`, `metrics.py`, `__init__.py`, `VERSION`, `pyproject.toml`) ni [`preprint.tex`](./papers/preprint/preprint.tex) n'a été modifié.

---

## 1. P5-A — Propagation sur graphes hétérophiles cSBM (`p34`)

Script reproductible : [`p34_v7_heterophilic_gnn.py`](../experiments/p34_v7_heterophilic_gnn.py) (`N = 400`, 4 classes, degré moyen `6`, `F_dim = 32`, `centroid_sigma = 0.36`, `noise_sigma = 1.0`, `EPOCHS = 120`, 5 graines `range(5)`).

![P5-A GNN heterophile cSBM](../figures/p34_v7_heterophilic_gnn.png)

### 1.1 Découverte technique : centrage sous ReLU pour restaurer la dualité de signe

Après une activation ReLU ($h_i \ge 0$), la similarité cosinus brute reste confinée au quadrant positif ($> +0{,}5$) : le contrôle V7 brut saturait à $u \approx 0$ sur tous les graphes. Le centrage par graphe avant cosinus, $\tilde{h}_i = h_i - \frac{1}{N}\sum_j h_j$, restaure la corrélation signée $r_{\mathrm{loc},i} = \cos(\tilde{h}_i, (W_{\mathrm{mean}}\tilde{h})_i)$ (`-0,070` à `h = 0,05` vs `+0,132` à `h = 0,90`) et permet un basculement homéostatique **sans aucun paramètre appris supplémentaire** ($k_h = 1{,}2$, `1188` paramètres comme `MLP` et `GCN_Res`, contre `1252` pour `FAGCN_Learned`).

### 1.2 Spectre d'homophilie (`p34_gnn_homophily_spectrum.csv`, $L = 4$ couches)

| `h_target` (`realized`) | `MLP` | `GCN_Res` | `Mem4GNN_AntiSync` (`u`) | **`Mem4GNN_Signed` (Acc)** | **`Mem4GNN_Signed` (`mean_u` / $E_{\mathrm{rel}}$)** | `FAGCN_Learned` |
|---|---|---|---|---|---|---|
| `0,05` (`0,0514`) | `0,7825` | `0,4300` | `0,7100` (`0,6768`) | **`0,7825`** | **`0,8770`** / `1,5905` | `0,8300` |
| `0,15` (`0,1562`) | `0,7975` | `0,5725` | `0,7050` (`0,6789`) | **`0,7850`** | **`0,7713`** / `1,4485` | `0,7825` |
| `0,30` (`0,3170`) | `0,7900` | `0,7125` | `0,7700` (`0,7153`) | `0,7825` | `0,5016` / `1,1363` | `0,7875` |
| `0,50` (`0,5173`) | `0,8150` | `0,8850` | `0,7550` (`0,7503`) | `0,8450` | `0,2240` / `0,7208` | `0,8675` |
| `0,70` (`0,7176`) | `0,8150` | `0,9575` | `0,7125` (`0,8060`) | `0,9075` | `0,0684` / `0,4493` | `0,9325` |
| `0,90` (`0,9103`) | `0,7875` | `0,9925` | `0,6850` (`0,8406`) | **`0,9325`** | **`0,0264`** / `0,3222` | `0,9875` |

### 1.3 Profondeur de propagation (`p34_gnn_oversmoothing_depth.csv`, $L = 2\dots 32$) et bilan loyal

- En régime hétérophile (`h = 0,10`), `Mem4GNN_Signed` devance `GCN_Res` jusqu'à $L = 8$ (`0,7825 -> 0,7625 -> 0,6750` vs `0,7025 -> 0,5425 -> 0,3150`), puis **sur-accentue** les hautes fréquences aux grandes profondeurs (`0,5325` à $L=16$, `0,3675` à $L=32$), là où `Mem4GNN_AntiSync` garde `0,6825` et `FAGCN_Learned` (attention apprise) reste à `0,8150`.
- En régime homophile (`h = 0,85`), `Mem4GNN_Signed` conserve l'énergie de Dirichlet contre l'effondrement exponentiel (`E_rel = 0,659` à $L=32$ vs `0,0277` pour `GCN_Res` et `0,00019` pour `GCN_Plain`), tout en cédant du terrain en précision à $L=32$ (`0,7600` vs `0,9825` `GCN_Res` et `0,9800` `FAGCN_Learned`).

---

## 2. P5-B — Débat multi-agents anti-sycophantie en espace d'embeddings (`p35`)

Script reproductible : [`p35_v7_anti_sycophancy_debate.py`](../experiments/p35_v7_anti_sycophancy_debate.py) (`N = 20` agents sur `BA(20, 3)` dans $\mathbb{R}^{16}$, `T = 60` tours, `30` graines `range(30)`, attraction vérité minoritaire `EV_PULL = 0,06` sur `20 %` des nœuds face à `TRAP_PULL = 0,04` à $\cos = -0{,}5$).

![P5-B Debat anti-sycophantie V7](../figures/p35_v7_anti_sycophancy_debate.png)

### 2.1 Piège de sycophantie (`p35_debate_sycophancy.csv`)

| Protocole | `trap = 0,60` (Surv. / Peak / Acc. moy.) | `trap = 0,70` (Surv. / Peak / Acc. moy.) | `trap = 0,80` (Surv. / Peak / Acc. moy.) | `diversity_mean` | `u_mean` (`repulsive_rate`) |
|---|---|---|---|---|---|
| `Standard_Debate` | `0,1000` / `0,26575` / `0,6333` | `0,0000` / `0,20974` / `0,4667` | `0,0000` / `0,15658` / `0,2000` | `0,05412 -> 0,05319` | `0,050` (`0,000`) |
| `Fixed_High_Temp` | `0,4333` / `0,48241` / `0,6667` | `0,4333` / `0,47565` / `0,5667` | `0,4333` / `0,46822` / `0,5000` | `0,94226 -> 0,94010` | `0,050` (`0,000`) |
| `Random_Devils_Advocate` | `0,9667` / `0,76211` / `0,3333` | `0,8667` / `0,73392` / `0,3333` | `0,8333` / `0,70372` / `0,1000` | `0,37426 -> 0,32376` | `0,050` (`0,481..0,471`) |
| `V6_Mag_Doubt` | `1,0000` / `0,82485` / `0,4333` | `1,0000` / `0,82680` / `0,4667` | `1,0000` / `0,82652` / `0,4667` | `0,883 -> 0,885` | `1,000` (`0,999..0,996`) |
| **`V7_Homeo_Debate`** | **`1,0000` / `0,82348`** / `0,4667` | **`1,0000` / `0,82572`** / `0,3000` | **`1,0000` / `0,84414`** / `0,4333` | **`0,860 -> 0,865`** | **`0,538 -> 0,444`** (`0,486..0,476`) |

### 2.2 Contrôle honnête sans piège (`p35_debate_nontrap_control.csv`, `majority_correct`)

- Lorsque la majorité (`70 %`) possède déjà le signal vrai (`majority_correct`), `Standard_Debate` (`consensus_acc = 1,0000`, `cos = 0,63707`, `div = 0,05307`) et `Random_Devils_Advocate` (`1,0000`, `cos = 0,59386`, `div = 0,43773`) l'emportent sur lecture par moyenne aveugle face à `V7_Homeo_Debate` (`consensus_acc = 0,6333`, `cos = 0,11050`, `div = 0,87773`, `u_mean = 0,48036`) et `V6_Mag_Doubt` (`0,5000`, `u = 1,000`).
- **Frontière exacte :** le doute homéostatique V7 ne remplace pas un vote majoritaire par moyenne vectorielle ; c'est un **mécanisme de préservation des hypothèses minoritaires** (`100 %` de survie contre `0–10 %` standard sous piège de sycophantie), conçu pour alimenter un **vérificateur ou juge externe**.

---

## 3. P5-C — Manuscrit arXiv concis (`mem4ristor_arxiv.tex` → `15` pages PDF)

- **Source LaTeX :** [`docs/papers/arxiv_submission/mem4ristor_arxiv.tex`](./papers/arxiv_submission/mem4ristor_arxiv.tex) (aucune modification du preprint V6 [`preprint.tex`](./papers/preprint/preprint.tex)).
- **PDF compilé :** [`docs/papers/arxiv_submission/mem4ristor_arxiv.pdf`](./papers/arxiv_submission/mem4ristor_arxiv.pdf) — compilé proprement en double passe via `pdflatex` (MiKTeX 24.1), **`15 pages`** (`3 726 898` octets, recompilé le 05/12/2026 après correction des formulations trop fortes), **0 erreur LaTeX**, **0 référence indéfinie**, **0 Overfull `\hbox`**, couvrant de façon autonome le cœur V6 + dissection `k_harm`, l'analyse de stabilité linéaire d'un modèle réduit en $\lambda_{\max}(\tilde{L})$ ($T_{\mathrm{NS}} = 455{,}76$ pas), l'architecture V7 (`p31`), les simulations STNO/RC et la netlist hybride NGSpice 46 `2N2222` (`p32`–`p33`) et les applications exploratoires Colonne B (`p34` cSBM, `p36` 8 graphes réels, `p35` débat vectoriel & `p37` contre-test LLM local 8B avec juge aveugle).
- **Tests associés :** [`tests/test_p5_applications.py`](../tests/test_p5_applications.py) (`4/4` tests couvrant `p34`, `p35` et le budget strict `12–15` pages du PDF).
