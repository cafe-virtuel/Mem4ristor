# Architecture V7 Opt-In — Doute Homéostatique par Co-Mouvement (P3 / `p31`)

**Statut :** Implémenté en module opt-in strictement isolé (`src/mem4ristor/v7.py`, `2026-12-03`).  
**Règle de préservation :** Aucun fichier du cœur V6 (`dynamics.py`, `topology.py`, `core.py`, `config.yaml`, `metrics.py`, `__init__.py`, `VERSION`, `pyproject.toml`) ni du preprint `V6.0.1` (`docs/papers/preprint/*`) n'a été modifié.

---

## 1. Motivation et diagnostic V6 → V7

Deux limites structurelles du cœur V6 avaient été identifiées lors de l'audit du `2026-12-03` (`p28`, `p29`, `p30`) :

1. **Zone morte sur graphes denses (théorème P2 / [`THEOREM_LAMBDA_MAX.md`](./THEOREM_LAMBDA_MAX.md)) :** sous normalisation `degree_linear`, le couplage effectif croît comme $\Pi = k_{\mathrm{harm}} \lambda_{\max}(\tilde{L})$, déclenchant l'instabilité de Neimark–Sacker / Euler discret dès que $\Pi > \Pi_c(\Delta t, u)$.
2. **Dérive unidirectionnelle du doute V6 (`|lv|`) :** dans V6, le doute $u_i$ intègre l'amplitude $|L v_i|$ avec rétroaction positive sans consigne de retour : en présence d'hétérogénéité (15 % d'hérétiques ou bruit soutenu), $u_i(t)$ sature à $u = 1$ et ne redescend pas lorsque le stimulus redevient nul.

La branche opt-in V7 (`HomeostaticMem4Network`) combine les deux correctifs validés dans `p29` et `p30`.

---

## 2. Équations du modèle V7

### 2.1 Opérateur de couplage découplé du degré

À partir de la matrice d'adjacence statique $A$ (dense ou sparse CSR, copiée défensivement sans aucun *rewiring* caché), on définit la moyenne des voisins $W_{\mathrm{mean}} = D^{-1} A = I - \tilde{L}$ et un gain fixe $g = \text{coupling\_gain}$ (`4.0` par défaut) indépendant de la densité du graphe :

$$
(lv)_i = g \left( (W_{\mathrm{mean}} v)_i - v_i \right) = -g \, (\tilde{L} v)_i
$$

La dynamique membranaire et lente suit la même base FitzHugh–Nagumo + auto-inhibition que V6 ($\Delta t = 0{,}05$, $D_{\mathrm{eff}} = D \cdot d_{\mathrm{scale}} = 0{,}015$, $u_f(u_i) = \tanh(\pi(0{,}5 - u_i)) + 0{,}01$) :

$$
\Delta v_i = \left( v_i - \frac{v_i^3}{5} - w_i + I_{\mathrm{eff}, i} + D_{\mathrm{eff}} u_f(u_i) (lv)_i - \alpha_{\mathrm{self}} \tanh(v_i) + \eta_i \right) \Delta t
$$

### 2.2 Borne analytique P2 sur le gain $g$

D'après le théorème P2 (`theoretical_ignition_gain()`), la borne d'allumage répulsif vaut pour tout graphe symétrique connexe :

$$
g_c(u) = \frac{\sigma_{\mathrm{Euler}}(\Delta t)}{(-D_{\mathrm{eff}}\, u_f(u))\, \lambda_{\max}(\tilde{L})}, \qquad \sigma_{\mathrm{Euler}}(0{,}05) = 0{,}105522
$$

- Sur les graphes Barabási–Albert pour $m \ge 2$ (`lambda_max <= 1,820`), $g_c(1{,}0) \ge 4{,}26 > 4{,}0$ : le gain par défaut $g = 4{,}0$ reste sous-critique même au plafond $u = 1$.
- Pour la stabilité linéaire de l'état de repos homogène (modèle réduit : $I = 0$, sans bruit ni plasticité) sur **tout** graphe non orienté (y compris bipartis/arbres/étoiles où $\lambda_{\max}(\tilde{L}) = 2{,}0$) jusqu'à $u = 1{,}0$, il suffit de choisir $g < \sigma_{\mathrm{Euler}} / (-2 D_{\mathrm{eff}} u_f(1{,}0)) = 3{,}877$. En régime `homeostatic_comove` sur `BA m=1` ($\lambda_{\max} = 2{,}0$), $u$ reste régulé autour de $0{,}46$–$0{,}77$, maintenant $g_c(u) > 4{,}0$.

### 2.3 Détecteur de co-mouvement passe-bande invariant d'échelle

Pour chaque nœud $i$, un double filtre RC causal sur la trace observable $v_i(t)$ ($\tau_{\mathrm{fast}} = 0{,}5$, $\tau_{\mathrm{slow}} = 5{,}0$) extrait les fluctuations dynamiques locales puis mesure leur corrélation EMA de Pearson causalement ($\beta_{\mathrm{ema}} = 0{,}02$, $\varepsilon_r = 10^{-6}$) avec le voisinage moyen :

$$
\mathrm{bp}_i = v_{\mathrm{fast}, i} - v_{\mathrm{slow}, i}, \qquad \mathrm{bp}_{\mathrm{nb}, i} = (W_{\mathrm{mean}}\, \mathrm{bp})_i, \qquad r_{\mathrm{loc}, i} = \frac{\mathrm{EMA}(\mathrm{bp}_i \, \mathrm{bp}_{\mathrm{nb}, i})}{\sqrt{\mathrm{EMA}(\mathrm{bp}_i^2)\, \mathrm{EMA}(\mathrm{bp}_{\mathrm{nb}, i}^2)} + \varepsilon_r}
$$

Le doute homéostatique intègre l'écart à la consigne $r_{\mathrm{target}} = 0{,}05$ ($k_{\mathrm{homeo}} = 0{,}4$) :

$$
u_i(t + \Delta t) = \mathrm{clip}\!\left(u_i(t) + k_{\mathrm{homeo}} (r_{\mathrm{loc}, i} - r_{\mathrm{target}}) \Delta t,\; u_{\min},\; u_{\max}\right)
$$

---

## 3. Utilisation API (`src/mem4ristor/v7.py`)

```python
import networkx as nx
from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network

adj = nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=42), dtype=float)
cfg = HomeostaticConfig(doubt_mode="homeostatic_comove", coupling_gain=4.0, r_target=0.05)
net = HomeostaticMem4Network(adj, config=cfg, seed=42, cold_start=True)

print("lambda_max =", net.spectral_lambda_max())
print("g_c(u=0.99) =", net.theoretical_ignition_gain(u=0.99))

trace = net.run(steps=3000, I_stimulus=0.5, sample_every=10, burn_in=1500)
```

Modes disponibles dans `HomeostaticConfig.doubt_mode` : `"homeostatic_comove"` (défaut V7), `"frozen"` (contrôle figé) et `"v6_positive"` (ablation utilisant $|lv|$ sur la même base découplée).

---

## 4. Résultats quantitatifs multi-topologies et benchmarks (`p31`)

Protocole : `experiments/p31_v7_homeostatic_benchmark.py`, 10 graines `[42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]`, $N = 100$, flux de bruit apparié entre bras, 15 % d'hérétiques fixes.

![Benchmark complet V7 P31](../figures/p31_v7_homeostatic_benchmark.png)

### 4.1 Cycle non stationnaire 3 phases (`I = 0.5 -> 0.0 -> 1.2`) sur 4 topologies

Source : `figures/p31_nonstationary_topologies.csv` (3000 pas/phase, seconde moitié analysée). **4/4 critères P29 (`G1..G4`) validés sur toutes les topologies testées :**

| Topologie | Critères `G1..G4` | `v6_positive` `u` (P1 / P2 / P3) | `V7` `u` (P1 / P2 / P3) | `V7` `sync` P1 vs `frozen_low` | Réduction `sd_x` P2 vs `frozen_high` |
|---|---|---|---|---|---|
| `BA_m3` | **4/4 PASS** | `0,794 / 0,993 / 1,000` | `0,842 / 0,485 / 0,761` | `0,449` vs `0,940` | **-63,5 %** (`0,500` vs `1,369`) |
| `BA_m5` | **4/4 PASS** | `0,838 / 0,991 / 1,000` | `0,871 / 0,490 / 0,802` | `0,452` vs `0,941` | **-61,0 %** (`0,468` vs `1,202`) |
| `BA_m10` | **4/4 PASS** | `0,895 / 0,994 / 1,000` | `0,898 / 0,498 / 0,858` | `0,475` vs `0,944` | **-52,4 %** (`0,486` vs `1,021`) |
| `Ring_k8` | **4/4 PASS** | `0,832 / 0,974 / 1,000` | `0,890 / 0,480 / 0,850` | `0,463` vs `0,940` | **-60,3 %** (`0,462` vs `1,164`) |

Contrairement à `v6_positive` qui sature définitivement à $u \approx 0{,}993$–$1{,}000$ dès P2 (`I=0`), le régulateur V7 redescend à `u ≈ 0,48–0,50` au repos et remonte à `0,76–0,86` sous fort stimulus `P3`.

### 4.2 Invariance d'échelle du détecteur passe-bande (`S` de $10^{-2}$ à $10^2$)

Source : `figures/p31_scale_invariance.csv` (10 graines sur `BA_m3`, signal rythmique commun + bruit hétérogène multiplié par $S$).

| Échelle $S$ | `V7 local_r` (moy ± std) | `V6 |lv|` (moy) |
|---|---|---|
| `0,01` | `0,94279 ± 0,00072` *(plancher `corr_eps=1e-6`)* | `0,01241` |
| `0,1` | `0,98698 ± 0,00056` | `0,12412` |
| `1,0` | `0,98744 ± 0,00056` | `1,24124` |
| `10,0` | `0,98744 ± 0,00056` | `12,41244` |
| `100,0` | `0,98744 ± 0,00056` | `124,12442` |

Sur 3 décades ($S \in [0{,}1,\, 100]$), `local_r` varie de moins de `0,0005`, tandis que `|lv|` est multiplié par `1 000×` (`10 000×` sur $[10^{-2}, 10^2]$). À très faible amplitude ($S = 0{,}01$), le régulateur numérique $\varepsilon_r = 10^{-6}$ au dénominateur abaisse légèrement `local_r` (`0,9428`), phénomène documenté et transparent.

### 4.3 Balayage de densité Barabási–Albert (`m = 1..20`) : V6 `degree_linear` vs V7

Source : `figures/p31_dense_survival.csv` (réseau V6 `Mem4Network(coupling_norm='degree_linear', rewire_threshold=999.0)` vs V7 `HomeostaticMem4Network`, 10 graines, 2000 pas).

| $m$ | $k_{\mathrm{harm}}$ | $\lambda_{\max}(\tilde{L})$ | V6 `H_cont` ($I=0 / 0{,}5$) | V6 `u` ($I=0 / 0{,}5$) | V7 `H_cont` ($I=0 / 0{,}5$) | V7 `u` ($I=0 / 0{,}5$) | V6 `|v|<3` ($I=0{,}5$) | V7 `|v|<3` ($I=0{,}5$) |
|---|---|---|---|---|---|---|---|---|
| `1` | `1,287` | `2,0000` | `3,083 / 3,540` | `0,124 / 0,331` | `3,782 / 4,265` | `0,457 / 0,774` | `1,0` | `1,0` |
| `3` | `4,250` | `1,7019` | `2,927 / 4,089` | `0,208 / 0,932` | `3,644 / 4,122` | `0,485 / 0,900` | `1,0` | `1,0` |
| `8` | `11,789` | `1,4496` | `3,353 / 2,991` | `0,602 / 0,998` | `3,499 / 3,988` | `0,516 / 0,914` | `1,0` | `1,0` |
| `15` | `21,776` | `1,3387` | `2,530 / 2,470` | `0,994 / 1,000` | `3,486 / 3,947` | `0,513 / 0,915` | `0,0` *(excès Euler)* | `1,0` |
| `20` | `28,001` | `1,3058` | `2,241 / 3,643` | `1,000 / 1,000` | `3,473 / 3,948` | `0,517 / 0,915` | `0,0` *(excès Euler)* | `1,0` |

Dès $m \ge 15$, V6 sature à $u \approx 1{,}000$, voit son entropie chuter jusqu'à `2,241 bits` ($I=0$) / `2,470 bits` ($m=15, I=0{,}5$) et dépasse $|v| > 3{,}0$ sur `10/10` graines à $I=0{,}5$ (avec rebond d'artefact limite-cycle `sd_x = 0,991`, `v_max = 3,056` à $m=20$), alors que V7 reste borné sur `10/10` graines et maintient un plateau quasi constant (`3,47–3,78 bits` à $I=0$, `3,95–4,26 bits` à $I=0{,}5$).

### 4.4 Frontière de Pareto sur la consigne `r_target` (`BA_m3`)

Source : `figures/p31_rtarget_tradeoff.csv`.

| `r_target` | `P1 u` | `P2 u` | `P3 u` | `P2 sd_x` | $\Delta u(P1 \to P2)$ | `P1 sync` | `P1 H_cont` (bits) | Critères |
|---|---|---|---|---|---|---|---|---|
| `-0,10` | `0,863` | `0,555` | `0,779` | `0,542` | `0,308` | `0,404` | `4,699` | `4/4` |
| `-0,05` | `0,856` | `0,525` | `0,770` | `0,525` | `0,331` | `0,419` | `4,693` | `4/4` |
| `0,00` | `0,849` | `0,511` | `0,777` | `0,508` | `0,338` | `0,435` | `4,682` | `4/4` |
| **`0,05`** *(défaut)* | `0,842` | `0,485` | `0,761` | `0,500` | `0,357` | `0,449` | `4,677` | **`4/4`** |
| `0,15` | `0,827` | `0,433` | `0,750` | `0,442` | `0,394` | `0,479` | `4,659` | `4/4` |
| `0,30` | `0,799` | `0,367` | `0,720` | `0,397` | `0,432` | `0,522` | `4,620` | `4/4` |

Le choix `r_target` matérialise un compromis explicite : augmenter `r_target` de `-0,10` à `+0,30` améliore le retour au calme (`P2 sd_x`: `0,542 -> 0,397`, récupération `Delta_u`: `0,308 -> 0,432`), au prix d'une légère remontée de la synchronisation active (`P1 sync`: `0,404 -> 0,522`) et d'une faible baisse d'entropie active (`4,699 -> 4,620 bits`).

---

## 5. Validation physique P4 et prochaines étapes (P5)

- **Validation physique réalisée dans P4 ([`P4_PHYSICAL_VALIDATION.md`](./P4_PHYSICAL_VALIDATION.md), `p32` & `p33`) :**
  - **Substrat STNO `B6` (`p32`) :** à gain capteur nul (`gain_u = 1`), `V7_RF` se passe du gain ×41 qu'exigeait V6 — par construction, son corrélateur étant invariant d'échelle, et sans bruit de lecture modélisé ($d = +5{,}59$ à $+8{,}56$ sur BA $m=3$, $+2{,}31$ à $+3{,}57$ sur grille, contre $d \approx 0$ pour `V6_RAW`).
  - **Baselines RC passives (`p32`) :** `LEAKY_RC_FLUX` conserve `1,000` en 1D scalaire (vs `V7_DOUBT_LV = 0,925`), mais sur réseau non stationnaire `BA_m3` un contrôleur RC passif d'amplitude échoue `1/4` contre `4/4` pour V7.
  - **NGSpice 46, simulation (`p33`) :** cellule de Gilbert 6 BJT à $R^2 = 0{,}99999$ (`367,5 µW` ; attendu par la physique de la paire différentielle) et netlist hybride 16 nœuds — 32 BJT `2N2222` pour le seul noyau tanh, FHN, multiplieurs et corrélateur en sources comportementales idéales — qui suit Python V7 sur le protocole à 3 bras (`-69,3 %` sur `sd_x` P2 vs `SPICE_FROZEN_HIGH`) ; la nomenclature « < 30 € » ne couvre que les paires, suiveurs et passifs.
- **Suites ouvertes (P5) :** GNN hétérophiles, régulation anti-sycophantie multi-LLM, maquette breadboard physique et condensation du manuscrit arXiv.
