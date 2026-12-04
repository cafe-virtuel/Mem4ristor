# P6 — Validation GNN sur 8 Graphes Hétérophiles et Homophiles Réels (`p36`)

**Statut :** Validé et vérifié (`2026-12-04`).  
**Périmètre Colonne B & Isolation :** Expérience applicative Colonne B prolongeant [`p34`](../experiments/p34_v7_heterophilic_gnn.py) des graphes synthétiques cSBM vers 8 jeux de données réels standards. Aucun fichier du cœur V6 (`dynamics.py`, `topology.py`, `core.py`, `config.yaml`, `metrics.py`, `__init__.py`, `VERSION`, `pyproject.toml`) ni [`preprint.tex`](./papers/preprint/preprint.tex) n'a été modifié. Les téléchargements bruts restent cachés localement sous `data/real_graphs/` (ignoré par `.gitignore`).

Script reproductible : [`p36_v7_real_heterophilic_gnn.py`](../experiments/p36_v7_real_heterophilic_gnn.py).

![P6 Graphes Heterophiles Reels](../figures/p36_v7_real_heterophilic_gnn.png)

---

## 1. Protocole expérimental loyal (zéro fuite, zéro réglage par dataset)

- **8 graphes réels couvrant tout le spectre réel ($h_{\mathrm{edge}} \in [0{,}061 ;\, 0{,}810]$) :**
  - **WebKB (`texas`, `cornell`, `wisconsin`) & `actor` :** graphes et 10 splits officiels Geom-GCN (`split_0.6_0.2_{0..9}.npz`, Pei et al. ICLR 2020).
  - **Wikipédia dédupliqué (`squirrel_filtered`, `chameleon_filtered`) :** versions filtrées sans nœuds dupliqués et 10 splits officiels (Platonov et al. ICLR 2023).
  - **Contrôles homophiles de citations (`citeseer`, `cora`) :** archives CSR Shchur et al., 10 splits stratifiés déterministes `48 % / 32 % / 20 %`.
- **Hyperparamètres figés identiques pour tous les graphes et modèles :** largeur cachée $d_h = 64$, `dropout = 0,50`, Adam (`lr = 0,01`, `weight_decay = 5e-4`), `EPOCHS = 150`, arrêt précoce sur validation (`PATIENCE = 25`), agrégation sparse `W_mean` CSR exacte sans boucle sur soi.
- **Zéro paramètre d'attention supplémentaire pour Mem4ristor :** `MLP`, `GCN_Plain`, `GCN_Res`, `Mem4GNN_AntiSync`, `Mem4GNN_Signed` et `Mem4GNN_Anchored` partagent exactement le même nombre de paramètres (`109 381` sur WebKB, `60 037` sur Actor, `134 085` sur Squirrel-f, `149 189` sur Chameleon-f, `237 446` sur CiteSeer, `92 231` sur Cora), tandis que `FAGCN_Learned` ajoute `+128` paramètres d'attention apprise par arête (`+2*d_h`).

---

## 2. Benchmark complet à $L = 4$ couches sur 10 splits (`p36_real_graphs_benchmark.csv`)

| Dataset (`N / E`) | $h_{\mathrm{edge}}$ / $h_{\mathrm{adj}}$ / `feat_cos_h` | `MLP` | `GCN_Plain` | `GCN_Res` | `Mem4_AntiSync` (`u`) | `Mem4_Signed` (`u`) | **`Mem4_Anchored`** (`u`) | `FAGCN_Learned` |
|---|---|---|---|---|---|---|---|---|
| `texas` (`183 / 279`) | `0,061` / `-0,294` / `0,024` | **`0,8297`** | `0,6568` | `0,5784` | `0,6487` (`0,712`) | `0,6514` (`0,622`) | `0,7054` (`0,645`) | `0,7622` |
| `cornell` (`183 / 277`) | `0,123` / `-0,220` / `0,043` | **`0,7432`** | `0,5297` | `0,4243` | `0,5730` (`0,732`) | `0,5865` (`0,506`) | `0,6460` (`0,582`) | `0,7135` |
| `wisconsin` (`251 / 450`) | `0,178` / `-0,173` / `0,056` | **`0,8118`** | `0,6177` | `0,5177` | `0,7216` (`0,752`) | `0,7216` (`0,498`) | `0,7824` (`0,568`) | `0,7961` |
| `squirrel_f` (`2223 / 46998`) | `0,207` / `0,009` / `0,012` | `0,3349` | **`0,3509`** | `0,3448` | `0,3411` (`0,618`) | `0,3260` (`0,338`) | `0,3260` (`0,369`) | `0,3351` |
| `actor` (`7600 / 26659`) | `0,217` / `0,003` / `-0,00005` | `0,3457` | `0,2603` | `0,3015` | `0,3349` (`0,633`) | **`0,3463`** (`0,556`) | `0,3443` (`0,556`) | `0,3447` |
| `chameleon_f` (`890 / 8854`) | `0,236` / `0,030` / `0,013` | `0,3264` | **`0,3744`** | `0,3686` | `0,2990` (`0,703`) | `0,3413` (`0,321`) | `0,3416` (`0,300`) | `0,3376` |
| `citeseer` (`3312 / 4536`) | `0,738` / `0,673` / `0,152` | `0,7209` | `0,7263` | `0,7510` | `0,5297` (`0,622`) | **`0,7576`** (`0,040`) | `0,7558` (`0,061`) | `0,7563` |
| `cora` (`2708 / 5278`) | `0,810` / `0,771` / `0,116` | `0,7304` | `0,8357` | **`0,8678`** | `0,4729` (`0,691`) | `0,8672` (`0,035`) | `0,8519` (`0,049`) | `0,8573` |

---

## 3. Résistance en profondeur ($L = 1 \dots 16$, 5 splits — `p36_real_graphs_depth.csv`)

L'ajout d'un ancrage initial sans paramètre (`Mem4GNN_Anchored`, $\beta = 0{,}30$) résout le problème de sur-amplification haute fréquence observé dans [`p34`](../experiments/p34_v7_heterophilic_gnn.py) et stabilise à la fois les graphes hétérophiles et homophiles :

| Dataset | $L$ | `GCN_Plain` | `GCN_Res` | `Mem4_Signed` (`u` / $E_{\mathrm{rel}}$) | **`Mem4_Anchored`** (`u` / $E_{\mathrm{rel}}$) | `FAGCN_Learned` |
|---|---|---|---|---|---|---|
| `wisconsin` | `1 / 2` | `0,6235 / 0,6510` | `0,6667 / 0,5961` | `0,7608 / 0,7647` (`1,219` à $L=2$) | **`0,7882 / 0,7647`** | `0,8039 / 0,8196` |
| `wisconsin` | `4 / 8 / 16` | `0,6039 / 0,5412 / 0,4784` | `0,5216 / 0,4863 / 0,4902` | `0,7177 / 0,5843 / 0,5412` (`3,892`) | **`0,7804 / 0,7686 / 0,7412`** (`0,533` / `1,543`) | `0,8157 / 0,8157 / 0,8157` |
| `chameleon_f` | `1 / 4 / 16` | `0,3847 / 0,3895 / 0,3445` | `0,3560 / 0,3800 / 0,3974` | `0,3419 / 0,3438 / 0,3581` (`0,628`) | `0,3213 / 0,3450 / 0,3402` (`0,872`) | `0,3331 / 0,3416 / 0,3436` |
| `cora` | `1 / 4` | `0,8236 / 0,8376` | `0,8586 / 0,8681` | `0,8409 / 0,8667` (`0,334` à $L=4$) | `0,8313 / 0,8560` | `0,8343 / 0,8597` |
| `cora` | `8 / 16` | `0,7584 / 0,6409` (`0,038`) | `0,8634 / 0,8608` (`0,059`) | `0,8623 / 0,7639` (`0,215`) | **`0,8641 / 0,8553`** (`0,036` / `0,539`) | `0,8667 / 0,8674` |

---

## 4. Enseignements honnêtes sur graphes réels

1. **La dualité de signe sans paramètre passe l'épreuve des graphes réels :**
   - Contre `GCN_Res`, `Mem4GNN_Anchored` progresse de **`+12,70 pts`** sur `texas`, **`+22,16 pts`** sur `cornell`, **`+26,47 pts`** sur `wisconsin`, et **`+25,10 pts`** sur `wisconsin` à profondeur $L = 16$ (`0,7412` vs `0,4902`), tout en restant à **`0,8553`** sur `cora` à $L = 16$ (`0,7576` 1er sur `citeseer` à $L=4$).
   - `Mem4GNN_AntiSync` (règle V6 littérale $+r$) échoue sur les contrôles homophiles réels (`0,5297` sur `citeseer`, `0,4729` sur `cora`, $u \approx 0{,}62$–$0{,}69$), confirmant que le signe inversé sous hétérophilie est indispensable.
2. **Trois frontières claires restent intactes (aucun sur-argument) :**
   - **Domination `MLP` sur WebKB :** sur `texas`, `cornell`, `wisconsin`, le signal réside majoritairement dans les sacs de mots nodaux ; un `MLP` sans arêtes (`0,8297 / 0,7432 / 0,8118`) bat *tous* les GNN testés (`FAGCN_Learned` et `Mem4GNN_Anchored` inclus) à $L=4$.
   - **Effet Platonov sur Wikipédia dédupliqué (`squirrel_filtered`, `chameleon_filtered`) :** bien que l'homophilie des labels soit faible ($h_{\mathrm{edge}} = 0{,}207$ et $0{,}236$, $h_{\mathrm{adj}} \approx 0{,}01$–$0{,}03$), les représentations de voisinage y restent partiellement corrélées ($u$ descend à `0,30`–$0{,}37$) et le lissage attractif (`GCN_Plain` `0,3509 / 0,3744`) devance légèrement tous les mécanismes signés (`0,3260 / 0,3416` et `FAGCN_Learned` `0,3351 / 0,3376`).
   - **Écart résiduel face à l'attention apprise (`FAGCN_Learned`) :** sur WebKB très petit (`N = 183–251`), l'attention entraînée par arête garde `+1,4` à `+6,8 pts` d'avance sur `Mem4GNN_Anchored` (`0,7622 / 0,7135 / 0,7961` vs `0,7054 / 0,6460 / 0,7824`), alors qu'à grande taille (`actor`, `citeseer`, `cora`), `Mem4GNN_Signed/Anchored` égale `FAGCN_Learned` avec zéro paramètre d'arête appris.

Tests hors-ligne associés : [`tests/test_p6_real_gnn.py`](../tests/test_p6_real_gnn.py) (`4/4` PASS).
