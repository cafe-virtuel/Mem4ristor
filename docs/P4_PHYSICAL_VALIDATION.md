# P4 — Simulations : STNO B6, Baselines RC Passives et Netlist Hybride BJT NGSpice 46 (`p32` & `p33`)

> **Revu le 05/12/2026 (Claude).** Tout ce document porte sur des **simulations** ; aucun matériel n'a été construit. Le gain ×41 devient inutile **par construction** (corrélateur normalisé, invariant d'échelle), sans bruit de lecture modélisé. La netlist 16 nœuds est **hybride** : seuls les 32 BJT du noyau tanh sont au niveau transistor (voir §2.2).

**Statut :** Validé et vérifié (`2026-12-03`).  
**Isolation V6 :** Aucun fichier du cœur V6 (`dynamics.py`, `topology.py`, `core.py`, `config.yaml`, `metrics.py`, `__init__.py`, `VERSION`, `pyproject.toml`) ni [`preprint.tex`](./papers/preprint/preprint.tex) n'a été modifié.

---

## 1. P4-A — Substrat physique STNO (`B6`) & Baselines RC passives (`p32`)

Script reproductible : [`p32_v7_stno_b6_and_rc.py`](../experiments/p32_v7_stno_b6_and_rc.py).

![P4-A STNO B6 et Baselines RC](../figures/p32_v7_stno_and_rc.png)

### 1.1 STNO B6 stationnaire : gain ×41 inutile par construction (`p32_stno_b6_stationary.csv`)

Modèle complet d'auto-oscillateurs non-linéaires de Slavin–Tiberkevich ($N = 100$, $\Delta t = 0{,}005$, 10 graines canoniques, non-isochronicité $N_{\mathrm{nonlin}} \in \{0, 3, 10\}$). Gate de fidélité `B6_G0` vérifié à $N_{\mathrm{nonlin}}=0$ contre `b6_sensor_gain_threshold.py` (`V6_RAW`: `0,06082` BA / `0,06069` Lattice ; `V6_CALIB`: `0,50344` BA / `0,52520` Lattice).

| Topologie | $N_{\mathrm{nonlin}}$ | `V6_RAW` ($u$ / Cohen $d$) | `V6_CALIB` $g=10$ ($u$ / $d$) | **`V7_RF` gain=1** ($u$ / `u_mid` / **$d$**) | **`V7_POW` diode $p$** ($u$ / $d$) |
|---|---|---|---|---|---|
| `BA_m3` | `0` | `0,061` / `+0,079` | `0,503` / `+4,587` | `0,531` / `23,4 %` / **`+6,891`** | `0,897` / **`+7,875`** |
| `BA_m3` | `3` | `0,061` / `+0,088` | `0,512` / `+5,494` | `0,464` / `33,9 %` / **`+8,555`** | `0,900` / **`+9,818`** |
| `BA_m3` | `10` | `0,060` / `+0,005` | `0,489` / `+4,410` | `0,464` / `40,0 %` / **`+5,593`** | `0,906` / **`+4,731`** |
| `LATTICE 10×10` | `0` | `0,061` / `+0,041` | `0,525` / `+2,555` | `0,533` / `23,8 %` / **`+3,566`** | `0,926` / **`+4,456`** |
| `LATTICE 10×10` | `3` | `0,061` / `+0,026` | `0,541` / `+1,785` | `0,478` / `34,3 %` / **`+2,314`** | `0,935` / **`+3,275`** |
| `LATTICE 10×10` | `10` | `0,060` / `-0,005` | `0,548` / `+2,598` | `0,480` / `42,8 %` / **`+3,322`** | `0,924` / **`+4,350`** |

- **Verdict P4-A sur `B6` :** La barrière historique du « facteur 41 » provenait uniquement de l'opérateur non normalisé $|S_i|$ dans V6 (`V6_RAW` bloqué à $u \approx 0{,}061$, effet nul $d \approx 0$). Le détecteur de co-mouvement passe-bande `V7_RF` (sur $\operatorname{Re}(a)$, sans aucun facteur de gain) régule $u$ dans la zone intérieure critique (`0,464–0,533`) et obtient des tailles d'effet $d = +2{,}31$ à $+8{,}56$ supérieures même à `V6_CALIB` (`gain_u = 10`). Sur puissance diode brute `V7_POW` ($p = |a|^2$), l'effet atteint $d = +3{,}28$ à $+9{,}82$ mais avec un régime plus chaud ($u \approx 0{,}90$–$0{,}93$, $p \approx 0{,}48$–$0{,}59$).

### 1.2 Cycle STNO non stationnaire (`p32_stno_b6_nonstationary.csv`, `BA_m3`, $N_{\mathrm{nonlin}} = 3$)

Deux cycles à 3 phases de 6000 pas ont été mesurés sur 10 graines :

1. **Modulation de couplage (`coupling_switch`: $K = 0{,}45 \to 0{,}05 \to 0{,}45$, $\sigma_\omega = 0{,}08$)** :
   - `V6_CALIB` reste aveugle en `P1_LOCK` ($R = 0{,}895$, $u = 0{,}106$), **s'inverse à la hausse** au décrochage en `P2_FREE` ($u = 0{,}736$), puis **se verrouille irréversiblement** à `u = 0,9999` en `P3_RELOCK` ($R = 0{,}077$, `u_mid = 0,03 %`).
   - `V7_RF` régule autour de la frontière en `P1_LOCK` ($u = 0{,}482$, `u_mid = 38,2 %`) et `P3_RELOCK` ($u = 0{,}491$, `u_mid = 39,7 %`) sans verrouillage mort. **Observation physique honnête :** en `P2_FREE`, des auto-oscillateurs faiblement désaccordés ($\Delta\omega \approx 0{,}08$) continuent d'osciller et génèrent des battements de phase lents ($\sim 78\text{ u.t.} \gg 2{,}5\text{ u.t.}$), maintenant `u = 0,555` tant que les oscillateurs ne passent pas sous seuil.
2. **Modulation du courant de spin (`bias_current_switch`: $\Gamma_+ = 1{,}2 \to 0{,}8 \to 1{,}4$, $K = 0{,}30$, $\sigma_\omega = 0{,}15$)** :
   - `V6_CALIB` dérive monotoniquement à travers la coupure sous-seuil (`u = 0,174 -> 0,303 -> 0,915`), tandis que `V7_RF` **suit la mise en veille puis la réactivation** (`u = 0,450 -> 0,413 -> 0,515`, `u_mid = 27,8–32,7 %` sur les 3 phases).

### 1.3 Face-à-face loyal face aux baselines RC passives (`p32_rc_deceptive_faceoff.csv` & `p32_rc_nonstationary_control.csv`)

1. **Tâche 1D trompeuse (`B1d`, grille `SEEDS_TRAIN = 0..19` → évaluation disjointe `SEEDS_TEST = 20..39`, contrôle bruit pur sain à `0,3833 / 0,5333`) :**
   - `LEAKY_RC_FLUX` (simple filtre exponentiel sur flux scalaire) atteint **`1,000`** au pas `1347,55`.
   - `V7_DOUBT_LV` obtient **`0,925`** (`1423,47` pas, devant `FIXED_BUDGET = 0,900` à `1800,0` et `LEAKY_RC_V7SIG = 0,900` à `1941,33`), `V6_DOUBT` obtient `0,900` (`308,60` pas) et `V7_DOUBT_COMOVE` obtient `0,800` (`1707,88` pas).
   - **Verdict honnête :** sur intégration scalaire 1D, le filtre RC passif à oubli exponentiel garde l'avantage (`1,000`), comme documenté dans [`BILAN_FORCES_FAIBLESSES.md`](./BILAN_FORCES_FAIBLESSES.md) §3.2.
2. **Contrôle réseau non stationnaire (`BA_m3`, 3 phases $I = 0{,}5 \to 0{,}0 \to 1{,}2$, 10 graines) :**
   - En revanche, dès qu'il faut désynchroniser un réseau couplé sans dériver au repos, un contrôleur RC passif local d'amplitude passe-bande (`RC_AMP_PASSIVE`, sans corrélation inter-voisins, balayé de $k_{\mathrm{rc}} = 0{,}5$ à $4{,}0$) **échoue `1/4`** aux critères P29 sur toute la grille : `P2_u` reste collé à **`0,893–1,000`** et `P2 sd_x` à **`1,246–1,339`**, contre **`P2_u = 0,486`**, **`P2 sd_x = 0,492`** et **`4/4` PASS** pour `v7_homeo`. C'est la frontière exacte de nécessité : *corrélation spatiale de co-mouvement*, non réductible à un passe-bande scalaire par nœud.

---

## 2. P4-B — Simulations NGSpice 46 avec modèles de transistors `2N2222` (`p33`)

Script reproductible : [`p33_spice_gilbert_v7.py`](../experiments/p33_spice_gilbert_v7.py) exécuté sur `ngspice-46` (`ngspice_con.exe`).

![P4-B Cellule de Gilbert 2N2222 et Circuit 16 Noeuds NGSpice 46](../figures/p33_spice_gilbert_v7.png)

### 2.1 Cellule de Gilbert 6-BJT `2N2222` (`p33_gilbert_dc_sweep.csv` & `p33_gilbert_thermal.csv`)

- **Topologie :** paire différentielle inférieure `Q5, Q6` dégénérée ($R_{\mathrm{deg}} = 2{,}0\text{ k}\Omega$), quad croisé supérieur `Q1..Q4`, pont diviseur passif $515{,}6\,\Omega / 100\,\Omega$ ($\kappa = 0{,}162443 \approx 2 V_T \pi$ à $27\,^\circ\mathrm{C}$).
- **Fidélité 2D (`V_u ∈ [0, 1] V × V_dv ∈ [-1,5 ; +1,5] V`, 273 points `.dc`) :** **$R^2 = 0{,}99999$**, **$\mathrm{NRMSE} = 0{,}08\,\%$** face à la loi idéale $\tanh(\pi(0{,}5 - V_u)) \cdot V_{\mathrm{dv}}$ sans aucun `tanh` comportemental dans la cellule.
- **Consommation basse puissance (`VCC = 5 V`, `VEE = -2,5 V`, `I_tail = 50 µA`) :** **`367,5 µW`** par cellule de Gilbert.
- **Dérive thermique (`10 → 27 → 50 °C`) :** variation régulière de la pente centrale conforme à $1/V_T = q/(k_B T)$, sans inversion ni instabilité de polarisation.

### 2.2 Réseau couplé 16 nœuds BA ($m=3$) à 32 transistors `2N2222` & RC passe-bande passif (`p33_spice_3arm_metrics.csv`)

Chaque nœud $i \in \{0\dots 15\}$ (3 nœuds hérétiques, bruit `PWL` apparié, 300 s) utilise une **vraie paire différentielle `2N2222`** (32 BJT au total, `100 µA`), un **vrai filtre passe-bande RC passif** (`100 kΩ / 5 µF` pour $\tau_f = 0{,}5\text{ s}$ et `1 MΩ / 5 µF` pour $\tau_s = 5{,}0\text{ s}$) et des **intégrateurs EMA RC passifs** (`1 MΩ / 2,5 µF`).

> ⚠️ **Netlist hybride (constat du 05/12/2026, `p33_spice_gilbert_v7.py`).** Sont des **sources comportementales idéales** (`B`/`E`) : la dynamique FHN du nœud (`B_DV`, `B_DW`, termes cubique et tanh, intégrés sur des condensateurs de 1 F), le produit du noyau par le terme de voisinage, la moyenne des voisins (`B_BPNB`), la soustraction passe-bande (`B_BP`), les trois multiplieurs du corrélateur (`B_P`, `B_X2`, `B_Y2`), la division et la racine de $r_{\mathrm{loc}}$ (`B_RLOC`), la mise à jour du doute (`B_DU`), le stimulus et les suiveurs (`E_UBUF`). L'accord avec Python montre que **les mêmes équations s'intègrent pareil quand le noyau est calculé par des modèles de transistors** — pas que le contrôleur complet soit réalisable en transistors.

| Backend & Bras | `P1 (I=0,5)` `sync` / `u` | `P2 (I=0,0)` `sync` / `u` / `sd_x` | `P3 (I=1,2)` `sync` / `u` / `sd_x` |
|---|---|---|---|
| `NGSpice_46` `SPICE_FROZEN_LOW` | `0,9314` / `0,0500` | `0,0608` / `0,0500` / `0,0874` | `0,9213` / `0,0500` / `0,8253` |
| `NGSpice_46` `SPICE_FROZEN_HIGH` | `0,3461` / `0,9900` | `0,0199` / `0,9900` / `1,3207` | `0,0522` / `0,9900` / `1,5936` |
| **`NGSpice_46` `SPICE_DYNAMIC_V7`** | **`0,6018` / `0,9036`** | **`0,0057` / `0,5496` / `0,4050`** *(-69,3 %)* | **`0,4527` / `0,8734` / `1,2420`** |
| `Python_V7` `PY_DYNAMIC_V7` *(jumeau)* | `0,6050` / `0,8983` | `-0,0226` / `0,5430` / `0,4292` | `0,4510` / `0,8865` / `1,2301` |

- **Leçon matérielle découverte par SPICE :** sans suiveur de tension entre le condensateur mémoire `C_U` et le pont diviseur de base des `2N2222` (`VBIAS = 4 V`), un courant de fuite continu ($\sim 6{,}5\text{ mA}$) chargeait `C_U` jusqu'au rail. L'ajout d'un **suiveur AOP unitaire (`E_UBUF`, 1/4 `TL074`/`LM324` par nœud)** rétablit un accord quantitatif étroit entre la netlist hybride NGSpice (32 BJT pour le noyau) et le modèle Python V7 sur les trois phases (`-69,3 %` de dispersion `sd_x` au repos P2 vs `SPICE_FROZEN_HIGH`).

---

## 3. Nomenclature indicative Breadboard 16 nœuds (< 30 €)

- **Transistors NPN appariés au lot :** 50× `2N2222A` ou `BC547B` (32 requis pour les 16 paires différentielles, ou 96 pour des cellules 4 quadrants complètes) ≈ `4 €`
- **Quad AOP suiveurs/sommateurs :** 8× `LM324N` ou `TL074CN` (32 AOP disponibles pour suiveurs `C_U`, soustracteurs passe-bande et générateurs FHN analogiques) ≈ `5 €`
- **Passifs E12 (résistances 1 % `100 Ω`, `515 Ω` / `510 Ω`, `10 kΩ`, `100 kΩ`, `1 MΩ` + condensateurs film/céramique `2,2–5 µF`) :** assortiment standard ≈ `8 €`
- **Multiplieurs/sommation et plaques d'essai (2× `830 pts` + fils) :** ≈ `8 €` — **Total indicatif : ~25 € HT (< 30 €)**.
- ⚠️ **Limite (05/12/2026) :** cette nomenclature ne chiffre que les paires différentielles, les suiveurs et les passifs. Un montage réel devrait aussi réaliser en analogique ce qui est comportemental dans la netlist : le nœud FHN (cubique, tanh), les quatre multiplications par nœud, la division et la racine du corrélateur. Le total réel n'est pas estimé.
