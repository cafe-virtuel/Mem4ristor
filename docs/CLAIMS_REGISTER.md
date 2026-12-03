# CLAIMS REGISTER — MEM4RISTOR Preprint

> Principe : tout claim numérique publié dans preprint.tex doit avoir un script de vérification listé ici.
> Zéro valeur sans script reproductible. Mis à jour à chaque session.
>
> 🔧 **31/07/2026 — cette promesse était FAUSSE pour 7 claims sur 18, et personne ne le mesurait.**
> `C05` (λ₂ = 2,31, cité dans l'abstract), `C08`, `C08b`, `C09`, `C10`, `C11` et `C12` avaient leur
> **unique producteur dans `experiments/scratch/`**, gitignoré : leurs CSV étaient vérifiés à chaque
> commit, mais **personne ne pouvait les régénérer**. Le Guardian garantissait que *le chiffre publié
> est celui du CSV* — jamais que *le CSV soit reproductible*. Les 7 scripts ont été **déplacés** vers
> `experiments/` (déplacement, pas patch : ils utilisaient tous `parent.parent`, donc ils étaient
> **cassés là où ils vivaient**, écrivant dans un `experiments/figures/` inexistant). Un contrôle
> **N4** a été ajouté au `tex_guardian` pour que l'écart ne puisse plus réapparaître sans être vu.
> *Le risque n'était pas théorique : c'est exactement ce qui a explosé le 12/06 (AUDIT-024), quand
> trois CSV pré-mai se sont révélés non reproductibles après le changement de bruit du 01/05.*
> Dernière mise à jour : 2026-06-12 (Claude Code/Fable — AUDIT-024 détecté ET résolu : CSV pré-mai régénérés avec le code actuel, preprint corrigé (Option A validée Julien) ; C20 reformulé ; C21 révisé)
>
> ✅ **AUDIT-024 RÉSOLU (2026-06-12, Option A validée par Julien)** : le commit `818cf67`
> (1er mai) avait introduit le scaling Euler-Maruyama du bruit (×4.47 effectif), rendant les
> CSV pré-mai non reproductibles. **Les 3 CSV canoniques (C01/C04/C08) ont été régénérés avec
> le code actuel et le preprint corrigé** (abstract, table MI, conclusion, limitations +
> convention de bruit explicitée dans les Méthodes). Guardian 13/13. Voir AUDIT_LOG AUDIT-024.

---

## Claims Primaires (n = 10 seeds)

| # | Claim | Valeur | Script | Seeds | Dernière exécution | Statut |
|---|-------|--------|--------|-------|-------------------|--------|
| C01 | H_stable lattice 10×10 | **4.09 ± 0.19 bits** (valeur publiée : `tab:scaling` L206 et `tab:benchmarks` L521) | `experiments/verify_table1_preprint.py` → `figures/p2_table1_lattice.csv` | 10 | 2026-07-08 | ✅ vérifié — **CORRIGÉ le 31/07** : le registre portait encore `4.06 ± 0.08`, valeur d'avant la régénération du 08/07 (`cold_start=True`), **que le preprint ne cite plus nulle part**. C'est exactement le défaut de C02 et C03, corrigés le 30/07 par la passe soustractive — **C01 avait été sauté** : la correction a été appliquée aux lignes trouvées, pas à l'affirmation. Le claim Guardian visait `p2_delta_sweep.csv` (δ=0 → 4.157, **valeur jamais publiée** — ce que le `tex_guardian` signalait en N2 depuis sa création) ; il est repointé sur `p2_table1_lattice.csv` (lattice_10x10 = 4.086280 ± 0.186014) et **ancré aux deux tableaux qui la publient** (`scaling-h-10x10`, `bench-h-this-work`). `p2_delta_sweep.csv` reste valide chez lui : il n'est simplement pas la source du chiffre publié |
| C02 | H_stable lattice 4×4 | 3.21 ± 0.12 bits | `experiments/verify_table1_preprint.py` | 10 | 2026-07-08 | ✅ vérifié — **régénéré le 08/07 (backlog A4, `cold_start=True`)** : 3.22 → 3.205 (CSV). Registre mis à jour le 30/07 par la passe soustractive : il portait encore la valeur du 06/05 alors que le preprint avait suivi dès le 08/07. |
| C03 | H_stable lattice 25×25 | 4.40 ± 0.09 bits | `experiments/verify_table1_preprint.py` | 10 | 2026-07-08 | ✅ vérifié — **régénéré le 08/07 (backlog A4, `cold_start=True`)** : 4.28 → 4.404 (CSV), l'écart le plus fort des trois tailles (+0.12), std 0.06 → 0.085. Registre mis à jour le 30/07 par la passe soustractive : **il portait encore 4.28 depuis le 06/05**, soit trois semaines de décalage avec le preprint et le CSV. |
| C04 | sync FULL vs FROZEN (séparation complète) | FULL=0.0072, FROZEN=0.6582 | `experiments/p2_sigma_social_ablation.py` | **10** | 2026-06-12 | ✅ **RÉGÉNÉRÉ 12/06 (Option A), puis monté à 10 seeds** : FULL strictement stable (0.0072 aux deux tailles), FROZEN 0.6513→0.6582. Preprint corrigé (« +985% » → « ~90-fold, 0.007 → 0.658 »). Anciennes valeurs 0.067/0.730 = ancien bruit (pré-818cf67). Voir AUDIT-024. **30/07 : le libellé disait « (~×90) »** — le ratio a été retiré du preprint (dénominateur ≈ 0, statistique fragile ; décision du 08/07 appliquée partout le 30/07). Le résultat s'énonce désormais comme une **séparation complète** (Cohen d ≈ 9, 30 graines). Les deux valeurs, elles, sont inchangées. |
| C05 | λ₂_crit midpoint (EBC) | 2.31 (intervalle 2.13–2.50) | `experiments/p2_edge_betweenness_analysis.py` (table EBC) + `experiments/lambda2_crit_regression.py` (régression logistique, midpoint) — chemins corrigés 2026-11-28 (avis Qwen B1) | 36 obs | 2026-04-27 | ✅ vérifié — voir note (*) |
| C06 | α_crit Hopf | 0.295 (preprint claim 0.296, écart 0.3%) | `experiments/reviewer2_linear_stability.py` | 1 | 2026-05-02 | ✅ vérifié |
| ~~C07~~ | ~~pairwise synchrony BA m=3 FORCED FULL~~ | ~~0.031 ± 0.034~~ `[valeur morte]` | ~~`experiments/ablation_coordination_topology_sweep.py`~~ | ~~10~~ | ~~2026-05-06~~ | **🔁 REMPLACÉ par C14 le 2026-07-31** (décision de Julien) — la valeur vient du CSV du **26/04**, antérieur au fix de bruit Euler-Maruyama du 01/05 (AUDIT-024). La **même quantité** (BA m=3, FORCED, FULL) a été régénérée le 29/07 → **0.002312**, dans un CSV versionné et reproductible bit à bit, et elle est protégée par **C14**. Son script source vit dans `experiments/scratch/` (gitignoré) : le claim n'était plus régénérable par qui clone le dépôt. Chiffre conservé exprès comme trace historique, acquitté par le `tex_guardian` via le marqueur `[valeur morte]` |
| C07b | pairwise synchrony lattice 10×10 FULL | **0.036 ± 0.023** (Cold Start) | `experiments/verify_table1_preprint.py` (lattice_10x10) | 10 | 2026-07-31 | ✅ vérifié — **valeur réelle lattice** (différente de C07 = BA m=3). **Deux corrections le 31/07** (décision de Julien). **(1) Étiquette** : c'est ce claim que le Guardian appelait `C07` — corrigé dans `claims_mapping.json` (`C07` → `C07b`) ; `AUDIT_LOG.md:1284` le nommait déjà C07b le 12/06, le registre avait raison. **(2) Protocole — le vrai défaut** : la valeur publiée était `0.0197 ± 0.0142` `[valeur morte]`, produite par `.brain/gen_c07_csv.py` **sans `cold_start`**, alors que le papier revendique le Cold Start Protocol et affirmait en trois endroits (L182, L195, L515) que les deux colonnes de `tab:benchmarks` viennent d'un seul protocole. Le CSV n'était pas faux — il se rejouait **au bit près** — mais il ne venait pas du protocole annoncé. Mesuré : **+0.0162, au-delà de l'écart-type publié**. `p2_table1_sync.csv` est désormais écrit par `verify_table1_preprint.py` dans le **même run** que l'entropie ; la phrase publiée est devenue vraie au lieu d'être corrigée. Gate de fidélité : `p2_table1_lattice.csv` **identique au bit près** (SHA256) après l'ajout. ✅ **Dette de régénération FERMÉE** — le CSV était versionné sans qu'aucun script du dépôt ne le produise |
| C08 | MI FROZEN_U / FULL ratio (lattice distance=1) | **2.85×** (0.6015 → 1.7118) | `experiments/p2_spatial_mutual_information.py` (lattice) | **10** | 2026-06-12 | ✅ **RÉGÉNÉRÉ 12/06 (Option A), puis monté à 10 seeds** : ratio très stable (2.84× à 3 seeds → 2.85× à 10 seeds). Preprint à jour. Nuance honnête : NO_SIGMOID ≈ FULL (la décorrélation vient de u) ; decay BA négatifs notés. Ancien : 2.25× (CSV 24/04, ancien bruit) |
| C08b | MI FROZEN_U / FULL ratio (BA m=3 distance=1) | **3.41×** (0.4875 → 1.6625 bits) | `experiments/p2_spatial_mutual_information.py` (ba_m3) | **10** | 2026-06-12 | ✅ **RÉGÉNÉRÉ 12/06 (Option A), puis monté à 10 seeds** (3.37× à 3 seeds → 3.41×). Preprint corrigé (était 1.84×, ancien bruit ; unité `bits` alignée avec `np.log2` le 03/12/2026). Mappé Guardian |
| C09 | ART hard H_min_post vs V4 | +0.40 bits (3.12 vs 2.72) | `experiments/p2_art_benchmark.py` | 10 | 2026-05-11 | ✅ vérifié |
| C10 | Combi metacog+compart | +0.50 bits additif, synergie ≈ 0 (+0.03, dans le bruit) — *était +0.49 avant la correction du tri des compartiments, 28/11* | `experiments/p2_v5_combination.py` | 10 | 2026-11-28 | ✅ vérifié — **réancré le 28/11** (4.5249 → 4.5333) : le tri des groupes n'était pas stable aux égalités de `u` |
| C11 | ART soft H_min_post circuit SPICE | **Le circuit reproduit la DIRECTION de l'effet ART, pas son amplitude.** H_min_post ART soft : SPICE 0.8476 = Python 0.8476 (accord exact sur la valeur absolue, c'est ce que le Guardian vérifie via `delta_pct`). Mais le **ratio** ART_soft/V4 vaut **1.134 côté SPICE contre 1.490 côté Python — 23.9 % d'écart** | `experiments/spice_art_kirchhoff.py` | 1 (seed=42) | 2026-05-15, **reformulé le 2026-08-05** | ✅ vérifié (reformulé) — voir note (**) |
| ~~C12~~ | ~~Transition thermodynamique du FSS via Binder U4~~ | ~~λ2_crit ≈ 2.31, convergence vers minimum U4~~ | ~~`experiments/v6_binder_cumulant_u4.py`~~ | ~~40~~ | ~~2026-05-19~~ | **🚨 INFIRMEE 2026-06-01** — U4 plat (0.6641–0.6666, variation 0.38%), pas de minimum. Section Binder FSS retirée du preprint V6.0.0 par AUDIT-017. Voir ligne supprimés ci-dessous. |
| C13 | LZ76 regime classification (adaptive D(u)=0.50·u) | LZ=0.88→0.66 (−25 %, moyenne 5 graines, p26) à m=6 ; plateau ≈0.58 jusqu’à m=10. Le statique D=0.15 passe aussi sous 0.85, graduellement (m=7). Seuils relatifs, pas « structuré » (calibration p21) | `experiments/fss_lz_sweep.py` | 5 (re-productible avec 3 seeds aussi) | 2026-06-01 | ✅ vérifié — voir note LZ |
| C20 | **Persistance temporelle endogène (révisé)** | AC@lag50 = +0.57 à +0.74 sans drive externe (I_stim=0), reproductible 5 seeds × 2 topologies (m=3, m=6) × 3 D. Le réseau maintient une cohérence temporelle réelle à 50 pas, sans stimulus. | `experiments/scratch/poc1_absence_v2.py` | 5 | 2026-06-12 | ✅ **REFORMULÉ 2026-06-12 (Claude Code/Fable)** suite contre-expertise 03/06 : les composantes fréquence (« f≈0.01 » — réel : f_fft≈0.002) et LZ (mesuré sur v_mean, incomparable ; LZ_state>0.85 partout sauf D=0 trivial) sont **retirées du claim**. Ne reste que la persistance AC@lag50, validée par la contre-expertise. L'appellation « intrinsic oscillator » est abandonnée (pas de bande étroite démontrée). Voir `figures/scratch/poc1_v2_raw.csv` + `poc1_v2.png` |
| C68 | Dissection `p28` (RR k=40, g=4, figé) | H_cog = **0.6445** (0/10 morts à k=40) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_2x2.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 (réfute l'échantillonnage champ moyen) |
| C69 | Dissection `p28` (BA m=25, g=4, figé) | H_cog = **0.6483** (0/10 morts à k_harm=32.93) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_2x2.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C70 | Dissection `p28` (RR k=4, g=8, figé) | dead_frac = **0.40** (transition par gain seul) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_2x2.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C71 | Dissection `p28` (RR k=4, g=10, figé) | dead_frac = **1.00** (dead zone par gain) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_2x2.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C72 | Dissection `p28` (BA m=10, λ=0, figé) | H_cont = **5.366** bits (0/10 morts sans plasticité) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_ba.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C73 | Dissection `p28` (BA m=10, λ=0, figé) | amp_t = **1.700** (vs 0.029 à λ=0.05) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_ba.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C74 | Dissection `p28` (BA m=10, λ=0.05, figé) | H_cont = **2.673** bits (trempe par plasticité) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_ba.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C75 | Dissection `p28` (anneau k=8 N=400, D_eff fixe) | H_cog = **0.306** (0/10 morts vs 100 % avec 1/√N) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_d5.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C76 | Dissection `p28` (ablation BA m=3 figé, Eq.6 g=1) | FROZEN_LOW sync = **0.109** (vs 0.016 FULL) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_ablation.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |
| C77 | Dissection `p28` (ablation BA m=3 figé, Eq.6 g=4) | FROZEN_LOW sync = **0.678** (vs 0.022 FULL) | `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` → `figures/p28_dissection_ablation.csv` | 10 | 2026-12-03 | ✅ vérifié V6.0.1 |

### (**) Note C11 — pourquoi le claim a été affaibli le 2026-08-05, volontairement

**Ce qui a changé.** Jusqu'à cette date, `spice_art_kirchhoff.py` tournait avec
`leak_delta = 0.05`, soit **cinq fois le δ publié** : le preprint spécifie
`w(u) = tanh(π(0.5−u)) + δ` avec **δ = 0.01** (`preprint.tex:97`), et `dynamics.py:60`
l'applique. **Le circuit censé valider le modèle du papier tournait donc sur un autre
modèle.** Écart relevé par l'audit externe du 05/08 (constat 5.9) ; personne ne l'avait
vu depuis mai. Réalignement décidé par Julien après mesure.

**Ce que ça coûte, mesuré avant d'être décidé** — le claim passe d'un accord parfait à
un écart mesuré :

| | δ = 0.05 (avant) | δ = 0.01 (publié) |
|---|---|---|
| H_min_post ART soft, SPICE vs Python | 0.8476 = 0.8476 | 0.8476 = 0.8476 (inchangé) |
| ratio ART_soft/V4 côté SPICE | 1.490 | **1.134** |
| ratio ART_soft/V4 côté Python | 1.490 | 1.490 |
| **écart des ratios** | **0.00 %** | **23.89 %** |
| direction de l'effet ART | reproduite | **reproduite** (0.8476 > 0.7476) |

**Pourquoi c'est quand même le bon choix.** Un accord parfait obtenu à un δ qui n'est
pas celui du papier ne prouve pas ce qu'il a l'air de prouver. Un écart de 23.9 % contre
le modèle réellement publié est un résultat ; un 0.00 % contre un autre modèle n'en est
pas un. Même famille de décision que le β≈0 dit franchement et que le retrait du
« ~90-fold ».

> 🔴 **ET UN ANGLE MORT DU DISPOSITIF, à traiter séparément.** Le Guardian vérifie pour
> C11 la colonne `delta_pct` de la ligne *ART soft*, qui compare deux **valeurs
> absolues** — elle vaut 0.0 **dans les deux configurations**. Le Guardian serait donc
> resté VERT pendant que la phrase publiée ici (« ratio 1.490 = 1.490, accord parfait »)
> devenait fausse. **Le garde-fou et le registre ne mesuraient pas la même grandeur.**
> Ancrer le *ratio* plutôt que la valeur absolue reste à faire.
>
> ✅ **FERMÉ LE 2026-08-06 — par deux claims, pas un.** Le défaut n'était pas que C11
> mesurait *mal*, mais qu'une spec de claim ne savait désigner qu'**une cellule** :
> quand le registre publie une grandeur qui n'en est pas une, l'ancrage se rabat sur la
> cellule la plus proche. Le mapping sait désormais déclarer une **grandeur dérivée**
> (`derived`, cf. `compute_derived()`), et l'entrée C11 ci-dessus — qui porte **trois**
> affirmations numériques — en a maintenant trois ancres :
>
> | affirmation publiée dans C11 | claim | valeur ancrée |
> |---|---|---|
> | `H_min_post` ART soft : SPICE = Python | `C11` | `delta_pct` = 0.0 |
> | ratio ART_soft/V4 **côté SPICE** = 1.134 | **`C11b`** | 1.1338 (dérivé de 2 lignes) |
> | **23.9 % d'écart** entre les deux ratios | **`C11c`** | −23.8898 % (dérivé de 4 cellules) |
>
> Le ratio Python (1.490) n'a pas de claim propre : il est déterminé par les deux autres.
> La phrase en gras du claim — *« le circuit reproduit la direction de l'effet ART »* —
> n'en a pas non plus : elle est vraie ssi le ratio SPICE > 1, donc **C11b l'ancre
> mécaniquement**.
>
> ⚠️ **Et il y a un contrôle positif, parce qu'un garde-fou vert ne prouve rien tant
> qu'on n'a pas montré qu'il sait rendre rouge.** `preprint_guardian.py --self-test`
> rejoue les trois claims contre le **témoin figé `6833cde`** (l'état d'avant le
> réalignement de δ) et exige deux choses : que **C11b et C11c y BLOQUENT** (1.4896 et
> 0.0000 contre 1.134 et −23.89), et que **C11 y rende exactement la même valeur
> qu'aujourd'hui** — `0.0000` des deux côtés. Cette seconde moitié est la démonstration
> **rejouable** de l'angle mort : sans elle, on prouverait que les nouveaux claims
> fonctionnent, pas qu'ils étaient nécessaires.

---

## Claims Secondaires / Exploratoires (n = 3–5 seeds)

Ces claims sont documentés comme directionnels dans preprint.tex §8 (Limitations).
Replication à n=10 planifiée pour révision future.

| # | Claim | Valeur | Script | Seeds | Statut |
|---|-------|--------|--------|-------|--------|
| C21 | **POC C Sweep v2 — entraînement graduel, PAS de bascule (révisé)** | Avec la métrique FFT correcte : la fréquence dominante reste endogène (f_fft≈0.002) dans 59/60 conditions jusqu'à 10% de pivots. L'entraînement est CONTINU : drive_power_frac croît monotonement avec n_pivots et avec D (max 0.343±0.127 à m=6 D=0.5 10%). Aucun seuil de bascule ≤ 10%. | `experiments/scratch/poc_c_sweep_v2.py` | 5 | 2026-06-12 | ⚠️ **RÉVISÉ 2026-06-12 (Claude Code/Fable)** : la « bascule à 8%/10% » de la v1 était un artefact du zero-crossing (harmoniques FHN) + classifieur binaire — exactement le PROBLÈME MAJEUR 1 de la contre-expertise du 03/06. v2 = FFT + drive_power_frac (continu) + LZ_state (T,N). La v1 reste archivée (`experiments/scratch/poc_c_sweep.py`, `figures/scratch/poc_c_sweep_*`). Voir `figures/scratch/poc_c_sweep_v2_agg.csv` + `poc_c_sweep_v2.png` |
| S01 | Stochastic resonance dead zone escape | H_cont monotone : 2.88 (σ=0) → 3.16 (σ=0.1) → 4.28 (σ=0.5) en UNIFORM, BA m=5 ; H_cog reste ≈0 ; HERETIC sature à 3.33 | `experiments/scratch/p2_stochastic_resonance_directed.py` | **10** | ✅ régénéré 12/06 (10 seeds, code actuel). Ancien (3 seeds, ancien bruit) : « 1.40 → 3.3-3.7 à η=0.1 » — la baseline monte car le bruit de fond par défaut est ×4.47 plus fort (AUDIT-024). Effet directionnel (bruit ↑ H) : CONFIRMÉ |
| S02 | SR topology variants | H monte avec σ sur les 7 topologies ; évasion H_cog>0 à σ≥0.3–0.5 (denses) ; σ*=1.2 partout (saturation de la grille) | `experiments/p2_stochastic_resonance_topology.py` | **10** | ✅ régénéré 12/06 (10 seeds, code actuel). Ancien : « brisent dead zone à η=0.1+ » — seuil décalé vers σ≥0.3 avec le nouveau bruit (AUDIT-024). Effet qualitatif : CONFIRMÉ |
| S03 | γ sweep (régime endogène I_stim=0) | **Résultat négatif renforcé** : aucun γ∈[0,1] ne franchit la dead zone ; m=2 : γ*=1.0, H_cog=0.59 ; m≥3 : H_cog≤0.01. H_cont décline doucement (3.9→2.3 bits) | `experiments/scratch/limit02_alpha_sweep.py` (+ CSV ajouté `figures/limit02_alpha_sweep.csv`) | **10** | ✅ régénéré 12/06 (10 seeds, code actuel). ⚠️ L'ancien détail « γ*(m=2)=0.7, γ*(m=3)=0.9, sur-correction » NE SURVIT PAS au nouveau bruit — retiré du preprint (table, narration, contribution (4), conclusion). Le claim central (normalisation γ insuffisante) se RENFORCE |
| S04 | ART hard SPICE vs Python divergence | SPICE ratio=4.43 vs Python=1.49 (rétroaction implicite trap > Euler) | `experiments/spice_art_kirchhoff.py` | 1 (seed=42) | 🔍 exploratoire |
| S05 | **Transduction photonique — tolérance au bruit de photons (Vague 2)** | Signatures des 2 régimes intactes jusqu'à Λ=10 photons/nœud/pas (bruit 32 %) ; fonctionnel tient même à Λ=3 (58 %) ; dead zone immune (H_cog=0.0000 partout). **Λ_min ≈ 10 = chiffre de dimensionnement** | `experiments/scratch/photonic_transduction_poc.py` | 10 | 🔍 exploratoire (dossier hardware, 12/06/2026) — prolonge le claim [12] : le bruit de grenaille poissonnien ne discrimine pas plus que le gaussien. Voir `docs/hardware/PHOTONIC_PATHWAY.md` |
| S06 | **Couplage photonique + TOUT-OPTIQUE (Vague 2, étape 1 pathway)** | Couplage optique seul : intact jusqu'à Λ=3 (58 % de bruit sur le canal du MÉCANISME). Tout-optique (stimulus+couplage) : intact dès Λ=10. Dead zone : H_cog=0.0000 sur les 12 conditions | `experiments/scratch/photonic_coupling_poc.py` (sous-classe vérifiée identique bit à bit au parent quand canal parfait) | 10 | 🔍 exploratoire (12/06/2026) — **un Mem4ristor entièrement photonique est viable à ~10 photons/nœud/pas par canal**. Interprétation : u (τ_u=10) agit en filtre passe-bas naturel sur le grain photonique. Voir `docs/hardware/PHOTONIC_PATHWAY.md` §4bis |
| S07 | **Chaîne GST réaliste : saturation + inertie (Vague 2, étape 2 pathway)** | **36/36 conditions OK** : saturation jusqu'à s=3 × inertie jusqu'à τ_mat=100 pas (à Λ=10). Fonctionnel intact, dead zone H_cog=0.0000 partout | `experiments/scratch/photonic_gst_transduction_poc.py` | 10 | 🔍 exploratoire (12/06/2026) — ⚠️ stimulus STATIONNAIRE : l'inertie filtre le bruit sans rien retarder ; aucune contrainte de bande passante matériau en stationnaire (WO₃ « lent » redevient candidat). Stimuli dynamiques = étape 2bis (S08). T(P) générique, courbe GST réelle branchable. Voir `PHOTONIC_PATHWAY.md` §4ter |
| S09 | **Variabilité de fabrication optique (étape 4 pathway)** | Aucun mode de défaillance : sync ≤ 0.012 partout, l'effet dominant est une HAUSSE de H_cont (+0.05 à +0.75 — quasi-hérétiques de gain). Spec 3 zones : σ_fab ≤ 5 % nominal ; ≤ 20-30 % qualitatif ; ≥ 30 % la dead zone s'érode (H_cog 0→0.097 à σ=0.5) | `experiments/scratch/photonic_fabrication_poc.py` | 10 | 🔍 exploratoire (12/06/2026) — confirme physiquement « l'imperfection est une ressource » ; cohérent avec la tolérance SPICE au mismatch. Photonique intégrée (quelques %) = zone verte. Voir `PHOTONIC_PATHWAY.md` §4quater + bilan du quatuor |
| S08 | **Événement dynamique à travers la chaîne GST (étape 2bis)** | Effet réseau transmis à ~100 % pour τ_mat ∈ [0, 300] (même à amplitude effective 0.47) ; i_eff_max suit la prédiction 1−exp(−T/τ). Spec : I_event·(1−exp(−T/τ)) ≥ seuil (~0.5) | `experiments/scratch/photonic_event_poc.py` | 10 | 🔍 exploratoire (12/06/2026). 🚨 **Découverte collatérale : la référence ELEC (code actuel) donne dH=−0.764 vs +1.20 du claim [13] d'avril — SIGNE INVERSÉ par le changement de bruit (AUDIT-024).** ✅ **RÉSOLU 11/07/2026 : grille COMPLÈTE rejouée** (`experiments/event_phase_transition_rerun_20260711.py`, protocole d'avril inchangé, sorties datées séparées) : **[13] ne se reproduit pas — 0/9 configs du claim positives, 9/9 négatives (dH≈−1.0)** ; sur la dead zone m=5 l'effet devient ~nul. [13] RÉVISÉ dans PROJECT_STATUS. Le preprint ne cite pas [13] — soumission non affectée |

---

## Claims Preprint Supprimés / Corrigés

| Claim supprimé | Raison | Session |
|----------------|--------|---------|
| Section Floquet (\|μ\|~10³–10⁴) | Jacobien donne \|μ\|≈0.20 — contradictoire | 2026-05-06 |
| τ_u = 12.5 | Erreur — valeur correcte est 10.0 | 2026-05-06 |
| "36 configurations" | Doublement faux — correct : 12 topologies × 3 seeds | 2026-05-06 |
| "complete separation" logistic regression (3 seeds) | Corrigé → 10 seeds + Albert & Anderson 1984 | 2026-05-06 |
| **C12 — Transition thermodynamique FSS via Binder U4** | **INFIRMEE 2026-06-01** — U4 plat (0.6641–0.6666, variation 0.38%), pas de minimum. CSV `v6_binder_cumulant_U4.csv` ne contient que 4 bins lambda2 (9 sims), pas 40. Section Binder FSS retirée du preprint V6.0.0 par AUDIT-017 (31 mai 2026). | 2026-06-01 |
| **C05b — λ₂_crit combined (3.99, CI95 [2.64, 5.91] ; anc. 3.14 pré-12/06)** | **Non-canonique** — valeur alternative dans `lambda2_crit_regression.csv`, non publiée. La valeur canonique preprint est l'EBC-only = 2.31 (`C05`, inchangé au bit près). Conservée comme mention secondaire pour traçabilité. | 2026-06-01 (maj 2026-10-19) |

---

## Notes d'audit Hermes M3 (2026-06-01, maj 2026-10-19)

**C05 note (\*)** : Le CSV `lambda2_crit_regression.csv` contient DEUX estimations :
- **EBC-only** (séparation complète sur la métrique EBC) : midpoint = 2.3149, gap [2.126, 2.504], n=36 → **CANONIQUE préprint (`C05`, reproductible au bit près)**
- **Combined** (EBC + Fiedler + SR) : midpoint = 3.989, CI95 [2.642, 5.914], n=58, σ_boot=0.848, R²=0.733 (avec `p2_stochastic_resonance_topology.csv` régénéré à 10 seeds le 12/06 ; valait 3.140, CI95 [1.928, 4.845] sur l'ancien CSV du 27/04) → valeur alternative non publiée

La valeur 2.31 est plus conservative et soutenue par un intervalle de séparation étroit. L'estimation combinée a un IC très large (> 3 unités de lambda2) qui reflète l'instabilité du mélange de protocoles (bruit fort à $\sigma=1.2$ dans SR). **Recommandation preprint : garder 2.31 (EBC).**

**C07 / C07b** *(mis à jour le 2026-07-31)* : la distinction reste vraie, et l'action qu'elle demandait est **faite**. Le claim historique C07 — « pairwise synchrony = 0.031 ± 0.034 » `[valeur morte]` — référait à **BA m=3 en régime FORCED** (I_stim=0.5), **PAS au lattice** ; la valeur lattice 10×10 était alors donnée à 0.0197 ± 0.0142 `[valeur morte]`, 36 % plus faible (elle vaut **0.036 ± 0.023** depuis le passage au Cold Start le 31/07 — voir C07b ci-dessus). Le preprint a été clarifié le **30/07** : `tab:benchmarks` se contredisait lui-même (corps « lattice 10×10 », légende « BA m=3 ») et publiait le chiffre BA ; il porte désormais les valeurs lattice, les deux colonnes venant enfin des mêmes runs (décision de Julien). Depuis le **31/07**, C07 est remplacé par **C14** (voir le tableau ci-dessus) et le Guardian n'appelle plus « C07 » ce qui est C07b.

---

## Processus de mise à jour

Avant tout push Zenodo ou soumission journal :
1. Vérifier que tous les claims ✅ ont leur script qui tourne sans erreur
2. Relancer les claims ⚠️ à n=10 (voir @TODO dans les scripts concernés)
3. Mettre à jour les dates "Dernière exécution" après chaque vérification
4. Ajouter tout nouveau claim numérique dans ce registre avant de l'insérer dans le preprint

Ce fichier peut être scanné par la Ronde Perpétuelle (brain_watcher.py).
