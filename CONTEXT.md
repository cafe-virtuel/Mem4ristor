# CONTEXT — Mem4ristor V6.0.0 (code) · V4.0.0 (dernière version déposée)

> Point d'entrée universel. Lisible par n'importe quel LLM ou humain en < 2 minutes.
> Pour l'état technique détaillé : PROJECT_STATUS.md
> Pour l'historique des sessions et investigations : PROJECT_HISTORY.md

---

## Le modèle en 3 phrases

Mem4ristor simule des réseaux de neurones FitzHugh-Nagumo (FHN) où chaque nœud possède une variable de **doute u ∈ [0,1]** qui module dynamiquement la polarité de son couplage avec ses voisins. En parallèle, une fraction fixe (15 %) de nœuds dits « hérétiques » reçoit le stimulus externe avec polarité inversée (-I_stim), empêchant l'effondrement synchrone sous forçage (ils sont inactifs à I_stim=0, cf. `p24`). La connectivité du réseau détermine si ce mécanisme peut fonctionner : au-delà d'un certain **degré de couplage** (degré harmonique k_harm ≈ 6), le réseau entre dans une **dead zone** où aucune entrée ne réactive la diversité. Le phénomène est réel ; sa cause n'est **pas** spectrale — sur graphes figés, un anneau à 8 voisins meurt de plus en plus quand on l'agrandit alors que son λ₂ s'effondre (preuve refaite le 11/11/2026 ; l'ancienne tournait sur un graphe recâblé). La séparation en λ₂ ≈ 2.31 observée sur le jeu initial (BA/ER) est une frontière **corrélationnelle** : λ₂ y covarie avec le degré. *(Mise à jour 03/12/2026 : `experiments/antigravity_audit_20261203/p28_k_harm_vs_gain_dissection.py` montre que dans le code actuel la frontière en k_harm provient du facteur multiplicatif k_harm de `topology.py` combiné à la plasticité `dw_learning`, plutôt que d'un échantillonnage en champ moyen.)*

---

## Glossaire (8 termes essentiels)

| Terme | Définition |
|-------|------------|
| **u** | Variable de doute constitutionnel ∈ [0,1]. Module la polarité du couplage. Le mécanisme central du modèle. |
| **Hérétique** | Nœud recevant le stimulus externe avec polarité inversée (`-I_stim`), indépendamment de `u`. Ratio typique : 15 %. Inactif si `I_stim = 0` (`p24`). |
| **Dead zone** | Régime BA m≥5 où H_cog ≈ 0 quelle que soit l'entrée. Gouvernée par le **degré de couplage** (k_harm ≈ 6) dans le code actuel (`p28` montre l'implication du gain `k_harm` et de `dw_learning`) — **pas** par λ₂. L'ancien nom « dead zone *spectrale* » est abandonné : il nommait une cause réfutée. |
| **FULL** | Configuration normale — u dynamique actif. |
| **FROZEN_U** | Ablation — u gelé à sa valeur initiale. Geler `u` bas (`0.05`) synchronise le réseau (`0.007 → 0.658`, séparation complète sur 30 graines), mais geler `u` haut désynchronise autant que FULL (`p17`/`p19`) : l'ablation isole le régime de couplage réglé par `u`. |
| **H_cog** | Entropie cognitive (5 bins) — mesure la diversité des états. H_cog > 0 = réseau fonctionnel. |
| **H_cont** | Entropie continue (100 bins) — mesure plus fine, utile pour comparaisons cross-conditions. |
| **Levitating Sigmoid** | `w(u) = tanh(π(0.5−u)) + δ`. Remplace la fonction linéaire (1−2u) — élimine la singularité à u=0.5. |

---

## 5 findings historiques — 4 tiennent, 1 est réfuté

> Les numéros d'origine sont conservés : on ne renumérote pas une liste dont un membre est mort,
> sinon les renvois anciens pointent vers le mauvais résultat.

| # | Finding | Chiffre clé | Script |
|---|---------|-------------|--------|
| 1 | **Dead zone** — un seuil de **degré de couplage** sépare réseaux fonctionnels et morts (k_harm ≈ 6) ; la séparation en λ₂ ≈ 2.31 du jeu initial est **corrélationnelle**, pas causale | graphes figés : anneau k=8 mort à 3 % → 97 % (N=100→400) pendant que λ₂ s'effondre ; k=6 : 0 % ; k=10 : 97-100 % | `experiments/fable_audit_20261111/` (11/11 — l'ancienne preuve tournait sur graphe recâblé) |
| 2 | **Intelligence topologique** — dans FULL, les hubs ont des trajectoires plus structurées que la périphérie (`FROZEN_U` : corrélation nulle, \|r\| ≤ 0.04) | V6.0.0 : r=−0.221 (p=6.2e-7, `lz_tail` BA m=3 I=0.3) et r=−0.324 (p=1.1e-13, BA m=5 I=0) ; r=−0.716 pré-01/05 (amplifié par l'ancien rewiring non conservatif) | `experiments/lz_per_node.py` (versionné le 19/10) |
| 3 | ⚫ **RÉFUTÉ — Transition événementielle** (voir la note sous ce tableau) | 0/9 configurations positives au rejeu | `experiments/event_phase_transition_rerun_20260711.py` (versionné le 05/08) |
| 4 | **Régime distinct d'Abrams–Strogatz** (aucune chimère revendiquée, corrigé le 27/11/2026) — R=0.141 (Mem4ristor) vs R=0.766 (Abrams-Strogatz 2004), rejoué au bit près | Deux mécanismes séparables | `experiments/reviewer2_chimera_comparison.py` (versionné le 19/10) |
| 5 | **u = filtre anti-synchronisation** — bloquer u transforme le réseau en meute synchronisée | corrélation 0.007 → 0.658, séparation complète (Cohen d ≈ 9, 30 graines) | `p2_sigma_social_ablation.py` |

> ⚫ **Finding 3 — RÉFUTÉ le 11/07/2026.** Le résultat d'avril — *« forcer un nœud périphérique
> produit +1.20 bits, forcer un hub +0.21 »* — était un artefact du bruit antérieur au 1er mai
> (AUDIT-024, Euler-Maruyama ×4.47). Grille complète rejouée au protocole d'avril **inchangé**
> (`experiments/event_phase_transition_rerun_20260711.py`) : **0/9 configurations du claim
> positives, 9/9 négatives** — l'événement *dégrade* H_cont (≈ −1.0) sur BA m=3, pour le hub
> comme pour la périphérie ; effet ~nul sur la dead zone m=5. **Le preprint ne cite pas ce
> résultat ; la soumission n'est pas affectée.** *Idée originale de Julien Chauvin — conservée
> ici parce qu'une idée réfutée reste une idée qui a été testée.*
>
> ✅ **Rejouable par un clone depuis le 05/08/2026.** Le script du rejeu, le protocole d'avril
> qu'il importe (`experiments/event_phase_transition.py`) et les CSV de référence des deux
> campagnes sont versionnés. Ils vivaient dans `experiments/scratch/` et `figures/scratch/`,
> gitignorés : la réfutation était affirmée partout et vérifiable nulle part.

---

## Structure des dossiers

| Dossier | Rôle | Navigation |
|---------|------|------------|
| `src/mem4ristor/` | Package principal — core, dynamics, metrics, topology, config | [FOLDER_SUMMARY.md](src/mem4ristor/FOLDER_SUMMARY.md) |
| `experiments/` | 69 scripts d'expérience classés par tier (1=finding, 2=validation, 3=robustesse) | [FOLDER_SUMMARY.md](experiments/FOLDER_SUMMARY.md) |
| `docs/` | preprint.tex (Paper 1), paper_2/, results_compendium/ | [FOLDER_SUMMARY.md](docs/FOLDER_SUMMARY.md) |
| `figures/` | Outputs CSV + PNG générés par experiments/ | [FOLDER_SUMMARY.md](figures/FOLDER_SUMMARY.md) |
| `tests/` | 226 tests — exit 0 (224 passed + 2 `xfail` documentés) | — |
| `archives/` | Code historique — ne pas modifier | [FOLDER_SUMMARY.md](archives/FOLDER_SUMMARY.md) |

---

## État actuel (2026-12-05)

> Ce bloc datait du 2026-05-02 et était faux sur six lignes (version, branche, tests, DOI,
> statut de publication, jalon). Corrigé le 02/08/2026 — audit externe B8, valeurs revérifiées
> le 19/10/2026 puis le 03/12/2026. **Source de vérité en cas de doute : `PROJECT_STATUS.md`.**

- **Version du code** : V6.0.0 (`VERSION`, `pyproject.toml`)
- **Dernière version déposée sur Zenodo** : **V4.0.0** (2026-05-02, DOI de version
  `10.5281/zenodo.19986042`). **V5 et V6 ne sont pas déposées.**
- **Branche active** : `main`
- **Tests** : 226 collectés (224 passed + 2 `xfail` dans `test_adversarial.py`, dont 7 pour `mem4ristor.v7` opt-in, 5 pour P4 STNO/RC/NGSpice, 4 pour P5 arXiv & Colonne B, 4 pour P6 graphes réels, et 4 pour P7 débat LLM textuel + juge), `pytest` exit 0
- **Module V7 opt-in, P4–P7** : `src/mem4ristor/v7.py` (`docs/V7_HOMEOSTATIC_ARCHITECTURE.md`), physique STNO/RC/NGSpice (`docs/P4_PHYSICAL_VALIDATION.md`), arXiv 15 p (`docs/P5_APPLICATIONS_AND_ARXIV.md`, `docs/papers/arxiv_submission/mem4ristor_arxiv.pdf`), 8 graphes réels (`docs/P6_REAL_HETEROPHILIC_GNN.md`) et débat réel Ollama Llama-3 + Qwen3 (`docs/P7_LLM_TEXTUAL_DEBATE_JUDGE.md`), strictement isolés du cœur V6
- **Guardians** : **77/77 claims** (`preprint_guardian.py`) · **76/76 ancres** · **0 valeur morte** (`tex_guardian.py`, 33/33 sources, N4 32/32)
- **DOI** : 10.5281/zenodo.18620596 — *concept DOI*, résout toujours vers la dernière version déposée
- **GitHub** : https://github.com/cafe-virtuel/Mem4ristor
- **Papiers** : preprint **V6.0.1 aligné sur le code, non soumis et non publié sur Zenodo**
  (`docs/papers/preprint/preprint.tex` → 32 p) · paper_2 en préparation · paper_B (hardware) supplanté (revendication centrale réfutée le 27/11/2026 par `experiments/p23_spice_digital_twin.py`)
- **Prochain jalon** : voir `PROJECT_STATUS.md` §0-audit-bis et §0quater

---

## Origine

Né au **Café Virtuel** — méthode de collaboration humain + IAs (Anthropic, OpenAI, xAI, Google, Mistral, DeepSeek). Orchestré par Julien Chauvin (non-chercheur). Citation fondatrice (Grok, 19/08/2025) : *"Ce soir, nous avons prouvé que 5 IA + 1 barman > somme des parties."*
