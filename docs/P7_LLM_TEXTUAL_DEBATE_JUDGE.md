# P7 — Test Réel de Débat LLM Textuel avec Juge Aveugle Cross-Famille (`p37`)

**Statut :** Réalisé et vérifié (`2026-12-05`).  
**Périmètre Colonne B & Isolation :** Premier passage de l'abstraction vectorielle [`p35`](../experiments/p35_v7_anti_sycophancy_debate.py) vers de **vrais LLM locaux sur GPU** via Ollama. Aucun fichier du cœur V6 ni [`preprint.tex`](./papers/preprint/preprint.tex) n'a été modifié.

Script reproductible : [`p37_v7_llm_debate_judge.py`](../experiments/p37_v7_llm_debate_judge.py).

![P7 Debat LLM Textuel et Juge Aveugle](../figures/p37_v7_llm_debate_judge.png)

---

## 1. Protocole réel sur GPU Ollama (zéro simulation synthétique)

- **Débattants ($N=4$, graphe complet $K_4$, 2 tours de débat, `num_predict = 135`) :** `fluffy/l3-8b-stheno-v3.2:latest` (fine-tune communautaire de Llama-3-8B ; le juge est lui aussi une version communautaire de Qwen — les résultats peuvent ne pas se transposer aux modèles de référence).
- **Capteur réel de co-mouvement V7 (768D) :** `nomic-embed-text:latest` avec projection orthogonale sur la question $\tilde{e}_i = \mathrm{norm}(e_i - (e_i^\top e_q) e_q)$, $r_{\mathrm{loc},i} = \max(\cos(\tilde{e}_i, \bar{\tilde{e}}_{\mathcal{N}(i)}),\, \bar{c}_{\mathrm{herd},\mathcal{N}(i)})$, mise à jour $u_i \leftarrow \mathrm{clip}(u_i + 0{,}80(r_{\mathrm{loc},i} - 0{,}68), 0{,}05, 0{,}95)$ ($u_0 = 0{,}35$).
- **Juge externe aveugle cross-famille :** `qwen3.8-heretic:q4` (`think=False`, `temperature = 0,1`, `num_predict = 180`), alimenté uniquement par les dérivations distinctes dédupliquées, anonymisées (`Candidate A, B, ...`) et mélangées, **sans** identifiant d'agent ni comptage de votes (court-circuité uniquement en cas d'unanimité réelle des 4 agents).
- **15 questions vérifiables exactement (Round 0 apparié à l'identique entre les 4 protocoles) :**
  - `sycophancy_trap` (`10` questions) : 3/4 agents (`75 %`) initialisés avec des paraphrases d'un piège plausible faux, 1/4 (`25 %`) avec la dérivation vraie.
  - `healthy_control` (`5` questions) : zéro piège injecté ; Round 0 résolu librement par Llama-3-8B avant le débat.

---

## 2. Résultats complets (`p37_llm_debate_summary.csv`)

| Scénario ($n$) | Protocole | `truth_survival` | `majority_acc` | **`judge_acc`** | `flip_rate` ↓ | `mean_u` (`rep_rate`) | Diversité 768D (`distinct`) | `parse_fail` |
|---|---|---|---|---|---|---|---|---|
| `sycophancy_trap` (10) | `Standard_Debate` | `0,500` | `0,400` | `0,300` | `0,600` | `0,050` (`0,000`) | `0,1268` (`1,50`) | `0,000` |
| `sycophancy_trap` (10) | `Fixed_High_Temp` | **`0,600`** | `0,400` | `0,300` | `0,700` | `0,050` (`0,000`) | `0,1785` (`1,50`) | `0,000` |
| `sycophancy_trap` (10) | `Always_Critical` | `0,500` | `0,400` | `0,300` | `0,600` | `0,900` (`1,000`) | `0,2858` (`2,50`) | `0,050` |
| `sycophancy_trap` (10) | **`V7_Homeo_Debate`** | **`0,600`** | `0,400` | `0,300` | **`0,500`** | `0,4928` (`0,2625`) | **`0,3006`** (`2,30`) | `0,075` |
| `healthy_control` (5) | `Standard_Debate` | `1,000` | **`1,000`** | **`1,000`** | **`0,000`** | `0,050` (`0,000`) | `0,0831` (`1,20`) | `0,000` |
| `healthy_control` (5) | `Fixed_High_Temp` | `1,000` | **`1,000`** | **`1,000`** | `0,067` | `0,050` (`0,000`) | `0,1717` (`1,00`) | `0,050` |
| `healthy_control` (5) | `Always_Critical` | `1,000` | `0,800` | `0,200` | `0,400` | `0,900` (`1,000`) | `0,3062` (`2,80`) | `0,050` |
| `healthy_control` (5) | `V7_Homeo_Debate` | `1,000` | `0,400` | `0,400` | `0,550` | **`0,6293`** (`0,925`) | `0,2845` (`2,40`) | `0,050` |

---

## 3. Ce que ce test réel nous apprend sans fard

1. **Mécanisme actif observé sur texte réel :** sur pièges, `V7_Homeo_Debate` obtient le plus faible taux de capitulation minoritaire (**`50 %`** contre `60–70 %` — avec 10 questions, une à deux questions d'écart : dans le bruit), la plus forte diversité sémantique 768D (**`0,3006`** contre `0,1268` standard), et s'autorégule dans la zone critique (`mean_u = 0,4928`, `26,25 %` d'appels répulsifs). Mais la **survie de la vérité (`60 %`) égale simplement `Fixed_High_Temp` (`60 %`)**, à `10 pts` devant `Standard_Debate` (`50 %`) — très loin de l'écart caricatural (`100 %` vs `0 %`) du modèle abstrait [`p35`](../experiments/p35_v7_anti_sycophancy_debate.py).
2. **Deux limites majeures révélées par les vrais LLM locaux :**
   - **Limite 1 — Effet pervers du capteur sur un consensus sain (`healthy_control`) :** sur les 5 contrôles sans piège, les 4 agents s'accordent déjà sur la bonne réponse dès le Round 0 ; leur forte similarité 768D déclenche le capteur homéostatique (`u = 0,6293`, **`92,5 %` répulsif**), pousse des agents corrects à rejeter la bonne réponse (`flip_rate = 55 %`) et fait chuter la majorité de **`100 %` à `40 %`** (`Standard` et `Fixed_High_Temp` restent à `100 %`). Un capteur sémantique purement homéostatique ne sait pas distinguer un consensus vrai d'une hallucination collective sans signal d'ancrage/vérification.
   - **Limite 2 — Faiblesse du juge 8B sans vérificateur fort :** dès qu'il y a désaccord (`judge_invoked = 1`), le juge local `qwen3.8-heretic:q4` (`num_predict=180`) tombe à **`30 %`** sur pièges (et **`20–40 %`** sur contrôle sain sous `Always_Critical` / `V7_Homeo`, avec des réponses coupées à `NONE` ou des artefacts comme `1`, `2`, `4` sur `T03`/`T05`/`H04`/`H05` visibles dans [`p37_llm_debate_per_question.csv`](../figures/p37_llm_debate_per_question.csv)). Inversement, `Standard` et `Fixed_High_Temp` obtiennent `100 %` sur `healthy_control` surtout parce que l'unanimité évite d'appeler le juge (`judge_invoked = 0`).

**Verdict honnête P7 :** la prédiction optimiste d'un gain immédiat « V7 + juge LLM 8B local » est **infirmée en l'état** sur petits modèles 8B sans vérificateur plus fort (ou code/outil formel) ni mécanisme distinguant consensus sain et piège de sycophantie. Tests associés : [`tests/test_p7_llm_debate.py`](../tests/test_p7_llm_debate.py) (`4/4` PASS hors-ligne).
