# experiments/scratch/ — scripts exploratoires et leurs archives

*Écrit le 2026-11-28 (restes de l'avis Qwen, B8).*

## Ce que contient ce dossier

Des scripts d'exploration (avril → novembre 2026), versionnés depuis le 28/11 (audit B1) pour
que chaque table du preprint ait un producteur dans un clone.

**Quatre CSV de claims du preprint sont produits (ou relus) par des scripts d'ici** :
`rk4_vs_euler_agg.csv` (`rk4_vs_euler.py`, C60), `p2_spatial_mutual_information.csv`
(`c19_spatial_mi.py`), `p2_sigma_social_ablation.csv` (`cohen_u3.py`, `c04_rerun_20260612.py`)
et `v6_binder_cumulant_U4.csv` (`plot_data_collapse.py`). Ceux-là écrivent dans `figures/`
(pas dans `figures/scratch/`) et sont verrouillés par les Guardians (`tools/claims_mapping.json`,
contrôle N4 de `tools/tex_guardian.py`). Tout le reste est exploratoire.

## Où écrivent ces scripts — et pourquoi on ne le « corrige » pas

| | Emplacement |
|---|---|
| Sortie d'origine, archivée | `figures/scratch/<nom>.csv` (versionnée) |
| Sortie d'un **rejeu** aujourd'hui | `figures/<nom>.csv` (non versionnée tant qu'on ne l'ajoute pas) |

Pour 113 sorties, le chemin écrit par le script ne correspond plus au chemin de son archive. **C'est voulu.**
Les archives sont **figées** : elles enregistrent ce que le code produisait *à leur date*,
et beaucoup sont antérieures à des changements du cœur qui modifient les valeurs :

- **1er mai 2026** : le bruit passe en Euler-Maruyama (×4.47, AUDIT-024) ;
- **22 avril 2026** : nouveaux bins de `H_cog` ;
- **28 novembre 2026** : la matrice d'adjacence n'est plus modifiée chez l'appelant (B6).

Rediriger les scripts vers leurs archives ferait **écraser la trace** au premier rejeu.

**Exemple mesuré.** `dt_sensitivity.py` (archive du 27/04), BA m=3, synchronie à dt=0.05 :
**0.46** dans l'archive, **0.20** rejoué sur le cœur actuel. Ni l'un ni l'autre n'est « faux » :
ce sont deux versions du modèle.

## Règle pour qui reprend le dépôt

1. Une archive `figures/scratch/*.csv` est un **document historique**, pas une mesure du code actuel.
2. Avant de citer un chiffre d'ici, **rejouer le script** et comparer avec l'archive.
3. Toute expérience sur graphe explicite doit passer `rewire_threshold=999.0` sauf si le recâblage
   est l'objet de l'étude (audit du 11/11 ; et le recâblage dépend de `dt`, voir `docs/limitations.md` LIMIT-08).
4. Un résultat destiné au preprint sort de `scratch/` : script dans `experiments/`, CSV dans `figures/`,
   claim dans `tools/claims_mapping.json`, ancre dans `tools/tex_anchors.json`.
