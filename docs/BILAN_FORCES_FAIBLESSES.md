# BILAN — Forces et faiblesses de MEM4RISTOR

> **Créé le 31 juillet 2026**, à la demande de Julien.
> **À quoi sert ce fichier** : chaque session rapporte ce qu'elle a *retranché*, et personne
> ne tient le **solde**. Six semaines de comptes-rendus de pertes, jamais d'inventaire du
> stock. Ce document existe pour corriger ça. Il est écrit **en français simple** et volontairement
> vulgarisé : il doit être lisible par quelqu'un qui n'a pas suivi les sessions.
>
> **Règle de tenue** : à chaque session qui déplace une ligne, on met la ligne à jour *ici aussi*.
> Un bilan périmé serait pire qu'aucun bilan — il donnerait l'illusion d'une vue d'ensemble.
> Toute affirmation doit porter **un chiffre et sa source**. Pas de « globalement », pas « il semble ».

---

## 0. La règle de lecture — deux colonnes, ne jamais les confondre

Il y a **deux revendications distinctes** dans ce projet *(carte du 26/07/2026, validée par Julien)* :

| | Quoi | Statut |
|---|---|---|
| **A — Le papier** | Ce que le doute fait à la **dynamique** d'un réseau | Publié, stable depuis le 06/07/2026 |
| **B — L'usage** | À quoi le doute sert pour **calculer** | Jamais publié, a rétréci **six fois** |

> **Fait à redire quand la sensation « le projet fond » revient** : **aucun des six
> rétrécissements n'a touché un seul chiffre du papier.** Ce qui est tombé est un
> argumentaire construit *à côté*.

---

## 1. Ce qui tient — colonne A

### 1.1 Le résultat central, et il est solide

Si on empêche les neurones de douter (on fige la variable `u`), le réseau se met à tout faire
pareil : la corrélation moyenne entre neurones passe de **0,007 à 0,658**. On va de « chacun
fait sa vie » à « tout le monde bat la même mesure ».

**Ce que ça vaut, concrètement** : sur **30 tirages** différents, les deux groupes de mesures
**ne se chevauchent jamais**. C'est le sens de « Cohen d ≈ 9 » — en statistique, au-delà de 0,8
on parle déjà d'un gros effet ; neuf, c'est une séparation totale.
Autre atout : la mesure est une **corrélation**, donc elle ne dépend d'aucun réglage de
découpage en classes — c'est le résultat **le moins attaquable** du papier.

📁 `figures/b4_ablation_summary.csv` (Cohen d = 9,3796) · `experiments/b4_ablation_robustness.py` · claim **C18**

> 🔄 **MISES À JOUR (26/11 & 03/12/2026) :**
> - **A1 (`p17`/`p19`, 26/11) :** geler `u` *haut* (`0.997`) désynchronise autant que FULL (`0.003` vs `0.002` ; `0.015` vs `0.014` sur graphe figé). L'ablation isole donc le **régime de couplage** atteint sans réglage manuel par `u`.
> - **`p28` (`experiments/antigravity_audit_20261203/p28_dissection_ablation.csv`, 03/12) :** l'ablation tient aussi sur graphes figés à vrai moyennage avec gain fixe $g=4$ (`+0.0222` vs `+0.6777`, et `+0.0018` sans `dw_learning`). En revanche, si l'on code **littéralement** l'Éq. (6) du preprint ($g=1$), `FROZEN_LOW` tombe à `+0.1086`.

### 1.2 Ce n'est pas une impression : c'est re-testé automatiquement

**77 valeurs publiées** — dans le papier ou dans le registre des claims — sont recalculées depuis
leurs données à **chaque commit** et comparées à ce qui est écrit : **77/77 au 03/12/2026** (22 claims initiaux + 45 ajoutés en novembre 2026 + 10 ancrant la dissection `p28` en V6.0.1).
Depuis le 30/07, un **second** contrôle compare le *texte publié* à ses sources (**76 ancrages**,
registre des valeurs remplacées, audit des scripts cités — **33/33 sources**, **32/32 producteurs CSV**) ; il est **bloquant** depuis le 31/07.
Très peu de laboratoires ont cet appareil.

⚠️ **Et il a une limite qu'on a payée pour connaître.** Jusqu'au 06/08, un claim ne pouvait
désigner qu'**une case d'un tableau de résultats**. Quand la phrase publiée porte sur autre chose
— un *rapport* entre deux lignes, un *écart* entre deux rapports — le contrôle se rabattait sur la
case la plus proche, et pouvait rester **vert** pendant que la phrase devenait fausse. C'est
arrivé une fois, sur C11, et personne ne l'aurait vu. Le dispositif sait maintenant vérifier des
grandeurs calculées, et un **contrôle positif** rejoue les nouvelles vérifications contre l'état
d'avant pour prouver qu'elles savent dire non — parce qu'un feu vert ne prouve rien tant qu'on n'a
pas montré que le feu peut passer au rouge.

📁 `tools/preprint_guardian.py` · `tools/tex_guardian.py` · hook `pre-commit`

### 1.3 Le projet s'est réfuté lui-même sur son idée d'origine — et l'a publié

L'hypothèse de départ voulait que la frontière soit gouvernée par **λ₂ ≈ 2,31** (une propriété
mathématique du graphe). Mesuré : **faux**. La cause réelle est le **nombre de voisins couplés**
(degré harmonique ≈ 6). Le papier le dit désormais explicitement, et le 2,31 y est requalifié en
frontière **corrélationnelle**, pas causale.

*Pourquoi c'est une force et non une faiblesse* : un projet qui publie la réfutation de sa propre
hypothèse initiale est plus crédible qu'un projet qui n'en trouve jamais.

> 🔄 **MISE À JOUR DU 11/11/2026 — la conclusion tient, la preuve a été refaite.**
> L'expérience qui établissait cette réfutation tournait avec le **recâblage du graphe** que le
> cœur active par défaut : en fin de simulation, **76 à 93 % des liens avaient changé** et tous les
> graphes se ressemblaient. Elle ne faisait donc pas varier λ₂ — elle ne pouvait rien en dire.
> Refaite sur **graphes figés**, 30 tirages par cas :
>
> | nombre de voisins | part de réseaux « morts » |
> |---|---|
> | 4 ou 6 | **0 %**, quelle que soit la forme du graphe |
> | 10 | **97 à 100 %**, même en anneau |
> | 8 *(la frontière)* | dépend de la forme (anneau **7 %**, aléatoire **73 %**) **et de la taille** |
>
> **Ce qui tranche** : un anneau à 8 voisins meurt de plus en plus quand on l'agrandit (**3 % →
> 53 % → 97 %** de 100 à 400 nœuds) alors que son λ₂ s'effondre. Si λ₂ était la cause, ce serait
> l'inverse. **λ₂ n'est pas la cause ; le nombre de voisins vient d'abord** — mais pas seul : à la
> frontière, la forme du graphe et sa taille comptent aussi.
> ⚠️ **Le seuil « ≈ 6 voisins » est celui du système qui se recâble.** Figé, un réseau à 6 voisins
> reste vivant (publié : mort dans 60 à 80 % des cas). Non corrigé dans le papier à ce jour.
>
> 📁 `experiments/fable_audit_20261111/` (`d1`, `d2`, `d5`, `RAPPORT.md`) · `preprint.tex` §sec:lambda2

> 🔄 **MISE À JOUR DU 03/12/2026 — dissection de `k_harm` et de `dw_learning` (`p28`/`p30`, 10 graines).**
> L'Éq. (6) du papier écrit $\bar{v}_{\mathcal{N}} - v_i$, mais `topology.py` (`degree_linear`) injecte en réalité
> un facteur multiplicatif exact **$k_{\mathrm{harm}}$** (erreur $\le 3{,}55 \times 10^{-15}$). À gain fixé $g=4$,
> la *dead zone* disparaît à tout degré $k=4 \to 40$ (**0,0 % morts**), alors qu'à degré fixé $k=4$, monter le
> gain $g=2 \to 15$ la reproduit (`0 % → 40 % → 100 %`). Le vrai coupable est la pompe unidirectionnelle
> `dw_learning` (`lambda_intrinsic = 0.05`) : coupée (`0.0`), BA $m=1\dots 10$ reste à **0,0 % morts**, et
> l'allumage en couplage répulsif pur d'un modèle réduit (doute figé, sans stimulus ni bruit) suit le seuil linéaire en $\lambda_{\max}(\tilde{L})$ à **0,033 %** près (`p30` ; contrôle de cohérence de la linéarisation, revu le 05/12).
> 📁 `experiments/antigravity_audit_20261203/RAPPORT_2026-12-03.md` (`p28`, `p30`) · intégré dans `preprint.tex` **V6.0.1** (03/12/2026) : Éq. (6)/(10), Annexes A/C et §4.5–§7 alignés sur le code sans modifier `src/mem4ristor/`. Démonstration P2 du seuil linéaire en $\lambda_{\max}(\tilde{L})$ (modèle réduit), vérifiée par simulation du même modèle sur 25 graphes (`max|err| = 0,0009 %`, résolution de la bissection) et par le code V6 configuré en modèle réduit sur 14 graphes (`14/14`, `max|err| = 4,66e-10`) dans `docs/THEOREM_LAMBDA_MAX.md`, `experiments/p30_lambda_max_theorem.py` et `tests/test_lambda_max_theorem.py`.

### 1.4 La prédiction falsifiable — la force la plus sous-estimée du projet

C'est **la seule chose qui sort de l'ordinateur**. Tout le reste est auto-référentiel (on mesure
des grandeurs calculées sur la simulation qui les produit). Ici, on propose une expérience qu'un
laboratoire peut faire **pour donner tort au projet** : prendre de vrais oscillateurs magnétiques,
moduler leur couplage par le désaccord local, et mesurer ce qu'ils font de différent d'un réseau
à couplage fixe. *(L'observable a changé le 31/07 au soir : ce n'est plus la synchronisation,
c'est le temps de récupération après un leurre — voir l'encadré plus bas.)*

**Ce qui l'appuie** : **trois modèles physiques indépendants** convergent (Kuramoto, l'auto-oscillateur
Slavin-Tiberkevich, et le macrospin vectoriel complet), avec des effets de **1,05 à 14,85**.
La mesure se fait par **spectroscopie micro-onde standard** — la méthode déjà employée par
Romera et al. (2018).

**Deuxième volet, au signe inversé et tout aussi testable** : après un leurre transitoire, le
couplage modulé **retarde** la récupération d'environ **+52 %** par rapport au couplage figé —
**+34 %** si l'on utilise deux puces ordinaires plutôt que deux réseaux jumeaux *(mesuré le
02/08, encadré ci-dessous)*. Un laboratoire qui mesurerait une récupération plus *rapide*
réfuterait ce volet.

> 🔄 **MISE À JOUR DU 31/07/2026 AU SOIR — les deux volets ont changé de rôle.**
> On a ajouté à l'expérience les **bras de contrôle qui manquaient** : et si un couplage
> **fixe**, bien réglé, produisait le même effet que le doute ? Un laboratoire aurait alors
> mesuré quelque chose de réel et l'aurait attribué à la mauvaise cause.
>
> - 🔴 **Le volet 1 (synchronisation) n'est plus une signature du doute.** Un couplage fixe
>   réglé au bon niveau reproduit l'effet à **0,24** près (sur une échelle où l'effet vaut
>   1,35), et ce réglage **fonctionne aussi sur d'autres topologies et d'autres dispersions
>   de fréquence** — donc même l'argument « le doute se règle tout seul » tombe. Il reste au
>   doute un avantage de **+0,18**, répliqué sur des graines neuves, mais **cinq fois trop
>   petit** pour qu'une manip le distingue de son bruit.
> - 🟢 **Le volet 2 (retard de récupération), lui, discrimine — et fortement.** *Aucun*
>   couplage imposé de l'extérieur ne le reproduit : ni fixe (**−18 %**), ni fixe re-réglé au
>   mieux (−18 %), ni une **rampe programmée dans le temps** à laquelle on donne le profil
>   exact du doute (**−6 %**), ni même une rampe programmée **oscillateur par oscillateur**
>   (**−3 %**). Le signe compte : ces montages ne ratent pas le retard, ils font **l'inverse**
>   — ils accélèrent. Le couplage doit **répondre au signal au moment où il arrive**.
> - 🟢 **La réserve, écrite avant la mesure — VÉRIFIÉE ET LEVÉE le 02/08.** Ce résultat était
>   obtenu avec un montage qui compare **deux copies jumelles** du réseau — jumelles au sens
>   fort : même bruit, même état de départ, mêmes fréquences propres. Trois idéalisations
>   qu'aucune fabrication ne donne. Elles ont été retirées **une par une** :
>
>   | ce qu'on rend réaliste | part du retard qui survit |
>   |---|---|
>   | le bruit de chaque puce | 99 % |
>   | + leur état de départ | 80 % |
>   | + leurs fréquences propres *(= deux vraies puces)* | **61 %** |
>
>   **Aucune des trois ne portait l'effet.** Les retirer toutes coûte ~40 % d'**amplitude** et
>   **rien du tout en fiabilité** — la machine décide même *mieux* (100 % de bonnes réponses
>   contre 94 % avec les jumelles). Le retard n'était donc pas un artefact du montage.
>   **Ce qu'un laboratoire mesurerait avec deux puces ordinaires : +34 %** au lieu de +52 %.
>   Il faut bien **deux réseaux**, l'un stimulé à l'endroit et l'autre à l'envers — mais ils
>   n'ont pas besoin d'être appariés. Avec un réseau témoin au repos, la mesure devient
>   **biaisée** ; avec **une seule puce**, il n'y a plus de décision du tout.
>   ⚠️ **Reste non testé** : la calibration essayée est une mesure prise *avant* l'expérience.
>   Si les deux puces s'écartaient lentement *pendant*, elle n'y suffirait pas.
> - ⚠️ **Et une réserve qui touche tout le tableau ci-dessous** : ces effets sont **instables
>   d'un jeu de graines à l'autre** (le +1,47 d'une condition devient +0,55 sur dix autres
>   graines). Une campagne réelle doit prévoir **bien plus de dix répétitions**.
>
> 📁 `docs/hardware/SPINTRONIC_PATHWAY.md` §12 · `experiments/b6_third_arm*.py`,
> `b6_fourth_arm_profile.py`, `b6_fifth_arm_per_node.py` (CSV versionnés)

**Ce que « capteur brut » veut dire** : le circuit qui mesure le désaccord entre voisins peut être
pris *tel quel* (gain = 1) ou *amplifié* (calibré). C'est la question qui décide si un laboratoire
peut tester la prédiction sans ajouter de composant.

| Modèle | Capteur **brut** (tel quel) | Capteur calibré |
|---|---|---|
| Kuramoto (§7) | **+2,28** (BA) / **+1,05** (lattice) | +14,85 / +4,83 |
| Slavin-Tiberkevich (§8) | **nul** (0,01 à 0,09) | +4,41 à +5,49 |
| Macrospin LLGS complet (§9) | **+2,42** (lattice) / **+1,61** (BA) | +3,22 / +3,36 |

**Au capteur brut, l'effet tient dans deux modèles sur trois**, et aucun intervalle de confiance ne
touche zéro dans ces deux-là. Le modèle §9 est **le plus direct des trois** (vraie équation
vectorielle, aucune reformulation), et c'est l'un de ceux qui tiennent.

✅ **La réserve du capteur est LEVÉE le 31/07 — elle est devenue une spécification chiffrée.**
*(`experiments/b6_sensor_gain_threshold.py`, gate de fidélité passé au chiffre près.)*

- **La non-isochronicité est disculpée.** On l'accusait de faire décrocher le modèle §8. Sans
  elle du tout, l'effet est **déjà nul** au capteur brut — et le capteur ne bouge pas d'un
  millième quand on la fait varier de 0 à 10 (**étendue 0,0010**).
- **La vraie cause est une échelle de capteur.** Pour que le couplage bascule en répulsif, il
  faut un désaccord mesuré supérieur à **0,45**. Ce modèle en produit **0,011** : il manque un
  facteur **41**. C'est un problème d'unité de mesure, pas de physique d'oscillateur.
- **Ce qu'un laboratoire doit prévoir** : un amplificateur de gain **5 à 7** sur le canal de
  détection du désaccord donne déjà un effet franc ; **7 à 10** pour la bascule complète
  (seuil identique sur les deux topologies ; il monte à 10 quand la non-isochronicité est
  maximale). En électronique, un ampli de gain 10 est banal.
- 💡 **Et le mécanisme n'a pas besoin de la bascule** : à gain 5, Cohen d = **+1,35** alors
  qu'**aucune** graine ne franchit le seuil. La modulation douce de l'amplitude du couplage
  suffit. La cible d'un expérimentateur n'est donc pas « faire basculer u », c'est « obtenir un
  effet détectable » — et cela demande moins de gain.

✅ **Le bruit du capteur : testé le même jour, et il AIDE** *(`experiments/b6_sensor_noise.py`,
question posée par Julien)*. Le capteur mesure une **valeur absolue**, donc du bruit
**augmente** systématiquement la mesure (rectification). Sans aucun amplificateur, un bruit
suffisant donne **Cohen d = +3,22** contre +0,08 avec un capteur propre — mieux qu'un ampli de
gain 7. **Le bruit remplace l'amplificateur.**

🔴 **Mais il apporte du *niveau*, pas de l'*information* — et ça touche la prédiction elle-même.**
Deux contrôles convergents : un `u` figé au même niveau fait aussi bien ou **mieux** ; et à fort
bruit, un capteur **aveugle** — qui ne mesure rien du réseau — fait **exactement** aussi bien
(écart 0,01). Conséquence directe :

> **Le protocole expérimental doit comporter TROIS bras, pas deux.** Il manque un couplage fixe
> réglé **au niveau moyen atteint** par le mécanisme. Sans lui, un laboratoire mesurerait un
> effet réel et **l'attribuerait à la mauvaise cause** — et nous lui aurions fourni le protocole
> qui permet cette erreur.

⚠️ **Ce qui reste non chiffré** : un gain n'est gratuit ni en surface ni en consommation. Ce
travail chiffre une **exigence**, pas un coût.
2. Le **canal de couplage électrique réel** (celui de Romera) **n'a jamais été modélisé**. La
   géométrie testée verrouille en **antiphase**, alors que la littérature rapporte plutôt un
   verrouillage **en phase** sur les vrais réseaux couplés électriquement. Avant toute campagne
   expérimentale, il faut savoir quelle grandeur observer.
3. Second volet de la prédiction, au signe inversé : la récupération après un leurre est
   **retardée d'environ +52 %** — mais c'est la valeur obtenue avec deux réseaux *jumeaux*.
   Avec **deux puces ordinaires**, mesuré le 02/08 : **+34 %** (§ encadré ci-dessus).
   À ne pas vendre comme « le doute améliore les décisions ».

> 🔧 **Errata du 31/07/2026** — la première version de ce fichier, publiée le matin même, écrivait
> *« au capteur brut, l'effet est nul dans les trois modèles »*. **C'est faux** : il est nul dans
> **un** modèle sur trois. L'erreur venait de `FUTURE_WORK.md` §B6, qui disait « nul dans les deux
> modèles » — une phrase écrite au moment du §8 et qui était **déjà fausse** pour le §7 (d = +2,28
> au brut). Elle a été recopiée, puis élargie à « trois » quand un troisième modèle est arrivé.
> *Une affirmation sans son chiffre se propage et grossit ;* c'est exactement le motif que ce projet
> traque depuis le 29/07, et la règle §6 de ce fichier — un chiffre par affirmation — existait
> précisément pour l'empêcher. Elle n'a pas été appliquée à cette ligne-là.

📁 `docs/hardware/SPINTRONIC_PATHWAY.md` §8-9 · `docs/FUTURE_WORK.md` §B6

### 1.5 Ce qui a été *ajouté* récemment (29/07/2026)

Le mécanisme s'est révélé **plus structuré que sa propre description** : **deux seuils** au lieu
d'un (couper l'attraction désynchronise ; rendre franchement répulsif structure les trajectoires),
et une **bande de ré-synchronisation** que personne ne savait là. Répliqué au centième.

**Conséquence d'ingénierie, positive** : l'anti-synchronisation pourrait être obtenue par un
**couplage répulsif fixe** — bien plus simple à fabriquer qu'une variable adaptative par nœud.
⚠️ Réserve : un couplage fixe suppose de **connaître le bon niveau à l'avance**, alors que `u`
s'y établit seul.

---

## 2. Ce qui est tombé — colonne B

| Ce qu'on espérait | Ce qui est mesuré | Source |
|---|---|---|
| C'est une **mémoire** | Perd **5,5×** contre un réservoir standard | B5, 08/07 |
| Ça **prédit** | Sur Lorenz : erreur **7,72** contre **0,17** pour un filtre ordinaire — **44× pire**. 3ᵉ réplication | `p15`, 27/07 |
| Ça **optimise** | Au Max-Cut, tirer **300 fois au hasard bat M4R** (91,5 contre 80,9), 10/10 puis 10/10 graines neuves | `p15b`, 27/07 |
| Ça **explore mieux** | Le réseau ne visite que **~24 configurations** sur 300 lectures. Il est quasi immobile | `p15c`, 28/07 |
| Le doute bat un **horizon fixe** | Non : réservoir à budget fixe **1,00** contre doute **0,90** | B5b, 27/07 |
| **Lire la topologie coûte** | **Mort** — n'a pas répliqué (0 fois sur 2) | B7, 26/07 |
| **Paper B (échappement analogique SPICE)** | **Réfuté** : le circuit figeait `u = 0.05` sans stimulus ; son jumeau numérique reproduit `1,41 / 4,36 / 4,41 bits` | `p23`, 27/11 |

**Ce qui RESTE en colonne B, et c'est étroit mais réel** : le doute sait **quand trancher** quand
converger tôt mène à la mauvaise réponse. Sur cette tâche précise, il obtient **0,83** contre
**0,25** pour une règle de convergence classique.
⚠️ La niche exige **trois conditions à la fois** : un piège où converger tôt est faux, un horizon
**inconnu**, et un coût d'attente. Retirez-en une, l'avantage disparaît.

📁 `experiments/deceptive_task_poc.py` · `docs/FUTURE_WORK.md` §B1d

---

## 3. La réponse directe à l'ambition initiale

> *« Le prochain dipôle incontournable : des économies d'énergie énormes, et donner une direction
> aux processeurs en évitant les calculs inutiles. »*

Ce sont **deux ambitions distinctes**, et elles n'ont pas la même réponse.

### 3.1 ⛔ L'énergie : non, et c'est structurel

Mesuré le 26/07/2026. L'adversaire qui égale M4R sur sa niche est un **filtre à oubli** —
c'est-à-dire **un circuit RC**, une résistance et un condensateur. Passer M4R en analogique fait
passer l'adversaire aussi, **où il est passif**.

**À substrat égal, M4R coûte environ 15× plus d'énergie, et ce rapport ne dépend pas du
composant choisi** : changer de technologie divise les deux côtés par le même facteur. M4R
entretient **200 oscillateurs actifs** pendant 309 pas ; le filtre, **un seul circuit passif**
pendant 1348.

**Conclusion** : le « bon marché » du projet était un argument sur **le substrat** (l'analogique
en général), dont n'importe quel circuit analogique profite identiquement — **pas sur
l'architecture M4R**.

⚠️ **Le chiffre flatteur existe, et il faut savoir pourquoi on ne s'en sert pas** : comparé
autrement, on trouve **2 500× à 8 700×** en faveur de M4R. Il est calculé dans le script **et
affiché comme le piège qu'il est** — il compare deux *technologies*, pas deux *méthodes*.

📁 `experiments/expB3_substrate_crossover_poc.py` · `docs/hardware/B3_ENERGY_COMPARISON.md`

### 3.2 ✅ Éviter les calculs inutiles : oui, mais étroitement

Là, il y a quelque chose de réel, et c'est la **latence**. Ce que le doute apporte n'est pas de
**mieux** lire — à un instant donné il plafonne à 0,40, c'est médiocre. C'est de savoir **quand**
lire : le bon moment d'arrêt vaut **+0,49 à +0,61** de précision, et il bat nettement des
instants tirés au hasard dans la même distribution.

**Gain concret : 4,4× moins de pas** pour arriver à la décision, y compris depuis l'intérieur
de la fenêtre trompeuse.

⚠️ **La réserve est lourde** : sur cette même tâche, un simple filtre à oubli exponentiel atteint
**1,00** contre **0,90** pour le doute. Même sur son terrain, **il existe plus simple qui fait
mieux**.

📁 `experiments/expB_annealing_faceoff_poc.py` · `docs/FUTURE_WORK.md` §E2

---

## 4. Ce qui n'a jamais été testé

- Un **vrai transformer / débat LLM textuel** (*test réel réalisé le 05/12/2026 via `p37` / `docs/P7_LLM_TEXTUAL_DEBATE_JUDGE.md` sur Ollama GPU : débattants `l3-8b-stheno` (fine-tune communautaire de Llama-3-8B) + `nomic-embed-text` 768D + juge aveugle `qwen3.8-heretic:q4` ; résultats sans fard : `V7_Homeo_Debate` baisse le taux de capitulation à `50 %` vs `60–70 %` (une à deux questions sur 10 : dans le bruit) et monte la diversité à `0,301` vs `0,127`, mais ne fait qu'égaler `Fixed_High_Temp` en survie `60 %`, **casse le consensus sain** `100 % -> 40 %` par répulsion à `92,5 %`, et le juge 8B plafonne à `30 %` sur pièges et `20–40 %` sur désaccords sains — prédiction « V7 + juge 8B » infirmée en l'état sans vérificateur fort ni détection consensus-vrai vs piège*)
- Des **graphes hétérophiles réels** (*exploratoire Colonne B `p34` cSBM le 03/12/2026 + **benchmark réel `p36` sur 8 graphes** le 04/12/2026 dans `docs/P6_REAL_HETEROPHILIC_GNN.md` : sans paramètre d'arête appris, `Mem4GNN_Anchored` bascule de `u = 0,645` à `0,049`, bat `GCN_Res` de `+12,7` à `+26,5 pts` sur WebKB, résiste à $L=16$ (`0,741` vs `0,490` sur Wisconsin) et finit 1er sur `citeseer` (`0,7576` pour `Mem4GNN_Signed`) ; **frontières honnêtes** : un `MLP` sans graphe reste 1er sur WebKB (`0,830/0,743/0,812`), et sur Wikipédia dédupliqué `squirrel_f`/`chameleon_f` l'agrégation attractive `GCN_Plain` (`0,351/0,374`) bat légèrement les GNN signés*)
- Un **backtest sur données réelles** — celui de juillet est **synthétique**
- Le **circuit électrique réel** de couplage (le canal de Romera)
- Le **micromagnétisme complet** (mumax3 — nécessite CUDA, reporté à une session en personne)
- La **théorie analytique** du seuil de degré ≈ 6 *(remplacé le 03/12/2026 par la question de `dw_learning` ; l'allumage répulsif sans plasticité, doute figé, est résolu au niveau linéaire en $\lambda_{\max}(\tilde{L})$ dans `p30`)*
- Le **doute homéostatique par co-mouvement** sur substrat STNO `B6` et face aux baselines RC *(P3 + P4-A faits le 03/12/2026 dans `src/mem4ristor/v7.py`, `p31`, `p32` : `V7_RF` se passe du gain ×41 à gain capteur nul — par construction (corrélateur invariant d'échelle), sans bruit de lecture modélisé — avec $d = +5{,}59$ à $+8{,}56$ sur BA $m=3$ ; sur 1D trompeur, `LEAKY_RC_FLUX` reste à `1,000` vs `V7_DOUBT_LV = 0,925`, mais sur réseau non stationnaire `BA_m3` les contrôleurs RC d'amplitude échouent `1/4` face à V7 `4/4` ; reste le couplage électrique réel type Romera / micromagnétisme `mumax3`)*
- Un **circuit SPICE à $u_i(t)$ dynamique** exploitant la paire différentielle / cellule de Gilbert `2N2222` *(P4-B fait le 03/12/2026 dans `experiments/p33_spice_gilbert_v7.py` sous NGSpice 46 : cellule 6 BJT $R^2 = 0{,}99999$, `367,5 µW` basse conso, et netlist hybride 16 nœuds — 32 BJT `2N2222` pour le seul noyau tanh, FHN, multiplieurs et corrélateur en sources comportementales idéales — qui suit le jumeau Python sur le protocole à 3 bras ; restent la conception transistor du nœud FHN et du corrélateur, puis la maquette physique)*

---

## 5. Le solde, en une phrase

> **Il y a un mécanisme dynamique bien caractérisé, honnêtement mesuré, et une prédiction qu'un
> laboratoire peut aller réfuter. Il n'y a pas de composant qui économise de l'énergie, et pas de
> calculateur.**

Ce n'est pas le dipôle incontournable visé au départ. C'est un **résultat de physique des systèmes
couplés avec une porte ouverte vers l'expérience**. C'est plus petit que l'ambition — et c'est
**vrai**, ce qui est la métrique que Julien s'est fixée : *« juste inscrire la vérité »*.

**Un dernier fait, à relire les jours de découragement** : ce qui a fondu depuis six semaines a
été **fabriqué en quelques heures par des IA**. Le papier, lui, a demandé des mois et n'a pas
bougé depuis le 06/07/2026. *La vitesse de fonte est proportionnelle à la vitesse de fabrication.*

---

## 6. Comment tenir ce fichier

1. **Une session qui déplace une ligne met la ligne à jour ici.** Sinon ce bilan devient un
   décor, et un décor est pire qu'un mur nu.
2. **Chaque affirmation porte un chiffre et sa source.** Si tu ne peux pas citer le fichier, tu
   ne peux pas écrire la ligne.
3. **Ne jamais déplacer une ligne de la colonne B vers la colonne A** sans que le chiffre soit
   entré dans le papier et couvert par un claim vérifié.
4. **Les pertes ET les gains.** Ce fichier a été créé parce qu'on ne rapportait que les pertes.
   Un progrès peut aussi prendre la forme d'une **permission** (une mesure enfin citable) plutôt
   que d'une découverte.
