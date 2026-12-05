# Théorème analytique en $\lambda_{\max}(\tilde{L})$ — Allumage oscillatoire par couplage répulsif

> **Statut :** Démonstration formelle (P2 / `p30`, 3 décembre 2026) — **sans modification du cœur V6 (`src/mem4ristor/`)**.
> **Portée (revue le 05/12/2026) :** résultat de **stabilité linéaire** pour un **modèle réduit** (doute figé à $u_0 > 0{,}5$, ni stimulus, ni bruit, ni plasticité) — calcul modal classique, dans l'esprit de la *master stability function* (Pecora & Carroll, PRL 1998). La « validation » de `p30` simule ce même modèle réduit depuis une perturbation de $10^{-6}$ le long du vecteur propre exact : l'écart de 0,0009 % est la résolution de la bissection et le Spearman de −1 en découle. C'est un **contrôle de cohérence** (algèbre, numérique, code), pas un test de la dynamique complète.
> **Script reproductible :** [`experiments/p30_lambda_max_theorem.py`](../experiments/p30_lambda_max_theorem.py)
> **Tests unitaires :** [`tests/test_lambda_max_theorem.py`](../tests/test_lambda_max_theorem.py) (`5/5 PASS`)
> **Données & Figure :** [`figures/p30_theorem_graphs.csv`](../figures/p30_theorem_graphs.csv), [`figures/p30_theorem_v6_real.csv`](../figures/p30_theorem_v6_real.csv), [`figures/p30_theorem_dt_scaling.csv`](../figures/p30_theorem_dt_scaling.csv), [`figures/p30_theorem_stochastic.csv`](../figures/p30_theorem_stochastic.csv), [`figures/p30_lambda_max_theorem.png`](../figures/p30_lambda_max_theorem.png)

![Analytical Repulsive Ignition Theorem](../figures/p30_lambda_max_theorem.png)

---

## 1. Intuition physique & dualité de polarité

Dans un réseau d'oscillateurs couplés :

- **Sous couplage attractif** ($w > 0$), le Laplacien amortit les différences entre voisins : la stabilité de la variété synchronisée est gouvernée par la **plus petite valeur propre non nulle** (trou spectral de Fiedler) $\lambda_2(\tilde{L})$.
- **Sous couplage répulsif** ($u > 0.5 \implies w_{\text{coup}}(u) = \tanh(\pi(0.5 - u)) + \delta < 0$), le signe du couplage s'inverse : ce sont les modes de haute fréquence spatiale (où deux voisins prennent des signes opposés) qui reçoivent le gain linéaire maximal. L'instabilité de l'état homogène de repos $(v^*, w^*)$ vers des oscillations anti-corrélées est donc gouvernée par la **plus grande valeur propre du Laplacien normalisé** $\lambda_{\max}(\tilde{L}) \in [1, 2]$, mesure spectrale directe de la **bipartitude** du graphe ($\lambda_{\max}(\tilde{L}) = 2$ si et seulement si le graphe possède une composante connexe bipartite non triviale).

Le résultat clé établi ci-dessous est double :
1. Sur **tout graphe non orienté connexe — régulier ou fortement hétérogène** (`Star K_{1,99}`, `BA m=1..8`, `ER`, `Watts–Strogatz`) — le seuil exact d'allumage en schéma d'Euler discret est donné par une **formule analytique fermée**, vérifiée à **`0,0009 %`** d'erreur maximale sur 25 graphes ($\mathrm{Spearman}(\lambda_{\max}, g_{\text{onset}}) = -1{,}0000$, contre $+0{,}0747$ non significatif pour $\lambda_2$).
2. Combiné avec l'identité algébrique de `p28` ($l_{v,\text{scaled}} = k_{\mathrm{harm}}(\bar{v}_{\mathcal{N}} - v)$ en mode `degree_linear`), ce théorème prédit **sans paramètre ajusté** quels graphes réels sont linéairement instables ou calmes dans le moteur V6 `Mem4Network(coupling_norm='degree_linear')` (`14/14` accords exacts de signe, erreur max sur le taux de croissance exponentiel $\gamma_{\text{meas}}$ égale à **`4,66e-10`**).

---

## 2. Cadre mathématique & démonstration formelle (prêt pour LaTeX)

Ci-dessous figure l'énoncé complet et la preuve en anglais, directement insérables dans un manuscrit V7 ou un matériel supplémentaire :

```latex
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\newtheorem{corollary}{Corollary}

Let $G = (V, E)$ be an undirected graph on $N$ nodes with $\deg(i) \ge 1$ for all $i \in V$, degree matrix $D_{\deg} = \operatorname{diag}(\deg(1),\dots,\deg(N))$, adjacency matrix $A$, unnormalized Laplacian $L = D_{\deg} - A$, and random-walk normalized Laplacian $\tilde{L} = I_N - D_{\deg}^{-1}A = D_{\deg}^{-1}L$.
Consider the noise-free ($I_{\mathrm{stim}} = 0$, $\sigma_v = 0$, $\lambda_{\mathrm{learn}} = 0$) FitzHugh--Nagumo network with quasi-static repulsive doubt $u_i \equiv u_0 > 0.5$ and normalized-averaging coupling gain $g > 0$:
\begin{align}
\dot{v}_i &= v_i - \frac{v_i^3}{v_{\mathrm{div}}} - w_i - \alpha_{\mathrm{self}}\tanh(v_i) - \frac{D}{\sqrt{N}}\,w_{\mathrm{coup}}(u_0)\, g\, (\tilde{L}v)_i, \label{eq:msf_v}\\
\dot{w}_i &= \varepsilon(v_i + a - b w_i) - \frac{w_i}{\tau_{\mathrm{plast}}}, \label{eq:msf_w}
\end{align}
where $w_{\mathrm{coup}}(u_0) = \tanh(\pi(0.5 - u_0)) + \delta < 0$, so that $\kappa := \frac{D}{\sqrt{N}}|w_{\mathrm{coup}}(u_0)| > 0$ and $-\frac{D}{\sqrt{N}} w_{\mathrm{coup}}(u_0)\, g\,\tilde{L}v = +\kappa g \tilde{L} v$.

\begin{lemma}[Real similarity spectrum on arbitrary heterogeneous graphs]
The non-symmetric operator $\tilde{L}$ is diagonalizable over $\mathbb{R}$ via the similarity transform
\[
\tilde{L} = D_{\deg}^{-1/2} L_{\mathrm{sym}} D_{\deg}^{1/2}, \qquad L_{\mathrm{sym}} := I_N - D_{\deg}^{-1/2} A D_{\deg}^{-1/2}.
\]
Its eigenvalues $0 = \mu_1 \le \mu_2 \le \dots \le \mu_N = \lambda_{\max}(\tilde{L}) \le 2$ are identical to those of the real symmetric matrix $L_{\mathrm{sym}}$, with biorthogonal right/left eigenpairs $\phi_k = D_{\deg}^{-1/2} q_k$, $\psi_k^\top = q_k^\top D_{\deg}^{1/2}$ ($\psi_j^\top \phi_k = \delta_{jk}$), where $L_{\mathrm{sym}} q_k = \mu_k q_k$ ($q_k^\top q_j = \delta_{kj}$). Moreover, $\lambda_{\max}(\tilde{L}) = 2$ if and only if $G$ contains a nontrivial bipartite connected component.
\end{lemma}

\begin{proof}
Since $A = A^\top$, $L_{\mathrm{sym}}$ is real symmetric, so by the spectral theorem $L_{\mathrm{sym}} = Q \Lambda Q^\top$ with $Q^\top Q = I_N$. By $L_{\mathrm{sym}} = I_N - D_{\deg}^{-1/2} A D_{\deg}^{-1/2}$, both $L_{\mathrm{sym}}$ and $2I_N - L_{\mathrm{sym}} = I_N + D_{\deg}^{-1/2} A D_{\deg}^{-1/2}$ are symmetric positive semidefinite via $x^\top (I_N \pm D_{\deg}^{-1/2}AD_{\deg}^{-1/2})x = \sum_{(i,j)\in E}(x_i/\sqrt{\deg(i)} \pm x_j/\sqrt{\deg(j)})^2 \ge 0$, whence $0 \le \mu_k \le 2$, with equality $\mu_N = 2$ iff a nontrivial $2$-coloring $(+,-)$ flips sign on every edge of a component. Similarity preserves eigenvalues and transforms eigenvectors via $\phi_k = D_{\deg}^{-1/2} q_k$ and $\psi_k^\top = q_k^\top D_{\deg}^{1/2}$.
\end{proof}

\begin{theorem}[Continuous Hopf repulsive ignition threshold in $\lambda_{\max}(\tilde{L})$]
Because $\tilde{L}\mathbf{1} = 0$, the homogeneous equilibrium $v_i \equiv v^*$, $w_i \equiv w^*$ solves $v^* - (v^*)^3/v_{\mathrm{div}} - w^* - \alpha_{\mathrm{self}}\tanh(v^*) = 0$, $\varepsilon(v^* + a - bw^*) - w^*/\tau_{\mathrm{plast}} = 0$, with isolated Jacobian $J_0 = \begin{pmatrix} a_{11} & -1 \\ \varepsilon & a_{22}\end{pmatrix}$, where $a_{11} = 1 - \frac{3}{v_{\mathrm{div}}}(v^*)^2 - \alpha_{\mathrm{self}}\operatorname{sech}^2(v^*)$ and $a_{22} = -\varepsilon b - \tau_{\mathrm{plast}}^{-1} < 0$.
Suppose $\operatorname{Tr}(J_0) < 0$, $\det(J_0) > 0$, and $\varepsilon > a_{22}^2$. Then:
\begin{enumerate}
\item Under repulsive coupling ($\kappa > 0$), the oscillatory Hopf instability strictly precedes the static pitchfork (Turing) instability ($\sigma_{\mathrm{Hopf}} = -\operatorname{Tr}(J_0) < \det(J_0)/(-a_{22}) = \sigma_{\mathrm{Turing}}$).
\item Linear stability of the homogeneous state is lost at the critical coupling gain
\[
g_{\mathrm{crit,cont}}(G) = \frac{-\operatorname{Tr}(J_0)}{\kappa\,\lambda_{\max}(\tilde{L})},
\]
independently of degree heterogeneity and independently of $\lambda_2(\tilde{L})$, via a Hopf bifurcation along the highest-bipartiteness eigenmode $\phi_{\max}$ with frequency $\omega_{\mathrm{Hopf}} = \sqrt{\varepsilon - a_{22}^2}$.
\end{enumerate}
\end{theorem}

\begin{proof}
Linearizing Eqs.~(\ref{eq:msf_v})--(\ref{eq:msf_w}) about $(v^*\mathbf{1}, w^*\mathbf{1})$ and projecting onto the biorthogonal basis $\{\phi_k, \psi_k\}$ of Lemma~1 decouples the $2N$-dimensional Jacobian into $N$ independent $2\times 2$ blocks
\[
J(\sigma_k) = \begin{pmatrix} a_{11} + \sigma_k & -1 \\ \varepsilon & a_{22} \end{pmatrix}, \qquad \sigma_k := \kappa g \mu_k \ge 0.
\]
For each mode $k$, $\operatorname{Tr}(J(\sigma_k)) = \operatorname{Tr}(J_0) + \sigma_k$ and $\det(J(\sigma_k)) = \det(J_0) + a_{22}\sigma_k$. Since $a_{22} < 0$, the quadratic identity
\[
\det(J(-\operatorname{Tr}(J_0))) = (a_{11} - (a_{11}+a_{22}))a_{22} + \varepsilon = \varepsilon - a_{22}^2 > 0
\]
guarantees $\det(J(\sigma_k)) > 0$ for all $\sigma_k \in [0, -\operatorname{Tr}(J_0)]$: thus no real eigenvalue can cross zero before $\operatorname{Tr}(J(\sigma_k))$ changes sign. Stability ($\operatorname{Tr} < 0$ and $\det > 0$ for all $k$) is therefore lost first on the largest spectral shift $\sigma_{\max} = \kappa g \lambda_{\max}(\tilde{L})$ exactly when $\sigma_{\max} = -\operatorname{Tr}(J_0)$, yielding $g_{\mathrm{crit,cont}}$ and $\omega_{\mathrm{Hopf}} = \sqrt{\det(J(-\operatorname{Tr}(J_0)))} = \sqrt{\varepsilon - a_{22}^2}$.
\end{proof}

\begin{corollary}[Exact closed-form discrete Euler / Neimark--Sacker threshold]
For explicit Euler integration with step size $\Delta t > 0$ satisfying $0 < \Delta t(\varepsilon - a_{22}^2) < 4(1 + \Delta t\,a_{22})/\Delta t$, each mode advances by $M(\sigma_k) = I_2 + \Delta t\,J(\sigma_k)$. Its spectral radius exceeds $1$ on a complex-conjugate pair ($\det M = 1$, $|\operatorname{Tr} M| < 2$) first on mode $\mu_N = \lambda_{\max}(\tilde{L})$ at the closed-form discrete threshold
\[
g_{\mathrm{crit,Euler}}(G; \Delta t) = \frac{\sigma_{\mathrm{Euler}}(\Delta t)}{\kappa\,\lambda_{\max}(\tilde{L})}, \qquad
\sigma_{\mathrm{Euler}}(\Delta t) := \frac{-\operatorname{Tr}(J_0) - \Delta t\,\det(J_0)}{1 + \Delta t\,a_{22}},
\]
with discrete angular step $\theta_{\mathrm{NS}} = \arccos\!\left(1 - \frac{\Delta t^2(\varepsilon - a_{22}^2)}{2(1 + \Delta t\,a_{22})}\right)$ and oscillation period $T_{\mathrm{NS}} = 2\pi / \theta_{\mathrm{NS}}$ steps. As $\Delta t \to 0^+$, $g_{\mathrm{crit,Euler}}(G; \Delta t) \to g_{\mathrm{crit,cont}}(G)$.
\end{corollary}

\begin{proof}
Because $\det(M(\sigma)) = 1 + \Delta t\,\operatorname{Tr}(J(\sigma)) + \Delta t^2\det(J(\sigma)) = 1 + \Delta t[\operatorname{Tr}(J_0) + \Delta t\,\det(J_0) + \sigma(1 + \Delta t\,a_{22})]$, setting $\det(M(\sigma)) = 1$ with $1 + \Delta t\,a_{22} > 0$ uniquely yields $\sigma = \sigma_{\mathrm{Euler}}(\Delta t)$. At this value, $\operatorname{Tr}(M)/2 = 1 + \frac{\Delta t}{2}(\operatorname{Tr}(J_0) + \sigma_{\mathrm{Euler}}) = 1 - \frac{\Delta t^2(\varepsilon - a_{22}^2)}{2(1 + \Delta t\,a_{22})} \in (-1, 1)$, so the eigenvalues form a complex conjugate unit-circle pair $\exp(\pm i\theta_{\mathrm{NS}})$.
\end{proof}

\begin{corollary}[Application to V6 \texttt{Mem4Network} with \texttt{degree\_linear}]
In V6 \texttt{topology.py} (\texttt{coupling\_norm='degree\_linear'}), mean-preserving reweighting enforces exact $g = k_{\mathrm{harm}}(G) = 1/\langle \deg^{-1}\rangle$. Hence, at $I_{\mathrm{stim}} = 0$, $\lambda_{\mathrm{learn}} = 0$, $u_i \equiv u_0 > 0.5$, a connected graph $G$ is linearly unstable to repulsive oscillations if and only if
\[
\Pi(G) := k_{\mathrm{harm}}(G)\cdot \lambda_{\max}(\tilde{L}) > \Pi_{\mathrm{crit}}(N, D, u_0, \Delta t) := \frac{\sigma_{\mathrm{Euler}}(\Delta t)}{\kappa}.
\]
\end{corollary}
```

---

## 3. Constantes numériques de référence (paramètres FHN V6 par défaut)

Pour $a = 0.7$, $b = 0.8$, $\varepsilon = 0.08$, $\alpha_{\text{self}} = 0.15$, $v_{\text{div}} = 5.0$, $\tau_{\text{plast}} = 1000$, $D = 0.15$, $\delta = 0.01$, $u_0 = 0.99$, $\Delta t = 0.05$, $N = 100$ :

| Quantité | Valeur exacte |
|---|---|
| Équilibre isolé $(v^*, w^*)$ | $(-1.294434,\; -0.731611)$ |
| Jacobien isolé $(a_{11},\; a_{22})$ | $(-0.044323,\; -0.065000)$ |
| $\operatorname{Tr}(J_0)$ / $\det(J_0)$ | $-0.109323$ / $+0.082881$ |
| Condition Hopf avant Turing ($\varepsilon > a_{22}^2$) | $0.080000 > 0.004225$ (satisfaite) |
| Gain de bifurcation $\sigma_{\text{Hopf}}$ vs $\sigma_{\text{Euler}}(0.05)$ | $0.109323$ vs $0.105522$ ($-3.48\%$ par effet d'Euler discret) |
| Période de Neimark–Sacker $T_{\text{NS}}$ ($\Delta t = 0.05$) | **$455.76$ pas** ($22.79$ unités de temps) |
| Produit critique V6 $\Pi_{\text{crit}}(N=100, u_0=0.99)$ | **$7.7989$** |

---

## 4. Résultats expérimentaux vérifiés

### 4.1 Généralisation sur 25 graphes réguliers + hétérogènes (`figures/p30_theorem_graphs.csv`)

Sur l'ensemble des **25 graphes** (11 réguliers et 14 fortement hétérogènes, rapports de degrés jusqu'à `99:1` sur `Star_N100`) :
- **Erreur max entre $g_{\text{onset}}$ mesuré et la formule fermée $g_{\text{crit,Euler}}$ :** **`0.0009 %`** (et $\le 1.7\times 10^{-12}$ contre `brentq`).
- **Erreur max sur la période d'oscillation $T_{\text{meas}}$ à $1.01\, g_{\text{crit,Euler}}$ :** **`0.0466 %`** (`455.97` vs `455.76` pas).
- **Pouvoir discriminant spectral :** $\mathrm{Spearman}(\lambda_{\max}(\tilde{L}), g_{\text{onset}}) = \mathbf{-1.0000}$ ($p = 0$), contre $\mathrm{Spearman}(\lambda_2(\tilde{L}), g_{\text{onset}}) = +0.0747$ ($p = 0.723$).
- **Invariance au degré et à l'hétérogénéité :** `Bipartite_k4` ($\deg \equiv 4$), `Bipartite_k6` ($\deg \equiv 6$), `BA_m1` ($\deg \in [1, 19]$) et `Star_N100` ($\deg \in [1, 99]$, $\lambda_2 = 1.000$) s'allument **tous exactement au même gain $g_{\text{onset}} = 3.8995$** car tous ont $\lambda_{\max}(\tilde{L}) = 2.0000$.

Extrait représentatif :

| Famille | Type | $\deg_{\min},\,\deg_{\max}$ | $\lambda_2(\tilde{L})$ | $\lambda_{\max}(\tilde{L})$ | $g_{\text{crit,cont}}$ | $g_{\text{crit,Euler}}$ | $g_{\text{onset}}$ | Écart |
|---|---|---|---|---|---|---|---|---|
| `Bipartite_k6` (idx 0) | Régulier | 6, 6 | 0.304 | 2.0000 | 4.0399 | 3.8995 | **3.8995** | +0.001% |
| `Bipartite_k4` (idx 0) | Régulier | 4, 4 | 0.149 | 2.0000 | 4.0399 | 3.8995 | **3.8995** | +0.001% |
| `Star_N100` | Hétérogène | 1, 99 | 1.000 | 2.0000 | 4.0399 | 3.8995 | **3.8995** | +0.001% |
| `BA_m1` (idx 0) | Hétérogène | 1, 18 | 0.008 | 2.0000 | 4.0399 | 3.8995 | **3.8995** | +0.001% |
| `BA_m3` (idx 0) | Hétérogène | 1, 32 | 0.321 | 1.6893 | 4.7830 | 4.6167 | **4.6168** | +0.001% |
| `BA_m8` (idx 0) | Hétérogène | 8, 47 | 0.548 | 1.4531 | 5.5606 | 5.3673 | **5.3673** | +0.001% |
| `ER_p006` | Hétérogène | 1, 12 | 0.266 | 1.7282 | 4.6753 | 4.5127 | **4.5127** | -0.001% |
| `Ring_k6` | Régulier | 6, 6 | 0.009 | 1.4374 | 5.6212 | 5.4258 | **5.4258** | +0.001% |
| `Cliques7_k6` ($N=98$) | Régulier | 6, 6 | 0.000 | 1.1667 | 6.8560 | 6.6176 | **6.6176** | -0.000% |

### 4.2 Validation directe sur le moteur réel V6 `Mem4Network(coupling_norm='degree_linear')` (`figures/p30_theorem_v6_real.csv`)

Sur **14 graphes** exécutés directement via `Mem4Network.step()` (`src/mem4ristor/` intact, $\lambda_{\text{learn}} = 0$, $u \equiv 0.99$, $\sigma_v = 0$, `rewire_threshold = 999.0`), le critère $\Pi(G) = k_{\mathrm{harm}} \lambda_{\max}(\tilde{L}) > 7.7989$ classe **14/14 graphes sans erreur**, et le taux de croissance exponentiel mesuré $\gamma_{\text{meas}}$ coïncide avec la théorie à **`4.664e-10`** près au maximum :

| Graphe | $k_{\mathrm{harm}}$ | $\lambda_{\max}(\tilde{L})$ | $\Pi = k_{\mathrm{harm}}\lambda_{\max}$ | $\gamma_{\text{theory}}$ ($\times 10^{-3}$) | $\gamma_{\text{meas}}$ ($\times 10^{-3}$) | Verdict |
|---|---|---|---|---|---|---|
| `Star_N100` | 1.010 | 2.0000 | 2.020 | -1.9522 | -1.9522 | CALME |
| `BA_m1` | 1.276 | 2.0000 | 2.551 | -1.7724 | -1.7724 | CALME |
| `BA_m3` | 4.079 | 1.7173 | 7.005 | -0.2677 | -0.2677 | CALME |
| `RandomReg_k4` | 4.000 | 1.8604 | 7.442 | -0.1204 | -0.1204 | CALME |
| `Bipartite_k4` | 4.000 | 2.0000 | **8.000** | **+0.0678** | **+0.0678** | **ACTIF** |
| `Ring_k6` | 6.000 | 1.4374 | 8.624 | +0.2782 | +0.2782 | ACTIF |
| `BA_m4` | 5.721 | 1.6389 | 9.377 | +0.5317 | +0.5317 | ACTIF |
| `BA_m8` | 11.883 | 1.4439 | 17.157 | +3.1453 | +3.1453 | ACTIF |

Notice remarquable : `Ring_k4` ($\Pi = 6.25$), `RandomReg_k4` ($\Pi = 7.44$) et `Bipartite_k4` ($\Pi = 8.00$) ont exactement le même degré $k=4$, mais seule `Bipartite_k4` dépasse $\Pi_{\text{crit}} = 7.799$ et s'allume — un test chirurgical pur de la bipartitude sur le code V6 réel.

### 4.3 Convergence en pas de temps $\Delta t \to 0$ (`figures/p30_theorem_dt_scaling.csv`)

Pour $\Delta t \in \{0.005, 0.01, 0.02, 0.05, 0.10\}$ sur `BA_m3` et `Bipartite_k6`, l'écart entre $g_{\text{onset}}$ mesuré et $g_{\text{crit,Euler}}(\Delta t)$ ne dépasse jamais **`0.0009 %`**, tandis que le décalage par rapport à la limite continue de Hopf décroît linéairement en $\Delta t$ de `-6.98 %` ($\Delta t = 0.10$) à `-3.48 %` ($\Delta t = 0.05$) et `-0.35 %` ($\Delta t = 0.005$).

### 4.4 Comportement en régime stochastique ($\sigma_v = 0.05$, `figures/p30_theorem_stochastic.csv`)

Sur 10 graines avec bruit continu $\sigma_v = 0.05$ ($\lambda_{\text{learn}} = 0$, $I_{\text{stim}} = 0$) :
- **Avec $u \equiv 0.99$ figé :** le seuil déterministe $\lambda_{\max}$ continue d'ordonner proprement l'amplitude d'oscillation (ex. à $g = 4.0$, `amp_t` = `1.205` sur `BA_m2`, `1.103` sur `Bipartite_k6`, `1.051` sur `RandomReg_k6`, `0.937` sur `Ring_k6`, `0.916` sur `Cliques7_k6`). Toutefois, le bruit seul excite déjà des oscillations sous-critiques (`amp_t = 0.51`–`0.69` à $g = 3.0 < g_{\text{crit}}$) par sensibilité de la spirale excitable à proximité de la bifurcation (effet pré-bifurcation de type *coherence resonance*).
- **Avec $u$ dynamique (loi V6 actuelle) :** à $I_{\text{stim}} = 0$ et sans facteur multiplicateur élevé, $u$ reste modéré ($\bar{u} \approx 0.18$–$0.53$ sur $g \in [3, 8]$), donc le couplage est majoritairement attractif ($u < 0.5$ jusqu'à $g \approx 6$) et le théorème purement répulsif ($u > 0.5$) ne s'applique pas avant que $g$ ne pousse $u$ au-dessus de $0.5$.

---

## 5. Domaine de validité & limites honnêtes

1. **Hypothèse $\lambda_{\text{learn}} = 0$ :** la preuve linéaire autour de $(v^*, w^*)$ suppose l'absence de la pompe asymétrique `dw_learning` ($\lambda_{\text{learn}} = 0.05$ par défaut en V6). Lorsque `lambda_intrinsic > 0` et $u > 0.65$, le terme $|Lv|$ brise la symétrie autour de l'équilibre dès que le bruit s'applique et entraîne la dérive hyperpolarisée disséquée dans `p28`.
2. **Régime quasi-statique $u_0 > 0.5$ et $I_{\text{stim}} = 0$ :** sous forçage hérétique ($I_{\text{stim}} \neq 0$) ou lorsque $u(t)$ reste en dessous de $0.5$, l'état homogène n'est plus point fixe.
3. **Horizon fini et bruit :** près du seuil, le ralentissement critique allonge le temps de saturation macroscopique (`amp > 0.05` à $T = 8000$ décale le seuil apparent d'environ $+33 \%$ dans `p30_lambda_max_ignition_poc.py`), et le bruit stochastique lisse la transition dure en régime excitable pré-Hopf.
