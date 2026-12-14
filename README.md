# hbnp

Étude par simulation des neural processes face à des références
bayésiennes hiérarchiques exactes.

Beaucoup de jeux de données se présentent en groupes apparentés : les
patients de plusieurs hôpitaux, les clients d'un système fédéré, une
collection de tâches similaires. Un modèle hiérarchique donne à chaque
groupe sa propre loi et tire ces lois d'une loi commune. Les neural
processes apprennent cette loi commune avec un réseau de neurones. Ils
prédisent souvent bien, mais on sait peu de choses sur les cas où ils
retrouvent la réponse bayésienne et ceux où ils échouent.

Ce dépôt étudie cette question sur des modèles simulés où la réponse
bayésienne exacte se calcule, de sorte que chaque erreur d'un prédicteur
appris peut être mesurée contre une référence connue.

## État d'avancement

| Étape | Contenu | État |
| --- | --- | --- |
| 1 | Modèle gaussien à deux étages, références exactes, mesures d'erreur | fait |
| 2 | Un neural process sur le modèle gaussien : retrouve-t-il la taille du contexte ? | fait |
| 3 | Peu de groupes d'entraînement : le neural process face au bayésien empirique | fait |
| 4 | Une observation par groupe : le regret et son plateau | à faire |
| 5 | Loi commune avec atomes ; fonctions tirées d'un processus gaussien | à faire |
| 6 | Loi commune hors de la famille d'entraînement | à faire |

Les étapes 1 à 3 sont implémentées, sur un seul modèle et un seul jeu de
paramètres. Les questions ouvertes qu'elles soulèvent sont listées à la
fin.

## Le modèle gaussien à deux étages

Chaque groupe `j` a une moyenne `theta_j ~ N(mu, tau^2)` et des
observations `y_ij ~ N(theta_j, sigma^2)`. Un nouveau groupe apporte
`n_new` observations (son contexte) et la tâche est de prédire son
observation suivante.

Deux prédicteurs sont disponibles en formule fermée :

- l'**oracle** connaît `mu` et `tau` ; en moyenne sur les groupes et les
  contextes, c'est le meilleur prédicteur possible pour la perte
  logarithmique ;
- le **plug-in bayésien empirique** estime `mu` et `tau^2` à partir de
  `m` groupes d'entraînement de `n` observations (méthode des moments,
  `sigma` connu) et applique la formule de l'oracle.

Deux erreurs sont séparées :

- l'**erreur de contexte**, l'erreur de l'oracle lui-même parce que le
  contexte est fini ; elle vaut `0.5 * log(1 + v / sigma^2)`, où `v` est
  la variance a posteriori de la moyenne du groupe, et aucune méthode ne
  peut descendre en dessous ;
- le **regret**, l'excès de perte logarithmique d'un prédicteur par
  rapport à l'oracle, égal en moyenne à `KL(oracle || prédicteur)`.

## Premier résultat : le regret du bayésien empirique décroît en 1/m

![Regret du prédicteur bayésien empirique](figures/eb_regret.png)

*Regret par rapport à l'oracle en fonction du nombre de groupes
d'entraînement `m`, pour 1, 5 et 20 observations par groupe
d'entraînement. Chaque courbe correspond à une taille de contexte du
nouveau groupe (0, 1, 5 ou 20 observations). La bande grise est un
développement au second ordre valable pour `m` grand et sans contexte.
`mu = 0`, `tau = sigma = 1` ; 20 000 réplications indépendantes par
point ; les erreurs standard sont plus petites que les marqueurs.*

Avec `tau = sigma = 1` :

- **Le regret décroît à peu près comme `1/m`.** Entre `m = 200` et
  `m = 1000`, le produit `m * regret` varie de moins de 3 % sans
  contexte et de moins de 20 % dans toutes les autres configurations.
  La dérive la plus forte concerne une observation par groupe et les
  contextes longs, où le produit décroît encore lentement.
- **Le développement coïncide avec la simulation sans contexte.** À
  `m = 1000`, le regret simulé vaut 0,001018, 0,000472 et 0,000398 pour
  `n` = 1, 5 et 20 (erreurs standard inférieures à 0,00001), contre
  0,001000, 0,000480 et 0,000400 pour le développement.
- **Le regret est petit devant l'erreur de contexte.** À `m = 1000` et
  pour un contexte de 5 observations, le regret vaut au plus 0,00011,
  alors que l'erreur de contexte vaut 0,077 : une fois mille groupes
  vus, presque toute l'erreur restante vient du contexte court, et non
  de l'estimation de la loi commune.
- **Avec très peu de groupes, un contexte plus long n'aide pas.** Avec
  `m = 2` groupes d'une observation, la variance inter-groupes estimée
  vaut 0 dans 52 % des réplications ; le plug-in ignore alors le
  contexte, et son regret vaut 0,520 (e.s. 0,008) avec 20 observations
  de contexte contre 0,487 (e.s. 0,004) sans contexte.

Le développement est un court calcul propre à ce projet, pas un résultat
publié : voir la docstring de `plugin_regret_no_context`. Il ignore la
troncature à 0 de l'estimateur de variance et n'est pas précis pour `m`
petit.

## Deuxième résultat : un neural process qui moyenne son contexte évalue mal sa propre incertitude

Dans ce modèle, la variance prédictive exacte ne dépend que du nombre
d'observations du contexte, pas de leurs valeurs. Un neural process à la
Garnelo et al. (2018) encode chaque observation, moyenne les encodages
et décode la moyenne. La moyenne ne change pas quand on répète deux fois
un contexte : elle ne transporte donc pas directement la taille du
contexte. L'expérience mesure ce que cela coûte.

Un neural process conditionnel (prédictive gaussienne, sans variable
latente) est entraîné avec des tailles de contexte tirées uniformément
entre 1 et 20, et trois façons de combiner les encodages : la
**moyenne**, la **somme** et la **moyenne à laquelle on ajoute la taille
du contexte**. Chaque pas d'entraînement tire de nouveaux groupes, si
bien que l'erreur restante ne vient pas d'un petit nombre de groupes.

![Regret du neural process selon la taille du contexte](figures/np_context_size.png)

*À gauche : regret par rapport à la prédictive exacte en fonction de la
taille du contexte du nouveau groupe ; les traits fins sont les 5
graines d'entraînement, les traits épais leur moyenne ; les cercles
vides sont l'agrégation par la moyenne entraînée quatre fois plus
longtemps (3 graines). La courbe grise en tirets est l'erreur de
contexte, et la courbe rouge en pointillés le meilleur prédicteur à
poids fixe et à variance fixe (voir plus bas). La zone grise marque les
tailles vues à l'entraînement. À droite : médiane de la variance
prédictive annoncée par le réseau. 20 000 pas d'entraînement de 256
groupes ; 20 000 groupes de test par point ; `mu = 0`,
`tau = sigma = 1`.*

- **L'agrégation par la moyenne annonce une variance qui bouge à peine
  avec la taille du contexte.** De 5 à 100 observations, elle passe de
  1,12 à 1,09, alors que la valeur exacte passe de 1,17 à 1,01. Le
  réseau manque de confiance pour les contextes longs et en a trop pour
  les contextes courts (1,38 contre 1,50 avec une observation).
- **Son regret vaut 35 à 200 fois celui du même réseau auquel on donne
  la taille.** Dans la plage d'entraînement, le regret vaut 0,0018 à
  0,027 pour la moyenne, contre 0,00005 à 0,00014 pour la moyenne avec
  la taille. Le contrôle montre que ce n'est pas un manque de
  capacité : entraînée sur des contextes de 5 observations uniquement,
  l'agrégation par la moyenne atteint un regret de 0,00001 à cette
  taille.
- **Le réseau n'est pas totalement aveugle à la taille.** Le meilleur
  prédicteur qui utilise la moyenne du contexte avec un poids fixe et
  une variance fixe a un regret de 0,124 avec une observation (voir
  `size_blind_regret`) ; le réseau atteint 0,027. Il tire un indice de
  la dispersion du contexte : une observation unique n'a aucune
  dispersion.
- **Un entraînement plus long affine cet indice pour une observation,
  pas pour deux.** Avec quatre fois plus de pas, le regret tombe de
  0,028 à 0,0035 avec une observation (mêmes 3 graines), reste à 0,015
  avec deux et à 0,0086 avec trois, et est à peu près divisé par deux à
  partir de 10 observations. Il reste 17 à 110 fois au-dessus de la
  moyenne avec la taille.
- **La somme fonctionne dans la plage d'entraînement et casse en
  dehors.** Son regret vaut environ 0,0002 jusqu'à 20 observations,
  0,031 à 40 et 0,71 à 100, parce que le résumé sort de la plage vue à
  l'entraînement. La moyenne avec la taille se dégrade beaucoup moins
  (0,001 à 100).
- **Rapporté à l'erreur de contexte, le coût est modeste pour les
  contextes courts et dominant pour les longs.** Le regret de
  l'agrégation par la moyenne représente environ 13 % de l'erreur de
  contexte avec 1 ou 20 observations, et la dépasse à 100 (0,0056
  contre 0,0049).

Trois réserves. L'affirmation selon laquelle la moyenne cache la taille
est un argument de ce projet, pas un théorème publié, et elle n'est pas
stricte : sous le modèle, toutes les observations sont distinctes, donc
la taille pourrait en principe se lire dans le résumé ; l'expérience
montre que le réseau n'en apprend qu'une partie dans le temps
d'entraînement utilisé. Le réseau est la variante conditionnelle ; la
variante latente de Garnelo et al. n'est pas testée. Enfin, il existe
des variantes qui agrègent par une somme de précisions (Volpp et al.,
2021, reprise par Rochussen et Fortuin, 2026), que cet argument ne
concerne pas.

## Troisième résultat : avec peu de groupes, le neural process est loin derrière le bayésien empirique, et les deux s'améliorent avec le nombre de groupes

L'étape 2 donnait au réseau une réserve illimitée de groupes. Ici, il ne
voit qu'une collection fixe de `m` groupes de 10 observations, comme un
praticien. Le réseau utilise la moyenne avec la taille du contexte, la
meilleure agrégation de l'étape 2. Un cinquième des groupes est mis de
côté pour l'arrêt anticipé. Le plug-in bayésien empirique de l'étape 1
est ajusté sur les mêmes `m` groupes.

![Regret en fonction du nombre de groupes d'entraînement](figures/np_few_groups.png)

*Regret sur de nouveaux groupes en fonction du nombre de groupes
d'entraînement, pour des contextes de 1, 5 et 9 observations. Les points
sont les 5 collections de groupes tirées pour chaque `m`, les lignes
leur médiane. La ligne en pointillés est l'erreur de contexte, l'erreur
de la prédictive exacte elle-même. 5 000 pas d'entraînement ; 20 000
groupes de test par point.*

Pour un contexte de 5 observations (médianes sur 5 collections) :

| groupes d'entraînement | bayésien empirique | neural process, arrêt anticipé | neural process, sans arrêt anticipé |
| --- | --- | --- | --- |
| 10 | 0,0064 | 0,36 | 1,17 |
| 30 | 0,0009 | 0,068 | 0,22 |
| 100 | 0,0005 | 0,011 | 0,020 |
| 300 | 0,00007 | 0,0057 | 0,0043 |
| 1000 | 0,00003 | 0,0011 | 0,0008 |
| 3000 | 0,00001 | 0,00034 | 0,00035 |

- **Le neural process a besoin de beaucoup plus de groupes pour la même
  précision.** Son regret vaut 23 à 85 fois celui du bayésien empirique
  pour un contexte de 5 observations (4 à 15 fois pour 1 observation,
  46 à 260 fois pour 9). Le bayésien empirique estime deux nombres ; le
  réseau doit apprendre toute la règle de prédiction.
- **Les deux regrets décroissent au moins aussi vite que `1/m` entre 30
  et 3000 groupes** : un facteur d'environ 90 pour le bayésien empirique
  et 200 pour le neural process quand `m` est multiplié par 100. Cinq
  collections par point ne permettent pas d'être plus précis sur
  l'exposant.
- **Avec très peu de groupes, l'erreur du réseau dépasse l'erreur de
  contexte.** Avec 10 groupes, son regret (0,36) vaut presque cinq fois
  l'erreur de contexte (0,077) : l'a priori appris nuit plus qu'un
  contexte court. Avec 30 groupes, les deux sont du même ordre (0,068),
  et à partir de 100 groupes le regret est nettement en dessous (0,011).
- **L'arrêt anticipé est décisif avec peu de groupes et inutile avec
  beaucoup.** Sans lui, le regret vaut 1,17 avec 10 groupes et 0,22 avec
  30, soit environ trois fois pire. Avec 300 et 1000 groupes, entraîner
  jusqu'au bout est légèrement meilleur que s'arrêter tôt, et avec 3000
  les deux coïncident.

Réserves : 5 collections de groupes par point, avec une forte dispersion
pour `m` petit (les points) ; 5 000 pas d'entraînement, donc à 3000
groupes une partie du regret restant peut venir de l'entraînement court
plutôt que du nombre de groupes, ce que ces expériences ne séparent pas.
La comparaison favorise le bayésien empirique par construction : le
modèle est celui qu'il suppose.

## Une mesure empruntée à Fortini et al. (2026)

`predictive_clt_variance` calcule la variance épistémique d'un
prédicteur à partir de ses seules prédictions successives, en suivant le
théorème central limite prédictif de Fortini et al. (2026). Appliqué à
la prédictive exacte du modèle gaussien, l'intervalle à 95 % qui en
résulte couvre la vraie moyenne du groupe dans 92,1 % de 20 000
réplications avec 20 observations, 94,4 % avec 100 et 95,0 % avec 500
(`scripts/check_predictive_clt.py`). Le théorème est énoncé pour des
observations bornées et une fonction de répartition ; son emploi pour
une moyenne gaussienne est une extrapolation vérifiée par cette seule
simulation. Il n'a pas encore été appliqué au neural process.

## Limites

- Un seul modèle, un seul jeu de paramètres (`tau = sigma = 1`).
- `sigma` est supposé connu.
- Le plug-in est une estimation par la méthode des moments, pas une loi
  a posteriori hiérarchique complète avec un a priori sur `(mu, tau)`.
- Une seule petite architecture (résumé de dimension 16, deux couches
  cachées de 64 unités), un seul réglage de l'optimiseur, 20 000 ou
  80 000 pas. Un résultat négatif vaut pour cette configuration.
- L'étape 3 utilise 5 collections de groupes par point et 5 000 pas
  d'entraînement.

## Questions ouvertes

Les trois résultats sont des mesures sur un seul modèle gaussien. Ils
suggèrent des questions que les simulations ne peuvent pas trancher.

1. **Qu'est-ce qui gouverne la constante devant `1/m` ?** Le bayésien
   empirique estime 2 paramètres et son regret est au plus de l'ordre de
   `1/m`. Le réseau est 4 à 260 fois moins bon selon la taille du
   contexte. Existe-t-il un nombre effectif de paramètres de la règle de
   prédiction apprise qui explique ce facteur, et croît-il avec les
   tailles de contexte couvertes ?
2. **Taille de groupe fixe, beaucoup de groupes.** Les vitesses de
   Nguyen (2016) demandent que le nombre de groupes et leur taille
   croissent ensemble, et le cas d'une taille fixe y est laissé ouvert.
   Toutes les expériences faites ici sont dans ce régime ouvert (10 ou
   20 observations par groupe). `1/m` est-elle la bonne vitesse pour le
   regret prédictif d'un nouveau groupe dans un modèle non
   paramétrique ?
3. **Quels résumés permettent la prédictive exacte à toute taille de
   contexte ?** La moyenne cache la taille, la somme casse hors de la
   plage d'entraînement, la moyenne avec la taille fonctionne ici.
   Existe-t-il une caractérisation des agrégations pour lesquelles la
   prédictive exacte est représentable uniformément en la taille du
   contexte, et apprenable ?
4. **Le neural process l'emporte-t-il quand le modèle n'est pas
   gaussien ?** Ici le bayésien empirique est bien spécifié et
   l'emporte. Avec une loi commune faite d'atomes (étape 5), le plug-in
   gaussien est mal spécifié et son regret ne s'annule pas en général,
   alors que le réseau peut en principe s'adapter. Où se situe le
   croisement en nombre de groupes ?
5. **Peut-on auditer l'incertitude du réseau à partir de ses seules
   prédictions ?** Le théorème central limite prédictif de Fortini et
   al. (2026) donne un moyen de le faire pour des suites
   asymptotiquement échangeables ; ses auteurs nomment les données
   partiellement échangeables, c'est-à-dire en groupes, comme prochaine
   étape. Les prédictions d'un neural process à l'intérieur d'un groupe
   vérifient-elles les conditions de ce théorème ?
6. **Variable latente et petits résumés.** Le réseau testé n'a pas de
   variable latente et un résumé de dimension 16 pour un modèle avec un
   seul nombre caché par groupe. Qu'est-ce qui change avec la variante
   latente, et quand le résumé est plus petit que ce que demande la loi
   du groupe ?

## Reproduire

```bash
pip install -e ".[experiments,neural,dev]"
pytest
python scripts/run_eb_regret.py         # environ 1 minute, écrit results/eb_regret.csv
python scripts/plot_eb_regret.py        # écrit figures/eb_regret.png
python scripts/run_np_context_size.py   # environ 20 minutes sur 2 cœurs, écrit results/np_context_size.csv
python scripts/plot_np_context_size.py  # écrit figures/np_context_size.png
python scripts/run_np_few_groups.py     # environ 5 minutes sur 2 cœurs, écrit results/np_few_groups.csv
python scripts/plot_np_few_groups.py    # écrit figures/np_few_groups.png
python scripts/check_predictive_clt.py  # affiche le tableau des couvertures
```

Les graines sont fixées, donc les fichiers CSV sont reproduits à
l'identique sur la même machine et avec les mêmes versions de
bibliothèques (vérifié en relançant deux des entraînements avec PyTorch
2.15 sur CPU, un fil d'exécution par entraînement).

## Organisation

```
src/hbnp/models.py     modèles hiérarchiques simulés
src/hbnp/exact.py      lois prédictives exactes et ajustement bayésien empirique
src/hbnp/metrics.py    divergences, perte logarithmique, couverture, variance du TCL prédictif
src/hbnp/neural.py     neural process conditionnel et sa boucle d'entraînement (demande PyTorch)
scripts/               un script par expérience
tests/                 tests unitaires des références et des scripts
results/, figures/     sorties des scripts
```

Le code, ses commentaires et les légendes des figures sont en anglais.

## Références

- Garnelo M. et al. (2018). Neural Processes. arXiv:1807.01622.
- Nguyen X. (2016). Borrowing strengh in hierarchical Bayes: posterior
  concentration of the Dirichlet base measure. Bernoulli 22(3),
  1535-1571.
- Rousseau J., Szabó B. (2017). Asymptotic behaviour of the empirical
  Bayes posteriors associated to maximum marginal likelihood estimator.
  The Annals of Statistics 45(2), 833-865.
- Lucas J. et al. (2020). Theoretical bounds on estimation error for
  meta-learning. arXiv:2010.07140.
- Fortini S., Ng K., Petrone S., Rousseau J., Wei S. (2026). Uncertainty
  decomposition for Bayes-filtered transformers via Bayesian predictive
  inference. arXiv:2602.04596.
- Rochussen T., Fortuin V. (2026). Amortising inference and
  meta-learning priors in neural networks. arXiv:2602.08782.
- Volpp M. et al. (2021). Bayesian context aggregation for neural
  processes. ICLR 2021.
- Cannella N. et al. (2026). Universal priors: solving empirical Bayes
  via Bayesian inference and pretraining. arXiv:2602.15136.

## Licence

MIT.
