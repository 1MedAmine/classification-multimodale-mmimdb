# Classification multimodale des genres de films (mm-IMDb)

> **Projet 1 · Intelligence artificielle avancée · Master 2 IMSD**
> Université de Lorraine, Nancy · Année 2026-2027

Prédire les genres d'un film à partir de son **affiche** et de son **résumé**. C'est une classification **multi-label** sur 23 genres : un film peut être à la fois Action, Drama et Thriller.

Tous les modèles sont **entraînés from scratch**, sans aucun poids pré-entraîné : un CNN à blocs résiduels pour l'affiche, un LSTM bidirectionnel pour le résumé, puis trois méthodes de fusion comparées (fusion tardive, concaténation et GMU).

📓 **[Notebook complet](notebooks/projet1_classification_multimodale_mmimdb.ipynb)** · 📊 **[Résultats](resultats/resultats.csv)** · 🎬 **[Test sur un film hors dataset](#test-sur-un-film-hors-dataset)**

---

## Le problème

On dispose, pour chaque film, de son affiche et de son résumé (en anglais), et on cherche à retrouver ses genres. Deux difficultés :

- **plusieurs genres par film** (2,48 en moyenne) : chaque genre est prédit indépendamment, avec une sigmoïde par genre et non un softmax ;
- **des genres très déséquilibrés** : Drama concerne 54 % des films, Film-Noir seulement 1,3 %. On utilise une perte pondérée et un seuil de décision propre à chaque genre.

### Les données

Dataset **[mm-IMDb](https://www.kaggle.com/datasets/johnarevalo/mmimdb)** (Arevalo et al., 2017), version officielle au format HDF5 :

- **Films** : 25 959, chacun avec son affiche, son résumé et ses genres
- **Genres** : 23
- **Découpage officiel** : 15 552 train · 2 608 validation · 7 799 test
- **Affiches** : 256 × 160 pixels

![Exploration des données](figures/exploration.png)

---

## Architecture

```
Affiche (3 × 256 × 160) ──► CNN résiduel ─────────► vecteur 256 ──┐
                                                                  ├──► Fusion ──► 23 sigmoïdes ──► genres
Résumé (≤ 300 mots) ──────► Embedding + BiLSTM ───► vecteur 256 ──┘
```

**Branche image : CNN inspiré de ResNet** (5,2 M de paramètres)
- une convolution d'entrée, puis 4 étages de 2 blocs résiduels (64, 128, 256 et 256 filtres), chaque étage divisant la taille de l'image par 2 ;
- chaque bloc ajoute son entrée à sa sortie, ce qui facilite l'entraînement d'un réseau profond :

$$y = \mathrm{ReLU}(F(x) + x)$$

- global average pooling, dropout, et augmentation de données à l'entraînement (miroir, décalage, luminosité et contraste).

**Branche texte : Embedding + LSTM bidirectionnel**
- vocabulaire construit sur le train uniquement (mots vus au moins 3 fois), résumés tronqués à 300 mots ;
- embedding de dimension 200 appris pendant l'entraînement ;
- LSTM bidirectionnel (128 unités par sens), puis pooling moyenne + maximum et couche dense vers un vecteur de 256.

**Sortie** : 23 neurones sigmoïdes, une probabilité par genre. Un genre est prédit si sa probabilité dépasse un seuil choisi pour ce genre sur la validation, et chaque film reçoit au moins un genre.

### Les trois méthodes de fusion

**Fusion tardive** : moyenne pondérée des probabilités des deux modèles unimodaux, le poids α étant choisi sur la validation.

$$p = \alpha p_{\mathrm{img}} + (1 - \alpha) p_{\mathrm{txt}}$$

**Concaténation** : les deux vecteurs sont mis bout à bout (512 valeurs), puis un MLP prédit les genres.

$$h = [h_{\mathrm{img}} ; h_{\mathrm{txt}}]$$

**GMU (Gated Multimodal Unit)** : une porte z, calculée à partir des deux modalités, dose pour chaque film la part de l'affiche et celle du résumé (Arevalo et al., 2017).

$$z = \sigma\left(W_z [h_{\mathrm{img}} ; h_{\mathrm{txt}}]\right)$$

$$h = z \odot \tanh(W_{\mathrm{img}} h_{\mathrm{img}}) + (1 - z) \odot \tanh(W_{\mathrm{txt}} h_{\mathrm{txt}})$$

### Entraînement

- **Étape 1** : chaque branche est entraînée seule, from scratch (30 époques au plus pour le CNN, 20 pour le texte).
- **Étape 2** : la concaténation et la GMU repartent des deux encodeurs ; les encodeurs sont ajustés avec un learning rate de 1e-4, les couches de fusion avec 1e-3 (10 époques au plus).
- Binary cross-entropy par genre, avec un poids plus fort pour les exemples positifs des genres rares.
- AdamW, learning rate en cosinus, gradient clipping, calcul en demi-précision sur GPU.
- Arrêt anticipé sur le F1 macro de validation.
- Entraînement sur Kaggle (GPU NVIDIA T4).

---

## Résultats

Scores sur le jeu de test (7 799 films). Les seuils et le choix du modèle sont faits sur la validation.

| Modèle | F1 macro | F1 micro | F1 weighted | F1 samples |
|---|---|---|---|---|
| Image seule (CNN) | 0,293 | 0,405 | 0,439 | 0,399 |
| Texte seul (BiLSTM) | 0,421 | 0,539 | 0,537 | 0,535 |
| **Fusion tardive** (modèle retenu) | **0,455** | **0,567** | **0,564** | **0,564** |
| Concaténation | 0,453 | 0,563 | 0,563 | 0,562 |
| GMU | 0,456 | 0,560 | 0,562 | 0,559 |

![Scores sur le test](figures/scores_test.png)

**Ce qu'on retient**
- Le **résumé est la modalité la plus informative** : 0,421 de F1 macro contre 0,293 pour l'affiche.
- La **fusion apporte environ 3,4 points** de F1 macro par rapport au texte seul : l'affiche contient bien une information complémentaire.
- Les **trois méthodes de fusion sont à égalité**, à quelques millièmes près : la plus simple, la moyenne pondérée, suffit.
- Le modèle retenu est la **fusion tardive**, qui a le meilleur F1 macro sur la validation (0,488).
- Pour situer : dans l'article d'origine, l'affiche seule obtient 0,284 de F1 macro avec des caractéristiques VGG **pré-entraînées** sur ImageNet. Notre CNN entraîné from scratch fait aussi bien (0,293). Avec des représentations pré-entraînées (VGG et word2vec), la GMU de l'article atteint 0,541.

### Où l'affiche aide-t-elle ?

<img src="figures/f1_par_genre.png" alt="F1 par genre" width="600">

- Le résumé domine pour la plupart des genres.
- Pour **Animation**, l'affiche seule fait mieux que le résumé, et la GMU fait encore mieux ; Film-Noir, Short et Western profitent aussi nettement de la fusion.
- L'affiche est presque inutile pour Sport, Music, History et Biography, des genres qui se lisent dans l'histoire plutôt que sur l'image.

### Ce que regarde la porte GMU

<img src="figures/porte_gmu.png" alt="Poids de l'affiche dans la GMU" width="520">

La porte vaut en moyenne environ 0,28 : le modèle s'appuie à un peu plus de 70 % sur le résumé. Elle donne plus de poids à l'affiche pour les genres visuels (Animation, Western, Family, Fantasy, Film-Noir) et moins pour les genres documentaires (Documentary, Biography, History).

### Courbes d'apprentissage

![Courbes d'apprentissage](figures/courbes_apprentissage.png)

- Le CNN progresse encore à la 30e époque : un entraînement plus long améliorerait probablement la branche image.
- Le BiLSTM plafonne vers l'époque 14 puis commence à surapprendre ; l'arrêt anticipé le coupe à l'époque 19.
- Les fusions se stabilisent en 5 à 6 époques, car elles partent d'encodeurs déjà entraînés.

---

## Test sur un film hors dataset

Pour vérifier le modèle sur un film qu'il n'a jamais vu, nous l'avons testé sur **The Old Guard** (2020), sorti après la création du dataset, avec son affiche et un résumé en anglais :

> *Andy leads a small group of immortal mercenaries who have protected humanity in secret for centuries. When their secret is exposed and a pharmaceutical company tries to capture them to study their gift, the team must fight to stay free, while they welcome a new immortal, a young American soldier.*

<img src="exemples/the_old_guard_prediction.png" alt="Prédiction pour The Old Guard" width="520">

| Genres prédits | Vrais genres (IMDb) |
|---|---|
| Drama, Comedy, Thriller, Action | Action, Adventure, Fantasy |

Le genre principal, **Action**, est trouvé : c'est le genre le plus probable (0,51 pour un seuil de 0,40). Thriller reste cohérent avec le résumé, même s'il ne fait pas partie des genres IMDb. Drama et Comedy, les deux genres les plus fréquents du dataset, sont des erreurs, et Adventure et Fantasy sont manqués : le mot « immortal » ne suffit pas au modèle pour reconnaître le fantastique.

---

## Contenu du dépôt

```
classification-multimodale-mmimdb/
├── notebooks/
│   └── projet1_classification_multimodale_mmimdb.ipynb   # projet complet
├── figures/                                              # figures générées par le notebook
├── resultats/
│   └── resultats.csv                                     # scores F1 des 5 modèles
├── exemples/
│   └── the_old_guard_prediction.png                      # test sur un film hors dataset
├── requirements.txt
├── LICENSE
└── README.md
```

Le notebook est organisé en 12 sections : configuration, chargement des données, exploration, préparation du texte et des images, modèles, principes d'entraînement, modèles unimodaux, fusions, évaluation sur le test, analyse de la porte GMU, exemple de prédiction et prédiction sur un nouveau film.

---

## Reproduire les résultats

Le notebook est prévu pour **Kaggle** (GPU T4) :

1. Créer un notebook Kaggle et importer `notebooks/projet1_classification_multimodale_mmimdb.ipynb`.
2. Ajouter le dataset **[mmimdb](https://www.kaggle.com/datasets/johnarevalo/mmimdb)** en input (fichiers `multimodal_imdb.hdf5` et `metadata.npy`).
3. Activer l'accélérateur GPU T4.
4. Lancer *Run All* (ou *Save Version* pour garder les fichiers produits). Les poids des modèles (fichiers `.pt`), les figures et `resultats.csv` sont enregistrés dans `/kaggle/working`.

Options de la cellule de configuration :
- `MODE_RAPIDE = True` : test rapide sur un petit sous-ensemble, pour vérifier que tout fonctionne ;
- `ENTRAINER = False` : recharge des poids déjà entraînés (fichiers `.pt` ajoutés en input) au lieu de réentraîner.

Pour prédire les genres d'un nouveau film, renseigner le chemin de l'affiche et le résumé en anglais dans la section 12.

Les poids entraînés ne sont pas versionnés dans ce dépôt en raison de leur taille (environ 130 Mo).

En local, les dépendances s'installent avec :

```bash
pip install -r requirements.txt
```

---

## Technologies

- **Python** : PyTorch, NumPy, pandas, h5py, scikit-learn, Matplotlib, Pillow
- **Kaggle** (GPU NVIDIA T4)

---

## Auteurs

- **Marouane Rida Zaki**
- **Mohammed-Amine Chnidguira** · [LinkedIn](https://www.linkedin.com/in/mohammed-amine-chnidguira-57215a244/) · [GitHub](https://github.com/1MedAmine)
- **Mohamed Amine El Ouerzli**

Master 2 Mathématiques et Applications, parcours IMSD · Université de Lorraine, Nancy

---

## Référence

J. Arevalo, T. Solorio, M. Montes-y-Gómez, F. A. González, *Gated Multimodal Units for Information Fusion*, ICLR Workshop, 2017. [arXiv:1702.01992](https://arxiv.org/abs/1702.01992)

---

## Licence

Code disponible sous [licence MIT](LICENSE). Le dataset mm-IMDb et l'affiche de The Old Guard restent la propriété de leurs auteurs.
