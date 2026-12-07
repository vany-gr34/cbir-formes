# Recherche d’images binaires par la forme



Le programme construit un index de silhouettes à partir de deux familles de descripteurs. Il retrouve les images les plus proches d’une requête et affiche les classements et les scores dans le terminal.

## Installation

Depuis le dossier `devoir_cbir`, avec Python 3.10 ou supérieur :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Sous Windows PowerShell, la commande d’activation est `.\.venv\Scripts\Activate.ps1`. Les mesures du rapport ont été produites sous Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 et Pillow 13.0.0.

## Reproduire le devoir

```bash
# Construire l’index sur les 180 images fournies dans ce dossier.
python cbir.py indexer Formes

# Comparer les trois recherches pour une même image.
python cbir.py chercher Formes/apple-9.jpg --mode contour -k 5
python cbir.py chercher Formes/apple-9.jpg --mode squelette -k 5
python cbir.py chercher Formes/apple-9.jpg --mode fusion -k 5

# Évaluer les trois représentations et exporter les résultats par requête.
python cbir.py evaluer -k 5 --json resultats.json
```

Une requête peut aussi être une image externe, en passant son chemin à `chercher`. Le programme affiche le nom de fichier, la classe connue et la distance, triée par ordre croissant. Si le chemin de la requête correspond à une entrée de l’index, cette entrée est exclue. Pour utiliser un autre fichier d’index, passer `--index chemin.npz` à chaque commande concernée. Reconstruire l’index après une modification du corpus.

Pour l’évaluation, la classe vient du préfixe avant le numéro final (`apple-9.jpg` ou `apple_9.jpg`) dans une base à plat, ou du nom du dossier parent pour les images rangées en sous-dossiers. Les classes servent uniquement à mesurer la pertinence et à afficher les résultats. La requête `car-01.jpg`, seule image de sa classe, reste candidate lors des autres requêtes.

## Organisation

| Élément | Rôle |
| --- | --- |
| `descripteurs.py` | Segmentation binaire, normalisation, amincissement Zhang-Suen et extraction des deux vecteurs |
| `cbir.py` | Indexation en NPZ, classement par distance et évaluation exhaustive |
| `Formes/` | Les 180 images de l’archive fournie |
| `requirements.txt` | Dépendances d’exécution |

Le vecteur `contour` contient huit scalaires (circularité, solidité, excentricité, occupation de la boîte, fraction de trous et trois quantiles radiaux). Le vecteur `squelette` contient huit scalaires (longueur, extrémités, jonctions, excentricité, deux statistiques de rayon local et deux statistiques d'étendue). La fusion concatène les deux blocs après standardisation et les pondère à parts égales. La recherche segmente une silhouette principale contrastée sur fond uniforme. Son orientation et les détails fins peuvent influencer les résultats.

## Résultats attendus

Chaque image évaluable sert de requête contre les 179 autres. La classe est utilisée pour décider si un résultat est pertinent. La mAP résume les classements complets et P@5 mesure la proportion pertinente dans les cinq premiers résultats.

| Vecteur | mAP | P@5 | R@5 | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Contour | 82,31 % | 92,29 % | 24,42 % | 97,21 % |
| Squelette | 77,24 % | 89,27 % | 23,63 % | 95,53 % |
| Fusion | 82,18 % | 90,84 % | 24,04 % | 97,77 % |
