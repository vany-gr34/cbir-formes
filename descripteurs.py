"""Extraction de deux vecteurs numériques à partir d'une silhouette binaire."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

VOISINAGE_8 = np.ones((3, 3), dtype=bool)
COTE = 160
MARGE = 4

NOMS = {
    "contour": (
        "circularite", "solidite", "excentricite", "occupation_boite",
        "fraction_trous", "rayon_contour_q10", "rayon_contour_q50",
        "rayon_contour_q90",
    ),
    "squelette": (
        "longueur_relative", "extremites", "jonctions", "excentricite",
        "epaisseur_moyenne", "epaisseur_ecart_type", "rayon_squelette_mediane",
        "rayon_squelette_iqr",
    ),
}


def preparer(chemin: Path) -> np.ndarray:
    """Binarise, isole la silhouette principale et normalise son échelle."""
    with Image.open(chemin) as image:
        gris = np.asarray(ImageOps.exif_transpose(image).convert("L"))
    blanc = gris >= 128
    # Le fond occupe la majorité du bord sur les requêtes attendues.
    bord = np.concatenate((blanc[0], blanc[-1], blanc[:, 0], blanc[:, -1]))
    forme = ~blanc if bord.mean() > 0.5 else blanc
    labels, nombre = ndi.label(forme, structure=VOISINAGE_8)
    if not nombre:
        raise ValueError(f"Silhouette absente dans {chemin}")
    tailles = np.bincount(labels[forme], minlength=nombre + 1)
    principale = int(tailles.argmax())
    cadre = ndi.find_objects(labels)[principale - 1]
    crop = labels[cadre] == principale

    hauteur, largeur = crop.shape
    facteur = COTE / max(hauteur, largeur)
    taille = (max(1, round(largeur * facteur)), max(1, round(hauteur * facteur)))
    redimensionnee = Image.fromarray(crop).resize(taille, Image.Resampling.NEAREST)
    masque = np.asarray(redimensionnee, dtype=bool)
    if not masque.any():
        raise ValueError(f"Silhouette perdue au redimensionnement dans {chemin}")
    return np.pad(masque, MARGE, constant_values=False)


def excentricite(points: np.ndarray) -> float:
    """Retourne l'excentricité de l'ellipse définie par la covariance."""
    centres = points - points.mean(axis=0)
    petite, grande = np.linalg.eigvalsh(centres.T @ centres / len(points))
    if grande <= 0:
        return 0.0
    return float(np.sqrt(np.clip(1 - petite / grande, 0, 1)))


def descripteurs_contour(masque: np.ndarray) -> np.ndarray:
    """Décrit la région, le périmètre et les distances radiales du contour."""
    points = np.argwhere(masque)
    aire = len(points)
    contour = np.argwhere(masque & ~ndi.binary_erosion(masque))
    trans_orth = (
        np.count_nonzero(masque[1:, :] != masque[:-1, :])
        + np.count_nonzero(masque[:, 1:] != masque[:, :-1])
    )
    trans_diag = (
        np.count_nonzero(masque[1:, 1:] != masque[:-1, :-1])
        + np.count_nonzero(masque[1:, :-1] != masque[:-1, 1:])
    )
    perimetre = np.pi / 8 * (trans_orth + trans_diag / np.sqrt(2))
    # L'enveloppe englobe les carrés des pixels et reste définie pour une ligne.
    coins = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
    sommets = (contour[:, None, :] + coins).reshape(-1, 2)
    aire_convexe = ConvexHull(sommets).volume
    aire_remplie = np.count_nonzero(ndi.binary_fill_holes(masque))
    rayons = np.linalg.norm(contour - points.mean(axis=0), axis=1) / np.sqrt(aire)
    return np.array([
        4 * np.pi * aire / perimetre**2,
        aire / aire_convexe,
        excentricite(points),
        aire / np.prod(np.ptp(points, axis=0) + 1),
        (aire_remplie - aire) / aire_remplie,
        *np.quantile(rayons, [0.10, 0.50, 0.90]),
    ])


def voisins(masque: np.ndarray) -> tuple[np.ndarray, ...]:
    """Renvoie les huit voisins de chaque pixel, du nord dans le sens horaire."""
    h, w = masque.shape
    p = np.pad(masque, 1, constant_values=False)
    return (
        p[:h, 1:w+1], p[:h, 2:], p[1:h+1, 2:], p[2:, 2:],
        p[2:, 1:w+1], p[2:, :w], p[1:h+1, :w], p[:h, :w],
    )


def squelette_zhang_suen(masque: np.ndarray) -> np.ndarray:
    """Amincit par deux sous-itérations de Zhang-Suen jusqu'à stabilité."""
    resultat = masque.copy()
    while True:
        modifie = False
        for seconde_passe in (False, True):
            adj = voisins(resultat)
            effectif = np.sum(adj, axis=0)
            transitions = np.sum(
                [~actuel & suivant for actuel, suivant in zip(adj, adj[1:] + adj[:1])],
                axis=0,
            )
            nord, est, sud, ouest = adj[::2]
            if seconde_passe:
                protege = (nord & est & ouest) | (nord & sud & ouest)
            else:
                protege = (nord & est & sud) | (est & sud & ouest)
            suppression = (
                resultat & (effectif >= 2) & (effectif <= 6)
                & (transitions == 1) & ~protege
            )
            if suppression.any():
                resultat[suppression] = False
                modifie = True
        if not modifie:
            # Sur certains motifs dégénérés, l'amincissement peut tout effacer.
            if not resultat.any():
                centre = np.unravel_index(ndi.distance_transform_edt(masque).argmax(), masque.shape)
                resultat[centre] = True
            return resultat


def descripteurs_squelette(masque: np.ndarray) -> np.ndarray:
    """Mesure la topologie, l'étendue et les rayons locaux du squelette."""
    squelette = squelette_zhang_suen(masque)
    n, ne, e, se, s, so, o, no = voisins(squelette)
    orthogonaux = np.sum([n, e, s, o], axis=0)
    # Une diagonale est redondante si un chemin à deux pas orthogonaux existe.
    diagonaux = np.sum([
        ne & ~(n | e), se & ~(s | e), so & ~(s | o), no & ~(n | o),
    ], axis=0)
    degre = orthogonaux + diagonaux
    longueur = (orthogonaux[squelette].sum() + np.sqrt(2) * diagonaux[squelette].sum()) / 2
    extremites = np.count_nonzero(squelette & (degre == 1))
    _, jonctions = ndi.label(squelette & (degre >= 3), structure=VOISINAGE_8)
    points = np.argwhere(squelette)
    echelle = np.sqrt(masque.sum())
    rayons_locaux = ndi.distance_transform_edt(masque)[squelette] / echelle
    rayons_squelette = np.linalg.norm(points - points.mean(axis=0), axis=1) / echelle
    q25, q50, q75 = np.quantile(rayons_squelette, [0.25, 0.50, 0.75])
    return np.array([
        longueur / echelle, extremites, jonctions, excentricite(points),
        rayons_locaux.mean(), rayons_locaux.std(), q50, q75 - q25,
    ])


def extraire(chemin: Path) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les vecteurs contour et squelette à partir du même masque."""
    masque = preparer(chemin)
    return descripteurs_contour(masque), descripteurs_squelette(masque)
