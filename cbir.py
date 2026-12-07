"""Indexation, recherche et évaluation CBIR en ligne de commande."""

import argparse
from collections import Counter
import json
from os.path import relpath
from pathlib import Path
import re

import numpy as np

from descripteurs import NOMS, extraire

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MODES = ("contour", "squelette", "fusion")
VERSION_INDEX = 1


def classe_image(chemin_relatif: Path) -> str:
    """Utilise le sous-dossier de classe ou le préfixe avant le numéro final."""
    if len(chemin_relatif.parts) > 1:
        return chemin_relatif.parent.name
    match = re.fullmatch(r"(.+)[-_]\d+", chemin_relatif.stem)
    return match[1] if match else ""


def indexer(dossier: Path, sortie: Path) -> None:
    dossier = dossier.resolve()
    if not dossier.is_dir():
        raise ValueError(f"Dossier d'images introuvable : {dossier}")
    images = sorted(p for p in dossier.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not images:
        raise ValueError(f"Aucune image dans {dossier}")
    relatifs = [p.relative_to(dossier) for p in images]
    contour, squelette = zip(*(extraire(p) for p in images))
    classes = [classe_image(p) for p in relatifs]
    # Le chemin relatif au fichier d'index facilite le déplacement du projet.
    racine = relpath(dossier, sortie.resolve().parent)
    with sortie.open("wb") as fichier:
        np.savez_compressed(
            fichier, version=VERSION_INDEX, racine=racine,
            chemins=[p.as_posix() for p in relatifs], classes=classes,
            contour=contour, squelette=squelette,
        )
    print(f"{len(images)} images indexées dans {sortie}.")
    print("Classes : " + ", ".join(
        f"{nom or 'sans étiquette'}={n}" for nom, n in sorted(Counter(classes).items())
    ))


def charger_index(chemin: Path) -> dict:
    with np.load(chemin, allow_pickle=False) as fichier:
        index = {nom: fichier[nom] for nom in fichier.files}
    if index["version"].item() != VERSION_INDEX:
        raise ValueError("Version d'index incompatible. Relancez la commande indexer.")
    return index


def distances(centres: dict, requete: dict, candidats: np.ndarray, mode: str) -> np.ndarray:
    """Calcule la distance euclidienne standardisée à partir des candidats."""
    familles = NOMS if mode == "fusion" else (mode,)
    carres = []
    for famille in familles:
        base = centres[famille][candidats]
        sigma = base.std(axis=0)
        variables = sigma > 1e-12
        if not variables.any():
            carres.append(np.zeros(len(base)))
            continue
        # Le centrage par la moyenne s'annule dans la différence requête-image.
        ecarts = (base[:, variables] - requete[famille][variables]) / sigma[variables]
        carres.append(np.mean(ecarts**2, axis=1))
    return np.sqrt(np.mean(carres, axis=0))


def classer(index: dict, requete: dict, candidats: np.ndarray, mode: str) -> tuple:
    d = distances(index, requete, candidats, mode)
    ordre = np.argsort(d, kind="stable")
    return candidats[ordre], d[ordre]


def chercher(index: dict, fichier_index: Path, image: Path, mode: str, k: int) -> None:
    racine = fichier_index.resolve().parent / index["racine"].item()
    image_absolue = image.resolve()
    candidats = np.array([
        i for i, p in enumerate(index["chemins"])
        if (racine / p).resolve() != image_absolue
    ], dtype=int)
    if not len(candidats):
        raise ValueError("Aucun candidat après exclusion de l'image requête.")
    requete = dict(zip(NOMS, extraire(image)))
    ids, d = classer(index, requete, candidats, mode)
    print(f"Requête : {image.name} | Vecteur : {mode} | Résultats : {min(k, len(ids))}")
    print(f"{'Rang':>4}  {'Distance':>10}  {'Classe':<14}  Image")
    for rang, (i, distance) in enumerate(zip(ids[:k], d[:k]), start=1):
        print(f"{rang:4d}  {distance:10.4f}  {index['classes'][i] or '—':14s}  {index['chemins'][i]}")


def evaluer(index: dict, k: int, sortie_json: Path | None) -> None:
    """Évalue chaque image étiquetée contre toutes les autres images."""
    classes = index["classes"]
    positions = np.arange(len(classes))
    effectifs = Counter(classes.tolist())
    if "" in effectifs:
        raise ValueError("Évaluation impossible : nommez les images classe-numéro ou utilisez des dossiers de classe.")
    if k >= len(positions):
        raise ValueError(f"k doit être inférieur au nombre d'images ({len(positions)}).")
    observations = {mode: [] for mode in MODES}
    exclues = []
    for i, classe in enumerate(classes):
        pertinents = effectifs[classe] - 1
        if not pertinents:
            exclues.append(index["chemins"][i].item())
            continue
        candidats = positions[positions != i]
        requete = {famille: index[famille][i] for famille in NOMS}
        for mode in MODES:
            ids, _ = classer(index, requete, candidats, mode)
            ok = classes[ids] == classe
            precisions = np.cumsum(ok) / np.arange(1, len(ids) + 1)
            nb_top = ok[:k].sum()
            observations[mode].append({
                "image": index["chemins"][i].item(),
                "classe": classe.item(),
                "ap": float(precisions[ok].sum() / pertinents),
                "precision": float(nb_top / k),
                "rappel": float(nb_top / pertinents),
                "top1": int(ok[0]),
            })
    if not observations["contour"]:
        raise ValueError("Aucune classe ne contient deux images.")
    mesures = ("ap", "precision", "rappel", "top1")
    scores = {}
    print(f"{len(classes)} images, {len(classes) - len(exclues)} requêtes évaluées, k={k}.")
    if exclues:
        print("Requêtes sans candidat pertinent : " + ", ".join(exclues))
    print(f"{'Vecteur':<12} {'mAP':>8} {f'P@{k}':>8} {f'R@{k}':>8} {'Top-1':>8}")
    for mode, lignes in observations.items():
        scores[mode] = {cle: float(np.mean([q[cle] for q in lignes])) for cle in mesures}
        valeurs = " ".join(f"{scores[mode][cle]:8.2%}" for cle in mesures)
        print(f"{mode:<12} {valeurs}")
    if sortie_json:
        resultat = {
            "k": k, "classes": dict(sorted(effectifs.items())),
            "exclues": exclues, "scores": scores, "par_requete": observations,
        }
        sortie_json.write_text(json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def entier_positif(valeur: str) -> int:
    nombre = int(valeur)
    if nombre < 1:
        raise argparse.ArgumentTypeError("entier strictement positif attendu")
    return nombre


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commandes = parser.add_subparsers(dest="commande", required=True)

    commande_index = commandes.add_parser("indexer", help="Calculer et enregistrer les vecteurs.")
    commande_index.add_argument("dossier", type=Path)
    commande_index.add_argument("--index", type=Path, default=Path("index.npz"))

    commande_recherche = commandes.add_parser("chercher", help="Classer les images par similarité.")
    commande_recherche.add_argument("image", type=Path)
    commande_recherche.add_argument("--index", type=Path, default=Path("index.npz"))
    commande_recherche.add_argument("--mode", choices=MODES, required=True)
    commande_recherche.add_argument("-k", type=entier_positif, default=5)

    commande_eval = commandes.add_parser("evaluer", help="Comparer les trois modes sur la base.")
    commande_eval.add_argument("--index", type=Path, default=Path("index.npz"))
    commande_eval.add_argument("-k", type=entier_positif, default=5)
    commande_eval.add_argument("--json", type=Path)

    args = parser.parse_args()
    try:
        if args.commande == "indexer":
            indexer(args.dossier, args.index)
            return
        index = charger_index(args.index)
        if args.commande == "chercher":
            chercher(index, args.index, args.image, args.mode, args.k)
        else:
            evaluer(index, args.k, args.json)
    except (OSError, ValueError, KeyError) as erreur:
        parser.exit(2, f"Erreur : {erreur}\n")


if __name__ == "__main__":
    main()
