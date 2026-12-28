"""Crée profondeur/<nom>.webp pour chaque pièce de contributions/ : clair = proche, sombre = loin.

Modèle : Depth Anything V2 Small (Apache 2.0), exécuté sur processeur. Aucun service payant.
"""
from pathlib import Path
import hashlib
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

MODELE = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx"
EMPREINTE = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
PIECES, CARTES = Path("contributions"), Path("profondeur")


def modele():
    octets = urllib.request.urlopen(MODELE, timeout=120).read()
    if hashlib.sha256(octets).hexdigest() != EMPREINTE:
        sys.exit("Le modèle téléchargé n'est pas celui attendu.")
    return ort.InferenceSession(octets, providers=["CPUExecutionProvider"])


def profondeur(session, image):
    largeur, hauteur = image.size
    echelle = 518 / min(largeur, hauteur)
    taille = [max(14, round(cote * echelle / 14) * 14) for cote in (largeur, hauteur)]
    pixels = np.asarray(image.resize(taille, Image.Resampling.BICUBIC), np.float32) / 255
    pixels = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    entree = pixels.transpose(2, 0, 1)[None].astype(np.float32)
    carte = session.run(None, {session.get_inputs()[0].name: entree})[0][0]
    loin, proche = np.percentile(carte, [1, 99])
    carte = np.clip((carte - loin) / max(proche - loin, 1e-6), 0, 1)
    reduite = Image.fromarray((carte * 255).astype("uint8"))
    reduite = reduite.resize((max(1, largeur // 2), max(1, hauteur // 2)), Image.Resampling.BICUBIC)
    return reduite.filter(ImageFilter.GaussianBlur(3))


pieces = {piece.name: piece for piece in PIECES.glob("*.webp")}
CARTES.mkdir(exist_ok=True)
for carte in CARTES.glob("*.webp"):
    if carte.name not in pieces:
        carte.unlink()
manquantes = [piece for nom, piece in sorted(pieces.items()) if not (CARTES / nom).exists()]
if manquantes:
    session = modele()
    for piece in manquantes:
        try:
            with Image.open(piece) as image:
                profondeur(session, image.convert("RGB")).save(CARTES / piece.name, quality=80)
            print("Profondeur créée :", piece.name)
        except Exception as erreur:
            print("Pièce ignorée :", piece.name, erreur)
