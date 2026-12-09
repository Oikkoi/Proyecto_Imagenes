import argparse
import json
import time
from pathlib import Path

import numpy as np
from skimage import io

from resolvedor import Resolvedor

# Con anclaje:  python ensamblar.py mosaico.png R C --ancla rs cs rt ct
# Sin anclaje:  python ensamblar.py mosaico.png R C --sin-ancla


def ensamblar(img, R, C, anclaje=None):
    """Resuelve el mosaico. anclaje = ((rs, cs), (rt, ct)) o None."""
    t0 = time.perf_counter()
    resolvedor = Resolvedor(img, R, C, anclaje)
    reconstruida, P_hat, d = resolvedor.resolver_imagen()
    tiempos = dict(resolvedor.tiempos)
    tiempos["total_con_overhead"] = time.perf_counter() - t0
    return {
        "P_hat": P_hat,
        "d": int(d),
        "reconstruida": reconstruida,
        "interpolada": resolvedor.interpolar(),
        "tiempos": tiempos,
    }


def main():
    parser = argparse.ArgumentParser(description="Reconstruye un mosaico de parches.")
    parser.add_argument("imagen")
    parser.add_argument("R", type=int)
    parser.add_argument("C", type=int)
    parser.add_argument("--ancla", type=int, nargs=4, metavar=("rs", "cs", "rt", "ct"))
    parser.add_argument("--sin-ancla", action="store_true")
    parser.add_argument("--salida", default="salida")
    args = parser.parse_args()

    if args.ancla is None and not args.sin_ancla:
        parser.error("Falta --ancla rs cs rt ct (o --sin-ancla).")

    img = io.imread(args.imagen)
    if img.ndim != 3 or img.shape[2] < 3 or img.dtype != np.uint8:
        raise SystemExit("La imagen tiene que ser RGB de 8 bits.")
    img = img[:, :, :3]  # por si viene con canal alpha

    anclaje = None
    if not args.sin_ancla:
        a = args.ancla
        anclaje = ((a[0], a[1]), (a[2], a[3]))

    resultado = ensamblar(img, args.R, args.C, anclaje)

    carpeta = Path(args.salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / "P_hat.npy", resultado["P_hat"])
    io.imsave(carpeta / "reconstruida.png", resultado["reconstruida"], check_contrast=False)
    io.imsave(carpeta / "interpolada.png", resultado["interpolada"], check_contrast=False)

    diagnostico = {
        "R": args.R,
        "C": args.C,
        "d_estimado": resultado["d"],
        "modo": "sin_ancla" if anclaje is None else "ancla",
        "anclaje": anclaje,
        "tiempos_s": resultado["tiempos"],
    }
    (carpeta / "diagnostico.json").write_text(json.dumps(diagnostico, indent=2))

    print(f"d estimado = {resultado['d']} | tiempo = {resultado['tiempos']['total']:.2f} s | salidas en {carpeta}/")


if __name__ == "__main__":
    main()