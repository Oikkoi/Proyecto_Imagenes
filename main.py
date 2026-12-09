import argparse
import json
import os
from pathlib import Path

import numpy as np
from skimage import io

import randomizador
from ensamblar import ensamblar
from evaluador import evaluar

# python main.py [nombre_imagen] R C d [--seed 0] [--salida resultados_main] [--sin-ancla]


def main():
    parser = argparse.ArgumentParser(
        description="Randomiza, ensambla y evalua en un solo paso.")
    parser.add_argument("imagen")
    parser.add_argument("R", type=int)
    parser.add_argument("C", type=int)
    parser.add_argument("d", type=int, help="interleave real: 0, 1, 3 o 5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--salida", default="resultados_main")
    parser.add_argument("--sin-ancla", action="store_true",
                        help="modo experimental sin anclaje")
    args = parser.parse_args()

    # problema:
    imagen = randomizador.verificar_imagen(os.path.abspath(args.imagen))
    medidas = randomizador.verificar_medidas(imagen, args.R, args.C, args.d)
    mosaico, P_GT, anclaje = randomizador.generar_mosaico(
        imagen, medidas, args.seed)

    # ensamblado
    resultado = ensamblar(mosaico, args.R, args.C,
                          None if args.sin_ancla else anclaje)

    # evaluar
    A_pos, A_adj = evaluar(resultado["P_hat"], P_GT)

    # guardar
    carpeta = Path(args.salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    io.imsave(carpeta / "mosaico.png", mosaico, check_contrast=False)
    io.imsave(carpeta / "reconstruida.png",
              resultado["reconstruida"], check_contrast=False)
    io.imsave(carpeta / "interpolada.png",
              resultado["interpolada"], check_contrast=False)
    np.save(carpeta / "P_hat.npy", resultado["P_hat"])
    np.savez(carpeta / "referencia.npz", P_GT=P_GT)
    diagnostico = {
        "R": args.R, "C": args.C, "d_real": args.d, "d_estimado": resultado["d"],
        "seed": args.seed, "modo": "sin_ancla" if args.sin_ancla else "ancla",
        "anclaje": anclaje, "A_pos": A_pos, "A_adj": A_adj, "tiempos_s": resultado["tiempos"],
    }
    (carpeta / "diagnostico.json").write_text(json.dumps(diagnostico, indent=2))

    # resumen resultados
    print(
        f"Grilla {args.R}x{args.C} | d real = {args.d} | d estimado = {resultado['d']}")
    print(
        f"A_pos = {A_pos:.2%} | A_adj = {A_adj:.2%} | tiempo = {resultado['tiempos']['total']:.2f} s")
    if args.sin_ancla:
        print("(sin ancla A_pos no tiene sentido, mirar A_adj)")
    print(f"Resultados en {carpeta}/")


if __name__ == "__main__":
    main()
