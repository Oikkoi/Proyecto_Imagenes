import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

import randomizador
from ensamblar import ensamblar
from evaluador import evaluar

# Corre muchos casos aleatorios sobre una carpeta de imagenes y resume las metricas.
# python benchmark.py carpeta_imagenes --n 5 --seed 0 1 2 [--sin-ancla] [--csv resultados.csv]
# Con varias semillas repite todo el benchmark una vez por semilla (otros casos y otras permutaciones).

EXTENSIONES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".avif")


def configuraciones_validas(imagen, n, rng):
    """Sortea (R, C, d) hasta juntar n que cumplan los limites de parche."""
    casos = []
    intentos = 0
    while len(casos) < n and intentos < 300:
        intentos += 1
        R = rng.randint(4, 9)
        C = rng.randint(4, 9)
        d = rng.choice((0, 1, 3, 5))
        try:
            medidas = randomizador.verificar_medidas(imagen, R, C, d)
        except ValueError:
            continue  # parche fuera de rango, se descarta
        casos.append((medidas, R, C, d))
    return casos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("carpeta")
    parser.add_argument("--n", type=int, default=5, help="casos por imagen y por semilla")
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="una o varias semillas")
    parser.add_argument("--sin-ancla", action="store_true")
    parser.add_argument("--csv", default="resultados.csv")
    args = parser.parse_args()

    rutas = sorted(p for p in Path(args.carpeta).iterdir() if p.suffix.lower() in EXTENSIONES)

    if not rutas:
        raise SystemExit(f"No hay imagenes en {args.carpeta} con extension {EXTENSIONES}.")

    # se leen las imagenes una sola vez, aunque haya varias semillas
    imagenes = []
    for ruta in rutas:
        try:
            imagenes.append((ruta, randomizador.verificar_imagen(str(ruta))))
        except ValueError as error:
            print(f"Se salta {ruta.name}: {error}")

    filas = []
    for seed in args.seed:
        rng = random.Random(seed)
        for ruta, imagen in imagenes:
            for medidas, R, C, d in configuraciones_validas(imagen, args.n, rng):
                semilla = rng.randint(0, 10**6)
                mosaico, P_GT, anclaje = randomizador.generar_mosaico(imagen, medidas, semilla)

                t0 = time.perf_counter()
                resultado = ensamblar(mosaico, R, C, None if args.sin_ancla else anclaje)
                tiempo = time.perf_counter() - t0

                A_pos, A_adj = evaluar(resultado["P_hat"], P_GT)
                filas.append({
                    "seed": seed, "imagen": ruta.name, "R": R, "C": C, "d": d, "d_est": resultado["d"],
                    "A_pos": A_pos, "A_adj": A_adj, "tiempo_s": round(tiempo, 3),
                })
                print(f"seed={seed} {ruta.name:20s} {R}x{C} d={d} d_est={resultado['d']} "
                      f"A_pos={A_pos:.3f} A_adj={A_adj:.3f} t={tiempo:.2f}s", flush=True)

    if not filas:
        raise SystemExit("No se pudo generar ningun caso valido (imagenes muy chicas o no RGB de 8 bits).")

    with open(args.csv, "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    A_pos = np.array([f["A_pos"] for f in filas])
    A_adj = np.array([f["A_adj"] for f in filas])
    if args.sin_ancla:
        exitos = A_adj == 1.0  # sin ancla A_pos no tiene sentido, se usa A_adj
    else:
        exitos = A_pos == 1.0
    tiempos = [f["tiempo_s"] for f in filas]

    print("\nRESUMEN")
    print(f"Casos: {len(filas)} en {len(args.seed)} semilla(s) ({'sin ancla, exito = A_adj 1' if args.sin_ancla else 'con ancla, exito = A_pos 1'})")
    print(f"A_pos media = {A_pos.mean():.3f} | A_adj media = {A_adj.mean():.3f} | tasa de exito = {exitos.mean():.1%}")
    print(f"d bien estimado: {np.mean([f['d'] == f['d_est'] for f in filas]):.1%}")
    print(f"Tiempo medio = {np.mean(tiempos):.2f} s | maximo = {max(tiempos):.2f} s | CSV: {args.csv}")

    # tasa de exito por semilla y por d, para ver si el resultado depende de la semilla
    print("\nExito por semilla:")
    for seed in args.seed:
        marca = np.array([f["seed"] == seed for f in filas])
        print(f"  seed {seed}: {exitos[marca].mean():.1%} ({marca.sum()} casos)")
    print("Exito por d:")
    for d in (0, 1, 3, 5):
        marca = np.array([f["d"] == d for f in filas])
        if marca.any():
            print(f"  d = {d}: {exitos[marca].mean():.1%} ({marca.sum()} casos)")


if __name__ == "__main__":
    main()