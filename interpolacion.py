import numpy as np

# Rellena los huecos (de ceros) entre parches de una imagen ya reconstruida.
# Solo sirve para visualizar, no se usa en la evaluación.


def interpolar_huecos(img, R, C, d):
    if d == 0:
        return img.copy()

    H, W = img.shape[:2]
    s_h = H // R
    s_w = W // C
    p_h = s_h - d
    p_w = s_w - d
    q = d // 2          # ceros antes del parche
    despues = d - q     # ceros después del parche

    out = img.astype(np.float32)

    # borde de afuera: se repite el valor del borde del parche
    for i in range(q):
        out[i, :] = out[q, :]
    for i in range(q):
        out[:, i] = out[:, q]
    for i in range(despues):
        out[H - 1 - i, :] = out[H - despues - 1, :]
    for i in range(despues):
        out[:, W - 1 - i] = out[:, W - despues - 1]

    # huecos verticales se interpola en horizontal
    for c in range(C - 1):
        col_izq = c * s_w + q + p_w - 1
        col_der = (c + 1) * s_w + q
        for k in range(1, d + 1):
            peso = k / (d + 1)
            out[:, col_izq + k] = (1 - peso) * out[:, col_izq] + peso * out[:, col_der]

    # huecos horizontales se interpola en vertical
    # los cruces quedan bilineales
    for r in range(R - 1):
        fila_arr = r * s_h + q + p_h - 1
        fila_abj = (r + 1) * s_h + q
        for k in range(1, d + 1):
            peso = k / (d + 1)
            out[fila_arr + k, :] = (1 - peso) * out[fila_arr, :] + peso * out[fila_abj, :]

    return np.clip(np.rint(out), 0, 255).astype(img.dtype)


if __name__ == "__main__":
    import argparse
    from skimage import io

    parser = argparse.ArgumentParser(description="Rellena las franjas de ceros (solo para visualizar).")
    parser.add_argument("reconstruida")
    parser.add_argument("R", type=int)
    parser.add_argument("C", type=int)
    parser.add_argument("d", type=int)
    parser.add_argument("--salida", default="interpolada.png")
    args = parser.parse_args()

    img = io.imread(args.reconstruida)[:, :, :3]
    io.imsave(args.salida, interpolar_huecos(img, args.R, args.C, args.d), check_contrast=False)
    print("Guardado en", args.salida)