import time
import numpy as np
from estimador_d import estimar_d, extraer_parches
from compatibilidad import calcular_costos




class Resolvedor:
    def __init__(self, img, r, c, anclaje):
        self.img = img
        self.final_img = None
        self.r = r
        self.c = c
        self.pos_og_pieza_ancl = (int(anclaje[0][0]) - 1, int(anclaje[0][1]) - 1)
        self.pos_new_pieza_ancl = (int(anclaje[1][0]) - 1, int(anclaje[1][1]) - 1)
        self.d = None
        self.parches = None
        self.D_H = None
        self.D_V = None
        self.plano_real = np.full((r, c), -1, dtype=int)
        self.P_hat = None
        self.tiempos = {}

    def estimar_d(self):
        t0 = time.perf_counter()
        self.d = estimar_d(self.img, self.r, self.c)
        self.tiempos["estimar_d"] = time.perf_counter() - t0
        return self.d
    
    def normalizar_costos(self, D: np.ndarray) -> np.ndarray:
        seg_fila = np.partition(D, kth=1, axis=1)[:, 1][:, None]
        seg_col = np.partition(D, kth=1, axis=0)[1, :][None, :]
        D_norm = D / (np.minimum(seg_fila, seg_col) + 1e-6)
        np.fill_diagonal(D_norm, np.inf)
        return D_norm
    
    def celdas_frontera(self, grilla: np.ndarray) -> list[tuple[int, int]]:
        frontera = []
        for r in range(self.r):
            for c in range(self.c):
                if grilla[r, c] != -1:
                    continue
                if (
                    (r > 0 and grilla[r - 1, c] != -1)
                    or (r + 1 < self.r and grilla[r + 1, c] != -1)
                    or (c > 0 and grilla[r, c - 1] != -1)
                    or (c + 1 < self.c and grilla[r, c + 1] != -1)
                ):
                    frontera.append((r, c))
        return frontera

    def refinar_2opt(self, grilla: np.ndarray, D_H: np.ndarray, D_V: np.ndarray) -> np.ndarray:
        ancla_t = self.pos_new_pieza_ancl
        posiciones = [
            (r, c)
            for r in range(self.r)
            for c in range(self.c)
            if (r, c) != ancla_t
        ]

        def costo_incidente(r: int, c: int, p: int) -> float:
            total = 0.0
            if r > 0:
                total += D_V[grilla[r - 1, c], p]
            if r + 1 < self.r:
                total += D_V[p, grilla[r + 1, c]]
            if c > 0:
                total += D_H[grilla[r, c - 1], p]
            if c + 1 < self.c:
                total += D_H[p, grilla[r, c + 1]]
            return total

        mejoro = True
        while mejoro:
            mejoro = False
            for i in range(len(posiciones)):
                r1, c1 = posiciones[i]
                p1 = grilla[r1, c1]
                for j in range(i + 1, len(posiciones)):
                    r2, c2 = posiciones[j]
                    p2 = grilla[r2, c2]

                    adyacentes = abs(r1 - r2) + abs(c1 - c2) == 1
                    antes = costo_incidente(r1, c1, p1) + costo_incidente(r2, c2, p2)
                    if adyacentes:
                        if r2 == r1 + 1:
                            antes -= D_V[p1, p2]
                        elif r1 == r2 + 1:
                            antes -= D_V[p2, p1]
                        elif c2 == c1 + 1:
                            antes -= D_H[p1, p2]
                        elif c1 == c2 + 1:
                            antes -= D_H[p2, p1]

                    grilla[r1, c1], grilla[r2, c2] = p2, p1
                    despues = costo_incidente(r1, c1, p2) + costo_incidente(r2, c2, p1)
                    if adyacentes:
                        if r2 == r1 + 1:
                            despues -= D_V[p2, p1]
                        elif r1 == r2 + 1:
                            despues -= D_V[p1, p2]
                        elif c2 == c1 + 1:
                            despues -= D_H[p2, p1]
                        elif c1 == c2 + 1:
                            despues -= D_H[p1, p2]

                    if despues + 1e-6 < antes:
                        mejoro = True
                        p1 = p2
                    else:
                        grilla[r1, c1], grilla[r2, c2] = p1, p2

        return grilla

    def reconstruir_imagen(self, grilla: np.ndarray) -> np.ndarray:
        H, W = self.img.shape[:2]
        s_h, s_w = H // self.r, W // self.c
        p_h, p_w = s_h - self.d, s_w - self.d
        q = self.d // 2

        lienzo = np.zeros((H, W, 3), dtype=self.img.dtype)
        for r in range(self.r):
            for c in range(self.c):
                idx_pieza = grilla[r, c]
                fila = r * s_h + q
                col = c * s_w + q
                lienzo[fila : fila + p_h, col : col + p_w] = self.parches[idx_pieza]
        return lienzo

    def resolver_imagen(self):
        t_total = time.perf_counter()

        if self.d is None:
            self.estimar_d()

        t0 = time.perf_counter()
        self.parches = extraer_parches(self.img, self.r, self.c, self.d)
        self.D_H, self.D_V = calcular_costos(self.parches, self.d)
        self.tiempos["compatibilidad"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        D_H_norm = self.normalizar_costos(self.D_H)
        D_V_norm = self.normalizar_costos(self.D_V)

        N = self.r * self.c
        r_s, c_s = self.pos_og_pieza_ancl
        r_t, c_t = self.pos_new_pieza_ancl
        idx_anclaje = r_s * self.c + c_s

        grilla = np.full((self.r, self.c), -1, dtype=int)
        grilla[r_t, c_t] = idx_anclaje
        usadas = np.zeros(N, dtype=bool)
        usadas[idx_anclaje] = True

        for _ in range(N - 1):
            candidatos = np.flatnonzero(~usadas)
            frontera = self.celdas_frontera(grilla)

            mejor_score = np.inf
            mejor_celda = None
            mejor_pieza = -1

            for r, c in frontera:
                costos_norm = np.zeros(len(candidatos), dtype=np.float64)
                costos_raw = np.zeros(len(candidatos), dtype=np.float64)
                n_vecinos = 0

                if r > 0 and grilla[r - 1, c] != -1:
                    p_up = grilla[r - 1, c]
                    costos_norm += D_V_norm[p_up, candidatos]
                    costos_raw += self.D_V[p_up, candidatos]
                    n_vecinos += 1

                if r + 1 < self.r and grilla[r + 1, c] != -1:
                    p_down = grilla[r + 1, c]
                    costos_norm += D_V_norm[candidatos, p_down]
                    costos_raw += self.D_V[candidatos, p_down]
                    n_vecinos += 1

                if c > 0 and grilla[r, c - 1] != -1:
                    p_left = grilla[r, c - 1]
                    costos_norm += D_H_norm[p_left, candidatos]
                    costos_raw += self.D_H[p_left, candidatos]
                    n_vecinos += 1

                if c + 1 < self.c and grilla[r, c + 1] != -1:
                    p_right = grilla[r, c + 1]
                    costos_norm += D_H_norm[candidatos, p_right]
                    costos_raw += self.D_H[candidatos, p_right]
                    n_vecinos += 1

                prom_norm = costos_norm / n_vecinos
                prom_raw = costos_raw / n_vecinos

                if len(candidatos) >= 2:
                    top2 = np.argpartition(prom_norm, kth=1)[:2]
                    i1, i2 = top2[0], top2[1]
                    if prom_norm[i2] < prom_norm[i1]:
                        i1, i2 = i2, i1
                    c1, c2 = prom_norm[i1], prom_norm[i2]
                    ratio_local = c1 / (c2 + 1e-6)
                    score = (0.7 * c1 + 0.3 * ratio_local) / (1.0 + 0.15 * (n_vecinos - 1)) + 1e-5 * prom_raw[i1]
                    pieza_elegida = candidatos[i1]
                else:
                    pieza_elegida = candidatos[0]
                    score = prom_norm[0]

                if score < mejor_score:
                    mejor_score = score
                    mejor_celda = (r, c)
                    mejor_pieza = int(pieza_elegida)

            grilla[mejor_celda] = mejor_pieza
            usadas[mejor_pieza] = True

        grilla = self.refinar_2opt(grilla, self.D_H, self.D_V)
        self.tiempos["ensamblaje"] = time.perf_counter() - t0

        self.plano_real = grilla
        self.P_hat = grilla + 1
        self.final_img = self.reconstruir_imagen(grilla)
        self.tiempos["total"] = time.perf_counter() - t_total

        return self.final_img, self.P_hat, self.d