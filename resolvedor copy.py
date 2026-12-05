import time
import numpy as np
from estimador_d import estimar_d, extraer_parches
from compatibilidad import calcular_costos as calcular_costos_compat
from costos import calcular_costos as calcular_costos_mgc, METODOS as METODOS_MGC

# Métodos de costo disponibles: los de costos.py y el original de compatibilidad.py
METODOS_COSTOS = tuple(METODOS_MGC) + ("compatibilidad",)




class Resolvedor:
    def __init__(self, img, r, c, anclaje=None, metodo_costos="mgc_lab"):
        self.img = img
        self.final_img = None
        self.r = r
        self.c = c
        if anclaje is not None:
            self.pos_og_pieza_ancl = (int(anclaje[0][0]) - 1, int(anclaje[0][1]) - 1)
            self.pos_new_pieza_ancl = (int(anclaje[1][0]) - 1, int(anclaje[1][1]) - 1)
        else:
            self.pos_og_pieza_ancl = None
            self.pos_new_pieza_ancl = None
        self.d = None
        self.parches = None
        self.D_H = None
        self.D_V = None
        self.plano_real = np.full((r, c), -1, dtype=int)
        self.P_hat = None
        self.tiempos = {}
        if metodo_costos not in METODOS_COSTOS:
            raise ValueError(f"metodo_costos debe ser uno de {METODOS_COSTOS}")
        self.metodo_costos = metodo_costos
        self.img_cruda = None   # reconstrucción sin interpolar (franjas en cero)

    def estimar_d(self):
        t0 = time.perf_counter()
        self.d = estimar_d(self.img, self.r, self.c)
        self.tiempos["estimar_d"] = time.perf_counter() - t0
        return self.d

    def calcular_costos(self):
        if self.metodo_costos == "compatibilidad":
            return calcular_costos_compat(self.parches, self.d)
        return calcular_costos_mgc(self.parches, self.d, metodo=self.metodo_costos,
                                   normalizacion="ninguno")
    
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

    def energia_total(self, grilla: np.ndarray, D_H: np.ndarray, D_V: np.ndarray) -> float:
        e_h = np.sum(D_H[grilla[:, :-1], grilla[:, 1:]])
        e_v = np.sum(D_V[grilla[:-1, :], grilla[1:, :]])
        return float(e_h + e_v)

    def seleccionar_semillas(self, D_H_norm: np.ndarray, D_V_norm: np.ndarray, k: int = 6) -> list[int]:
        N = len(self.parches)
        p_f = self.parches.astype(np.float32)
        var_bordes = (
            np.std(p_f[:, 0, :, :], axis=(1, 2))
            + np.std(p_f[:, -1, :, :], axis=(1, 2))
            + np.std(p_f[:, :, 0, :], axis=(1, 2))
            + np.std(p_f[:, :, -1, :], axis=(1, 2))
        )
        min_vec = (
            np.min(D_H_norm, axis=1)
            + np.min(D_H_norm, axis=0)
            + np.min(D_V_norm, axis=1)
            + np.min(D_V_norm, axis=0)
        )
        score_semilla = var_bordes / (min_vec + 1e-3)
        return [int(idx) for idx in np.argsort(-score_semilla)[: min(k, N)]]

    def refinar_2opt(self, grilla: np.ndarray, D_H: np.ndarray, D_V: np.ndarray,permitir_mover_ancla: bool = False) -> np.ndarray: 
        if permitir_mover_ancla:
            ancla_t = None
        else:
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

    def ensamblar_flotante(self, semilla: int, D_H_norm: np.ndarray, D_V_norm: np.ndarray) -> np.ndarray:
        N = self.r * self.c
        H_L, W_L = 2 * self.r - 1, 2 * self.c - 1
        lienzo = np.full((H_L, W_L), -1, dtype=int)
        r0, c0 = self.r - 1, self.c - 1
        lienzo[r0, c0] = semilla
        min_r = max_r = r0
        min_c = max_c = c0
        usadas = np.zeros(N, dtype=bool)
        usadas[semilla] = True
        for _ in range(N - 1):
            candidatos = np.flatnonzero(~usadas)
            r_ini = max(0, max_r - self.r + 1)
            r_fin = min(H_L - 1, min_r + self.r - 1)
            c_ini = max(0, max_c - self.c + 1)
            c_fin = min(W_L - 1, min_c + self.c - 1)
            mejor_score = np.inf
            mejor_celda = None
            mejor_pieza = -1
            for r in range(r_ini, r_fin + 1):
                for c in range(c_ini, c_fin + 1):
                    if lienzo[r, c] != -1:
                        continue
                    costos_norm = np.zeros(len(candidatos), dtype=np.float64)
                    costos_raw = np.zeros(len(candidatos), dtype=np.float64)
                    n_vecinos = 0
                    if r > 0 and lienzo[r - 1, c] != -1:
                        p_up = lienzo[r - 1, c]
                        costos_norm += D_V_norm[p_up, candidatos]
                        costos_raw += self.D_V[p_up, candidatos]
                        n_vecinos += 1
                    if r + 1 < H_L and lienzo[r + 1, c] != -1:
                        p_down = lienzo[r + 1, c]
                        costos_norm += D_V_norm[candidatos, p_down]
                        costos_raw += self.D_V[candidatos, p_down]
                        n_vecinos += 1
                    if c > 0 and lienzo[r, c - 1] != -1:
                        p_left = lienzo[r, c - 1]
                        costos_norm += D_H_norm[p_left, candidatos]
                        costos_raw += self.D_H[p_left, candidatos]
                        n_vecinos += 1
                    if c + 1 < W_L and lienzo[r, c + 1] != -1:
                        p_right = lienzo[r, c + 1]
                        costos_norm += D_H_norm[candidatos, p_right]
                        costos_raw += self.D_H[candidatos, p_right]
                        n_vecinos += 1
                    if n_vecinos == 0:
                        continue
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
            mr, mc = mejor_celda
            lienzo[mr, mc] = mejor_pieza
            usadas[mejor_pieza] = True
            min_r = min(min_r, mr)
            max_r = max(max_r, mr)
            min_c = min(min_c, mc)
            max_c = max(max_c, mc)
        return lienzo[min_r : min_r + self.r, min_c : min_c + self.c].copy()

    def alinear_cortes_ciclicos(self, grilla: np.ndarray, D_H_norm: np.ndarray, D_V_norm: np.ndarray) -> np.ndarray:
        costos_col = [
            float(np.sum(np.log1p(np.minimum(D_H_norm[grilla[:, c], grilla[:, (c + 1) % self.c]], 1e6))))
            for c in range(self.c)
        ]
        corte_c = int(np.argmax(costos_col))
        if corte_c != self.c - 1:
            grilla = np.roll(grilla, shift=-(corte_c + 1), axis=1)
        costos_fila = [
            float(np.sum(np.log1p(np.minimum(D_V_norm[grilla[r, :], grilla[(r + 1) % self.r, :]], 1e6))))
            for r in range(self.r)
        ]
        corte_r = int(np.argmax(costos_fila))
        if corte_r != self.r - 1:
            grilla = np.roll(grilla, shift=-(corte_r + 1), axis=0)
        return grilla

    def resolver_imagen(self, n_semillas = 6):
        t_total = time.perf_counter()

        if self.d is None:
            self.estimar_d()

        t0 = time.perf_counter()
        self.parches = extraer_parches(self.img, self.r, self.c, self.d)
        self.D_H, self.D_V = self.calcular_costos()
        self.tiempos["compatibilidad"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        D_H_norm = self.normalizar_costos(self.D_H)
        D_V_norm = self.normalizar_costos(self.D_V)
        if self.pos_og_pieza_ancl is None or self.pos_new_pieza_ancl is None:
            mejor_grilla = None
            mejor_energia = np.inf
            semillas = self.seleccionar_semillas(D_H_norm, D_V_norm, k = n_semillas)
            for semilla in semillas:
                cand = self.ensamblar_flotante(semilla, D_H_norm, D_V_norm)
                cand = self.refinar_2opt(cand, self.D_H, self.D_V, permitir_mover_ancla=True)
                cand = self.alinear_cortes_ciclicos(cand, D_H_norm, D_V_norm)
                cand = self.refinar_2opt(cand, self.D_H, self.D_V, permitir_mover_ancla=True)
                energia = self.energia_total(cand, self.D_H, self.D_V)
                if energia < mejor_energia:
                    mejor_energia = energia
                    mejor_grilla = cand
            self.tiempos["ensamblaje"] = time.perf_counter() - t0
            self.plano_real = mejor_grilla
            self.P_hat = mejor_grilla + 1
            self.final_img = self.reconstruir_imagen(mejor_grilla)
            self.tiempos["total"] = time.perf_counter() - t_total
        else:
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
                    costos_norm = np.zeros(len(candidatos), dtype = np.float64)
                    costos_raw = np.zeros(len(candidatos), dtype = np.float64)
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
                        top2 = np.argpartition(prom_norm, kth = 1)[:2]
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
        self.img_cruda = self.final_img.copy()
        self.interpolar()
        return self.final_img, self.P_hat, self.d
    def interpolar(self) -> np.ndarray:
        H, W = self.final_img.shape[:2]
        s_h, s_w = H // self.r, W // self.c
        p_h, p_w = s_h - self.d, s_w - self.d
        q = self.d // 2
        posterior = self.d - q
        out = self.final_img.astype(np.float32).copy()

        if q > 0:
            out[:q, :, :] = out[q : q + 1, :, :]
            out[:, :q, :] = out[:, q : q + 1, :]
        if posterior > 0:
            out[H - posterior :, :, :] = out[H - posterior - 1 : H - posterior, :, :]
            out[:, W - posterior :, :] = out[:, W - posterior - 1 : W - posterior, :]

        pesos = np.arange(1, self.d + 1, dtype=np.float32) / (self.d + 1.0)

        pesos_h = pesos[None, :, None]
        for c in range(self.c - 1):
            col_izq = c * s_w + q + p_w - 1
            col_der = (c + 1) * s_w + q
            izq = out[:, col_izq : col_izq + 1, :]
            der = out[:, col_der : col_der + 1, :]
            out[:, col_izq + 1 : col_der, :] = (1.0 - pesos_h) * izq + pesos_h * der

        pesos_v = pesos[:, None, None]
        for r in range(self.r - 1):
            fila_arr = r * s_h + q + p_h - 1
            fila_abj = (r + 1) * s_h + q
            arr = out[fila_arr : fila_arr + 1, :, :]
            abj = out[fila_abj : fila_abj + 1, :, :]
            out[fila_arr + 1 : fila_abj, :, :] = (1.0 - pesos_v) * arr + pesos_v * abj
        self.final_img = np.clip(np.rint(out), 0, 255).astype(self.final_img.dtype)