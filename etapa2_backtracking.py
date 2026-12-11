"""
Etapa 2 - Backtracking con poda por cota superior (Algoritmo 1).

Contenido:
  1. backtracking_poda(...)   -> el algoritmo (SE PEGA EN LA CELDA 4 / celda auxiliar)
  2. fuerza_bruta(...)        -> referencia para verificar la correccion
  3. Simuladores del modelo separable (SOLO para pruebas; no tocan oraculo.py)
  4. pruebas()                -> verifica admisibilidad de la cota y optimalidad

Modelo (hipotesis S): v_i(c) = prod_j g[i][j][c_j], con g en {0,1}.
Cota para un nodo con prefijo p (t ranuras fijadas):
  S(p) = { i : prod_{j<t} g[i][j][p_j] = 1  y  para todo j>=t existe o con g[i][j][o]=1 }
  U(p) = |S(p)| / n
"""
import random
import itertools
import numpy as np


# ----------------------------------------------------------------------
# 1. ALGORITMO
# ----------------------------------------------------------------------
def _popcount(x):
    return bin(x).count("1")


def preparar_mascaras(g, n, d, k):
    """g[i][j][o] in {0,1}. Devuelve (masks, comp) como enteros-bitmask sobre las n instancias.
    masks[j][o]: instancias con g[i][j][o]=1
    comp[t]    : instancias que, para TODA ranura j>=t, tienen al menos una opcion inofensiva
                 (comp[d] = todas). Coste: O(n*d*k) (una sola vez)."""
    masks = [[0] * k for _ in range(d)]
    for i in range(n):
        for j in range(d):
            for o in range(k):
                if g[i][j][o]:
                    masks[j][o] |= (1 << i)
    todas = (1 << n) - 1
    comp = [0] * (d + 1)
    comp[d] = todas
    for t in range(d - 1, -1, -1):
        alguna = 0
        for o in range(k):
            alguna |= masks[t][o]
        comp[t] = comp[t + 1] & alguna
    return masks, comp


def backtracking_poda(masks, comp, n, d, k, ordenar_hijos=True):
    """Branch & bound. Devuelve (mejor_config, mejor_acc, estadisticas).
    Poda un hijo si U(hijo) <= mejor (solo interesa mejorar estrictamente)."""
    todas = (1 << n) - 1
    mejor = -1
    mejor_cfg = None
    est = {"nodos_evaluados": 1, "podados": 0, "hojas_visitadas": 0}  # 1 = la raiz

    def rec(t, surv, prefijo):
        nonlocal mejor, mejor_cfg
        if t == d:                                   # hoja: U = Acc exacta
            est["hojas_visitadas"] += 1
            acc = _popcount(surv)
            if acc > mejor:
                mejor, mejor_cfg = acc, tuple(prefijo)
            return
        hijos = []
        for o in range(k):                           # k cotas por nodo expandido
            s = surv & masks[t][o]
            ub = _popcount(s & comp[t + 1])
            hijos.append((ub, o, s))
        est["nodos_evaluados"] += k
        if ordenar_hijos:
            hijos.sort(key=lambda x: -x[0])          # mas prometedor primero
        for idx, (ub, o, s) in enumerate(hijos):
            if ub <= mejor:                          # PODA
                if ordenar_hijos:                    # ordenados: los restantes tambien se podan
                    est["podados"] += len(hijos) - idx
                    break
                est["podados"] += 1
                continue
            prefijo.append(o)
            rec(t + 1, s, prefijo)
            prefijo.pop()

    rec(0, todas & comp[0], [])
    return mejor_cfg, mejor / n, est


# ----------------------------------------------------------------------
# 2. REFERENCIA
# ----------------------------------------------------------------------
def acc_todas(g, n, d, k):
    """Acc de las k^d configuraciones (fuerza bruta vectorizada)."""
    tot = np.zeros((k,) * d, dtype=np.int32)
    for i in range(n):
        t = np.array(g[i][0], dtype=np.int32)
        for j in range(1, d):
            t = np.multiply.outer(t, np.array(g[i][j], dtype=np.int32))
        tot += t
    return tot / n


# ----------------------------------------------------------------------
# 3. SIMULADORES (solo pruebas)
# ----------------------------------------------------------------------
def sim_separable(n, d, k, seed, q_lo=0.1, q_hi=0.9, q_limpia=0.0):
    """Por ranura una opcion 'limpia' que daña a cada instancia con prob. q_limpia
    (0 => perfecta); las demas dañan con probabilidad q_o ~ U(q_lo, q_hi).
    Con q_limpia=0.25 y d=5 el techo esperado es ~0.75^5 ~ 0.24 (como en el repo)."""
    rng = random.Random(seed)
    g = [[[1] * k for _ in range(d)] for _ in range(n)]
    for j in range(d):
        limpia = rng.randrange(k)
        q = [rng.uniform(q_lo, q_hi) for _ in range(k)]
        q[limpia] = q_limpia
        for o in range(k):
            for i in range(n):
                if rng.random() < q[o]:
                    g[i][j][o] = 0
    return g


def sim_peor_caso(n, d, k, seed):
    """Solo la ULTIMA ranura discrimina: cada instancia tiene una unica opcion
    inofensiva ahi (al menos 2 distintas) -> la cota vale 1.0 en todo nodo interno."""
    rng = random.Random(seed)
    g = [[[1] * k for _ in range(d)] for _ in range(n)]
    ops = [i % min(k, 2) for i in range(n)]
    for i in range(n):
        g[i][d - 1] = [1 if o == ops[i] else 0 for o in range(k)]
    return g


def sim_mejor_caso(n, d, k, seed):
    """La opcion 0 es limpia en toda ranura; las demas dañan a todas."""
    g = [[[1 if o == 0 else 0 for o in range(k)] for _ in range(d)] for _ in range(n)]
    return g


# ----------------------------------------------------------------------
# 4. PRUEBAS
# ----------------------------------------------------------------------
def prueba_admisibilidad(n=30, d=4, k=5, semillas=60):
    """Para TODO prefijo: U(p) >= max_{c extiende p} Acc(c); y U(hoja)=Acc(hoja)."""
    for s in range(semillas):
        g = sim_separable(n, d, k, s, 0.1, 0.9)
        masks, comp = preparar_mascaras(g, n, d, k)
        A = acc_todas(g, n, d, k)
        for t in range(d + 1):
            for p in itertools.product(range(k), repeat=t):
                surv = (1 << n) - 1
                for j, o in enumerate(p):
                    surv &= masks[j][o]
                U = _popcount(surv & comp[t]) / n
                M = A[p].max() if t > 0 else A.max()
                assert U >= M - 1e-12, (s, p, U, M)
                if t == d:
                    assert abs(U - A[p]) < 1e-12
    return True


def prueba_optimalidad(n=30, d=4, k=5, semillas=300):
    for s in range(semillas):
        g = sim_separable(n, d, k, s, 0.05, 0.95)
        masks, comp = preparar_mascaras(g, n, d, k)
        A = acc_todas(g, n, d, k)
        for ordenar in (True, False):
            cfg, acc, _ = backtracking_poda(masks, comp, n, d, k, ordenar)
            assert abs(acc - A.max()) < 1e-12 and abs(A[cfg] - acc) < 1e-12
    return True


def tamano_real(nombre, fabrica, **kw):
    n, d, k = 100, 5, 8
    g = fabrica(n, d, k, **kw)
    masks, comp = preparar_mascaras(g, n, d, k)
    A = acc_todas(g, n, d, k)
    res = {}
    for ordenar in (True, False):
        cfg, acc, est = backtracking_poda(masks, comp, n, d, k, ordenar)
        assert abs(acc - A.max()) < 1e-12
        res[ordenar] = (acc, est["nodos_evaluados"], est["hojas_visitadas"])
    return res


if __name__ == "__main__":
    print("admisibilidad:", prueba_admisibilidad())
    print("optimalidad  :", prueba_optimalidad())
    total = sum(8 ** t for t in range(6))
    print("nodos totales del arbol (n=100,d=5,k=8):", total)
    for nombre, f, kw in [
        ("peor caso", sim_peor_caso, {"seed": 0}),
        ("mejor caso", sim_mejor_caso, {"seed": 0}),
    ] + [(f"realista seed={s}", sim_separable, {"seed": s, "q_lo": 0.3, "q_hi": 0.9, "q_limpia": 0.25})
         for s in range(8)]:
        r = tamano_real(nombre, f, **kw)
        print(f"{nombre:18s} ordenado: acc={r[True][0]:.2f} nodos={r[True][1]:6d} hojas={r[True][2]:5d} | "
              f"sin ordenar: nodos={r[False][1]:6d} hojas={r[False][2]:5d}")
