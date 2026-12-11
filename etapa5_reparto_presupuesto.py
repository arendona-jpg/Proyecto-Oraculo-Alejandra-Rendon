"""
Etapa 5 - Reparto del presupuesto de consultas B (Algoritmo 4): uniforme vs adaptativo.
(+ variante de Coordinate Search: inicio aleatorio vs mejor de un sorteo, a igual presupuesto)

Requiere en la misma carpeta: etapa2_backtracking.py, etapa3_successive_halving.py, etapa4_coordinate_search.py

Contenido
  1. reparto_uniforme(...)      m instancias a cada una de min(|C|, B//m) configs elegidas al azar
  2. reparto_adaptativo(...)    plan de presupuesto + Successive Halving (Etapa 3)
  3. cs_multiinicio(...)        Coordinate Search con reinicios, con tope de presupuesto B
  4. perfil_adaptativo(...)     donde gasta sus consultas el esquema adaptativo
  5. experimentos (simulador)   SOLO verificacion / ilustracion, no son los resultados finales
"""
import math
import random
import json
import sys
import os
import numpy as np

from etapa2_backtracking import sim_separable
from etapa3_successive_halving import (successive_halving, plan_presupuesto, consultas_teoricas,
                                        tamanos_ronda, matriz_v, OraculoSimulado)
from etapa4_coordinate_search import coordinate_search, _idx


# ----------------------------------------------------------------------
# 1-2. LOS DOS ESQUEMAS DE REPARTO
# ----------------------------------------------------------------------
def reparto_uniforme(configs, evaluar, instancias, B, m, semilla=0, evaluar_lote=None):
    """Mismo numero m de instancias para cada config evaluada.
    Si B >= |C|*m se cubren todas (B = |C|*m exacto del enunciado); si no, se eligen al azar
    q = B//m configuraciones. Devuelve (config, consultas_gastadas) con gasto = q*m <= B."""
    rng = random.Random(semilla)
    configs = list(configs)
    q = min(len(configs), B // m)
    if q < 1:
        raise ValueError("B < m: no alcanza ni para una configuracion")
    elegidas = configs if q == len(configs) else rng.sample(configs, q)
    perm = list(instancias)
    rng.shuffle(perm)
    muestra = perm[:m]
    if evaluar_lote is not None:
        pun = list(evaluar_lote(elegidas, muestra))
    else:
        pun = [evaluar(c, muestra) for c in elegidas]
    desempate = [rng.random() for _ in elegidas]
    mejor = max(range(q), key=lambda i: (pun[i], desempate[i]))
    return elegidas[mejor], q * m


def reparto_adaptativo(configs, evaluar, instancias, B, n0=2, semilla=0):
    """Reparto progresivo: Successive Halving con tantos candidatos iniciales como el
    presupuesto permita (plan_presupuesto). Devuelve (config, consultas_teoricas, m0)."""
    configs = list(configs)
    m0, q = plan_presupuesto(B, len(configs), len(instancias), n0)
    cand = configs if m0 == len(configs) else random.Random(semilla + 777).sample(configs, m0)
    return successive_halving(cand, evaluar, instancias, n0=n0, semilla=semilla), q, m0


# ----------------------------------------------------------------------
# 3. COORDINATE SEARCH CON REINICIOS Y TOPE DE PRESUPUESTO
# ----------------------------------------------------------------------
class PresupuestoAgotado(Exception):
    pass


def cs_multiinicio(orc, n, d, k, B, m=100, sorteo=0, semilla=0, max_reinicios=60):
    """Reinicia Coordinate Search hasta gastar B consultas (el tope se hace cumplir ANTES de
    cada generacion). Inicio aleatorio, o (sorteo>0) la mejor de `sorteo` configs al azar.
    Devuelve la mejor config evaluada. La muestra es la misma en todos los reinicios (cache)."""
    rng = random.Random(semilla)
    mejor = [-1.0, None]
    muestra_fija = list(range(n))
    random.Random(0).shuffle(muestra_fija)
    muestra_fija = muestra_fija[:m]

    def ev(cfg, muestra):
        idx = _idx(cfg, k)
        nuevos = sum(1 for i in muestra if idx * n + i not in orc.vistos)
        if orc.consultas + nuevos > B:
            raise PresupuestoAgotado
        v = orc.evaluar(idx, muestra)
        if v > mejor[0]:
            mejor[0], mejor[1] = v, cfg
        return v

    try:
        for _ in range(max_reinicios):
            if sorteo > 0:
                cands = [tuple(rng.randrange(k) for _ in range(d)) for _ in range(sorteo)]
                ini = max(cands, key=lambda c: ev(c, muestra_fija))
            else:
                ini = tuple(rng.randrange(k) for _ in range(d))
            coordinate_search(ev, list(range(n)), d, k, m, semilla=0, inicial=ini)
    except PresupuestoAgotado:
        pass
    return mejor[1]


# ----------------------------------------------------------------------
# 4. DONDE GASTA EL ESQUEMA ADAPTATIVO
# ----------------------------------------------------------------------
def perfil_adaptativo(m0, n0, n):
    """Lista (ronda, |C_r|, n_r, consultas_nuevas, %del_total) con muestras anidadas."""
    filas = tamanos_ronda(m0, n0, n)
    total = consultas_teoricas(m0, n0, n)
    out, prev = [], 0
    for r, (s, nr) in enumerate(filas):
        nuevas = s * (nr - prev)
        out.append((r, s, nr, nuevas, nuevas / total))
        prev = nr
    return out


# ----------------------------------------------------------------------
# 5. EXPERIMENTOS EN SIMULADOR
# ----------------------------------------------------------------------
GRID_B = [5000, 20000, 50000, 100000, 247808]
MS_UNIF = [1, 2, 3, 4, 7, 8, 16, 24, 32, 48, 64, 100]
D, K, N, M_VAL = 5, 8, 100, 87


def _simular(s):
    g = sim_separable(N + M_VAL, D, K, s, 0.3, 0.9, 0.25)
    V = matriz_v(g, N + M_VAL, D, K)
    accB, accV = V[:, :N].mean(axis=1), V[:, N:].mean(axis=1)
    return V[:, :N], accB, accV


def _metricas(c, accB, accV, q):
    return (bool(accB[c] == accB.max()), float(accB.max() - accB[c]),
            float((accB > accB[c]).mean()), float(accV[c]), bool(accB[c] == 0), q)


def prueba_equivalencia_uniforme():
    """El modo por lotes (rapido) elige lo mismo que el modo generico (config a config)."""
    VB, accB, accV = _simular(0)
    orc = OraculoSimulado(VB)
    for B, m in [(5000, 2), (50000, 4), (247808, 7)]:
        a, qa = reparto_uniforme(range(K ** D), orc.evaluar, list(range(N)), B, m, semilla=3)
        b, qb = reparto_uniforme(range(K ** D), None, list(range(N)), B, m, semilla=3,
                                 evaluar_lote=lambda cs, mu: VB[np.array(cs)][:, mu].mean(axis=1))
        assert a == b and qa == qb <= B
    return True


def exp_uniforme(sims=20, semillas=3):
    res = {}
    for s in range(sims):
        VB, accB, accV = _simular(s)
        lote = lambda cs, mu: VB[np.array(cs)][:, mu].mean(axis=1)
        for B in GRID_B:
            for m in MS_UNIF:
                if B // m < 1:
                    continue
                for ss in range(semillas):
                    c, q = reparto_uniforme(range(K ** D), None, list(range(N)), B, m, ss, evaluar_lote=lote)
                    assert q <= B
                    res.setdefault(f"U{m}|{B}", []).append(_metricas(c, accB, accV, q))
    return res


def exp_adaptativo(sims=20, semillas=3):
    res = {}
    for s in range(sims):
        VB, accB, accV = _simular(s)
        for B in GRID_B:
            for ss in range(semillas):
                orc = OraculoSimulado(VB)
                c, qteo, m0 = reparto_adaptativo(range(K ** D), orc.evaluar, list(range(N)), B, 2, ss)
                assert orc.consultas == qteo <= B
                res.setdefault(f"SH|{B}", []).append(_metricas(c, accB, accV, orc.consultas))
    return res


def exp_cs(sims=20, semillas=3):
    res = {}
    for s in range(sims):
        VB, accB, accV = _simular(s)
        for B in GRID_B:
            for nombre, sorteo in (("CSa", 0), ("CSs", 20)):
                for ss in range(semillas):
                    orc = OraculoSimulado(VB)
                    c = cs_multiinicio(orc, N, D, K, B, 100, sorteo, semilla=ss)
                    assert orc.consultas <= B
                    res.setdefault(f"{nombre}|{B}", []).append(_metricas(_idx(c, K), accB, accV, orc.consultas))
    return res


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else "todo"
    if modo in ("test", "todo"):
        print("equivalencia uniforme lote/generico:", prueba_equivalencia_uniforme())
    for nombre, f in (("uniforme", exp_uniforme), ("adaptativo", exp_adaptativo), ("cs", exp_cs)):
        if modo in (nombre, "todo"):
            r = f()
            json.dump(r, open(os.path.join(os.environ.get("ORACULO_TMP", "."), f"res_{nombre}.json"), "w"))
            print("guardado", nombre, len(r))
