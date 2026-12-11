"""
Etapa 7 - Experimentacion con instancias sinteticas de tamano creciente.

Requiere en la misma carpeta: etapa2_backtracking, etapa3_successive_halving, etapa4_coordinate_search.

Contenido
  1. voraz_estandar(...)        Algoritmo aproximado (voraz estandar sobre pares ranura-opcion)
  2. Oraculos simulados         modelo S (todo o nada, separable) y modelo de cobertura (unión)
  3. Experimento A              tamano |C| creciente (d = 2..6, k = 8, n = 100)
  4. Experimento B              tamano n creciente (n = 25..400, d = 5, k = 8)
  5. Experimento C              verificacion de la garantia del voraz (modelo de cobertura)
  6. Graficas y tablas

Uso:  python3 etapa7_experimentos.py expA | expB | expC | graficas
TODO es SIMULADOR: el tiempo medido es el del algoritmo + una consulta simulada (tabla). El tiempo de
inferencia del LLM real NO esta medido; ver `medir_inferencia_colab` (resultados PENDIENTES).
"""
import sys
import os
import json
import math
import random
import time
import itertools
import numpy as np

from etapa2_backtracking import (sim_separable, sim_peor_caso, preparar_mascaras, backtracking_poda)
from etapa3_successive_halving import (successive_halving, matriz_v, evaluaciones, consultas_teoricas)
from etapa4_coordinate_search import coordinate_search, _idx

SALIDA = os.environ.get("ORACULO_OUT", ".")   # donde se guardan figuras y CSV
TMP = os.environ.get("ORACULO_TMP", ".")      # donde se guardan resultados intermedios (JSON)


# ----------------------------------------------------------------------
# 1. ALGORITMO APROXIMADO: VORAZ ESTANDAR
# ----------------------------------------------------------------------
def voraz_estandar(evaluar, instancias, d, k, m=None, semilla=0):
    """Voraz estandar: en cada una de las d rondas se evalua, para cada ranura aun vacia y cada
    opcion, la configuracion PARCIAL (ranuras no elegidas = ausentes -> None) y se fija el par
    (ranura, opcion) de mayor valor (= mayor ganancia marginal). Empates: menor (ranura, opcion).
    Evaluaciones: k * d(d+1)/2.  Garantia (solo si la precision es monotona y submodular, p.ej.
    modelo de cobertura): 1/2 con listas distintas por ranura (Fisher-Nemhauser-Wolsey 1978);
    1-1/e si las ranuras comparten la lista de opciones (Nemhauser-Wolsey-Fisher 1978)."""
    rng = random.Random(semilla)
    perm = list(instancias)
    rng.shuffle(perm)
    muestra = perm if m is None else perm[:m]
    cfg = [None] * d
    for _ in range(d):
        mejor = None
        for j in range(d):
            if cfg[j] is not None:
                continue
            for o in range(k):
                prueba = tuple(cfg[:j] + [o] + cfg[j + 1:])
                v = evaluar(prueba, muestra)
                if mejor is None or v > mejor[0]:
                    mejor = (v, j, o)
        cfg[mejor[1]] = mejor[2]
    return tuple(cfg), mejor[0]


def medir_inferencia_colab(oraculo, config_ejemplo, instancias, repeticiones=3):
    """(PARA COLAB) Mide segundos por generacion NUEVA del LLM real, para estimar
    t_total ~= t_algoritmo + Q * t_gen. Usa len(oraculo.cache) para contar generaciones nuevas.
    Devuelve la lista de (generaciones_nuevas, segundos). RESULTADOS PENDIENTES (no medidos aqui)."""
    out = []
    for r in range(repeticiones):
        antes = len(oraculo.cache)
        t0 = time.perf_counter()
        oraculo.evaluar(config_ejemplo, instancias[r * 8:(r + 1) * 8], semilla=1)
        out.append((len(oraculo.cache) - antes, time.perf_counter() - t0))
    return out


# ----------------------------------------------------------------------
# 2. ORACULOS SIMULADOS (con contadores de consultas y tiempo)
# ----------------------------------------------------------------------
class OraculoS:
    """Modelo S: v_i(c) = prod_j g_ij(c_j). Una ranura AUSENTE (None) no restringe (g=1).
    Cuenta generaciones unicas (valido porque las muestras de una corrida son prefijos de una
    misma permutacion) y separa el tiempo dentro del oraculo del tiempo del algoritmo."""
    def __init__(self, V, G, k):
        self.V, self.G, self.k, self.n = V, G, k, V.shape[1]
        self.maxlen = np.zeros(V.shape[0], dtype=np.int64)
        self.parc = {}
        self.t_orc = 0.0
        self.llamadas = 0
        self.evals = 0

    def evaluar(self, cfg, muestra):
        t0 = time.perf_counter()
        m = len(muestra)
        self.llamadas += 1
        self.evals += m
        if isinstance(cfg, (int, np.integer)):
            idx = int(cfg)
        elif None not in cfg:
            idx = _idx(cfg, self.k)
        else:
            idx = None
        if idx is not None:
            if m > self.maxlen[idx]:
                self.maxlen[idx] = m
            v = self.V[idx, muestra].mean()
        else:
            if m > self.parc.get(cfg, 0):
                self.parc[cfg] = m
            w = np.ones(m, dtype=np.uint8)
            for j, o in enumerate(cfg):
                if o is not None:
                    w &= self.G[muestra, j, o]
            v = w.mean()
        self.t_orc += time.perf_counter() - t0
        return v

    @property
    def consultas(self):
        return int(self.maxlen.sum()) + sum(self.parc.values())


class OraculoCob:
    """Modelo de cobertura: instancia = elemento; correcta si ALGUNA opcion elegida lo cubre."""
    def __init__(self, G):                # G[j][o] : vector booleano sobre las n instancias
        self.G = G

    def evaluar(self, cfg, muestra):
        cub = np.zeros(len(muestra), dtype=bool)
        for j, o in enumerate(cfg):
            if o is not None:
                cub |= self.G[j][o][muestra]
        return cub.mean()


# ----------------------------------------------------------------------
# 3. EXPERIMENTOS A y B
# ----------------------------------------------------------------------
Q_PARAMS = dict(q_lo=0.3, q_hi=0.9, q_limpia=0.25)     # igual que las Etapas 2-5


def _instancia(n, d, k, seed):
    g = sim_separable(n, d, k, seed, Q_PARAMS["q_lo"], Q_PARAMS["q_hi"], Q_PARAMS["q_limpia"])
    G = np.array(g, dtype=np.uint8)                    # (n, d, k)
    V = matriz_v(g, n, d, k)                           # (k^d, n)
    return g, G, V


def _regret(V, idx):
    acc = V.mean(axis=1)
    return float(acc.max() - acc[idx]), bool(acc[idx] == acc.max())


def correr_tamano(n, d, k, seeds=5):
    C = k ** d
    filas = []
    for s in range(seeds):
        g, G, V = _instancia(n, d, k, s)
        base = dict(n=n, d=d, k=k, C=C, seed=s)
        # --- Backtracking con poda (modelo S) ---
        masks, comp = preparar_mascaras(g, n, d, k)
        t0 = time.perf_counter()
        cfg, acc, est = backtracking_poda(masks, comp, n, d, k, True)
        t = time.perf_counter() - t0
        reg, hit = _regret(V, _idx(cfg, k))
        filas.append({**base, "alg": "BP", "t_total": t, "t_orc": 0.0, "nodos": est["nodos_evaluados"],
                      "consultas": None, "evals": None, "regret": reg, "hit": hit})
        # --- Backtracking, instancia de peor caso (arbol completo) ---
        gw = sim_peor_caso(n, d, k, s)
        mw, cw = preparar_mascaras(gw, n, d, k)
        t0 = time.perf_counter()
        _, _, estw = backtracking_poda(mw, cw, n, d, k, True)
        filas.append({**base, "alg": "BPpeor", "t_total": time.perf_counter() - t0, "t_orc": 0.0,
                      "nodos": estw["nodos_evaluados"], "consultas": None, "evals": None,
                      "regret": 0.0, "hit": True})
        # --- Successive Halving ---
        orc = OraculoS(V, G, k)
        t0 = time.perf_counter()
        c = successive_halving(range(C), orc.evaluar, list(range(n)), n0=2, semilla=s)
        t = time.perf_counter() - t0
        assert orc.consultas == consultas_teoricas(C, 2, n) and orc.evals == evaluaciones(C, 2, n)
        reg, hit = _regret(V, c)
        filas.append({**base, "alg": "SH", "t_total": t, "t_orc": orc.t_orc, "nodos": None,
                      "consultas": orc.consultas, "evals": orc.evals, "regret": reg, "hit": hit})
        # --- Coordinate Search (m = n) ---
        orc = OraculoS(V, G, k)
        t0 = time.perf_counter()
        cfg, _, pas = coordinate_search(orc.evaluar, list(range(n)), d, k, n, semilla=s)
        t = time.perf_counter() - t0
        assert orc.llamadas == 1 + pas * d * (k - 1)
        reg, hit = _regret(V, _idx(cfg, k))
        filas.append({**base, "alg": "CS", "t_total": t, "t_orc": orc.t_orc, "nodos": None,
                      "consultas": orc.consultas, "evals": orc.evals, "regret": reg, "hit": hit,
                      "pasadas": pas})
        # --- Voraz estandar (modelo S: heuristica, sin garantia) ---
        orc = OraculoS(V, G, k)
        t0 = time.perf_counter()
        cfg, _ = voraz_estandar(orc.evaluar, list(range(n)), d, k, n, semilla=s)
        t = time.perf_counter() - t0
        assert orc.llamadas == k * d * (d + 1) // 2
        reg, hit = _regret(V, _idx(cfg, k))
        filas.append({**base, "alg": "VZ", "t_total": t, "t_orc": orc.t_orc, "nodos": None,
                      "consultas": orc.consultas, "evals": orc.evals, "regret": reg, "hit": hit})
        # --- Referencia exhaustiva (consultas = |C| * n) ---
        filas.append({**base, "alg": "EXH", "t_total": None, "t_orc": None, "nodos": None,
                      "consultas": C * n, "evals": C * n, "regret": 0.0, "hit": True})
    return filas


def exp(nombre, specs, seeds=5):
    todas = []
    for n, d, k in specs:
        t0 = time.time()
        todas += correr_tamano(n, d, k, seeds)
        print(f"  n={n} d={d} k={k} |C|={k**d}: {time.time()-t0:.1f}s", flush=True)
    json.dump(todas, open(f"{TMP}/res7_{nombre}.json", "w"))
    return todas


# ----------------------------------------------------------------------
# 4. EXPERIMENTO C: garantia del voraz en el modelo de cobertura
# ----------------------------------------------------------------------
def _cobertura_todas(G, d, k, n):
    cur = G[0]                                   # (k, n)
    for j in range(1, d):
        cur = cur[..., None, :] | G[j][(None,) * j + (slice(None), slice(None))]
    return cur.sum(axis=-1)                      # conteos para cada config


def experimento_cobertura(ensayos=300, n=100, k=8, d=5):
    rng = np.random.default_rng(2026)
    res = {"distinto": [], "compartido": []}
    for e in range(ensayos):
        dens = rng.uniform(0.02, 0.30, size=(d, k))
        G_dist = [[rng.random(n) < dens[j, o] for o in range(k)] for j in range(d)]
        G_comp = [[G_dist[0][o] for o in range(k)] for _ in range(d)]        # misma lista en todas
        for nombre, G in (("distinto", G_dist), ("compartido", G_comp)):
            Gn = np.array([[np.asarray(x) for x in fila] for fila in G])      # (d,k,n)
            opt = _cobertura_todas(Gn, d, k, n).max()
            cfg, v = voraz_estandar(OraculoCob(G).evaluar, list(range(n)), d, k, n, semilla=0)
            res[nombre].append(float(v * n / opt))
    return res


# ----------------------------------------------------------------------
# 5. GRAFICAS Y TABLAS
# ----------------------------------------------------------------------
NOMBRES = {"BP": "Backtracking (realista)", "BPpeor": "Backtracking (peor caso)",
           "SH": "Successive Halving", "CS": "Coordinate Search", "VZ": "Voraz estandar"}
COLORES = {"BP": "tab:blue", "BPpeor": "tab:cyan", "SH": "tab:orange", "CS": "tab:green", "VZ": "tab:red"}


def _agregar(filas, alg, xkey, campo, f=np.median):
    xs = sorted({r[xkey] for r in filas})
    ys = []
    for x in xs:
        v = [r[campo] for r in filas if r["alg"] == alg and r[xkey] == x and r[campo] is not None]
        ys.append(f(v) if v else np.nan)
    return np.array(xs, float), np.array(ys, float)


def pendiente(x, y):
    ok = ~np.isnan(y) & (y > 0)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def teorico(alg, d, n, k, filas_sz):
    """T(n) deducido (en operaciones) para cada algoritmo; filas_sz: filas de ese tamano."""
    C = k ** d
    if alg == "BPpeor":
        return n * (k ** (d + 1) - 1) // (k - 1) + n * d * k
    if alg == "SH":
        return evaluaciones(C, 2, n)
    if alg == "CS":
        I = np.mean([r["pasadas"] for r in filas_sz if r["alg"] == "CS"])
        return n * (1 + I * d * (k - 1))
    if alg == "VZ":
        return n * k * d * (d + 1) // 2
    return np.nan


def _rasgos(r):
    """(llamadas, evaluaciones-de-instancia) que el modelo de costo predice para una fila."""
    n, d, k, C = r["n"], r["d"], r["k"], r["C"]
    if r["alg"] == "SH":
        calls, s = 0, C
        while s > 1:
            calls += s
            s = math.ceil(s / 2)
        return calls, evaluaciones(C, 2, n)
    if r["alg"] == "CS":
        calls = 1 + r["pasadas"] * d * (k - 1)
        return calls, n * calls
    if r["alg"] == "VZ":
        calls = k * d * (d + 1) // 2
        return calls, n * calls
    return r["nodos"], r["nodos"] * n                      # BP / BPpeor


def ajustar_tiempo(filas, alg):
    """t ~= a*llamadas + b*evaluaciones (a,b >= 0), pooled sobre todos los tamanos."""
    F = [r for r in filas if r["alg"] == alg]
    X = np.array([_rasgos(r) for r in F], float)
    t = np.array([r["t_total"] for r in F], float)
    coef = np.linalg.lstsq(X, t, rcond=None)[0]
    if (coef < 0).any():                                   # refit con un solo termino
        mejores = []
        for j in range(2):
            cj = float(X[:, j] @ t / (X[:, j] @ X[:, j]))
            err = float(((t - cj * X[:, j]) ** 2).sum())
            mejores.append((err, j, cj))
        _, j, cj = min(mejores)
        coef = np.zeros(2); coef[j] = cj
    pred = X @ coef
    r2 = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    return coef, float(r2)


def graficas():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = json.load(open(f"{TMP}/res7_A.json"))
    B = json.load(open(f"{TMP}/res7_B.json"))
    ajustes = {}
    for alg in ("BPpeor", "BP", "SH", "CS", "VZ"):
        ajustes[alg] = ajustar_tiempo(A + B, alg)
    resumen = {}
    for nombre, filas, xkey, etiqueta in (("A", A, "C", "|C| = 8^d  (n = 100)"),
                                          ("B", B, "n", "n  (d = 5, |C| = 32768)")):
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        for alg in ("BPpeor", "BP", "SH", "CS", "VZ"):
            x, y = _agregar(filas, alg, xkey, "t_total")
            ax[0].plot(x, y, "o", color=COLORES[alg], label=NOMBRES[alg])
            coef, _ = ajustes[alg]
            pred = []
            for xv in x:
                sz = [r for r in filas if r[xkey] == xv and r["alg"] == alg]
                pred.append(np.median([np.dot(coef, _rasgos(r)) for r in sz]))
            ax[0].plot(x, pred, "--", color=COLORES[alg], alpha=0.8)
            resumen[(nombre, alg)] = pendiente(x, y)
        ax[0].set_xscale("log"); ax[0].set_yscale("log")
        ax[0].set_xlabel(etiqueta); ax[0].set_ylabel("tiempo del algoritmo (s, mediana de 5)")
        ax[0].set_title("Tiempo medido (puntos) y modelo a*llamadas+b*evaluaciones (guiones)")
        ax[0].legend(fontsize=8)
        for alg, col in (("SH", "tab:orange"), ("CS", "tab:green"), ("VZ", "tab:red"), ("EXH", "gray")):
            x, y = _agregar(filas, alg, xkey, "consultas")
            ax[1].plot(x, y, "o-", color=col, label={"EXH": "Exhaustivo |C|*n"}.get(alg, NOMBRES.get(alg)))
        ax[1].set_xscale("log"); ax[1].set_yscale("log")
        ax[1].set_xlabel(etiqueta); ax[1].set_ylabel("consultas unicas al oraculo")
        ax[1].set_title("Consultas (exactas, verificadas contra la formula)"); ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{SALIDA}/fig7_{nombre}_tiempo_consultas.png", dpi=130)
        plt.close(fig)
    return resumen, ajustes


def tablas():
    out = []
    for nombre, xkey in (("A", "C"), ("B", "n")):
        filas = json.load(open(f"{TMP}/res7_{nombre}.json"))
        xs = sorted({r[xkey] for r in filas})
        out.append(f"\n=== Experimento {nombre} (mediana sobre 5 simuladores) ===")
        out.append(f"{xkey:>8} | {'alg':6} | t_total(s)  t_orc(s) t_alg(s) | consultas |  nodos  | regret medio | P(optimo) | pasadas")
        for x in xs:
            for alg in ("BP", "BPpeor", "SH", "CS", "VZ"):
                r = [q for q in filas if q["alg"] == alg and q[xkey] == x]
                med = lambda c: np.median([q[c] for q in r if q[c] is not None]) if any(q[c] is not None for q in r) else float("nan")
                tt, to = med("t_total"), med("t_orc")
                pas = np.mean([q["pasadas"] for q in r]) if alg == "CS" else float("nan")
                out.append(f"{x:8d} | {alg:6} | {tt:9.4f} {to:9.4f} {tt-(0 if np.isnan(to) else to):9.4f} | "
                           f"{med('consultas'):9.0f} | {med('nodos'):7.0f} | {np.mean([q['regret'] for q in r]):.4f} | "
                           f"{np.mean([q['hit'] for q in r]):.2f} | {pas:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    modo = sys.argv[1]
    if modo == "expA":
        exp("A", [(100, d, 8) for d in (2, 3, 4, 5, 6)])
    elif modo == "expB":
        exp("B", [(n, 5, 8) for n in (25, 50, 100, 200, 400)])
    elif modo == "expC":
        r = experimento_cobertura()
        json.dump(r, open(f"{TMP}/res7_C.json", "w"))
        for nom, v in r.items():
            v = np.array(v)
            print(f"{nom:10s}: min={v.min():.3f}  media={v.mean():.3f}  P(optimo)={np.mean(v>=1-1e-12):.2f}")
    elif modo == "graficas":
        resumen, ajustes = graficas()
        print("Pendientes log-log del tiempo medido:")
        for k, v in resumen.items():
            print("  ", k, round(v, 2))
        print("Ajuste t = a*llamadas + b*evaluaciones (pooled, 50 puntos por algoritmo):")
        for alg, (coef, r2) in ajustes.items():
            print(f"   {alg:7s} a={coef[0]*1e6:8.3f} us/llamada  b={coef[1]*1e9:8.3f} ns/eval  R2={r2:.4f}")
        print(tablas())
        import csv
        filas = json.load(open(f"{TMP}/res7_A.json")) + json.load(open(f"{TMP}/res7_B.json"))
        cols = ["n", "d", "k", "C", "seed", "alg", "t_total", "t_orc", "nodos", "consultas", "evals", "regret", "hit", "pasadas"]
        with open(f"{SALIDA}/resultados7_filas.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(filas)
