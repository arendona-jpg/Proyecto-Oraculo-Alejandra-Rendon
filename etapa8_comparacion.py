"""
Etapa 8 - Comparacion final a igual presupuesto de consultas.

Criterio acordado: menor regret medio a igual presupuesto B (malla de la Etapa 5), con el regret
MAXIMO como medida de riesgo. 20 simuladores x 3 semillas por celda.

Dos simuladores (ambos reproducibles):
  S : modelo separable todo-o-nada de las Etapas 2-7.
  I : S + INTERACCIONES entre pares de ranuras (viola la hipotesis S; prueba de robustez).
      Cada instancia, con prob. 0.6, prohibe una fraccion 0.2 de las parejas de opciones de un par de ranuras.

Algoritmos (presupuesto B):
  U   uniforme (m fijado por la Etapa 5; ventaja para el uniforme: m ajustado en el modelo S)
  SH  Successive Halving adaptativo (plan_presupuesto, n0=2)
  CS  Coordinate Search con reinicios y tope B (m=100)
  VZ  voraz estandar (m = min(100, B//120)); usa lo que necesita, no todo B
  BP  backtracking con poda (solo modelo S; no depende de B; exacto bajo S)

Uso: python3 etapa8_comparacion.py S | I | analisis
"""
import sys
import os
import json
import random
import time
import numpy as np

from etapa2_backtracking import sim_separable, preparar_mascaras, backtracking_poda
from etapa3_successive_halving import OraculoSimulado, matriz_v
from etapa4_coordinate_search import _idx
from etapa5_reparto_presupuesto import (reparto_uniforme, reparto_adaptativo, cs_multiinicio, GRID_B)
from etapa7_experimentos import voraz_estandar, OraculoS

TMP = os.environ.get("ORACULO_TMP", ".")
SALIDA = os.environ.get("ORACULO_OUT", ".")
D, K, N, M_VAL = 5, 8, 100, 87
M_UNIF = {5000: 24, 20000: 32, 50000: 48, 100000: 64, 247808: 64}     # de la Etapa 5
ALGS = ["U", "SH", "CS", "VZ"]


# ----------------------------------------------------------------------
# Simulador con interacciones
# ----------------------------------------------------------------------
def sim_interaccion(n, d, k, seed, p_int=0.6, q2=0.2):
    g = sim_separable(n, d, k, seed, 0.3, 0.9, 0.25)
    rng = random.Random(seed + 9999)
    Fab = {(a, b): np.ones((n, k, k), dtype=np.uint8) for a in range(d) for b in range(a + 1, d)}
    for i in range(n):
        if rng.random() < p_int:
            a, b = sorted(rng.sample(range(d), 2))
            Fab[(a, b)][i] = np.array([[0 if rng.random() < q2 else 1 for _ in range(k)] for _ in range(k)],
                                      dtype=np.uint8)
    return g, Fab


def matriz_v_inter(g, Fab, n, d, k):
    V = np.zeros((k ** d, n), dtype=np.uint8)
    for i in range(n):
        t = np.array(g[i][0], dtype=np.uint8)
        for j in range(1, d):
            t = np.multiply.outer(t, np.array(g[i][j], dtype=np.uint8))
        for (a, b), F in Fab.items():
            if not F[i].all():
                forma = [1] * d
                forma[a] = forma[b] = k
                t = t * F[i].reshape(forma)
        V[:, i] = t.reshape(-1)
    return V


class OraculoGen(OraculoS):
    """OraculoS + interacciones en las evaluaciones PARCIALES (ranura ausente = no restringe)."""
    def __init__(self, V, G, k, Fab=None):
        super().__init__(V, G, k)
        self.Fab = Fab

    def evaluar(self, cfg, muestra):
        if (not isinstance(cfg, (int, np.integer))) and None in cfg and self.Fab is not None:
            t0 = time.perf_counter()
            m = len(muestra)
            self.llamadas += 1
            self.evals += m
            if m > self.parc.get(cfg, 0):
                self.parc[cfg] = m
            w = np.ones(m, dtype=np.uint8)
            pres = [(j, o) for j, o in enumerate(cfg) if o is not None]
            for j, o in pres:
                w &= self.G[muestra, j, o]
            for x in range(len(pres)):
                for y in range(x + 1, len(pres)):
                    (a, oa), (b, ob) = pres[x], pres[y]
                    w &= self.Fab[(a, b)][muestra, oa, ob]
            self.t_orc += time.perf_counter() - t0
            return w.mean()
        return super().evaluar(cfg, muestra)


def prueba_consistencia_parcial():
    """Con todas las ranuras presentes, la formula parcial coincide con la matriz V."""
    n, d, k = 30, 4, 5
    g, Fab = sim_interaccion(n, d, k, 3)
    V = matriz_v_inter(g, Fab, n, d, k)
    G = np.array(g, dtype=np.uint8)
    orc = OraculoGen(V, G, k, Fab)
    rng = random.Random(1)
    for _ in range(200):
        cfg = tuple(rng.randrange(k) for _ in range(d))
        w = np.ones(n, dtype=np.uint8)
        for j, o in enumerate(cfg):
            w &= G[:, j, o]
        for (a, b), F in Fab.items():
            w &= F[:, cfg[a], cfg[b]]
        assert np.array_equal(w, V[_idx(cfg, k)])
    return True


# ----------------------------------------------------------------------
# Experimento
# ----------------------------------------------------------------------
def construir(modelo, s):
    tot = N + M_VAL
    if modelo == "S":
        g = sim_separable(tot, D, K, s, 0.3, 0.9, 0.25)
        Fab = None
        V = matriz_v(g, tot, D, K)
    else:
        g, Fab = sim_interaccion(tot, D, K, s)
        V = matriz_v_inter(g, Fab, tot, D, K)
    G = np.array(g, dtype=np.uint8)
    Fb = None if Fab is None else {key: v[:N] for key, v in Fab.items()}
    return g, G, Fb, V[:, :N], V[:, N:]


def metricas(c, accB, accV, q):
    return [bool(accB[c] == accB.max()), float(accB.max() - accB[c]), float((accB > accB[c]).mean()),
            float(accV[c]), q]


def correr(modelo, sims=20, semillas=3):
    res = {}
    for s in range(sims):
        g, G, Fb, VB, VV = construir(modelo, s)
        accB, accV = VB.mean(axis=1), VV.mean(axis=1)
        lote = lambda cs, mu: VB[np.array(cs)][:, mu].mean(axis=1)
        if modelo == "S":                                           # BP: referencia exacta (no usa B)
            masks, comp = preparar_mascaras(g[:N], N, D, K)
            t0 = time.perf_counter()
            cfg, _, est = backtracking_poda(masks, comp, N, D, K, True)
            res.setdefault("BP|0", []).append(metricas(_idx(cfg, K), accB, accV, 0) + [est["nodos_evaluados"]])
        for B in GRID_B:
            for ss in range(semillas):
                c, q = reparto_uniforme(range(K ** D), None, list(range(N)), B, M_UNIF[B], ss, evaluar_lote=lote)
                res.setdefault(f"U|{B}", []).append(metricas(c, accB, accV, q))
                orc = OraculoSimulado(VB)
                c, qt, m0 = reparto_adaptativo(range(K ** D), orc.evaluar, list(range(N)), B, 2, ss)
                assert orc.consultas <= B
                res.setdefault(f"SH|{B}", []).append(metricas(c, accB, accV, orc.consultas))
                orc = OraculoSimulado(VB)
                c = cs_multiinicio(orc, N, D, K, B, 100, 0, semilla=ss)
                assert orc.consultas <= B
                res.setdefault(f"CS|{B}", []).append(metricas(_idx(c, K), accB, accV, orc.consultas))
                mg = min(100, B // (K * D * (D + 1) // 2))
                orc = OraculoGen(VB, G[:N], K, Fb)
                cfg, _ = voraz_estandar(orc.evaluar, list(range(N)), D, K, mg, semilla=ss)
                assert orc.consultas <= B
                res.setdefault(f"VZ|{B}", []).append(metricas(_idx(cfg, K), accB, accV, orc.consultas))
        print(f"  simulador {s} listo", flush=True)
    json.dump(res, open(f"{TMP}/res8_{modelo}.json", "w"))
    return res


# ----------------------------------------------------------------------
# Analisis
# ----------------------------------------------------------------------
NOM = {"U": "Uniforme (m ajustado)", "SH": "Successive Halving", "CS": "Coord. Search + reinicios",
       "VZ": "Voraz estandar", "BP": "Backtracking (exacto en S)"}


def _por_sim(R, key, col, ss=3):
    a = np.array(R[key], dtype=float)[:, col]
    return a.reshape(-1, ss).mean(axis=1)


def resumen(R, alg, B):
    key = f"{alg}|{B}"
    a = np.array(R[key], dtype=float)
    reg = _por_sim(R, key, 1)
    return dict(reg=reg.mean(), se=reg.std(ddof=1) / np.sqrt(len(reg)), regmax=a[:, 1].max(),
                hit=a[:, 0].mean(), accV=a[:, 3].mean(), q=a[:, 4].mean())


def analisis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, modelo, titulo in zip(axs, ("S", "I"), ("Modelo S (separable)", "Modelo I (con interacciones)")):
        R = json.load(open(f"{TMP}/res8_{modelo}.json"))
        out.append(f"\n===== {titulo} =====")
        out.append("   B    | algoritmo                | regret medio ± EE | regret max | P(optimo) | Acc valid. | consultas")
        for B in GRID_B:
            for alg in ALGS:
                r = resumen(R, alg, B)
                out.append(f"{B:7d} | {NOM[alg]:24s} | {r['reg']:.4f} ± {r['se']:.4f}  | {r['regmax']:.3f}      | "
                           f"{r['hit']*100:5.1f}%    | {r['accV']:.3f}      | {r['q']:8.0f}")
            # mejor y comparaciones pareadas
            regs = {a: _por_sim(R, f"{a}|{B}", 1) for a in ALGS}
            mejor = min(ALGS, key=lambda a: regs[a].mean())
            for a in ALGS:
                if a != mejor:
                    d = regs[a] - regs[mejor]
                    out.append(f"          dif. pareada {NOM[a]} - {NOM[mejor]} = {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(20):.4f}"
                               f"  ({int((d > 0).sum())}/20 simuladores a favor de {mejor})")
            out.append("")
        if modelo == "S":
            a = np.array(R["BP|0"], dtype=float)
            out.append(f"BP (exacto bajo S): regret medio={a[:,1].mean():.4f}, nodos medios={a[:,5].mean():.0f} de 37449")
        for alg in ALGS:
            m = [resumen(R, alg, B)["reg"] for B in GRID_B]
            se = [resumen(R, alg, B)["se"] for B in GRID_B]
            ax.errorbar(GRID_B, m, yerr=se, marker="o", capsize=3, label=NOM[alg])
        ax.set_xscale("log"); ax.set_xlabel("presupuesto B (consultas)"); ax.set_title(titulo)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("regret medio ± error estandar (20 simuladores)")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{SALIDA}/fig8_regret_vs_presupuesto.png", dpi=130)
    return "\n".join(out)


if __name__ == "__main__":
    modo = sys.argv[1]
    if modo == "test":
        print("consistencia parcial/completa (modelo I):", prueba_consistencia_parcial())
    elif modo in ("S", "I"):
        correr(modo)
    elif modo == "analisis":
        print(analisis())
