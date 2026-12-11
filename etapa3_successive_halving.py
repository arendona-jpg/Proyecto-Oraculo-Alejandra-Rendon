"""
Etapa 3 - Divide y Venceras por rondas: Successive Halving (Algoritmo 2).

Contenido
  1. successive_halving(...)      -> el algoritmo (generico: recibe una funcion `evaluar`)
  2. consultas_teoricas(...)      -> formulas exactas de costo (con tope n y cache anidado)
  3. plan_presupuesto(...)        -> reparto progresivo del presupuesto B
  4. Simulador + pruebas          -> SOLO verificacion (no son los experimentos finales)

Uso con el oraculo real (celda 4):
    evaluar = lambda cfg, muestra: oraculo.evaluar(cfg, muestra, semilla=1).precision
    mejor = successive_halving(configs, evaluar, busqueda, n0=2, semilla=0)
  * `muestra` es una lista de instancias de `busqueda`; las muestras de rondas
    sucesivas estan ANIDADAS (prefijos de una misma permutacion), asi el cache del
    oraculo reutiliza lo ya generado y cada ronda solo paga las instancias nuevas.
  * Use SIEMPRE la misma `semilla` del oraculo: cambiarla invalida el cache.
"""
import math
import random
import numpy as np


# ----------------------------------------------------------------------
# 1. ALGORITMO
# ----------------------------------------------------------------------
def successive_halving(configs, evaluar, instancias, n0=2, semilla=0, historial=None):
    """configs   : lista de candidatos (cualquier objeto que `evaluar` entienda)
       evaluar   : f(config, muestra) -> precision media sobre `muestra`
       instancias: instancias de BUSQUEDA (nunca las de validacion)
       n0        : instancias por candidato en la ronda 0
       historial : lista opcional; se le agregan los sobrevivientes de cada ronda
    Ronda r: n_r = min(n0*2^r, n); se conserva la mitad (techo) mejor puntuada;
    los empates se rompen al azar (semilla fija -> reproducible)."""
    rng = random.Random(semilla)
    perm = list(instancias)
    rng.shuffle(perm)                       # permutacion comun -> muestras anidadas
    n = len(perm)
    cand = list(configs)
    r = 0
    while len(cand) > 1:
        nr = min(n0 * 2 ** r, n)
        muestra = perm[:nr]
        puntajes = [(evaluar(c, muestra), rng.random(), c) for c in cand]
        puntajes.sort(key=lambda x: (-x[0], x[1]))     # mayor precision; empate al azar
        cand = [c for _, _, c in puntajes[: math.ceil(len(cand) / 2)]]
        if historial is not None:
            historial.append(list(cand))
        r += 1
    return cand[0]


# ----------------------------------------------------------------------
# 2. COSTO TEORICO EXACTO
# ----------------------------------------------------------------------
def tamanos_ronda(m0, n0, n):
    """(|C_r|, n_r) para cada ronda r = 0..R-1, con |C_{r+1}| = ceil(|C_r|/2)."""
    filas, s, r = [], m0, 0
    while s > 1:
        filas.append((s, min(n0 * 2 ** r, n)))
        s = math.ceil(s / 2)
        r += 1
    return filas


def evaluaciones(m0, n0, n):
    """Costo SIN reutilizar mediciones: sum_r |C_r| * n_r (es el T de las instrucciones)."""
    return sum(s * nr for s, nr in tamanos_ronda(m0, n0, n))


def consultas_teoricas(m0, n0, n):
    """Generaciones UNICAS con muestras anidadas + cache: un candidato eliminado en la
    ronda r cuesta n_r en total, y el ganador cuesta n_{R-1}."""
    filas = tamanos_ronda(m0, n0, n)
    total = 0
    for idx, (s, nr) in enumerate(filas):
        s_sig = filas[idx + 1][0] if idx + 1 < len(filas) else 1
        total += (s - s_sig) * nr
    return total + (filas[-1][1] if filas else 0)


# ----------------------------------------------------------------------
# 3. REPARTO PROGRESIVO DEL PRESUPUESTO
# ----------------------------------------------------------------------
def plan_presupuesto(B, C, n, n0=2):
    """Mayor numero de candidatos iniciales m0 (potencia de 2 <= |C|) cuyo costo
    anidado cabe en B. Si B < consultas_teoricas(|C|,...) hay que muestrear m0
    configuraciones al azar de C (cobertura parcial del espacio)."""
    m0 = 2 ** int(math.floor(math.log2(C)))
    while m0 >= 2:
        q = consultas_teoricas(m0, n0, n)
        if q <= B:
            return m0, q
        m0 //= 2
    raise ValueError("Presupuesto insuficiente incluso para 2 candidatos")


# ----------------------------------------------------------------------
# 4. SIMULADOR Y PRUEBAS (solo verificacion)
# ----------------------------------------------------------------------
def matriz_v(g, n, d, k):
    """V[c, i] = prod_j g[i][j][c_j]  (modelo separable). c indexa C en orden C-lexicografico."""
    V = np.zeros((k ** d, n), dtype=np.uint8)
    for i in range(n):
        t = np.array(g[i][0], dtype=np.uint8)
        for j in range(1, d):
            t = np.multiply.outer(t, np.array(g[i][j], dtype=np.uint8))
        V[:, i] = t.reshape(-1)
    return V


class OraculoSimulado:
    """Imita el cache del oraculo real: cuenta generaciones unicas (config, instancia)."""
    def __init__(self, V):
        self.V, self.vistos = V, set()
        self.n = V.shape[1]

    def evaluar(self, c, muestra):
        for i in muestra:
            self.vistos.add(c * self.n + i)
        return self.V[c, muestra].mean()

    @property
    def consultas(self):
        return len(self.vistos)


def _contar_evaluaciones(m0, n0, n, semilla=0):
    """Cuenta llamadas*tamano de muestra (sin cache) ejecutando el algoritmo."""
    cuenta = [0]
    rng = np.random.default_rng(semilla)
    def ev(c, muestra):
        cuenta[0] += len(muestra)
        return rng.random()
    successive_halving(range(m0), ev, range(n), n0=n0, semilla=semilla)
    return cuenta[0]


def prueba_costos():
    # (a) tope inactivo: |C|=2^10, n0=2, n>=n0*2^(R-1)=1024  ->  T = |C| n0 log2|C|
    m0, n0, n = 1024, 2, 1024
    assert evaluaciones(m0, n0, n) == m0 * n0 * 10 == 20480
    assert _contar_evaluaciones(m0, n0, n) == 20480
    # (b) repositorio: |C|=32768, n=100, n0=2 (tope activo desde la ronda 6)
    m0, n0, n = 32768, 2, 100
    assert evaluaciones(m0, n0, n) == 495416
    assert consultas_teoricas(m0, n0, n) == 247808
    assert _contar_evaluaciones(m0, n0, n) == 495416
    # (c) cota: T <= |C| n0 (r*+2), r* = ceil(log2(n/n0))
    rstar = math.ceil(math.log2(n / n0))
    assert 495416 <= m0 * n0 * (rstar + 2)
    # (d) formula cerrada con tope: |C| n0 r* + 2 n |C| / 2^r* - 2n
    assert m0 * n0 * rstar + 2 * n * m0 // 2 ** rstar - 2 * n == 495416
    return True


def prueba_consultas_con_cache():
    """El contador de generaciones unicas coincide con la formula anidada."""
    d, k, n = 5, 8, 100
    from etapa2_backtracking import sim_separable
    g = sim_separable(n, d, k, 0, 0.3, 0.9, 0.25)
    V = matriz_v(g, n, d, k)
    orc = OraculoSimulado(V)
    successive_halving(range(k ** d), orc.evaluar, list(range(n)), n0=2, semilla=0)
    assert orc.consultas == consultas_teoricas(k ** d, 2, n) == 247808, orc.consultas
    return orc.consultas


def experimento_calidad(sims=20, sh_semillas=3, n=100, m=87, d=5, k=8):
    from etapa2_backtracking import sim_separable
    resumen = []
    superv = np.zeros(15)           # fraccion de corridas donde sobrevive alguna config optima
    corridas = 0
    for s in range(sims):
        g = sim_separable(n + m, d, k, s, 0.3, 0.9, 0.25)
        V = matriz_v(g, n + m, d, k)
        accB = V[:, :n].mean(axis=1)
        accV = V[:, n:].mean(axis=1)
        optimos = set(np.flatnonzero(accB == accB.max()).tolist())
        for ss in range(sh_semillas):
            orc = OraculoSimulado(V[:, :n])
            hist = []
            c = successive_halving(range(k ** d), orc.evaluar, list(range(n)), n0=2,
                                   semilla=ss, historial=hist)
            for r, surv in enumerate(hist):
                superv[r] += any(x in optimos for x in surv)
            corridas += 1
            resumen.append(dict(
                hit=c in optimos, regret=accB.max() - accB[c], accB=accB[c],
                accV=accV[c], accV_opt=accV[list(optimos)[0]], q=orc.consultas,
                cero=float((accB == 0).mean()), media=float(accB.mean())))
    return resumen, superv / corridas


if __name__ == "__main__":
    print("costos teoricos verificados:", prueba_costos())
    print("consultas unicas con cache  :", prueba_consultas_con_cache(), "(= formula anidada)")
    res, superv = experimento_calidad()
    f = lambda key: np.array([x[key] for x in res], dtype=float)
    print(f"\nCorridas: {len(res)}  (20 simuladores x 3 semillas de SH)")
    print(f"Realismo del simulador: precision media de una config al azar = {f('media').mean():.3f}; "
          f"fraccion de configs con Acc=0 = {f('cero').mean():.2f}")
    print(f"Consultas unicas: min={f('q').min():.0f} max={f('q').max():.0f}  (exhaustivo = 3276800)")
    print(f"Acierta un optimo exacto (sobre busqueda): {f('hit').mean():.1%}")
    print(f"Regret medio sobre busqueda: {f('regret').mean():.4f}  max={f('regret').max():.3f}")
    print(f"Acc busqueda de la elegida: {f('accB').mean():.3f} | Acc validacion elegida: {f('accV').mean():.3f} "
          f"| Acc validacion del optimo de busqueda: {f('accV_opt').mean():.3f}")
    print("P(sobrevive algun optimo) tras ronda r =", " ".join(f"{p:.2f}" for p in superv))
