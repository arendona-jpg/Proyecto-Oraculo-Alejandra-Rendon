"""
Etapa 4 - Busqueda local por descenso de coordenadas (Algoritmo 3).

Contenido
  1. coordinate_search(...)   -> el algoritmo (generico: recibe `evaluar`)
  2. cotas de costo           -> configs/consultas maximas para I pasadas
  3. Pruebas y experimentos   -> SOLO verificacion en simulador (requiere etapa2 y etapa3 en la misma carpeta)

Uso con el oraculo real (celda 4):
    evaluar = lambda cfg, muestra: oraculo.evaluar(
        dict(zip(RANURAS, cfg), temperatura=0.0), muestra, semilla=1).precision
    cfg, acc, pasadas = coordinate_search(evaluar, busqueda, d=5, k=8, m=30, semilla=0)
  * La muestra es FIJA durante toda la corrida (prefijo de una permutacion sembrada):
    asi las comparaciones son coherentes y el cache del oraculo evita repetir generaciones.
"""
import math
import random
import numpy as np


# ----------------------------------------------------------------------
# 1. ALGORITMO
# ----------------------------------------------------------------------
def coordinate_search(evaluar, instancias, d=5, k=8, m=None, semilla=0,
                      inicial=None, orden=None, max_pasadas=10, traza=None):
    """Descenso de coordenadas con mejora ESTRICTA.
    evaluar   : f(cfg_tupla, muestra) -> precision media sobre `muestra`
    instancias: instancias de BUSQUEDA
    m         : tamano de muestra por evaluacion (None -> todas)
    inicial   : configuracion de partida (None -> aleatoria con `semilla`)
    orden     : orden de las ranuras (None -> 0..d-1)
    max_pasadas: tope I de pasadas completas
    traza     : lista opcional; se le agrega el valor tras cada cambio
    Devuelve (config, precision_en_muestra, pasadas_realizadas)."""
    rng = random.Random(semilla)
    perm = list(instancias)
    rng.shuffle(perm)
    muestra = perm if m is None else perm[:m]
    c = list(inicial) if inicial is not None else [rng.randrange(k) for _ in range(d)]
    orden = list(range(d)) if orden is None else list(orden)
    actual = evaluar(tuple(c), muestra)
    if traza is not None:
        traza.append(actual)
    pasadas = 0
    for _ in range(max_pasadas):
        pasadas += 1
        hubo_cambio = False
        for j in orden:
            mejor_o, mejor_v = c[j], actual
            for o in range(k):                       # la linea de la ranura j
                if o == c[j]:
                    continue                         # la actual ya esta medida (cache)
                cand = c[:j] + [o] + c[j + 1:]
                v = evaluar(tuple(cand), muestra)
                if v > mejor_v:                      # solo mejora estricta
                    mejor_o, mejor_v = o, v
            if mejor_o != c[j]:
                c[j], actual, hubo_cambio = mejor_o, mejor_v, True
                if traza is not None:
                    traza.append(actual)
        if not hubo_cambio:                          # convergencia: pasada sin cambios
            break
    return tuple(c), actual, pasadas


# ----------------------------------------------------------------------
# 2. COSTOS
# ----------------------------------------------------------------------
def evaluaciones_por_pasada(d, k):
    """Sin cache: sum_i k_i = d*k. Con la actual ya medida: d*(k-1) nuevas."""
    return d * k, d * (k - 1)


def max_configs_distintas(I, d, k):
    """Cota: 1 inicial + I pasadas * d*(k-1) vecinos nuevos."""
    return 1 + I * d * (k - 1)


def max_consultas(I, d, k, m):
    return max_configs_distintas(I, d, k) * m


def cota_pasadas(m):
    """Cada cambio sube la precision >= 1/m y esta en [0,1] -> <= m cambios -> <= m+1 pasadas."""
    return m + 1


# ----------------------------------------------------------------------
# 3. PRUEBAS Y EXPERIMENTOS (simulador)
# ----------------------------------------------------------------------
def _idx(cfg, k):
    i = 0
    for x in cfg:
        i = i * k + x
    return i


def prueba_terminacion_y_optimo_local(sims=30, d=5, k=8, n=100):
    from etapa2_backtracking import sim_separable
    from etapa3_successive_halving import matriz_v, OraculoSimulado
    for s in range(sims):
        g = sim_separable(n, d, k, s, 0.3, 0.9, 0.25)
        V = matriz_v(g, n, d, k)
        for m in (10, 40, 100):
            orc = OraculoSimulado(V)
            tr = []
            ev = lambda cfg, muestra: orc.evaluar(_idx(cfg, k), muestra)
            cfg, val, pas = coordinate_search(ev, list(range(n)), d, k, m, semilla=s, traza=tr)
            assert all(b > a for a, b in zip(tr, tr[1:])), "valores no estrictamente crecientes"
            assert pas <= cota_pasadas(m)
            assert orc.consultas <= max_consultas(pas, d, k, m), (orc.consultas, pas)
            # optimo local por coordenadas sobre la muestra
            rng = random.Random(s); perm = list(range(n)); rng.shuffle(perm); mu = perm[:m]
            for j in range(d):
                for o in range(k):
                    v2 = V[_idx(cfg[:j] + (o,) + cfg[j + 1:], k), mu].mean()
                    assert v2 <= val + 1e-12
    return True


def prueba_separable_aditivo(d=5, k=8, ensayos=200):
    """Si f(c)=sum_j h_j(c_j) (independencia), CS halla el optimo global."""
    rng = random.Random(1)
    for t in range(ensayos):
        h = [[rng.random() for _ in range(k)] for _ in range(d)]
        f = lambda cfg, muestra: sum(h[j][cfg[j]] for j in range(d))
        cfg, val, pas = coordinate_search(f, list(range(10)), d, k, None, semilla=t)
        assert abs(val - sum(max(hj) for hj in h)) < 1e-12 and pas <= 2
    return True


def contraejemplo(d=5, k=8, q=30, r=60, n=100):
    """Instancias 'singleton' (correctas en UNA sola config, valido bajo la hipotesis S):
    q instancias solo en c_loc, r>q solo en c_glob. CS desde c_loc se queda en c_loc."""
    c_loc, c_glob = (0,) * d, (1,) * d           # distancia de Hamming d >= 2
    def f(cfg, muestra):
        return (q / n) if cfg == c_loc else ((r / n) if cfg == c_glob else 0.0)
    a, va, _ = coordinate_search(f, list(range(n)), d, k, None, inicial=c_loc)
    b, vb, _ = coordinate_search(f, list(range(n)), d, k, None, inicial=(0,) * (d - 1) + (3,))
    return a == c_loc and va == q / n and vb == q / n and r / n > va


def cs_exacto_todos(acc, d, k):
    """CS (m = n, exacto) desde TODAS las k^d configuraciones, vectorizado."""
    N = k ** d
    D = np.stack([(np.arange(N) // k ** (d - 1 - j)) % k for j in range(d)], axis=1)
    strides = [k ** (d - 1 - j) for j in range(d)]
    cur = np.arange(N)
    algo = True
    while algo:
        algo = False
        cambio_pasada = np.zeros(N, dtype=bool)
        for j in range(d):
            base = cur - D[:, j] * strides[j]
            linea = acc[base[:, None] + np.arange(k)[None, :] * strides[j]]
            mejor, arg = linea.max(axis=1), linea.argmax(axis=1)
            mejora = mejor > acc[cur]
            D[mejora, j] = arg[mejora]
            cur = base + D[:, j] * strides[j]
            cambio_pasada |= mejora
        algo = cambio_pasada.any()
    return cur


def experimento_exacto(sims=20, d=5, k=8, n=100):
    from etapa2_backtracking import sim_separable
    from etapa3_successive_halving import matriz_v
    out = []
    for s in range(sims):
        g = sim_separable(n, d, k, s, 0.3, 0.9, 0.25)
        V = matriz_v(g, n, d, k)
        acc = V.mean(axis=1)
        fin = cs_exacto_todos(acc, d, k)
        opt = acc.max()
        locales = np.unique(fin[acc[fin] > 0])
        out.append(dict(basin=float((acc[fin] == opt).mean()),
                        cero=float((acc[fin] == 0).mean()),
                        ratio=float(acc[fin].mean() / opt),
                        n_locales=len(locales), opt=float(opt)))
    return out


def experimento_muestreado(sims=20, starts=50, ms=(10, 30, 100), d=5, k=8, n=100):
    from etapa2_backtracking import sim_separable
    from etapa3_successive_halving import matriz_v, OraculoSimulado
    res = {m: [] for m in ms}
    for s in range(sims):
        g = sim_separable(n, d, k, s, 0.3, 0.9, 0.25)
        V = matriz_v(g, n, d, k)
        acc = V.mean(axis=1)
        opt = acc.max()
        for m in ms:
            for st in range(starts):
                orc = OraculoSimulado(V)
                ev = lambda cfg, muestra: orc.evaluar(_idx(cfg, k), muestra)
                cfg, _, pas = coordinate_search(ev, list(range(n)), d, k, m, semilla=1000 * s + st)
                a = acc[_idx(cfg, k)]
                res[m].append((a == opt, opt - a, a == 0, pas, orc.consultas))
    return res


if __name__ == "__main__":
    print("terminacion/optimo local/cotas :", prueba_terminacion_y_optimo_local())
    print("separable aditivo -> optimo     :", prueba_separable_aditivo())
    print("contraejemplo (sin razon const.):", contraejemplo())
    print("cota teorica consultas (I=3,m=100):", max_consultas(3, 5, 8, 100))

    ex = experimento_exacto()
    f = lambda key: np.array([x[key] for x in ex])
    print("\n[Exacto, m=100, desde las 32768 configuraciones iniciales; 20 simuladores]")
    print(f"  P(llega al optimo global) = {f('basin').mean():.2%}  (min {f('basin').min():.2%}, max {f('basin').max():.2%})")
    print(f"  P(termina con Acc=0)      = {f('cero').mean():.2%}")
    print(f"  Acc final media / optimo  = {f('ratio').mean():.2f}")
    print(f"  optimos locales distintos con Acc>0: media {f('n_locales').mean():.0f}  (min {f('n_locales').min():.0f}, max {f('n_locales').max():.0f})")

    rs = experimento_muestreado()
    print("\n[Muestreado: 20 simuladores x 50 inicios aleatorios por tamano de muestra m]")
    for m, lst in rs.items():
        a = np.array(lst, dtype=float)
        print(f"  m={m:3d}: acierta optimo {a[:,0].mean():6.1%} | regret medio {a[:,1].mean():.4f} | "
              f"termina en 0: {a[:,2].mean():6.1%} | pasadas {a[:,3].mean():.2f} (max {a[:,3].max():.0f}) | "
              f"consultas {a[:,4].mean():7.0f} (max {a[:,4].max():.0f})")
