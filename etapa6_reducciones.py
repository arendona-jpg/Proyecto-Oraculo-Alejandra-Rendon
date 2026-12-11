"""
Etapa 6 - Reducciones para la NP-dureza (verificacion computacional de las construcciones).

MODELO "MAX-CONFIG" (forma de universo)
  Entrada: universo U de reglas, d ranuras con K opciones cada una, A[j][o] subconjunto de U
           (reglas que satisface la opcion o de la ranura j) e instancias R[i] subconjunto de U.
  Configuracion: c en [K]^d.   Instancia i correcta  <=>  R[i] contenido en union_j A[j][c_j]
  (todo o nada: TODAS las reglas de la instancia deben quedar cubiertas).
  Valor(c) = numero de instancias correctas.   Objetivo: maximizar.

Reducciones:
  (1) Maximum Coverage -> MAX-CONFIG      (instancias con UNA sola regla)
  (2) Max-Cut          -> MAX-CONFIG      (K = 2, cada ranura cubre solo sus reglas: modelo separable S)
Cadena de dureza de la fuente:  Vertex Cover -> Set Cover -> Maximum Coverage.
"""
import itertools
import random
import time


# ----------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------
def valor(inst, c):
    cubierto = set()
    for j, o in enumerate(c):
        cubierto |= inst["A"][j][o]
    return sum(1 for r in inst["R"] if r <= cubierto)


def optimo(inst):
    return max(valor(inst, c) for c in itertools.product(range(inst["K"]), repeat=inst["d"]))


def tamano(inst):
    """Tamano de la codificacion: numero de elementos almacenados."""
    return (inst["d"] + inst["K"] + sum(len(s) for fila in inst["A"] for s in fila)
            + sum(len(r) for r in inst["R"]) + len(inst["R"]))


# ----------------------------------------------------------------------
# Reduccion 1: Maximum Coverage -> MAX-CONFIG
# ----------------------------------------------------------------------
def mc_a_maxconfig(N, S, k):
    """MC: universo {0..N-1}, familia S (lista de frozensets), entero k>=1.
    d = min(k, |S|) ranuras; K = |S| opciones; la opcion o de CUALQUIER ranura cubre S[o];
    una instancia por elemento con la unica regla {e}."""
    M = len(S)
    d = min(k, M)
    return dict(U=N, d=d, K=M,
                A=[[S[o] for o in range(M)] for _ in range(d)],
                R=[frozenset([e]) for e in range(N)])


def cobertura_mc(S, indices):
    u = set()
    for o in indices:
        u |= S[o]
    return len(u)


# ----------------------------------------------------------------------
# Reduccion 2: Max-Cut -> MAX-CONFIG
# ----------------------------------------------------------------------
def maxcut_a_maxconfig(nv, aristas):
    """Grafo con vertices 0..nv-1. Regla (v,b) = 2v+b ('x_v = b').
    Ranura v, opcion b cubre {2v+b}. Por arista (u,v): dos instancias
    {(u,1),(v,0)} y {(u,0),(v,1)}."""
    A = [[frozenset([2 * v + b]) for b in (0, 1)] for v in range(nv)]
    R = []
    for (u, v) in aristas:
        R.append(frozenset([2 * u + 1, 2 * v + 0]))
        R.append(frozenset([2 * u + 0, 2 * v + 1]))
    return dict(U=2 * nv, d=nv, K=2, A=A, R=R)


def corte(aristas, c):
    return sum(1 for (u, v) in aristas if c[u] != c[v])


# ----------------------------------------------------------------------
# Cadena de la fuente: Vertex Cover -> Set Cover -> Maximum Coverage
# ----------------------------------------------------------------------
def vc_a_mc(nv, aristas, k):
    """Universo = aristas; S_v = aristas incidentes en v; t = |aristas| (cubrirlas todas)."""
    S = [frozenset(i for i, (a, b) in enumerate(aristas) if v in (a, b)) for v in range(nv)]
    return len(aristas), S, k, len(aristas)


# ----------------------------------------------------------------------
# PRUEBAS
# ----------------------------------------------------------------------
def prueba_mc(ensayos=300):
    rng = random.Random(7)
    for _ in range(ensayos):
        N = rng.randint(3, 8); M = rng.randint(2, 6); k = rng.randint(1, 5)
        S = [frozenset(e for e in range(N) if rng.random() < 0.4) for _ in range(M)]
        inst = mc_a_maxconfig(N, S, k)
        # (a) PRESERVACION DE VALORES: para TODA config, valor = cobertura de la familia que codifica
        for c in itertools.product(range(inst["K"]), repeat=inst["d"]):
            assert valor(inst, c) == cobertura_mc(S, set(c))
        # (b) optimos iguales: max sobre familias de a lo sumo k subconjuntos
        mejor_mc = max(cobertura_mc(S, fam) for r in range(0, min(k, M) + 1)
                       for fam in itertools.combinations(range(M), r))
        assert optimo(inst) == mejor_mc
        # (c) equivalencia de decision para todo umbral t
        for t in range(0, N + 1):
            assert (optimo(inst) >= t) == (mejor_mc >= t)
        # (d) correspondencia inversa: toda familia de <=k subconjuntos se realiza como config
        for r in range(1, min(k, M) + 1):
            for fam in itertools.combinations(range(M), r):
                c = list(fam) + [fam[0]] * (inst["d"] - r)       # relleno con repetidos
                assert valor(inst, tuple(c)) == cobertura_mc(S, fam)
    return True


def prueba_maxcut(ensayos=300):
    rng = random.Random(11)
    for _ in range(ensayos):
        nv = rng.randint(2, 8)
        todas = list(itertools.combinations(range(nv), 2))
        aristas = [e for e in todas if rng.random() < 0.5] or [todas[0]]
        inst = maxcut_a_maxconfig(nv, aristas)
        for c in itertools.product((0, 1), repeat=nv):
            assert valor(inst, c) == corte(aristas, c)           # valor = tamano del corte
        assert optimo(inst) == max(corte(aristas, c) for c in itertools.product((0, 1), repeat=nv))
    return True


def prueba_cadena_vc(ensayos=200):
    rng = random.Random(5)
    for _ in range(ensayos):
        nv = rng.randint(3, 7)
        todas = list(itertools.combinations(range(nv), 2))
        aristas = [e for e in todas if rng.random() < 0.5] or [todas[0]]
        for k in range(1, nv + 1):
            N, S, kk, t = vc_a_mc(nv, aristas, k)
            hay_vc = any(all(a in X or b in X for a, b in aristas)
                         for r in range(0, k + 1) for X in map(set, itertools.combinations(range(nv), r)))
            inst = mc_a_maxconfig(N, S, kk)
            assert hay_vc == (optimo(inst) >= t)
    return True


def prueba_tiempo_polinomial():
    """El tamano de la salida crece polinomialmente (cota explicita) con el de la entrada."""
    rng = random.Random(3)
    filas = []
    for N, M, k in [(50, 20, 5), (100, 40, 10), (200, 80, 20), (400, 160, 40)]:
        S = [frozenset(e for e in range(N) if rng.random() < 0.2) for _ in range(M)]
        ent = N + M + sum(len(s) for s in S) + k
        t0 = time.perf_counter()
        inst = mc_a_maxconfig(N, S, k)
        dt = time.perf_counter() - t0
        sal = tamano(inst)
        assert sal <= (k + 2) * ent                              # cota explicita O(k * |entrada|)
        filas.append((N, M, k, ent, sal, dt))
    return filas


def prueba_cota_consultas(ensayos=200):
    """Adversario: sobre una tabla de ceros, para toda estrategia que consulte < (|C|-1)*n pares,
    existe una tabla consistente donde su respuesta no es optima (ver Proposicion 5)."""
    rng = random.Random(2)
    for _ in range(ensayos):
        C, n = rng.randint(3, 6), rng.randint(1, 4)
        pares = [(c, i) for c in range(C) for i in range(n)]
        consultados = set(rng.sample(pares, rng.randint(0, (C - 1) * n - 1)))
        for resp in range(C):                                    # cualquier config que se responda
            no_consultados_otras = [(c, i) for (c, i) in pares if c != resp and (c, i) not in consultados]
            assert no_consultados_otras, "debe existir un par sin consultar fuera de la respuesta"
    return True


if __name__ == "__main__":
    print("Max. Coverage -> MAX-CONFIG (valores, optimos, decision, inversa):", prueba_mc())
    print("Max-Cut       -> MAX-CONFIG (valor = tamano del corte)            :", prueba_maxcut())
    print("Vertex Cover  -> Set Cover -> MC -> MAX-CONFIG                    :", prueba_cadena_vc())
    print("Tamano de salida vs entrada (cota (k+2)*|entrada|):")
    for N, M, k, ent, sal, dt in prueba_tiempo_polinomial():
        print(f"   N={N:4d} M={M:4d} k={k:3d} | entrada={ent:6d} salida={sal:7d} | {dt*1000:7.2f} ms")
    print("Cota inferior de consultas (adversario)                           :", prueba_cota_consultas())
