

"""
main.py
=======
Interfata principala pentru rezolvarea problemelor de Programare Liniara
prin Algoritmul Simplex Primal (ASP) cu metoda Big-M.


    PAS 1 — Construirea PLS (citire input + forma standard)
    PAS 2 — Tabelul Simplex initial + Solutia de baza initiala
    PAS 3 — Iteratii Simplex pana la STOP + Validare (Proba)
"""

import programare_liniara as pl
from programare_liniara import simplex_primal
import numpy as np


def format_print(m):
    """Afiseaza o matrice numpy cu 4 zecimale aliniate."""
    return np.array2string(
        m,
        formatter={'float_kind': lambda x: "%.4f" % x},
        separator='  '
    )


# =============================================================================
#  PAS 1 — Conditia (1): Functia obiectiv
# =============================================================================

print("=" * 60)
print("  PROGRAMARE LINIARA — SIMPLEX PRIMAL")
print("=" * 60)

print("\n[PAS 1 — Conditia (1)] FUNCTIA OBIECTIV")
s1 = input("  Introduceti functia (ex: max f(x) = a*x1 + b*x2 + c*x3): ")

optim, n_vechi, x, c = pl.parsare_conditie_1(s1)

print(f"\n  Tip optimizare : {optim.upper()}")
print(f"  Variabile      : {x}")
print(f"  Coeficienti c  : {c}")

# =============================================================================
#  PAS 1 — Conditia (2): Restrictiile in forma standard
# =============================================================================

print("\n[PAS 1 — Conditia (2)] RESTRICTIILE")

(A, b, semne,
 x, c_nou,
 A_vechi, x_vechi, c_vechi, semne_vechi) = pl.parsare_conditie_2(x, optim, c)

c_arr = np.array(c_nou, dtype=float)
b_initial = b.copy()

print(f"\n  Variabile extinse (x originale + y slack/surplus + z artificiale):")
print(f"    {x}")
print(f"  Coeficienti c extinsi (c original + 0 pentru y + M pentru z):")
print(f"    {[round(v, 2) for v in c_nou]}")
print(f"\n  Matricea A (forma standard — include coloanele y si z):")
print(format_print(A))
print(f"\n  Vectorul b: {b}")

# =============================================================================
#  PAS 1 — Conditia (3): Conditii de nenegativitate
# =============================================================================

print("\n[PAS 1 — Conditia (3)] CONDITII DE NENEGATIVITATE")
pl.parsare_conditie_3(x)

# =============================================================================
#  PAS 2 + PAS 3 — Tabelul Simplex + Algoritmul Simplex Primal
# =============================================================================

print("\n" + "=" * 60)
print("  PAS 2 + PAS 3 — ALGORITMUL SIMPLEX PRIMAL")
print("=" * 60)

rezultat = simplex_primal(A, b, c_arr, optim, x_names=x, n_orig=n_vechi)

# =============================================================================
#  AFISARE SOLUTIE FINALA  +  PAS 3 (Validare): Proba matematica
# =============================================================================

if rezultat[0] is not None and all(r is not None for r in rezultat):
    A_fin, b_fin, indici_baza, cb_fin = rezultat

    print("\n" + "=" * 60)
    print("  SOLUTIA FINALA")
    print("=" * 60)

    z_optim = float(np.dot(cb_fin, b_fin))
    print(f"\n  Valoarea optima Z ({optim.upper()}) = {round(z_optim, 6)}")

    print(f"\n  {'Variabila':<10} {'Valoare':<12} {'Status in baza'}")
    print(f"  {'-' * 40}")
    for i in range(n_vechi):
        if i in indici_baza:
            pos = indici_baza.index(i)
            valoare = round(float(b_fin[pos]), 6)
            status = "Baza (variabila principala)"
        else:
            valoare = 0.0
            status = "Secundara (= 0)"
        print(f"  {x_vechi[i]:<10} {valoare:<12} {status}")

    # --- VALIDARE MATEMATICA (PROBA) ---
    print("\n" + "=" * 60)
    print("  PAS 3 — VALIDARE MATEMATICA (PROBA)")
    print("=" * 60)

    # Reconstruim A_initial_ext
    m_r = A_vechi.shape[0]
    semne_flat = semne_vechi.flatten()
    aux_cols_list = []

    for i, semn in enumerate(semne_flat):
        if semn in ("<=", ">="):
            col = [0.0] * m_r
            col[i] = 1.0 if semn == "<=" else -1.0
            aux_cols_list.append(col)

    for i, semn in enumerate(semne_flat):
        if semn in (">=", "="):
            col = [0.0] * m_r
            col[i] = 1.0
            z_cols_list = col  # folosim col creat
            aux_cols_list.append(col)

    if aux_cols_list:
        A_initial_ext = np.hstack([A_vechi, np.array(aux_cols_list, dtype=float).T])
    else:
        A_initial_ext = A_vechi.copy()

    S = A_initial_ext[:, indici_baza]
    verificare_b = np.dot(S, b_fin)

    print("\n  VIZUALIZARE PROBA (S * X_B = b_initial):")
    header = f"  {'Matricea S':^20}   {'X_B':^10}     {'Rezultat':^10}    {'b_init':^10}"
    print(header)
    print("  " + "-" * len(header))

    for i in range(S.shape[0]):
        # Construim sirul pentru randul din S
        s_row_str = "  ".join(f"{val:8.4f}" for val in S[i])

        # Valorile vectorilor
        xb_val = f"{b_fin[i]:8.4f}"
        res_val = f"{verificare_b[i]:8.4f}"
        b_init_val = f"{b_initial[i]:8.4f}"

        # Simboluri matematice pe randul din mijloc
        mid = S.shape[0] // 2
        sep_mul = "  x  " if i == mid else "     "
        sep_eq = "  =  " if i == mid else "     "
        sep_tst = " ==? " if i == mid else "     "

        print(f"  [{s_row_str}] {sep_mul} [{xb_val}] {sep_eq} [{res_val}] {sep_tst} [{b_init_val}]")

    if np.allclose(verificare_b.flatten(), b_initial.flatten(), atol=1e-6):
        print("\n  [V] PROBA REUSITA: S * X_B == b initial.")
    else:
        diff = np.abs(verificare_b.flatten() - b_initial.flatten())
        print(f"\n  [!] EROARE: diferente = {diff}")

else:
    print("\n  [!] Problema nu are solutie finita (Optim Infinit sau incompatibila).")