

"""
programare_liniara.py
=====================
Implementare Algoritm Simplex Primal cu metoda Big-M.
Structura corespunde exact pasilor  2 (CO) — ASP (Algoritmul Simplex Primal).

STRUCTURA ALGORITMULUI (cf. ):
    PAS 1  — Construirea PLS (Problema de Programare Liniara Standard)
               parsare_conditie_1()  ->  conditia (1): functia obiectiv
               parsare_conditie_2()  ->  conditia (2): restrictiile in forma standard
               parsare_conditie_3()  ->  conditia (3): conditii de nenegativitate

    PAS 2  — Tabelul Simplex (TS) + Solutia initiala a PL
               gaseste_indici_identitate()  -> identifica baza initiala B = {a_j: col. identitate}
               calculul Z^0, z_j, Delta_j in simplex_primal()

    PAS 3  — Iteratii Simplex: repeta pana la STOP
               TO(I_k, MAX/MIN)     ->  test_optimalitate()
               C_down_B (Coloana intra in Baza)  ->  criteriu_intrare_baza()
               C_up_B   (Coloana iese din Baza)  ->  criteriu_iesire_baza()
               Completare tabel nou  ->  pivotare()   [Regula patrat = Gauss-Jordan]

    CAZURI SPECIALE:
               Optim Infinit        ->  verificare_optim_infinit()
               Optim Multiplu       ->  verificare_optim_multiplu()
"""

import numpy as np
import re

# =============================================================================
#  CONSTANTE  —  valoarea numerica pentru M (Big-M) din metoda penalizarii
#
#  : M >> 0 (M -> infinit).
#  Practic folosim M = 1000, suficient de mare fata de coeficientii problemei.
#
#  Conventie :
#    MAX  ->  variabilele artificiale z primesc coeficientul -M in functia obiectiv
#             (penalizare: o valoare artificiala mare SCADE Z, deci iese fortat din baza)
#    MIN  ->  variabilele artificiale z primesc coeficientul +M
#             (penalizare: o valoare artificiala mare CRESTE Z, deci iese fortat din baza)
# =============================================================================
M_MAX = -1000   # coeficient z in obiectiv pentru MAX
M_MIN =  1000   # coeficient z in obiectiv pentru MIN


# =============================================================================
#  UTILITARE
# =============================================================================

def gaseste_indici_identitate(A):
    """
    -----------------------------------------------------------------------
    PAS 2 — Identificarea bazei initiale B din Tabelul Simplex (TS)
    -----------------------------------------------------------------------
    In tabelul simplex, baza initiala B este formata din coloanele care
    constituie matricea identitate I_m (vectorii unitari e_1, e_2, ..., e_m).

    :
        B = {a_j | a_j = e_i pentru un i}
        Coloanele din baza corespund variabilelor:
            - slack y_i   (din restrictii <=)  ->  coloana +e_i
            - artificiale z_i (din >= sau =)   ->  coloana +e_i

    Returneaza lista de indici [j_0, j_1, ..., j_{m-1}] astfel incat
    coloana j_k din A este vectorul unitar e_{k+1}.

    Exemplu (problema 2 , I_0):
        Baza: {a_4(y_1), a_6(z_1), a_7(z_2)}  ->  returneaza [3, 5, 6]
    """
    epsilon = 1e-8
    n = len(A)       # numarul de randuri (restrictii)
    m = len(A[0])    # numarul de coloane (variabile totale)
    harta = {}       # rand -> indice coloana corespunzatoare

    for j in range(m):
        coloana = [A[i][j] for i in range(n)]

        # O coloana este vector unitar e_i daca are exact un 1 si restul 0
        nr_unu  = sum(1 for v in coloana if abs(v - 1.0) < epsilon)
        nr_zero = sum(1 for v in coloana if abs(v)       < epsilon)

        if nr_unu == 1 and nr_zero == n - 1:
            # Identificam randul pe care se afla valoarea 1
            idx_rand = next(i for i in range(n) if abs(coloana[i] - 1.0) < epsilon)
            # Primul j valid pentru un rand castiga (nu suprascriem)
            if idx_rand not in harta:
                harta[idx_rand] = j

    # Verificare: trebuie gasiti exact m vectori unitari distincti (cate unul per rand)
    if len(harta) != n:
        raise ValueError(
            f"Nu s-a putut determina o baza valida: "
            f"gasiti {len(harta)} din {n} coloane-unitate necesare. "
            f"Verificati ca matricea A contine o submatrice identitate."
        )

    return [harta[i] for i in range(n)]


def afisare_matrice(A, nume):
    """Utilitar afisare matrice (debugging)."""
    print(f"\n{nume} =")
    for linie in A:
        print(linie)


def afisare_vector_coloana(v, nume):
    """Utilitar afisare vector coloana (debugging)."""
    print(f"\n{nume} =")
    for elem in v:
        print(f"[ {elem} ]")


def afisare_vector_linie(v, nume):
    """Utilitar afisare vector linie (debugging)."""
    print(f"\n{nume} = [ {' | '.join(str(elem) for elem in v)} ]")


# =============================================================================
#  CRITERII SIMPLEX  —  PAS 3: Test Optimalitate + Criterii C_down_B si C_up_B
# =============================================================================

def test_optimalitate(delta, optim):
    """
    -----------------------------------------------------------------------
    PAS 3 — TO(I_k, MAX/MIN): Test de Optimalitate
    -----------------------------------------------------------------------
    :
        TO(I_k, MAX):  pentru toti j: Delta_j <= 0  ->  DA  ->  STOP  (I_k = I_STOP)
        TO(I_k, MIN):  pentru toti j: Delta_j >= 0  ->  DA  ->  STOP  (I_k = I_STOP)

        Daca testul esueaza (NU), continuam la o alta iteratie I_{k+1}.

    Returneaza True daca optimul a fost atins, False altfel.
    """
    epsilon = 1e-8
    if optim == "max":
        # MAX: optim atins cand nu mai exista niciun Delta_j > 0
        return all(d <= epsilon for d in delta)
    else:
        # MIN: optim atins cand nu mai exista niciun Delta_j < 0
        return all(d >= -epsilon for d in delta)


def criteriu_intrare_baza(delta, c, optim):
    """
    -----------------------------------------------------------------------
    PAS 3 — C_down_B (MAX) / C_down_B (MIN): Criteriul coloanei care INTRA in baza
    -----------------------------------------------------------------------
    :
        C_down_B (MAX):  max{Delta_j > 0} = Delta_p  ->  a_p intra in B
        C_down_B (MIN):  min{Delta_j < 0} = Delta_p  ->  a_p intra in B

        Se alege coloana p cu Delta cel mai favorabil.
        Departajare la egalitate (mai multi j cu acelasi Delta):
            -> se alege coloana cu coeficientul c_j cel mai favorabil
               (cel mai mare pentru MAX, cel mai mic pentru MIN).

    Returneaza indicele j al coloanei care intra in baza.
    """
    epsilon = 1e-8

    # Valoarea-tinta: maximul (MAX) sau minimul (MIN) dintre toate Delta_j
    val_tinta = max(delta) if optim == "max" else min(delta)

    # Toate coloanele cu Delta_j egal cu valoarea-tinta (departajare posibila)
    indici = [i for i, v in enumerate(delta) if abs(v - val_tinta) < epsilon]

    # Daca exista un singur candidat, il returnam direct
    castigator = indici[0]

    # Departajare: dintre candidatii cu acelasi Delta, alegem pe cel cu c_j mai favorabil
    for idx in indici[1:]:
        if optim == "max":
            if c[idx] > c[castigator]:
                castigator = idx
        else:
            if c[idx] < c[castigator]:
                castigator = idx

    return castigator


def criteriu_iesire_baza(A, termeni_liberi, index_intrare, indici_baza):
    """
    -----------------------------------------------------------------------
    PAS 3 — C_up_B: Criteriul coloanei (randului) care IESE din baza
    -----------------------------------------------------------------------
    :
        C_up_B:  min{ X_B_i / a_{ip} | a_{ip} > 0 } = X_B_r / a_{rp}  ->  a_r iese din B

        Raportul Theta_i = X_B_i / a_{ip} se calculeaza DOAR pentru elementele
        pozitive ale coloanei pivot (a_{ip} > 0).
        Randul cu Theta minim determina variabila care iese.

        Departajare la egalitate:
            -> iese variabila cu INDICELE CEL MAI MARE din baza curenta
               (conventie  pentru reproducerea tabelului manual)

    Returneaza indicele randului r al variabilei care iese din baza,
    sau None daca nu exista element pozitiv in coloana pivot (Optim Infinit).
    """
    m         = A.shape[0]
    col_pivot = A[:, index_intrare]   # coloana p din tabelul curent
    rapoarte  = np.full(m, np.inf)    # Theta_i, initializat cu infinit
    epsilon   = 1e-8

    # Calculam Theta_i = X_B_i / a_{ip} doar pentru a_{ip} > 0
    for i in range(m):
        if col_pivot[i] > epsilon:
            rapoarte[i] = termeni_liberi[i] / col_pivot[i]

    theta_min = np.min(rapoarte)

    # Daca toate elementele coloanei pivot sunt <= 0 -> Optim Infinit
    if theta_min == np.inf:
        return None

    # Randurile cu Theta egal cu minimul (posibila departajare)
    egali = [i for i in range(m) if abs(rapoarte[i] - theta_min) < epsilon]

    if len(egali) == 1:
        return egali[0]

    # Departajare: iese variabila cu indicele cel mai mare din baza curenta
    return max(egali, key=lambda i: indici_baza[i])


# =============================================================================
#  VERIFICARI CAZURI SPECIALE
# =============================================================================

def verificare_optim_infinit(A, delta, optim):
    """
    -----------------------------------------------------------------------
    Caz special: OPTIM INFINIT
    -----------------------------------------------------------------------
    :
        Daca exista o coloana k cu Delta_k favorabil (Delta_k > 0 pentru MAX,
        Delta_k < 0 pentru MIN) si TOATA coloana a_k <= 0, atunci nu exista
        rand eligibil pentru C_up_B  ->  Z -> infinit (problema nu este marginita).

    Returneaza (True, k) daca s-a detectat optim infinit, altfel (False, None).
    """
    epsilon = 1e-8
    for k, d in enumerate(delta):
        este_favorabil = (optim == "max" and d > epsilon) or \
                         (optim == "min" and d < -epsilon)
        if este_favorabil:
            # Verificam daca intreaga coloana k este <= 0
            if all(v <= epsilon for v in A[:, k]):
                return True, k
    return False, None


def verificare_optim_multiplu(A, delta, indici_baza):
    """
    -----------------------------------------------------------------------
    Caz special: OPTIM MULTIPLU 
    -----------------------------------------------------------------------
     (OBS):
        La iteratia I_STOP, daca in linia Delta_j exista o variabila SECUNDARA
        (a_j nu este in B) cu Delta_j = 0 STRICT, problema are optim multiplu:
        exista cel putin o a doua solutie optima.

        Pentru a determina a doua solutie de baza optima, continuam
        algoritmul cu inca o iteratie, fortand intrarea acelei variabile.

    Returneaza (True, j) daca s-a detectat optim multiplu, altfel (False, None).
    """
    epsilon = 1e-8
    n = A.shape[1]
    for j in range(n):
        # Verificam doar variabilele SECUNDARE (care NU sunt in baza curenta)
        if j not in indici_baza:
            # Delta_j = 0 strict (comparatie numerica robusta)
            if abs(delta[j]) < epsilon:
                # Coloana trebuie sa aiba cel putin un element pozitiv
                # (altfel nu se poate face o pivotare valida)
                if any(float(A[i, j]) > epsilon for i in range(A.shape[0])):
                    return True, j
    return False, None


# =============================================================================
#  PIVOTARE  —  Regula patrat (Gauss-Jordan)
# =============================================================================

def pivotare(A, m, n, i_piv, j_piv):
    """
    -----------------------------------------------------------------------
    PAS 3 — Regula patrat: Completarea noului tabel simplex prin Gauss-Jordan
    -----------------------------------------------------------------------
    :
        Elementul pivot = a_{rp} (intersectia randului r cu coloana p).

        Regula patrat (transformare Gauss-Jordan):
            - Randul pivot (r): se imparte INTREG la valoarea pivotului a_{rp}
                  Rand_r_nou = Rand_r_vechi / a_{rp}

            - Orice alt rand i (i != r): se elimina elementul din coloana p
                  Rand_i_nou = Rand_i_vechi - a_{ip} * Rand_r_nou

        Rezultat: coloana p devine vectorul unitar e_{r+1} (noua variabila
        de baza are coloana identitate in tabelul actualizat).

    Primeste tabelul extins [A | b] concatenat, returneaza tabelul transformat.
    """
    A_np  = np.array(A, dtype=float)
    piv   = A_np[i_piv, j_piv]   # valoarea elementului pivot a_{rp}
    A_nou = np.zeros((m, n))

    # Randul pivot: impartim la valoarea pivotului
    A_nou[i_piv, :] = A_np[i_piv, :] / piv

    # Celelalte randuri: eliminare Gauss-Jordan
    for i in range(m):
        if i != i_piv:
            A_nou[i, :] = A_np[i, :] - A_np[i, j_piv] * A_nou[i_piv, :]

    return A_nou.tolist()


# =============================================================================
#  ALGORITM SIMPLEX PRIMAL  —  bucla principala a PAS 3
# =============================================================================

def simplex_primal(A_start, b_start, c_obiectiv, optim, x_names=None, n_orig=None):
    """
    -----------------------------------------------------------------------
    PAS 3 — ASP: Algoritmul Simplex Primal (iteratii I_0, I_1, I_2, ...)
    -----------------------------------------------------------------------
    Implementeaza bucla iterativa :

        Iteratia I_k = { [C_B, B, X_B, A_ij'] -> [Z^k, z_j^k, Delta_j^k] }

        La fiecare iteratie:
            1. Se identifica baza curenta B si se calculeaza C_B, X_B
            2. Se calculeaza z_j = Suma C_B * a_j  si  Delta_j = c_j - z_j  pentru toti j
            3. Se calculeaza Z^k = Suma C_B * X_B  (valoarea functiei obiectiv)
            4. TO(I_k): daca toti Delta_j favorabili  ->  STOP
            5. C_down_B: se alege coloana p care intra in baza (Delta_p cel mai favorabil)
            6. C_up_B:   se alege randul r care iese din baza (min Theta = X_B_r / a_{rp})
            7. Regula patrat: se actualizeaza tabelul prin pivotare Gauss-Jordan
            8. Se trece la iteratia I_{k+1}

    Parametri:
        A_start    — matricea A a sistemului in forma standard (m x n_total)
        b_start    — vectorul termenilor liberi b (m x 1)
        c_obiectiv — vectorul coeficientilor functiei obiectiv c (n_total)
        optim      — "max" sau "min"
        x_names    — lista numelor variabilelor (pentru afisare)
        n_orig     — numarul de variabile originale x_1..x_n (fara auxiliare)

    Returneaza: (A_fin, b_fin, indici_baza, cb_fin) la STOP,
                sau (None, None, None, None) daca problema nu are solutie finita.
    """
    A = A_start.copy().astype(float)
    b = b_start.copy().astype(float)
    c = np.array(c_obiectiv, dtype=float)

    iteratie         = 0          # contor iteratii (I_0, I_1, ...)
    deja_gasit_optim = False      # flag pentru detectarea optimului multiplu
    MAX_ITERATII     = 1000       # limita de siguranta

    # Format afisare numere flotante in tabel
    def fmt(mat):
        return np.array2string(
            mat,
            formatter={'float_kind': lambda x: "%8.4f" % x},
            separator=' '
        )

    # =========================================================================
    #  BUCLA PRINCIPALA: iteratii I_0, I_1, I_2, ... pana la STOP
    # =========================================================================
    while iteratie < MAX_ITERATII:
        iteratie += 1

        # ---------------------------------------------------------------------
        # PASUL 2 (repetat la fiecare iteratie):
        # Identificam baza curenta B = coloanele-identitate din A
        # si calculam C_B = coeficientii functiei obiectiv pentru variabilele din B
        # ---------------------------------------------------------------------
        try:
            indici_baza = gaseste_indici_identitate(A.tolist())
        except ValueError as e:
            print(f"\n[!] Eroare la identificarea bazei: {e}")
            return None, None, None, None

        # C_B: coeficientii c_j pentru variabilele aflate in baza curenta
        cb = np.array([c[idx] for idx in indici_baza])

        # ---------------------------------------------------------------------
        # CALCULUL z_j si Delta_j
        # (cf. : z_j = Suma C_B * a_j,  Delta_j = c_j - z_j)
        #
        # z_j = produsul scalar dintre C_B si coloana j din tabelul curent
        # Delta_j = c_j - z_j  (reducerea costului pentru variabila j)
        #
        # Proprietate: Delta_j = 0 pentru orice variabila din baza (j in B)
        # ---------------------------------------------------------------------
        zj    = [float(np.dot(cb, A[:, j])) for j in range(A.shape[1])]
        delta = [float(c[j]) - zj[j]        for j in range(A.shape[1])]

        # Z^k = Suma C_B * X_B  (valoarea curenta a functiei obiectiv)
        Z = float(np.dot(cb, b))

        # Afisare tabel iteratie curenta (structura TS )
        print(f"\n{'='*60}")
        print(f"  ITERATIA {iteratie}  (I_{iteratie - 1})")
        print(f"{'='*60}")
        print("Tabelul simplex curent:")
        print(fmt(A))
        print(f"\nB (baza):    {[f'a{i+1}' for i in indici_baza]}")
        xb_display = [f"a{indici_baza[i]+1}={round(float(b[i]), 4)}"
                      for i in range(len(b))]
        print(f"X_B:         {xb_display}")
        print(f"Delta_j:     {[round(d, 4) for d in delta]}")
        print(f"Z^k:         {round(Z, 4)}")
        print(f"{'='*60}")

        # ---------------------------------------------------------------------
        # VERIFICARE OPTIM INFINIT
        # (se verifica inainte de TO pentru a detecta cazul degenerat)
        # ---------------------------------------------------------------------
        infinit, idx_k = verificare_optim_infinit(A, delta, optim)
        if infinit:
            print(f"\n[!] OPTIM INFINIT: coloana x{idx_k+1} are Delta favorabil "
                  f"dar toata coloana <= 0  ->  Z -> infinit.")
            return None, None, None, None

        # ---------------------------------------------------------------------
        # TO(I_k, MAX/MIN): TEST DE OPTIMALITATE
        # Daca DA -> STOP (sau continuam o iteratie pentru optim multiplu)
        # Daca NU -> C_down_B (alegem coloana care intra in baza)
        # ---------------------------------------------------------------------
        este_optim = test_optimalitate(delta, optim)

        if este_optim:
            # Verificam daca exista optim multiplu 
            multiplu, idx_alt = verificare_optim_multiplu(A, delta, indici_baza)
            if multiplu and not deja_gasit_optim:
                # Am gasit prima solutie optima; exista si o a doua
                print(f"\n[OBS] OPTIM MULTIPLU: x{idx_alt+1} este secundara cu Delta=0.")
                print(f"      Continuam pentru a determina Solutia 2  "
                      f"(I_STOP = I_{iteratie-1}, continuam cu I_{iteratie})...")
                j_in = idx_alt          # fortam intrarea variabilei cu Delta=0
                deja_gasit_optim = True
            else:
                # TO = DA  ->  STOP definitiv
                print(f"\n[V] TO(I_{iteratie-1}, {optim.upper()}) = DA  ->  "
                      f"I_STOP = I_{iteratie-1}  ->  STOP.")
                return A, b, indici_baza, cb

        else:
            # TO = NU  ->  C_down_B: alegem coloana p care intra in baza
            j_in = criteriu_intrare_baza(delta, c, optim)

        # ---------------------------------------------------------------------
        # C_up_B: alegem randul r (variabila care IESE din baza)
        # prin criteriul min Theta = X_B_i / a_{ip},  a_{ip} > 0
        # ---------------------------------------------------------------------
        i_out = criteriu_iesire_baza(A, b, j_in, indici_baza)
        if i_out is None:
            print("[!] Coloana pivot nu are elemente pozitive  ->  Optim Infinit.")
            return None, None, None, None

        print(f"\n  C_down_B: intra  {x_names[j_in] if x_names else f'x{j_in+1}'}  "
              f"(Delta_{j_in+1} = {round(delta[j_in], 4)})")
        print(f"  C_up_B:   iese   a{indici_baza[i_out]+1}  "
              f"(Theta_min = {round(float(b[i_out] / A[i_out, j_in]), 4)})")
        print(f"  Pivot a_{{r,p}} = a_{{{indici_baza[i_out]+1},{j_in+1}}} = "
              f"{round(float(A[i_out, j_in]), 4)}")

        # ---------------------------------------------------------------------
        # Regula patrat: actualizam tabelul simplex prin pivotare Gauss-Jordan
        # Concatenam [A | b] -> pivotam -> separam inapoi A si b
        # ---------------------------------------------------------------------
        tabel     = np.hstack([A, b.reshape(-1, 1)])
        tabel_nou = np.array(pivotare(tabel.tolist(), *tabel.shape, i_out, j_in))
        A, b      = tabel_nou[:, :-1], tabel_nou[:, -1]

    # Daca am depasit limita de iteratii (nu ar trebui sa se intample normal)
    print(f"\n[!] Limita {MAX_ITERATII} iteratii atinsa fara convergenta.")
    return None, None, None, None


# =============================================================================
#  PARSARE INPUT  —  PAS 1: Construirea PLS
# =============================================================================

def parsare_conditie_1(s):
    """
    -----------------------------------------------------------------------
    PAS 1 — Conditia (1): Functia obiectiv
    -----------------------------------------------------------------------
     (PLS):
        (1)  max/min f(x) = c_1*x_1 + c_2*x_2 + ... + c_n*x_n
                          + 0*(y_1 + y_2) - M*(z_1 + z_2)      [pentru MAX]
                          + 0*(y_1 + y_2) + M*(z_1 + z_2)      [pentru MIN]

    Citeste un sir de forma: 'max f(x) = 8*x1 + 5*x2 + 2*x3'
    Returneaza: (optim, n, x, c)
        optim — "max" sau "min"
        n     — numarul de variabile originale
        x     — lista numelor ['x1', 'x2', ...]
        c     — lista coeficientilor [c_1, c_2, ...]
    """
    s = s.strip()

    # Extragem tipul de optimizare (max sau min)
    m = re.match(r'^(max|min)', s, re.IGNORECASE)
    if not m:
        raise ValueError("Nu s-a gasit 'max' sau 'min'")
    optim = m.group(1).lower()

    # Extragem expresia de dupa '='
    expr_m = re.search(r'=(.*)', s)
    if not expr_m:
        raise ValueError("Nu exista '=' in expresie")
    expr = expr_m.group(1)

    # Extragem perechile (coeficient, indice_variabila) din expresie
    # Pattern: coeficient optional (cu semn) urmat de '*' optional si 'x{numar}'
    pattern = r'([+-]?\s*\d*\.?\d*)\s*\*?\s*[xX](\d+)'
    c, x = [], []
    for coef_str, var_index in re.findall(pattern, expr):
        coef_str = coef_str.replace(" ", "")
        if coef_str in ["", "+"]:
            coef = 1.0       # coeficient implicit +1
        elif coef_str == "-":
            coef = -1.0      # coeficient implicit -1
        else:
            coef = float(coef_str)
        c.append(coef)
        x.append(f"x{var_index}")

    return optim, len(x), x, c


def parsare_conditie_2(x_asteptat, optim, c_asteptat):
    """
    -----------------------------------------------------------------------
    PAS 1 — Conditia (2): Restrictiile in forma standard (PLS)
    -----------------------------------------------------------------------
    , conversia la forma standard:

        (a) Restrictie <=:  a_{i1}*x_1 + ... + a_{in}*x_n  <=  b_i
                ->  a_{i1}*x_1 + ... + a_{in}*x_n  +  y_i  =  b_i
                    y_i = variabila de SLACK (excedent), coef. 0 in obiectiv
                    y_i serveste drept variabila de baza initiala (coloana +e_i)

        (b) Restrictie >=:  a_{i1}*x_1 + ... + a_{in}*x_n  >=  b_i
                ->  a_{i1}*x_1 + ... + a_{in}*x_n  -  y_i  +  z_i  =  b_i
                    y_i = variabila de SURPLUS, coef. 0 in obiectiv
                    z_i = variabila ARTIFICIALA, coef. -M (MAX) sau +M (MIN)
                    z_i serveste drept variabila de baza initiala (coloana +e_i)

        (c) Restrictie =:   a_{i1}*x_1 + ... + a_{in}*x_n  =  b_i
                ->  a_{i1}*x_1 + ... + a_{in}*x_n  +  z_i  =  b_i
                    z_i = variabila ARTIFICIALA, coef. -M (MAX) sau +M (MIN)
                    z_i serveste drept variabila de baza initiala (coloana +e_i)

    Ordinea coloanelor in tabel (cf. ):
        x_1, ..., x_n  |  y_1, ..., y_k  |  z_1, ..., z_p
        (originale)        (slack/surplus)   (artificiale)

    Returneaza:
        A_nou       — matricea A in forma standard extinsa (m x n_total)
        b           — vectorul b (m x 1)
        semne       — vectorul semnelor in forma standard (toate '=')
        x_nou       — lista tuturor numelor de variabile (inclusiv auxiliare)
        c_nou       — vectorul c extins (inclusiv coeficientii auxiliarelor)
        A_vechi     — matricea A ORIGINALA (doar coeficientii lui x_1..x_n)
        x_vechi     — lista numelor variabilelor originale
        c_vechi     — lista coeficientilor originali
        semne_vechi — semnele restrictiilor originale ('<=' / '>=' / '=')
    """
    # Valoarea Big-M: -1000 pentru MAX, +1000 pentru MIN
    M = M_MAX if optim == "max" else M_MIN

    m_rest = int(input("Numar de restrictii: "))
    print("Restrictii:")

    n          = len(x_asteptat)   # numarul de variabile originale
    A_raw      = []                # coeficientii restrictiilor (doar x_1..x_n)
    b_list     = []                # termenii liberi b_i
    semne_list = []                # semnele originale ale restrictiilor

    # Citim fiecare restrictie si extragem coeficientii, semnul si termenul liber
    for _ in range(m_rest):
        s = input().strip()

        # Identificam semnul restrictiei (<=, >= sau =)
        match = re.search(r'(<=|>=|=)', s)
        if not match:
            raise ValueError(f"Nu exista semn valid in: {s}")
        semn = match.group(1)
        semne_list.append(semn)

        # Separam partea stanga si dreapta fata de semnul de relatie
        stanga, dreapta = re.split(r'(?:<=|>=|=)', s, maxsplit=1)
        b_val = float(dreapta.strip())
        b_list.append(b_val)

        # Extragem coeficientii variabilelor originale din partea stanga
        coef_row = [0.0] * n
        pattern  = r'([+-]?\s*\d*\.?\d*)\s*\*?\s*[xX](\d+)'
        for coef_str, var_index in re.findall(pattern, stanga):
            var = f"x{var_index}"
            if var not in x_asteptat:
                raise ValueError(f"Variabila {var} nu apare in functia obiectiv!")
            coef_str = coef_str.replace(" ", "")
            if coef_str in ["", "+"]:
                coef = 1.0
            elif coef_str == "-":
                coef = -1.0
            else:
                coef = float(coef_str)
            coef_row[x_asteptat.index(var)] = coef
        A_raw.append(coef_row)

    # ---- Salvam versiunile ORIGINALE (inainte de adaugarea variabilelor auxiliare)
    # Acestea vor fi folosite ulterior in proba matematica (PAS 3, Validare)
    A_vechi     = np.array(A_raw, dtype=float)
    b           = np.array(b_list, dtype=float)
    semne_vechi = np.array(semne_list).reshape(-1, 1)
    x_vechi     = list(x_asteptat)
    c_vechi     = list(c_asteptat)

    # ---- Construim forma extinsa: pornim cu coeficientii originali
    A_ext = [row[:] for row in A_raw]
    x_nou = list(x_asteptat)
    c_nou = list(float(v) for v in c_asteptat)

    nr_x = n   # indexul urmator de variabila auxiliara (continua de la n+1)

    # ---- ADAUGAM COLOANELE y (SLACK pentru <=, SURPLUS pentru >=)
    # Ordinea: mai intai TOATE y-urile, in ordinea restrictiilor
    y_cols, y_names, y_c = [], [], []
    for i, semn in enumerate(semne_list):
        if semn in ("<=", ">="):
            nr_x += 1
            col    = [0.0] * m_rest
            # y_i apare cu +1 pentru <=  (slack adauga excedent)
            # y_i apare cu -1 pentru >=  (surplus scade excedentul)
            col[i] = 1.0 if semn == "<=" else -1.0
            y_cols.append(col)
            y_names.append(f"x{nr_x}")
            y_c.append(0.0)   # coeficientul lui y in functia obiectiv = 0

    # ---- ADAUGAM COLOANELE z (ARTIFICIALE pentru >= si =)
    # Ordinea: dupa toate y-urile
    # z_i apare cu +1 in restrictie (coloana +e_i -> baza initiala)
    # z_i apare cu -M (MAX) sau +M (MIN) in functia obiectiv (penalizare Big-M)
    z_cols, z_names, z_c = [], [], []
    for i, semn in enumerate(semne_list):
        if semn == ">=" or semn == "=":
            nr_x += 1
            col    = [0.0] * m_rest
            col[i] = 1.0
            z_cols.append(col)
            z_names.append(f"x{nr_x}")
            z_c.append(float(M))   # coeficient: -M pentru MAX, +M pentru MIN

    # ---- Adaugam toate coloanele auxiliare la matricea A extinsa
    # Ordinea finala a coloanelor: [x_1..x_n | y_1..y_k | z_1..z_p]
    for col in y_cols + z_cols:
        for i in range(m_rest):
            A_ext[i].append(col[i])

    x_nou += y_names + z_names
    c_nou += y_c + z_c

    A_nou = np.array(A_ext, dtype=float)
    # Toate restrictiile sunt acum egalitati (forma standard completa)
    semne = np.array(["="] * m_rest).reshape(-1, 1)

    return (
        A_nou, b, semne,
        x_nou, c_nou,
        A_vechi, x_vechi, c_vechi, semne_vechi
    )


def parsare_conditie_3(x_asteptat):
    """
    -----------------------------------------------------------------------
    PAS 1 — Conditia (3): Conditii de nenegativitate
    -----------------------------------------------------------------------
     (PLS):
        (3)  x_{1,2,...,n} >= 0,  y_{1,2} >= 0,  z_{1,2} >= 0

    Afiseaza conditia x_j >= 0 pentru fiecare variabila (originale + auxiliare).
    """
    for var in x_asteptat:
        print(f"  {var} >= 0")