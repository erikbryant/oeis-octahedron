#!/usr/bin/env python3
"""Check every computation the paper relies on.  Needs sympy; takes under a minute.

    python3 verify.py            run all checks
    python3 verify.py write      also rewrite ode_T.txt from scratch

The checks marked "exact" are steps of proofs. The others are numerical and only
guard against mistakes.
"""
import cmath
import math
import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache

from sympy import (I, Poly, QQ, Rational, cancel, diff, discriminant, expand,
                   factor_list, fraction, gcd, gcdex, igcd, ilcm, lcm, rem,
                   resultant, sqrt, symbols, together, eye, Matrix)
from sympy.polys.matrices import DomainMatrix

from generate_terms import START, rolls, states, terms

L, s, l, r, b, t, u = symbols("L s l r b t u")   # L is lambda in the paper
N_TERMS = 100


def check(name, ok):
    print(("ok    " if ok else "FAIL  ") + name, flush=True)
    if not ok:
        sys.exit(1)


# ---------------------------------------------------------------- the equation

a = list(terms(N_TERMS))
with open("terms.txt") as f:
    check("terms.txt agrees with the direct count",
          [int(line.split()[1]) for line in f] == a)

A, T, one_sided = [], [], True
for n, count in enumerate(states(24)):
    if n % 2 == 0:
        back = [count.get((START, p), 0) for p in range(8)]
        A.append(sum(back))
        signed = [sum(c * (-1) ** (p >> k & 1) for p, c in enumerate(back))
                  for k in range(3)]
        one_sided &= signed[0] == signed[1] == signed[2]
        T.append(signed[0])
        one_sided &= back[0] == a[n // 2] and 4 * back[0] == A[-1] + 3 * T[-1]
check("4a(n) = A(n) + 3T(n), and T(n) is the same for all three colors, n <= 12",
      one_sided)


def honeycomb(n):
    return sum(math.comb(n, k) ** 2 * math.comb(2 * k, k) for k in range(n + 1))


check("A(n) is the sum of C(n,k)^2 C(2k,k), n <= 12",
      A == [honeycomb(n) for n in range(13)])
T = [(4 * a[n] - honeycomb(n)) // 3 for n in range(N_TERMS + 1)]

# ------------------------------------------------------------ the face on top

# Roll the octahedron itself, without colors. Its corners are 1, 2, 3 and their
# opposites -1, -2, -3. A position is the set of (grid point, corner) pairs on
# the ground, and the face on the ground stands for the opposite face on top.
FACES = [{i, 2 * j, 3 * k} for i in (1, -1) for j in (1, -1) for k in (1, -1)]
HOME = frozenset({((0, 0), 1), ((1, 0), 2), ((0, 1), 3)})


def roll_over_edges(position):
    """The three positions one roll away."""
    for lifted in position:
        (p1, c1), (p2, c2) = kept = position - {lifted}
        p0, c0 = lifted
        (c3,) = (corner for face in FACES if {c1, c2} < face
                 for corner in face - {c1, c2, c0})
        yield kept | {((p1[0] + p2[0] - p0[0], p1[1] + p2[1] - p0[1]), c3)}


def cell_and_face(position):
    points, corners = zip(*position)
    return frozenset(points), frozenset(corners)


count, one_position, splits = {HOME: 1}, True, True
for m in range(1, 17):
    new = {}
    for position, c in count.items():
        for position2 in roll_over_edges(position):
            new[position2] = new.get(position2, 0) + c
    count = new
    one_position &= len(set(map(cell_and_face, count))) == len(count)
    if m % 2 == 0:
        n, (home_cell, home_face) = m // 2, cell_and_face(HOME)
        by_face = {}
        for position, c in count.items():
            cell, face = cell_and_face(position)
            if cell == home_cell:
                by_face[face] = by_face.get(face, 0) + c
        splits &= by_face.pop(home_face) == a[n]
        others = [(honeycomb(n) - T[n]) // 4] * 3
        splits &= sorted(by_face.values()) == (others if n >= 3 else [])
check("the face on top determines the position on every cell, up to 16 rolls",
      one_position)
check("returns with the starting face on top: a(n); with each of three others: "
      "(A(n) - T(n))/4, n <= 8", splits)

# --------------------------------------------------------- the shortest loops

tree, level = [], {0: 1}
for m in range(13):
    if m % 2 == 0:
        tree.append(level.get(0, 0))
    new = {}
    for h, c in level.items():
        for h2, ways in ([(1, 3)] if h == 0 else [(h - 1, 1), (h + 1, 2)]):
            new[h2] = new.get(h2, 0) + c * ways
    level = new
check("no restoring walk of 10 rolls or fewer beyond those that undo themselves",
      a[:6] == tree[:6])
check("exactly 30 further ones of 12 rolls", a[6] - tree[6] == 30)

simple = around = 0
stack = [((START,), 0)]
while stack:
    path, flips = stack.pop()
    if len(path) == 13:
        if path[-1] == START and flips == 0 and path[1] != path[-2]:
            distinct = len(set(path))
            simple += distinct == 12
            around += distinct == 6
        continue
    for color, nxt in rolls(path[-1]):
        if len(path) < 2 or nxt != path[-2]:
            stack.append((path + (nxt,), flips ^ (1 << color)))
check("of these, 24 visit 12 different cells and 6 circle one point twice",
      (simple, around) == (24, 6))

# ------------------------------------------------ the characteristic equation

H = Matrix([[l, -r, b], [-b, l, r], [r, b, -l]])
H_star = H.T.subs({l: 1 / l, r: 1 / r, b: 1 / b}, simultaneous=True)
p = expand((L * eye(3) - (H * H_star).applyfunc(expand)).det())
HH, power, traces = (H * H_star).applyfunc(expand), eye(3), []
for _ in range(4):
    power = (power * HH).applyfunc(expand)
    traces.append(power.trace().as_independent(l, r, b, as_Add=True)[0])
check("the average of tr (HH*)^n is 3T(n), n = 1 to 4",
      traces == [3 * x for x in T[1:5]])
X, Y, Z = l**2 / (r * b), r**2 / (l * b), b**2 / (l * r)
e, e_bar = X + Y + Z, 1 / X + 1 / Y + 1 / Z
check("exact: characteristic polynomial = L(L-4)^2 - |e-(L-1)|^2",
      expand(p - (L * (L - 4)**2 - (e - (L - 1)) * (e_bar - (L - 1)))) == 0)
w = (X - Y) * (X - Z) * (Y - Z)
check("exact: w^2 in terms of e and its conjugate",
      expand(w**2 - ((e * e_bar)**2 - 4 * e**3 - 4 * e_bar**3
                     + 18 * e * e_bar - 27)) == 0)

R, m = L * (L - 4)**2, L - 1
N = expand(R - m**2 + m * s)                      # e * e_bar on the curve
Delta = expand(N**2 - 4 * (s**3 - 3 * s * N) + 18 * N - 27)
F = expand(Delta * ((s - 2 * m)**2 - 4 * R))
check("exact: the factored form of F in the paper", expand(F - (
    (L**2 - 2 * L - 2 - s)
    * (4 * s**2 + 3 * (L**2 - 6 * L + 1) * s
       + L**4 - 16 * L**3 + 87 * L**2 - 166 * L + 22)
    * (s**2 - 4 * (L - 1) * s - 4 * L**3 + 36 * L**2 - 72 * L + 4))) == 0)
p_L = 3 * L**2 - 18 * L + 18 + s
check("exact: the derivative of p on the curve", expand(
    diff(L**3 - 9 * L**2 + 18 * L - 1 + (L - 1) * s - u, L) - p_L) == 0)
disc = discriminant(Poly(F, s), s)
check("exact: discriminant of F", expand(
    disc + 1024 * L**3 * (L - 1)**12 * (L - 4)**16 * (L - 7)**3 * (7 * L - 1)
    * (L**2 - 9 * L + 16)**2) == 0)

# ---------------------------------------------------------- the K3 surface

m = L - 1
lin1, lin2 = (1 - t) * m + 3, t**2 * m - 4 * t - 4
quad = (4*t**2 + 3*t + 1) * m**2 - (12*t**2 + 12*t + 9) * m + 36 * (t + 1)
check("exact: F becomes a square times a quartic for s = 6 + t(L-1)(L-4)", expand(
    F.subs(s, 6 + t * m * (L - 4)) - m**2 * (L - 4)**4 * lin1 * lin2 * quad) == 0)
q4, q3, q2, q1, q0 = Poly(expand((lin1 * lin2 * quad).subs(L, u + 1)), u).all_coeffs()
k3a = (16*t**8 - 32*t**7 - 200*t**6 + 120*t**5 + 857*t**4 + 544*t**3
       + 24*t**2 + 16)
k3b = ((4*t**4 - 4*t**3 - 27*t**2 - 48*t - 20)
       * (16*t**8 - 32*t**7 - 200*t**6 + 264*t**5 + 809*t**4 - 560*t**3
          - 1656*t**2 - 960*t - 176))
inv_I = 12*q4*q0 - 3*q3*q1 + q2**2
inv_J = 72*q4*q2*q0 + 9*q3*q2*q1 - 27*q4*q1**2 - 27*q0*q3**2 - 2*q2**3
# y^2 = x^3 - 27 I x - 27 J is y^2 = x^3 - 3a x - 2b after scaling by 3^2 and 3^3
check("exact: the invariants of the quartic give a(t) and b(t)",
      expand(-27 * inv_I + 3**4 * 3 * k3a) == 0
      and expand(-27 * inv_J + 3**6 * 2 * k3b) == 0)
bad = ((t - 2)**2 * (t + 1)**4 * (t + 2)**2 * (2*t - 7) * (2*t + 1)**3
       * (3*t + 2)**2 * (t**2 - 3*t - 2)**2)
ratio = cancel((k3a**3 - k3b**2) / bad)
check("exact: its discriminant, which has no root in common with a(t)",
      ratio.is_number and ratio != 0 and gcd(k3a, bad) == 1)

# --------------------------------------------- the Jacobian is simple (mod 13)

q = 13
coeffs = [int(c) % q for c in Poly(F.subs(L, 6), s).all_coeffs()]
check("exact: F has degree 5 and no repeated root at L = 6 modulo 13",
      coeffs[0] != 0 and int(disc.subs(L, 6)) % q != 0)


def is_square(x):
    return pow(x, (q - 1) // 2, q) == 1


N1 = 1
for x in range(q):
    v = 0
    for c in coeffs:
        v = (v * x + c) % q
    N1 += 1 if v == 0 else 2 * is_square(v)
nr = next(x for x in range(2, q) if not is_square(x))   # F_169 = F_13(sqrt(nr))
N2 = 1
for x0 in range(q):
    for x1 in range(q):
        v0 = v1 = 0
        for c in coeffs:
            v0, v1 = (v0 * x0 + nr * v1 * x1 + c) % q, (v0 * x1 + v1 * x0) % q
        norm = (v0 * v0 - nr * v1 * v1) % q
        N2 += 1 if norm == 0 else 2 * is_square(norm)
c1 = N1 - q - 1
c2 = (N2 - q * q - 1 + c1 * c1) // 2
frob = Poly(t**4 + c1 * t**3 + c2 * t**2 + q * c1 * t + q * q, t)
check(f"exact: {N1} and {N2} points over F_13 and F_169; Frobenius polynomial "
      f"{frob.as_expr()}", frob.as_expr() == t**4 - 2*t**3 + 14*t**2 - 26*t + 169)
check("exact: it is irreducible", frob.is_irreducible)
distinct = True
for k in range(1, 31):
    power = Poly(resultant(frob.as_expr(), u - t**k, t), u)
    distinct &= gcd(power, power.diff(u)).degree() == 0
check("exact: the k-th powers of its roots stay distinct, k <= 30", distinct)

# ------------------------------------------------------- the explicit formula

check("exact: L^3 det(I - HH*/L) in terms of g = 1 + e", expand(
    L * (L - 4)**2 - (t - (L - 1)) * (u - (L - 1))
    - (L * (L - 4)**2 - (L - (1 + t)) * (L - (1 + u)))) == 0)


def binom(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


@lru_cache(None)
def G(c, d):
    return sum(binom(c, i) * binom(d, k) * binom(i + k, (i + k) // 2)
               * binom(c + d - i - k, c - (3 * i - k) // 2)
               for i in range(c + 1) for k in range(i % 2, d + 1, 2))


def average_of_powers(c, d):
    """The average of g^c conj(g)^d, g = 1 + X + Y + 1/(XY), by multiplying out."""
    poly = {(0, 0): 1}
    for sign in [1] * c + [-1] * d:
        new = defaultdict(int)
        for (x, y), w in poly.items():
            for dx, dy in ((0, 0), (1, 0), (0, 1), (-1, -1)):
                new[x + sign * dx, y + sign * dy] += w
        poly = new
    return poly.get((0, 0), 0)


def explicit_T(n):
    total = Fraction(2 * 4**n)
    for j in range(1, n + 1):
        for c in range(min(j, n - j) + 1):
            for d in range(min(j, n - j - c) + 1):
                total += (Fraction(n, j) * (-1)**(c + d) * binom(j, c) * binom(j, d)
                          * binom(n + j - c - d - 1, 2 * j - 1)
                          * 4**(n - j - c - d) * G(c, d))
    return total / 3


check("G(c,d) is the average of g^c conj(g)^d, c, d <= 7",
      all(G(c, d) == average_of_powers(c, d) for c in range(8) for d in range(8)))
check("the explicit formula gives T(n), n = 1 to 30",
      all(explicit_T(n) == T[n] for n in range(1, 31)))

# ------------------------------------------------- the differential equation

K = QQ.frac_field(L)


def P(expr):
    return Poly(expr, s, domain=K)


Fp, F_s, F_L = P(F), P(F).diff(s), P(expand(diff(F, L)))
inv, _, g = gcdex(F_s, Fp)
assert g.degree() == 0


def reduce_form(form):
    """Subtract derivatives of s^k sqrt(F) until the degree is at most 3."""
    while form.degree() > 3:
        k = form.degree() - 4
        exact = (P(k * s**(k - 1)) * Fp if k else P(0)) + P(s**k / 2) * F_s
        form -= exact.mul_ground(form.LC() / exact.LC())
    return form


def d_dL(form):
    """The polynomial B with d/dL (form/sqrt F) = B/sqrt F + d/ds(...)."""
    rhs = P(Rational(-1, 2)) * form * F_L
    beta = (rhs * inv).rem(Fp)
    alpha = (rhs - beta * F_s).quo(Fp)
    assert alpha * Fp + beta * F_s == rhs
    return reduce_form(P(diff(form.as_expr(), L)) + alpha + 2 * beta.diff(s))


forms = [P(L * p_L)]
for _ in range(4):
    forms.append(d_dL(forms[-1]) * P(L))
rows = [[K.convert(f.nth(i)) if not isinstance(f.nth(i), int) else K(f.nth(i))
         for f in forms] for i in range(4)]
M = DomainMatrix(rows, (4, 5), K)
check("exact: the first four derivatives are independent",
      DomainMatrix([row[:4] for row in rows], (4, 4), K).rank() == 4)
rel = [together(x) for x in M.nullspace().to_Matrix().row(0)]
den = 1
for x in rel:
    den = lcm(den, fraction(x)[1])
rel = [Poly(cancel(x * den), L) for x in rel]
common = rel[0]
for x in rel:
    common = gcd(common, x)
rel = [x.quo(common) for x in rel]
scale = ilcm(*[c.q for x in rel for c in x.all_coeffs()])
rel = [x * scale for x in rel]
content = igcd(*[c for x in rel for c in x.all_coeffs()])
if rel[4].LC() < 0:
    content = -content
ode = [[int(c / content) for c in x.all_coeffs()[::-1]] for x in rel]
if sys.argv[1:] == ["write"]:
    with open("ode_T.txt", "w") as f:
        for row in ode:
            f.write(" ".join(map(str, row)) + "\n")
with open("ode_T.txt") as f:
    check("exact: ode_T.txt is the differential equation",
          [[int(c) for c in line.split()] for line in f] == ode)
lead = factor_list(Poly(ode[4][::-1], L))
print("      leading coefficient:", lead[0], [(g.as_expr(), k) for g, k in lead[1]])

# --------------------------------------------------------------- the recurrence

degree = max(map(len, ode)) - 1


def recurrence(n, j):
    """The coefficient of T(n-j) in the recurrence."""
    k = degree - j
    return sum(row[k] * (j - n)**i for i, row in enumerate(ode) if k < len(row))


n_ = symbols("n")
check("exact: order 20, with leading coefficient 3087 n^2 (n-1)(n-2)",
      degree == 20 and
      expand(recurrence(n_, 0) - 3087 * n_**2 * (n_ - 1) * (n_ - 2)) == 0)
seq = T[:3]
for n in range(3, N_TERMS + 1):
    top = -sum(recurrence(n, j) * seq[n - j] for j in range(1, min(n, 20) + 1))
    value = Fraction(top, recurrence(n, 0))
    assert value.denominator == 1
    seq.append(int(value))
check("from T(0), T(1), T(2) the recurrence gives every T(n) counted directly, "
      f"n <= {N_TERMS}", seq == T)

# ------------------------------------------------------ the recurrence of order 8

with open("recurrence_T8.txt") as f:
    short = [Poly([int(c) for c in line.split()][::-1], n_) for line in f]
check("exact: recurrence_T8.txt has order 8, and its polynomials have degree 16",
      len(short) == 9 and all(x.degree() == 16 for x in short))


def holds(m):
    return sum(int(x.eval(m)) * T[m + i] for i, x in enumerate(short)) == 0


check("exact: the recurrence of order 8 holds for n = 0 to 12", all(map(holds, range(13))))
check(f"it also holds for the other T(n) counted directly, n <= {N_TERMS - 8}",
      all(map(holds, range(N_TERMS - 7))))
rest, zero = short[8].div(Poly(7 * (n_ + 6) * (n_ + 7) * (n_ + 8)**2, n_))
check("exact: its leading coefficient has no zero at n >= 0",
      zero.is_zero and all(c > 0 for c in rest.all_coeffs()))


def implies_order_20(m):
    """Do the eight basis solutions of the short recurrence, started at m, satisfy
    the recurrence of order 20 there?"""
    value = [[int(x.eval(m + k)) for x in short] for k in range(13)]
    for start in range(8):
        seq = [Fraction(i == start) for i in range(8)]
        for v in value:
            seq.append(-sum(c * y for c, y in zip(v, seq[-8:])) / v[8])
        if sum(recurrence(m + 20, 20 - i) * y for i, y in enumerate(seq)) != 0:
            return False
    return True


check("exact: it implies the recurrence of order 20 (213 evaluations)",
      all(map(implies_order_20, range(4 + 13 * 16 + 1))))

# --------------------------------------------------------------- the integral


def integral(lam, n_points=4096):
    """The contour integral over |q| = sqrt(R), which should be 3 sum T(n)/lam^n."""
    RR, mm, total = lam * (lam - 4)**2, lam - 1, 0
    for k in range(n_points):
        qq = math.sqrt(RR) * cmath.exp(2j * math.pi * k / n_points)
        ee, ff = mm + qq, mm + RR / qq
        delta = (ee * ff)**2 - 4 * ee**3 - 4 * ff**3 + 18 * ee * ff - 27
        root = cmath.sqrt(delta / RR**2) * RR
        total += lam * (3 * lam**2 - 18 * lam + 18 + ee + ff) / root
    return total / n_points


lam = 400.0
check("the contour integral agrees with the series at L = 400",
      abs(integral(lam) - 3 * sum(T[n] / lam**n for n in range(40))) < 1e-9)

# ------------------------------------------------------------------ the growth

omega = Rational(-1, 2) + sqrt(3) / 2 * I
corner = expand(L * (L - 4)**2 - (3 * omega - L + 1) * (3 * omega.conjugate() - L + 1))
check("exact: p = (L-1)^2 (L-7) where X = Y = Z is a cube root of 1, not 1",
      expand(corner - (L - 1)**2 * (L - 7)) == 0)
check("exact: p = L(L-4)^2 - (L-4)^2 where X = Y = Z = 1",
      expand(L * (L - 4)**2 - (3 - L + 1)**2 - (L - 1) * (L - 4)**2) == 0)
n = N_TERMS
print("      T(n) / estimate at n = 100:",
      round(T[n] / 7**n * n * math.pi * math.sqrt(3) / 7, 4))
print("      a(n) / estimate at n = 100:",
      round(a[n] / 9**n * n * 16 * math.pi / (3 * math.sqrt(3)), 4))
print("      relative error / (28/3)(7/9)^n at n = 100:",
      round(3 * T[n] / honeycomb(n) / (28 / 3 * (7 / 9)**n), 4))
for n in (3, 6, 10, 20, 50):
    print(f"      after {2*n} rolls, a/A = {a[n] / honeycomb(n):.8f}")
print("      T:", *T[:12])
print("all checks passed")
