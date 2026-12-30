"""Two sigmoid units, two bounded targets, identical unperturbed observations."""
from paths import RESULTS
from mpmath import mp

mp.dps = 90
N = 9
X = [mp.mpf(t)/10 for t in [3, 6, 9, 14, 19, 25, 33, 46, 61]]
ETA = mp.mpf(20)
G = mp.mpf("0.0195")
S = 1 - ETA * G


def dot(a, b):
    return mp.fdot(a, b) / N


def basis(s):
    f = [mp.sigmoid(s*x) for x in X]
    p = [y*(1-y) for y in f]
    return (mp.matrix(f), mp.matrix([x*z for x, z in zip(X, p)]),
            mp.matrix([x*x*z*(1-2*y) for x, z, y in zip(X, p, f)]),
            mp.matrix([x**3*z*(1-6*z) for x, z in zip(X, p)]))


def telemetry(s, y):
    f, d, h, _ = basis(s)
    r = f-y
    # At u=0, L_u = L_su = 0 by exchange symmetry.
    return dot(r, r)/2, dot(r, d), dot(r, h)+dot(d, d), dot(r, h)


def curvature(y):
    f, d, h, w = basis(1)
    k = dot(f-y, h)
    kp = dot(d, h) + dot(f-y, w)
    _, g1, _, k1 = telemetry(S, y)
    return k1*(1-ETA*k)**2 - ETA*g1*kp


def loss_grad(s, u, y):
    a, da, _, _ = basis(s+u)
    b, db, _, _ = basis(s-u)
    r = (a+b)/2 - y
    return dot(r, r)/2, dot(r, (da+db)/2), dot(r, (da-db)/2)


def make_targets():
    f, d, h, w = basis(1)
    mat = mp.matrix([list(d), list(h)]).T
    projection = mat * mp.inverse(mat.T*mat) * N

    def base(k):
        return f - projection * mp.matrix([G, k])

    k = mp.findroot(lambda value: curvature(base(value)), "-0.0205")
    y0 = base(k)
    jets = mp.matrix([list(v) for v in [f, d, h, *basis(S)[:3]]]).T
    z = w - jets * mp.lu_solve(jets.T*jets, jets.T*w)
    delta = mp.mpf(".02")*z/mp.norm(z)
    return y0+delta, y0-delta


def main():
    a, b = make_targets()
    assert all(0 < v < 1 for y in (a, b) for v in y)
    gap = max(abs(l-r) for s in (1, S) for l, r in zip(telemetry(s, a), telemetry(s, b)))
    assert gap < mp.mpf("1e-60")
    assert curvature(a)*curvature(b) < 0
    lines = ["Numerical witness, 90-digit working precision",
             "Maximum difference in observed loss, gradient or Hessian = "+mp.nstr(gap, 6)]
    for name, y in zip(("A", "B"), (a, b)):
        l, g, h, k = telemetry(1, y)
        assert k < 0 and abs(g-G) < mp.mpf("1e-60")
        lines += [f"Case {name}", "Soft targets = "+mp.nstr(list(y), 24),
                  "Initial split curvature = "+mp.nstr(k, 18),
                  "After-update split curvature = "+mp.nstr(curvature(y), 18)]
        for radius in ("0.001", "0.0001", "0.00001"):
            u = mp.mpf(radius)
            pre, gs, gu = loss_grad(mp.mpf(1), u, y)
            post, _, _ = loss_grad(1-ETA*gs, u-ETA*gu, y)
            diff = post-telemetry(S, y)[0]
            assert pre < l and diff*curvature(y) > 0
            lines.append(f"radius {radius}  instant delta {mp.nstr(pre-l, 10)}  "
                         f"delayed delta {mp.nstr(diff, 10)}  "
                         f"scaled delayed delta {mp.nstr(2*diff/u**2, 12)}")
    text = "\n".join(lines)+"\n"
    print(text, end="")
    (RESULTS / "witness.txt").write_text(text)


if __name__ == "__main__":
    main()
