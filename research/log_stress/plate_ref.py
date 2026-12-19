"""Independent FP64 first step for a free cloth between y = ±half.

Same physical units as nedo.energy.kernels. The cloth has no gravity,
bending or friction. A negative gap is permitted only for the native law,
so its stationary point can diagnose an incompatibility with strict DAT.
Run this file directly for CPU derivative checks and the 12-case sweep.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def _contact(d, barrier, k, r):
    """Energy, positive normal load and energy curvature for signed gaps."""
    if not barrier:
        p = np.maximum(r - d, 0.)
        load = (k / r) * p**2
        return load * p / 3, load, (2 * k / r) * p
    if np.any(d <= 0):
        raise ValueError("Nonpositive gap in the log barrier")
    u = np.minimum(d / r, 1.)
    q, log_s = u**2 - 1, 2 * np.log(u)
    c = k / (3 * (3 + 2 * np.log(4.)))
    t = 2 * u * log_s + q / u
    return (-c * r**2 * q**2 * log_s, 2 * c * r * q * t,
            -2 * c * (2 * u * t + q * (2 * log_s + 5 + 1 / u**2)))


def _geometry(x, f, dm, area):
    """Use supplied model.dm_inverse and face_area or rebuild in FP64."""
    if dm is None or area is None:
        a, b = (x[f[:, 1:]] - x[f[:, :1]]).transpose(1, 0, 2)
        cross = np.cross(a, b)
        length = np.linalg.norm(cross, axis=1)
        if np.any(length <= 0):
            raise ValueError("Degenerate rest mesh")
        if area is None:
            area = length / 2
        if dm is None:
            e = a / np.linalg.norm(a, axis=1, keepdims=True)
            t = np.cross(cross / length[:, None], e)
            dm = np.linalg.inv(np.stack((e, t), 1) @ np.stack((a, b), 2))
    dm = np.asarray(dm, dtype=float)
    D = np.concatenate((-dm.sum(1, keepdims=True), dm), 1).transpose(0, 2, 1)
    D = sp.csr_matrix((D.ravel(), np.repeat(f, 2, axis=0).ravel(),
                       np.arange(0, D.size + 1, 3)), shape=(2 * len(f), len(x)))
    return sp.kron(D, sp.eye(3), format="csr"), np.asarray(area, dtype=float)


def _membrane(x, B, area, mu, bulk, tangent):
    """Full 3D membrane tangent using the identity in reports/motion/newton3d.py."""
    F = (B @ x.ravel()).reshape(-1, 6)
    a, b = F[:, :3], F[:, 3:]
    cross = np.cross(a, b)
    J = np.linalg.norm(cross, axis=1)
    if np.any(J < 1.e-10):
        raise ValueError("Collapsed reference triangle")
    normal = cross / J[:, None]
    j = np.hstack((np.cross(b, normal), np.cross(normal, a)))
    E = area @ (.5 * mu * ((F**2).sum(1) - 2 * J) + .5 * bulk * (J - 1)**2)
    tau = bulk * (J - 1) - mu
    stress = mu * F + tau[:, None] * j
    g = (B.T @ (area[:, None] * stress).ravel()).reshape(x.shape)
    if not tangent:
        return E, g, None

    # K = Hessian of J²/2 = (|a|²|b|² - (a·b)²)/2.
    def outer(u, v):
        return u[:, :, None] * v[:, None, :]

    def inner(u, v):
        return (u * v).sum(1)[:, None, None]

    I = np.eye(3)
    K = np.empty((len(F), 6, 6))
    K[:, :3, :3] = inner(b, b) * I - outer(b, b)
    K[:, 3:, 3:] = inner(a, a) * I - outer(a, a)
    K[:, :3, 3:] = 2 * outer(a, b) - outer(b, a) - inner(a, b) * I
    K[:, 3:, :3] = K[:, :3, 3:].transpose(0, 2, 1)
    W = mu * np.eye(6) + ((mu + bulk) * outer(j, j) + tau[:, None, None] * K) / J[:, None, None]
    blocks = sp.bsr_matrix((area[:, None, None] * W, np.arange(len(F)), np.arange(len(F) + 1)),
                           shape=(F.size, F.size))
    return E, g, B.T @ blocks @ B


def solve(x, f, mass, dt, vy, half, barrier, *, dm=None, area=None,
          tri_ke=20., tri_ka=40., k=1000., r=.002, tol=1.e-12, max_iter=40):
    """Return (positions, diagnostics) for a uniform initial y velocity.

    All 3N variables are free. Newton starts at the supplied rest pose.
    Both reactions are magnitudes in N. A converged point is checked for
    local positive definiteness on this small mesh, not global optimality.
    """
    x = np.array(x, dtype=float, copy=True)
    f = np.asarray(f, dtype=int)
    m = np.asarray(mass, dtype=float).reshape(-1) / dt**2
    if not isinstance(barrier, (bool, np.bool_)):
        raise TypeError("barrier must be a boolean")
    if len(m) != len(x) or np.any(m <= 0) or half <= 0:
        raise ValueError("Expected one positive mass per vertex and positive plate separation")
    B, area = _geometry(x, f, dm, area)
    target = x.copy()
    target[:, 1] += dt * vy

    def evaluate(z, tangent):
        E, g, H = _membrane(z, B, area, tri_ke, tri_ke + tri_ka, tangent)
        d = z - target
        e, load, curv = _contact(half + z[:, 1:2] * np.array([1., -1.]), barrier, k, r)
        E += .5 * (m @ (d**2).sum(1)) + e.sum()
        g += m[:, None] * d
        g[:, 1] += load[:, 1] - load[:, 0]
        if tangent:
            diag = np.repeat(m, 3)
            diag[1::3] += curv.sum(1)
            H = (H + sp.diags(diag)).tocsc()
        return E, g, H, load.sum(0)

    for it in range(max_iter + 1):
        E, g, H, (lower, upper) = evaluate(x, True)
        norm = np.linalg.norm(g)
        if norm <= tol or it == max_iter:
            break
        p = spsolve(H, -g.ravel()).reshape(x.shape)
        slope = (g * p).sum()
        if not slope < 0:
            raise ArithmeticError("Non-descent plate Newton direction")
        for alpha in .5 ** np.arange(40):
            z = x + alpha * p
            if barrier and np.max(np.abs(z[:, 1])) >= half:
                continue
            Ez, gz, _, _ = evaluate(z, False)
            slack = 1.e-14 * max(1., abs(E))
            if Ez <= E + 1.e-4 * alpha * slope or (Ez <= E + slack and np.linalg.norm(gz) < norm):
                x = z
                break
        else:
            break
    if norm <= tol:
        np.linalg.cholesky(H.toarray())
    gap = half - np.max(np.abs(x[:, 1]))
    return x, dict(grad_N=float(norm), lower_N=float(lower), upper_N=float(upper),
                   min_gap_m=float(gap), iterations=it, converged=bool(norm <= tol),
                   feasible=bool(gap > 0))


def _check():
    n, dt = 9, 1 / 300
    u = np.linspace(-.12, .12, n)
    X, Z = np.meshgrid(u, u, indexing="ij")
    x = np.stack((X, np.zeros_like(X), Z), -1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    f = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    m = np.bincount(f.ravel()) * .03**2 * 4 / 6

    B, area = _geometry(x, f, None, None)
    rng = np.random.default_rng(20261219)
    z = x + rng.normal(size=x.shape) * .001
    p = rng.normal(size=x.shape)
    eps = 1.e-7
    _, g, H = _membrane(z, B, area, 20., 60., True)
    Ep, gp, _ = _membrane(z + eps * p, B, area, 20., 60., False)
    Em, gm, _ = _membrane(z - eps * p, B, area, 20., 60., False)
    np.testing.assert_allclose((Ep - Em) / (2 * eps), (g * p).sum(), rtol=1.e-7)
    np.testing.assert_allclose((gp - gm).ravel() / (2 * eps), H @ p.ravel(), rtol=1.e-7, atol=1.e-7)

    for law in (False, True):
        d = np.array([.00009, .001, .00195, .0021])
        if not law:
            d = np.insert(d, 0, -.0003)
        eps = 1.e-9
        _, load, curv = _contact(d, law, 1000., .002)
        Ep, fp, _ = _contact(d + eps, law, 1000., .002)
        Em, fm, _ = _contact(d - eps, law, 1000., .002)
        np.testing.assert_allclose((Em - Ep) / (2 * eps), load, rtol=1.e-7)
        np.testing.assert_allclose((fm - fp) / (2 * eps), curv, rtol=1.e-7)
        # Both laws are calibrated at d = r/2 to load = k*r/4.
        np.testing.assert_allclose(load[-3], .5, atol=1.e-14, rtol=0)
        for half in (.0015, .0005, .0002):
            for vy in (-.5, -3.):
                z, info = solve(x, f, m, dt, vy, half, law)
                assert info["converged"] and info["feasible"] == (law or vy == -.5)
                net = info["lower_N"] - info["upper_N"]
                np.testing.assert_allclose(net, m @ (z[:, 1] - dt * vy) / dt**2, rtol=0, atol=1.e-10)
                print("log" if law else "native", half, vy, info)


if __name__ == "__main__":
    _check()
