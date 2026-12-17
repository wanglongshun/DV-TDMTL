"""Fold-local expression representations and masked trace-norm regression."""
import math

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from predict import encode


def representation(raw, primary, device):
    # Preserve input order when the full feature panel is used.
    keep = min(3000, raw.shape[1]) if primary else raw.shape[1]
    indices = np.arange(raw.shape[1])
    if keep < len(indices):
        indices = np.argpartition(np.nanvar(raw, axis=0), -keep)[-keep:]
    selected = raw[:, indices].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(selected).astype(np.float32, copy=False)
    rank = min(128 if primary else 64, len(raw) - 1, keep)
    if rank < 1:
        raise ValueError("PCA needs at least two fitting cells and one gene")
    torch.manual_seed(2026)
    matrix = torch.tensor(scaled, device=device)
    _, _, basis = torch.pca_lowrank(matrix, q=rank, center=False, niter=4)
    coords = (matrix @ basis).cpu().numpy()
    return dict(top_indices=indices, feature_means=np.nanmean(selected, axis=0),
                scaler_mean=scaler.mean_.astype(np.float32),
                scaler_scale=scaler.scale_.astype(np.float32).clip(1e-12),
                components=basis.cpu().numpy(), coordinate_mean=coords.mean(0, keepdims=True),
                coordinate_scale=coords.std(0, keepdims=True).clip(1e-6))


def lipschitz(x, mask, n):
    vectors = x.new_ones((x.shape[1], mask.shape[1]))
    vectors /= torch.linalg.vector_norm(vectors, dim=0, keepdim=True)

    def hessian(v):
        return x.T @ (mask * (x @ v)) / n

    for _ in range(35):
        v = hessian(vectors)
        vectors = v / torch.linalg.vector_norm(v, dim=0, keepdim=True).clamp_min(1e-12)
    return float((vectors * hessian(vectors)).sum(0).max()) * 1.02 + 1e-12


def shrink(w, threshold):
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    return (u * (s - threshold).clamp_min(0)) @ vh


def trace_fit(x, y, mask, n, lam, lip, primary):
    """Accelerated proximal steps. The two estimators use different stopping tests."""
    w = x.new_zeros((x.shape[1], y.shape[1]))
    z, momentum, last, stable = w, 1., math.inf, 0

    def loss(a):
        return (mask * (x @ a - y).square()).sum() / (2 * n)

    def gradient(a):
        return x.T @ (mask * (x @ a - y)) / n

    def relative(a):
        g = gradient(a)
        step = a - shrink(a - g / lip, lam / lip)
        divisor = max(float(torch.linalg.vector_norm(g)), lam * math.sqrt(min(a.shape)), 1e-12)
        return float(torch.linalg.vector_norm(lip * step)) / divisor

    for i in range(1, (5000 if primary else 500) + 1):
        grad = gradient(z)
        new = shrink(z - grad / lip, lam / lip)
        if primary:
            initial = loss(z)
            for _ in range(60):
                delta = new - z
                if loss(new) <= initial + (grad * delta).sum() + lip * delta.square().sum() / 2 + 1e-13:
                    break
                lip *= 2
                new = shrink(z - grad / lip, lam / lip)
            else:
                raise RuntimeError("Primary line search failed")
        t = (1 + math.sqrt(1 + 4 * momentum * momentum)) / 2
        z = new + ((momentum - 1) / t) * (new - w)
        w, momentum = new, t
        if primary and i % 20 == 0 and relative(w) <= 1e-5:
            if relative(w.float().double()) >= 2e-5:
                raise RuntimeError("Primary precision check failed")
            return w.float().numpy()
        if not primary and i % 10 == 0:
            value = float(loss(w) + lam * torch.linalg.svdvals(w).sum())
            change = abs(last - value) / max(abs(value), 1e-12)
            stable = stable + 1 if i >= 40 and change < 1e-6 else 0
            last = value
            if stable >= 3:
                return w.numpy()
    raise RuntimeError("Trace-norm solver did not converge within its iteration budget")


def standardized(frame):
    cells, row = np.unique(frame.cell_line_name.to_numpy(str), return_inverse=True)
    drugs, col = np.unique(frame.pubchem_id.to_numpy(str), return_inverse=True)
    response = frame.response.to_numpy(float)
    counts = np.bincount(col)
    mean = np.bincount(col, weights=response) / counts
    sd = np.sqrt((np.bincount(col, weights=response**2) / counts - mean**2).clip(0)).clip(1e-6)
    target = torch.zeros((len(cells), len(drugs)), dtype=torch.float32)
    mask = torch.zeros_like(target)
    target[row, col] = torch.tensor((response - mean[col]) / sd[col], dtype=torch.float32)
    mask[row, col] = 1
    return cells, drugs.tolist(), mean.astype(np.float32), sd.astype(np.float32), target, mask


@torch.no_grad()
def views(frame, expression, union, ratios, primary_device, auxiliary=False):
    cells, drugs, means, scales, y, mask = standardized(frame)
    raw = expression.get_feature_matrix("gene_expression", cells)
    name = "auxiliary" if auxiliary else "primary"
    if auxiliary:
        raw = raw[:, union]
    prep = representation(raw, not auxiliary, "cpu" if auxiliary else primary_device)
    params = {f"{name}_{k}": v for k, v in dict(prep, means=means, scales=scales).items()}
    x = encode(raw, params, name)
    n = len(frame)
    lip = lipschitz(x, mask, n)
    if auxiliary:
        counts = mask.sum(1, keepdim=True)
        average = (mask * y).sum(1, keepdim=True) / counts
        weighted = x * torch.sqrt(counts)
        gram = weighted.T @ weighted / n
        rho = float(torch.linalg.eigvalsh(gram)[-1]) + 1e-12
        rhs = x.T @ (counts * average) / n
    else:
        x, y, mask = x.double(), y.double(), mask.double()
        gram = x.T @ (mask.sum(1, keepdim=True) * x) / n
        rho = float(torch.linalg.eigvalsh(gram)[-1])
        rhs = x.T @ (mask * y).sum(1, keepdim=True) / n
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    ridge = torch.linalg.solve(gram + (rho + max(rho, 1.) * 1e-8) * eye, rhs)
    residual = y - x @ ridge
    maximum = float(torch.linalg.svdvals(x.T @ (mask * residual) / n)[0])
    # In the direct primary model the ridge reference only sets the penalty scale.
    params[name + "_cell_weight"] = ridge.flatten().numpy() if auxiliary else np.zeros(x.shape[1], np.float32)
    for ratio in ratios:
        w = trace_fit(x, residual if auxiliary else y, mask, n, ratio * maximum, lip, not auxiliary)
        yield drugs, dict(params, **{name + "_weight": w})
