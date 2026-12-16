"""Point cloud evaluation metrics (CD, EMD, F-score, MMD, COV, 1-NN, JSD)."""
import warnings
import torch
import numpy as np
from scipy.stats import entropy
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm
from tqdm import tqdm


def _chamfer_3d_dist():
    """Lazy singleton for the JIT Chamfer Distance module."""
    if not hasattr(_chamfer_3d_dist, '_instance'):
        from metrics.ChamferDistancePytorch.chamfer3D.dist_chamfer_3D import chamfer_3DDist
        _chamfer_3d_dist._instance = chamfer_3DDist()
    return _chamfer_3d_dist._instance


def _fscore(dist1, dist2, threshold=0.001):
    """Lazy wrapper for fscore to keep the import lightweight."""
    from metrics.ChamferDistancePytorch.fscore import fscore
    return fscore(dist1, dist2, threshold)


def _emd_available():
    try:
        from metrics.PyTorchEMD.emd import earth_mover_distance
        _emd_available._fn = earth_mover_distance
        return True
    except Exception:
        return False


def _emd_fn():
    if not _emd_available():
        raise RuntimeError(
            "PyTorchEMD is not installed. Run scripts/install_extensions.sh or "
            "cd metrics/PyTorchEMD && python setup.py install"
        )
    return _emd_available._fn


def dist_chamfer_python(a, b):
    """Pure PyTorch Chamfer distance (fallback when CUDA ext is unavailable).

    Args:
        a, b: tensors of shape [B, N, 3].

    Returns:
        dist1, dist2: squared nearest-neighbor distances [B, N].
    """
    x, y = a, b
    bs, num_points, points_dim = x.size()
    xx = torch.bmm(x, x.transpose(2, 1))
    yy = torch.bmm(y, y.transpose(2, 1))
    zz = torch.bmm(x, y.transpose(2, 1))
    diag_ind = torch.arange(0, num_points, device=a.device).long()
    rx = xx[:, diag_ind, diag_ind].unsqueeze(1).expand_as(xx)
    ry = yy[:, diag_ind, diag_ind].unsqueeze(1).expand_as(yy)
    P = rx.transpose(2, 1) + ry - 2 * zz
    return P.min(1)[0], P.min(2)[0]


def _chamfer_dist(a, b):
    """Compute Chamfer distances, preferring CUDA implementation with CPU fallback."""
    try:
        dl, dr, _, _ = _chamfer_3d_dist()(a, b)
        return dl, dr
    except Exception as e:
        warnings.warn(f"CUDA Chamfer distance failed ({e}), falling back to pure PyTorch.")
        return dist_chamfer_python(a, b)


def EMD_CD(sample_pcs, ref_pcs, batch_size, reduced=True):
    """Compute EMD-CD metrics over two matched point cloud sets.

    Args:
        sample_pcs, ref_pcs: tensors [N, P, 3].
        batch_size: batch size for metric computation.
        reduced: if True return means, else per-sample values.

    Returns:
        dict with MMD-l1_CD, MMD-l2_CD, MMD-EMD, fscore.
    """
    N_sample = sample_pcs.shape[0]
    N_ref = ref_pcs.shape[0]
    assert N_sample == N_ref, "REF:%d SMP:%d" % (N_ref, N_sample)

    cd1_lst = []
    cd2_lst = []
    emd_lst = []
    fs_lst = []
    iterator = range(0, N_sample, batch_size)
    use_emd = _emd_available()

    for b_start in iterator:
        b_end = min(N_sample, b_start + batch_size)
        sample_batch = sample_pcs[b_start:b_end]
        ref_batch = ref_pcs[b_start:b_end]

        dl, dr = _chamfer_dist(sample_batch.cuda(), ref_batch.cuda())
        fs = _fscore(dl, dr)[0].cpu()
        fs_lst.append(fs)

        dl1 = torch.mean(torch.sqrt(dl), dim=1)
        dr1 = torch.mean(torch.sqrt(dr), dim=1)
        cd1_lst.append((dl1 + dr1) / 2)

        dl2 = torch.mean(dl, dim=1)
        dr2 = torch.mean(dr, dim=1)
        cd2_lst.append(dl2 + dr2)

        if use_emd:
            emd_batch = _emd_fn()(sample_batch.cuda(), ref_batch.cuda(), transpose=False)
            emd_lst.append(emd_batch)
        else:
            emd_lst.append(torch.zeros(dl.shape[0], device='cpu'))

    if reduced:
        cd1 = torch.cat(cd1_lst).mean()
        cd2 = torch.cat(cd2_lst).mean()
        emd = torch.cat(emd_lst).mean()
    else:
        cd1 = torch.cat(cd1_lst)
        cd2 = torch.cat(cd2_lst)
        emd = torch.cat(emd_lst)

    fs_lst = torch.cat(fs_lst).mean()
    results = {
        'MMD-l1_CD': cd1,
        'MMD-l2_CD': cd2,
        'MMD-EMD': emd,
        'fscore': fs_lst,
    }
    return results


def l2_cd(pcs1, pcs2):
    dist1, dist2 = _chamfer_dist(pcs1.cuda(), pcs2.cuda())
    dist1 = torch.mean(dist1, dim=1)
    dist2 = torch.mean(dist2, dim=1)
    return torch.sum(dist1 + dist2)


def l1_cd(pcs1, pcs2):
    dist1, dist2 = _chamfer_dist(pcs1.cuda(), pcs2.cuda())
    dist1 = torch.mean(torch.sqrt(dist1), 1)
    dist2 = torch.mean(torch.sqrt(dist2), 1)
    return torch.sum(dist1 + dist2) / 2


def emd(pcs1, pcs2):
    dists = _emd_fn()(pcs1.cuda(), pcs2.cuda())
    return torch.sum(dists)


def f_score(pcs1, pcs2):
    dist1, dist2 = _chamfer_dist(pcs1.cuda(), pcs2.cuda())
    dists = _fscore(dist1, dist2)[0].cpu()
    return torch.sum(dists)


def _pairwise_EMD_CD_(sample_pcs, ref_pcs, batch_size, accelerated_cd=True):
    N_sample = sample_pcs.shape[0]
    N_ref = ref_pcs.shape[0]
    all_cd = []
    all_emd = []
    use_emd = _emd_available()

    for sample_b_start in tqdm(range(N_sample), desc='Pairwise metrics'):
        sample_batch = sample_pcs[sample_b_start]

        cd_lst = []
        emd_lst = []
        for ref_b_start in range(0, N_ref, batch_size):
            ref_b_end = min(N_ref, ref_b_start + batch_size)
            ref_batch = ref_pcs[ref_b_start:ref_b_end]

            batch_size_ref = ref_batch.size(0)
            sample_batch_exp = sample_batch.view(1, -1, 3).expand(batch_size_ref, -1, -1).contiguous()

            dl, dr = _chamfer_dist(sample_batch_exp.cuda(), ref_batch.cuda())
            cd_lst.append((dl.mean(dim=1) + dr.mean(dim=1)).view(1, -1).detach().cpu())

            if use_emd:
                emd_batch = _emd_fn()(sample_batch_exp.cuda(), ref_batch.cuda(), transpose=False)
            else:
                emd_batch = torch.zeros(dl.shape[0], device='cpu')
            emd_lst.append(emd_batch.view(1, -1).detach().cpu())

        cd_lst = torch.cat(cd_lst, dim=1)
        emd_lst = torch.cat(emd_lst, dim=1)
        all_cd.append(cd_lst)
        all_emd.append(emd_lst)

    all_cd = torch.cat(all_cd, dim=0)
    all_emd = torch.cat(all_emd, dim=0)
    return all_cd, all_emd


def knn(Mxx, Mxy, Myy, k, sqrt=False):
    n0 = Mxx.size(0)
    n1 = Myy.size(0)
    label = torch.cat((torch.ones(n0), torch.zeros(n1))).to(Mxx)
    M = torch.cat((torch.cat((Mxx, Mxy), 1), torch.cat((Mxy.transpose(0, 1), Myy), 1)), 0)
    if sqrt:
        M = M.abs().sqrt()
    INFINITY = float('inf')
    val, idx = (M + torch.diag(INFINITY * torch.ones(n0 + n1).to(Mxx))).topk(k, 0, False)

    count = torch.zeros(n0 + n1).to(Mxx)
    for i in range(k):
        count = count + label.index_select(0, idx[i])
    pred = torch.ge(count, (float(k) / 2) * torch.ones(n0 + n1).to(Mxx)).float()

    s = {
        'tp': (pred * label).sum(),
        'fp': (pred * (1 - label)).sum(),
        'fn': ((1 - pred) * label).sum(),
        'tn': ((1 - pred) * (1 - label)).sum(),
    }
    s.update({
        'precision': s['tp'] / (s['tp'] + s['fp'] + 1e-10),
        'recall': s['tp'] / (s['tp'] + s['fn'] + 1e-10),
        'acc_t': s['tp'] / (s['tp'] + s['fn'] + 1e-10),
        'acc_f': s['tn'] / (s['tn'] + s['fp'] + 1e-10),
        'acc': torch.eq(label, pred).float().mean(),
    })
    return s


def lgan_mmd_cov(all_dist):
    N_sample, N_ref = all_dist.size(0), all_dist.size(1)
    min_val_fromsmp, min_idx = torch.min(all_dist, dim=1)
    min_val, _ = torch.min(all_dist, dim=0)
    mmd = min_val.mean()
    mmd_smp = min_val_fromsmp.mean()
    cov = float(min_idx.unique().view(-1).size(0)) / float(N_ref)
    cov = torch.tensor(cov).to(all_dist)
    return {
        'lgan_mmd': mmd,
        'lgan_cov': cov,
        'lgan_mmd_smp': mmd_smp,
    }


def compute_all_metrics(sample_pcs, ref_pcs, batch_size):
    results = {}

    M_rs_cd, M_rs_emd = _pairwise_EMD_CD_(ref_pcs, sample_pcs, batch_size)

    res_cd = lgan_mmd_cov(M_rs_cd.t())
    results.update({"%s-CD" % k: v for k, v in res_cd.items()})

    res_emd = lgan_mmd_cov(M_rs_emd.t())
    results.update({"%s-EMD" % k: v for k, v in res_emd.items()})

    M_rr_cd, M_rr_emd = _pairwise_EMD_CD_(ref_pcs, ref_pcs, batch_size)
    M_ss_cd, M_ss_emd = _pairwise_EMD_CD_(sample_pcs, sample_pcs, batch_size)

    one_nn_cd_res = knn(M_rr_cd, M_rs_cd, M_ss_cd, 1, sqrt=False)
    results.update({"1-NN-CD-%s" % k: v for k, v in one_nn_cd_res.items() if 'acc' in k})

    one_nn_emd_res = knn(M_rr_emd, M_rs_emd, M_ss_emd, 1, sqrt=False)
    results.update({"1-NN-EMD-%s" % k: v for k, v in one_nn_emd_res.items() if 'acc' in k})

    return results


def unit_cube_grid_point_cloud(resolution, clip_sphere=False):
    grid = np.ndarray((resolution, resolution, resolution, 3), np.float32)
    spacing = 1.0 / float(resolution - 1)
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):
                grid[i, j, k, 0] = i * spacing - 0.5
                grid[i, j, k, 1] = j * spacing - 0.5
                grid[i, j, k, 2] = k * spacing - 0.5

    if clip_sphere:
        grid = grid.reshape(-1, 3)
        grid = grid[norm(grid, axis=1) <= 0.5]
    return grid, spacing


def jsd_between_point_cloud_sets(sample_pcs, ref_pcs, resolution=28):
    in_unit_sphere = True
    sample_grid_var = entropy_of_occupancy_grid(sample_pcs, resolution, in_unit_sphere)[1]
    ref_grid_var = entropy_of_occupancy_grid(ref_pcs, resolution, in_unit_sphere)[1]
    return jensen_shannon_divergence(sample_grid_var, ref_grid_var)


def entropy_of_occupancy_grid(pclouds, grid_resolution, in_sphere=False, verbose=False):
    epsilon = 10e-4
    bound = 0.5 + epsilon
    if abs(np.max(pclouds)) > bound or abs(np.min(pclouds)) > bound:
        if verbose:
            warnings.warn('Point-clouds are not in unit cube.')

    if in_sphere and np.max(np.sqrt(np.sum(pclouds ** 2, axis=2))) > bound:
        if verbose:
            warnings.warn('Point-clouds are not in unit sphere.')

    grid_coordinates, _ = unit_cube_grid_point_cloud(grid_resolution, in_sphere)
    grid_coordinates = grid_coordinates.reshape(-1, 3)
    grid_counters = np.zeros(len(grid_coordinates))
    grid_bernoulli_rvars = np.zeros(len(grid_coordinates))
    nn = NearestNeighbors(n_neighbors=1).fit(grid_coordinates)

    for pc in pclouds:
        _, indices = nn.kneighbors(pc)
        indices = np.squeeze(indices)
        for i in indices:
            grid_counters[i] += 1
        indices = np.unique(indices)
        for i in indices:
            grid_bernoulli_rvars[i] += 1

    acc_entropy = 0.0
    n = float(len(pclouds))
    for g in grid_bernoulli_rvars:
        if g > 0:
            p = float(g) / n
            acc_entropy += entropy([p, 1.0 - p])

    return acc_entropy / len(grid_counters), grid_counters


def jensen_shannon_divergence(P, Q):
    if np.any(P < 0) or np.any(Q < 0):
        raise ValueError('Negative values.')
    if len(P) != len(Q):
        raise ValueError('Non equal size.')

    P_ = P / np.sum(P)
    Q_ = Q / np.sum(Q)

    e1 = entropy(P_, base=2)
    e2 = entropy(Q_, base=2)
    e_sum = entropy((P_ + Q_) / 2.0, base=2)
    res = e_sum - ((e1 + e2) / 2.0)

    res2 = _jsdiv(P_, Q_)
    if not np.allclose(res, res2, atol=10e-5, rtol=0):
        warnings.warn('Numerical values of two JSD methods don\'t agree.')

    return res


def _jsdiv(P, Q):
    def _kldiv(A, B):
        a = A.copy()
        b = B.copy()
        idx = np.logical_and(a > 0, b > 0)
        a = a[idx]
        b = b[idx]
        return np.sum([v for v in a * np.log2(a / b)])

    P_ = P / np.sum(P)
    Q_ = Q / np.sum(Q)
    M = 0.5 * (P_ + Q_)
    return 0.5 * (_kldiv(P_, M) + _kldiv(Q_, M))
