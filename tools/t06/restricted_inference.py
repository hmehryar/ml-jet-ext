"""Pure cached-logit kernels. No filesystem, model, training or split access."""
import numpy as np
import torch


def condition_grid(protocol):
    return [(a, q, ai, qi) for a, ai in protocol['factor_alpha'].items()
            for q, qi in protocol['factor_q0'].items()]


def _mask(indices, count):
    if not indices or list(indices) != sorted(set(indices)) or any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError('Candidate indices must be sorted, unique and in range')
    return list(indices)


def rank_logits(alpha, q0, ai, qi, device='cpu'):
    """Rank in historical float32, normalize probabilities in float64.

    Original global indices are returned; stable ties use ascending indices.
    Only actual retained columns are materialized, not sentinel logits.
    """
    if device not in ('cpu', 'cuda'):
        raise ValueError('Device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent fallback')
    a, q = np.asarray(alpha), np.asarray(q0)
    if (a.ndim != 2 or q.ndim != 2 or len(a) != len(q) or not len(a)
            or a.dtype != np.float32 or q.dtype != np.float32
            or not np.isfinite(a).all() or not np.isfinite(q).all()):
        raise ValueError('Expected aligned finite nonempty float32 logit matrices')
    ai, qi = _mask(ai, a.shape[1]), _mask(qi, q.shape[1])
    with torch.inference_mode():
        x, z = (torch.as_tensor(v, device=device) for v in (a, q))
        ia, iq = (torch.tensor(v, dtype=torch.long, device=device) for v in (ai, qi))
        u, v = x[:, ia], z[:, iq]
        scores = (u[:, :, None] + v[:, None, :]).reshape(len(a), -1)
        if not torch.isfinite(scores).all(): raise ValueError('Nonfinite joint scores')
        ids = (ia[:, None] * q.shape[1] + iq[None, :]).flatten()
        pa, pq = torch.softmax(x.double(), 1), torch.softmax(z.double(), 1)
        ma, mq = pa[:, ia].sum(1), pq[:, iq].sum(1)
        result = dict(alpha_order=ia[torch.argsort(u, dim=1, descending=True, stable=True)],
                      q0_order=iq[torch.argsort(v, dim=1, descending=True, stable=True)],
                      joint_order=ids[torch.argsort(scores, dim=1, descending=True, stable=True)],
                      alpha_logp=torch.log_softmax(u.double(), 1), q0_logp=torch.log_softmax(v.double(), 1),
                      alpha_excluded=(1-ma).clamp(0,1), q0_excluded=(1-mq).clamp(0,1),
                      joint_excluded=(1-ma*mq).clamp(0,1))
        return {k:t.cpu().numpy() for k,t in result.items()}
