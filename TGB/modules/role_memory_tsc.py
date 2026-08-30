"""
TSC v6: candidate-set-relative calibration.
Instead of feeding absolute statistics into the encoder, the TSC columns are
normalized inside each event's candidate group (positive + its negatives), so
the model sees *where the candidate ranks among its alternatives* - directly
aligned with the MRR ranking objective. Raw stats: exclusivity, freshness, PMI.

Role-aware dual memory module for SC-TGN link prediction.

This module is inspired by TIGER's dual-memory idea, but adapted to
supply-chain hyperedge link prediction.

It does NOT replace the original TGNPLMemory. Instead, it maintains an
auxiliary role-aware memory over historical supply-chain relations:

    (src, dst, prod)
    (src, dst)
    (src, prod)
    (dst, prod)

The module enhances z_src, z_dst, z_prod before DecoderTGNPL.
It is designed to affect link prediction only.

Optional TSC:
    Triadic Specificity Calibration (TSC) adds two relation-specificity
    features that measure whether the complete triadic relation
    (src, dst, prod) provides stronger historical evidence than its
    decomposed pairwise role relations.
"""

import math
from typing import Dict, Tuple, Optional

import torch
from torch import Tensor, nn


class RoleMemoryEnhancer(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        raw_msg_dim: int,
        num_firms: Optional[int] = None,
        num_products: Optional[int] = None,
        role_mem_dim: int = None,
        alpha: float = 0.9,
        tau: float = 10.0,
        dropout: float = 0.1,
        init_scale: float = 0.1,
        use_tsc: bool = False,
        tsc_scale: float = 1.0,
        device=None,
    ):
        super().__init__()

        self.emb_dim = emb_dim
        self.raw_msg_dim = raw_msg_dim
        self.num_firms = num_firms
        self.num_products = num_products
        self.role_mem_dim = role_mem_dim if role_mem_dim is not None else emb_dim
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.device = device

        # Triadic Specificity Calibration.
        # If enabled, add:
        #   tsc_count   = log_count(s,b,p) - mean(log_count(s,b), log_count(s,p), log_count(b,p))
        #   tsc_recency = recency(s,b,p)   - mean(recency(s,b),   recency(s,p),   recency(b,p))
        self.use_tsc = bool(use_tsc)
        self.tsc_scale = float(tsc_scale)

        stat_dim = 11 if self.use_tsc else 8
        ema_msg_dim = 4 * raw_msg_dim
        input_dim = stat_dim + ema_msg_dim

        self.ctx_encoder = nn.Sequential(
            nn.Linear(input_dim, self.role_mem_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.role_mem_dim, self.role_mem_dim),
            nn.ReLU(),
        )

        self.ctx_norm = nn.LayerNorm(self.role_mem_dim)

        self.src_delta = nn.Linear(self.role_mem_dim, emb_dim)
        self.dst_delta = nn.Linear(self.role_mem_dim, emb_dim)
        self.prod_delta = nn.Linear(self.role_mem_dim, emb_dim)

        # Small residual scale. tanh keeps it bounded.
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

        self.reset_state()

    def reset_state(self):
        """
        Reset all non-parametric role memories.
        """
        # EMA memories of raw messages.
        self.mem_sbp: Dict[Tuple[int, int, int], Tensor] = {}
        self.mem_sb: Dict[Tuple[int, int], Tensor] = {}
        self.mem_sp: Dict[Tuple[int, int], Tensor] = {}
        self.mem_bp: Dict[Tuple[int, int], Tensor] = {}

        # Historical counts.
        self.count_sbp: Dict[Tuple[int, int, int], int] = {}
        self.count_sb: Dict[Tuple[int, int], int] = {}
        self.count_sp: Dict[Tuple[int, int], int] = {}
        self.count_bp: Dict[Tuple[int, int], int] = {}

        # Node marginal degrees and total event count (for PMI-style expected count).
        self.deg_src: Dict[int, int] = {}
        self.deg_dst: Dict[int, int] = {}
        self.deg_prod: Dict[int, int] = {}
        self.total_events: int = 0

        # Last timestamps.
        self.last_sbp: Dict[Tuple[int, int, int], float] = {}
        self.last_sb: Dict[Tuple[int, int], float] = {}
        self.last_sp: Dict[Tuple[int, int], float] = {}
        self.last_bp: Dict[Tuple[int, int], float] = {}

    def _to_list(self, x):
        if torch.is_tensor(x):
            return x.detach().cpu().tolist()
        return list(x)

    def _zero_msg(self, device):
        return torch.zeros(self.raw_msg_dim, dtype=torch.float32, device=device)

    def _get_msg_mem(self, store, key, device):
        if key not in store:
            return self._zero_msg(device)
        return store[key].to(device)

    def _log_count(self, store, key):
        return math.log1p(store.get(key, 0))

    def _recency(self, store, key, curr_t):
        if key not in store:
            return 0.0
        delta = max(float(curr_t) - float(store[key]), 0.0)
        return math.exp(-delta / self.tau)

    @torch.no_grad()
    def update(self, src: Tensor, dst: Tensor, prod: Tensor, t: Tensor, msg: Tensor):
        """
        Update role-aware memories with ground-truth positive hyperedges.

        Important:
            This function must be called AFTER prediction and loss computation
            for the current batch, otherwise it causes temporal leakage.
        """
        src_list = self._to_list(src)
        dst_list = self._to_list(dst)
        prod_list = self._to_list(prod)
        t_list = self._to_list(t)

        msg_cpu = msg.detach().float().cpu()

        for i, (s, d, p, ts) in enumerate(zip(src_list, dst_list, prod_list, t_list)):
            s, d, p = int(s), int(d), int(p)
            ts = float(ts)

            key_sbp = (s, d, p)
            key_sb = (s, d)
            key_sp = (s, p)
            key_bp = (d, p)

            event_msg = msg_cpu[i]
            amt = float(event_msg[0]) if event_msg.numel() > 0 else 0.0  # amount is always first feature in msg

            self._ema_update(self.mem_sbp, key_sbp, event_msg)
            self._ema_update(self.mem_sb, key_sb, event_msg)
            self._ema_update(self.mem_sp, key_sp, event_msg)
            self._ema_update(self.mem_bp, key_bp, event_msg)

            self.count_sbp[key_sbp] = self.count_sbp.get(key_sbp, 0) + 1
            self.count_sb[key_sb] = self.count_sb.get(key_sb, 0) + 1
            self.count_sp[key_sp] = self.count_sp.get(key_sp, 0) + 1
            self.count_bp[key_bp] = self.count_bp.get(key_bp, 0) + 1

            self.deg_src[s] = self.deg_src.get(s, 0) + 1
            self.deg_dst[d] = self.deg_dst.get(d, 0) + 1
            self.deg_prod[p] = self.deg_prod.get(p, 0) + 1
            self.total_events += 1

            self.last_sbp[key_sbp] = ts
            self.last_sb[key_sb] = ts
            self.last_sp[key_sp] = ts
            self.last_bp[key_bp] = ts

    def _ema_update(self, store, key, event_msg: Tensor):
        if key not in store:
            store[key] = event_msg.clone()
        else:
            store[key] = self.alpha * store[key] + (1.0 - self.alpha) * event_msg

    def _build_role_features(self, src: Tensor, dst: Tensor, prod: Tensor, t: Tensor, device, num_samples: int = None):
        src_list = self._to_list(src)
        dst_list = self._to_list(dst)
        prod_list = self._to_list(prod)
        t_list = self._to_list(t)

        eps = 1e-6
        raw = []      # per candidate: 8 base stats + (exclusivity, freshness, pmi)
        msg_rows = [] # per candidate: concatenated EMA messages of the 4 roles

        for s, d, p, ts in zip(src_list, dst_list, prod_list, t_list):
            s, d, p = int(s), int(d), int(p)
            ts = float(ts)

            key_sbp = (s, d, p)
            key_sb = (s, d)
            key_sp = (s, p)
            key_bp = (d, p)

            c_sbp = self._log_count(self.count_sbp, key_sbp)
            c_sb = self._log_count(self.count_sb, key_sb)
            c_sp = self._log_count(self.count_sp, key_sp)
            c_bp = self._log_count(self.count_bp, key_bp)

            r_sbp = self._recency(self.last_sbp, key_sbp, ts)
            r_sb = self._recency(self.last_sb, key_sb, ts)
            r_sp = self._recency(self.last_sp, key_sp, ts)
            r_bp = self._recency(self.last_bp, key_bp, ts)

            base = [c_sbp, c_sb, c_sp, c_bp, r_sbp, r_sb, r_sp, r_bp]

            msg_row = torch.cat(
                [
                    self._get_msg_mem(self.mem_sbp, key_sbp, device),
                    self._get_msg_mem(self.mem_sb, key_sb, device),
                    self._get_msg_mem(self.mem_sp, key_sp, device),
                    self._get_msg_mem(self.mem_bp, key_bp, device),
                ],
                dim=0,
            )
            msg_rows.append(msg_row.detach().cpu())

            if self.use_tsc:
                cnt_sbp = self.count_sbp.get(key_sbp, 0)
                cnt_sb = self.count_sb.get(key_sb, 0)
                cnt_sp = self.count_sp.get(key_sp, 0)
                cnt_bp = self.count_bp.get(key_bp, 0)
                frac_sb = cnt_sbp / (cnt_sb + eps)
                frac_sp = cnt_sbp / (cnt_sp + eps)
                frac_bp = cnt_sbp / (cnt_bp + eps)
                tsc_excl = max(frac_sb, frac_sp, frac_bp)

                r_max = max(r_sb, r_sp, r_bp)
                tsc_fresh = r_sbp / (r_max + eps)

                deg_s = self.deg_src.get(s, 0)
                deg_d = self.deg_dst.get(d, 0)
                deg_p = self.deg_prod.get(p, 0)
                T = max(self.total_events, 1)
                exp_sbp = deg_s * deg_d * deg_p / max(T * T, 1.0)
                tsc_pmi = math.log1p(cnt_sbp) - math.log1p(exp_sbp)

                raw.append(base + [tsc_excl, tsc_fresh, tsc_pmi])
            else:
                raw.append(base)

        n_cols = (11 if self.use_tsc else 8) + 4 * self.raw_msg_dim
        if not raw:
            return torch.zeros((0, n_cols), dtype=torch.float32, device=device)

        stat_feat = torch.tensor(raw, dtype=torch.float32, device=device)  # [N, 8 or 11]

        if self.use_tsc and num_samples is not None and num_samples > 1 and stat_feat.size(0) >= num_samples:
            # Candidate-set-relative calibration: candidates are laid out per event
            # (row-wise flatten of bs x num_samples), so normalize the three TSC
            # columns inside each candidate group via min-max. The model then sees
            # the candidate's relative standing among its alternatives (0..1),
            # which is what MRR actually ranks on.
            n = stat_feat.size(0)
            n_groups = n // num_samples
            tsc = stat_feat[:, 8:].view(n_groups, num_samples, 3)
            vmin = tsc.min(dim=1, keepdim=True).values
            vmax = tsc.max(dim=1, keepdim=True).values
            const_mask = (vmax - vmin) < eps
            rel = (tsc - vmin) / (vmax - vmin).clamp(min=eps)
            rel = torch.where(const_mask, torch.full_like(rel, 0.5), rel)
            stat_feat = torch.cat([stat_feat[:, :8], self.tsc_scale * rel.view(n, 3)], dim=1)

        msg_t = torch.stack(msg_rows, dim=0).to(device)  # [N, 4*raw_msg_dim]
        return torch.cat([stat_feat, msg_t], dim=1)

    def forward(
        self,
        z_src: Tensor,
        z_dst: Tensor,
        z_prod: Tensor,
        src: Tensor,
        dst: Tensor,
        prod: Tensor,
        t: Tensor,
        num_samples: int = None,
    ):
        """
        Enhance z_src, z_dst, z_prod for link prediction.

        Args:
            z_src:  Tensor, [num_candidates, emb_dim]
            z_dst:  Tensor, [num_candidates, emb_dim]
            z_prod: Tensor, [num_candidates, emb_dim]
            src/dst/prod/t: flattened candidate hyperedge ids/timestamps

        Returns:
            enhanced z_src, z_dst, z_prod
        """
        device = z_src.device

        role_feat = self._build_role_features(src, dst, prod, t, device, num_samples=num_samples)
        ctx = self.ctx_encoder(role_feat)
        ctx = self.ctx_norm(ctx)

        scale = torch.tanh(self.res_scale)

        z_src = z_src + scale * self.src_delta(ctx)
        z_dst = z_dst + scale * self.dst_delta(ctx)
        z_prod = z_prod + scale * self.prod_delta(ctx)

        return z_src, z_dst, z_prod
