"""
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
"""

import math
from typing import Dict, Tuple

import torch
from torch import Tensor, nn


class RoleMemoryEnhancer(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        raw_msg_dim: int,
        role_mem_dim: int = None,
        alpha: float = 0.9,
        tau: float = 10.0,
        dropout: float = 0.1,
        init_scale: float = 0.1,
        device=None,
    ):
        super().__init__()

        self.emb_dim = emb_dim
        self.raw_msg_dim = raw_msg_dim
        self.role_mem_dim = role_mem_dim if role_mem_dim is not None else emb_dim
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.device = device

        stat_dim = 8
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

            self._ema_update(self.mem_sbp, key_sbp, event_msg)
            self._ema_update(self.mem_sb, key_sb, event_msg)
            self._ema_update(self.mem_sp, key_sp, event_msg)
            self._ema_update(self.mem_bp, key_bp, event_msg)

            self.count_sbp[key_sbp] = self.count_sbp.get(key_sbp, 0) + 1
            self.count_sb[key_sb] = self.count_sb.get(key_sb, 0) + 1
            self.count_sp[key_sp] = self.count_sp.get(key_sp, 0) + 1
            self.count_bp[key_bp] = self.count_bp.get(key_bp, 0) + 1

            self.last_sbp[key_sbp] = ts
            self.last_sb[key_sb] = ts
            self.last_sp[key_sp] = ts
            self.last_bp[key_bp] = ts

    def _ema_update(self, store, key, event_msg: Tensor):
        if key not in store:
            store[key] = event_msg.clone()
        else:
            store[key] = self.alpha * store[key] + (1.0 - self.alpha) * event_msg

    def _build_role_features(self, src: Tensor, dst: Tensor, prod: Tensor, t: Tensor, device):
        src_list = self._to_list(src)
        dst_list = self._to_list(dst)
        prod_list = self._to_list(prod)
        t_list = self._to_list(t)

        feats = []

        for s, d, p, ts in zip(src_list, dst_list, prod_list, t_list):
            s, d, p = int(s), int(d), int(p)
            ts = float(ts)

            key_sbp = (s, d, p)
            key_sb = (s, d)
            key_sp = (s, p)
            key_bp = (d, p)

            stat_feat = torch.tensor(
                [
                    self._log_count(self.count_sbp, key_sbp),
                    self._log_count(self.count_sb, key_sb),
                    self._log_count(self.count_sp, key_sp),
                    self._log_count(self.count_bp, key_bp),
                    self._recency(self.last_sbp, key_sbp, ts),
                    self._recency(self.last_sb, key_sb, ts),
                    self._recency(self.last_sp, key_sp, ts),
                    self._recency(self.last_bp, key_bp, ts),
                ],
                dtype=torch.float32,
                device=device,
            )

            msg_feat = torch.cat(
                [
                    self._get_msg_mem(self.mem_sbp, key_sbp, device),
                    self._get_msg_mem(self.mem_sb, key_sb, device),
                    self._get_msg_mem(self.mem_sp, key_sp, device),
                    self._get_msg_mem(self.mem_bp, key_bp, device),
                ],
                dim=0,
            )

            feats.append(torch.cat([stat_feat, msg_feat], dim=0))

        return torch.stack(feats, dim=0)

    def forward(
        self,
        z_src: Tensor,
        z_dst: Tensor,
        z_prod: Tensor,
        src: Tensor,
        dst: Tensor,
        prod: Tensor,
        t: Tensor,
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

        role_feat = self._build_role_features(src, dst, prod, t, device)
        ctx = self.ctx_encoder(role_feat)
        ctx = self.ctx_norm(ctx)

        scale = torch.tanh(self.res_scale)

        z_src = z_src + scale * self.src_delta(ctx)
        z_dst = z_dst + scale * self.dst_delta(ctx)
        z_prod = z_prod + scale * self.prod_delta(ctx)

        return z_src, z_dst, z_prod