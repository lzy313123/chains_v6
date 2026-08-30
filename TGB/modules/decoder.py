"""
Decoder modules for dynamic link prediction

"""

import torch
import torch.nn.init as init
from torch.nn import Linear
import torch.nn.functional as F

class DecoderTGNPL(torch.nn.Module):
    """
    Decoder for TGN-PL, used for link prediction and amount prediction.
    Compared to TGN decoder (below):
    - we have three input embeddings instead of two, because of hyperedge,
    - we concatenate then pass through lin_hidden,
    - we remove the final sigmoid since our loss, softmax cross-entropy,
      uses non-normalized logits.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.lin_hidden = Linear(in_channels * 3, in_channels)
        self.lin_final = Linear(in_channels, 1)

    def forward(self, z_src, z_dst, z_prod):
        h = self.lin_hidden(torch.cat([z_src, z_dst, z_prod], dim=1))
        h = h.relu()
        return self.lin_final(h)


class RoleAwareDecoderTGNPL(torch.nn.Module):
    """
    Role-aware hyperedge decoder for supply-chain events.

    Compared with DecoderTGNPL, this module gives supplier, buyer, and
    product embeddings separate projections, then explicitly models pairwise
    and three-way interactions before producing one logit/value.
    """

    def __init__(self, in_channels, hidden_channels=None, dropout=0.1):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = in_channels

        self.src_proj = Linear(in_channels, hidden_channels)
        self.dst_proj = Linear(in_channels, hidden_channels)
        self.prod_proj = Linear(in_channels, hidden_channels)

        self.mlp = torch.nn.Sequential(
            Linear(hidden_channels * 7, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            Linear(hidden_channels, 1),
        )

    def forward(self, z_src, z_dst, z_prod):
        z_src = self.src_proj(z_src)
        z_dst = self.dst_proj(z_dst)
        z_prod = self.prod_proj(z_prod)

        h = torch.cat([
            z_src,
            z_dst,
            z_prod,
            z_src * z_dst,
            z_src * z_prod,
            z_dst * z_prod,
            z_src * z_dst * z_prod,
        ], dim=1)
        return self.mlp(h)


class RoleGatedDecoderTGNPL(torch.nn.Module):
    """
    Role-gated hyperedge decoder for supply-chain link prediction.

    This decoder keeps a residual base score from the original concatenation
    decoder, and adds a gated interaction score from supplier-buyer,
    supplier-product, buyer-product, and full hyperedge interactions.
    """

    def __init__(self, in_channels, hidden_channels=None, dropout=0.1):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = in_channels

        self.src_proj = Linear(in_channels, hidden_channels)
        self.dst_proj = Linear(in_channels, hidden_channels)
        self.prod_proj = Linear(in_channels, hidden_channels)

        self.base_mlp = torch.nn.Sequential(
            Linear(in_channels * 3, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            Linear(hidden_channels, 1),
        )

        self.sb_gate = Linear(hidden_channels * 2, hidden_channels)
        self.sp_gate = Linear(hidden_channels * 2, hidden_channels)
        self.bp_gate = Linear(hidden_channels * 2, hidden_channels)
        self.hyper_gate = Linear(hidden_channels * 3, hidden_channels)

        self.interaction_mlp = torch.nn.Sequential(
            Linear(hidden_channels * 7, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            Linear(hidden_channels, 1),
        )

    def forward(self, z_src, z_dst, z_prod):
        s = self.src_proj(z_src)
        d = self.dst_proj(z_dst)
        p = self.prod_proj(z_prod)

        sb = torch.sigmoid(self.sb_gate(torch.cat([s, d], dim=1))) * (s * d)
        sp = torch.sigmoid(self.sp_gate(torch.cat([s, p], dim=1))) * (s * p)
        bp = torch.sigmoid(self.bp_gate(torch.cat([d, p], dim=1))) * (d * p)
        hyper = torch.sigmoid(self.hyper_gate(torch.cat([s, d, p], dim=1))) * (s * d * p)

        h = torch.cat([s, d, p, sb, sp, bp, hyper], dim=1)
        return self.base_mlp(torch.cat([z_src, z_dst, z_prod], dim=1)) + self.interaction_mlp(h)
