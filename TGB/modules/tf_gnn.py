"""
TF-TGN: TransFormer-enhanced Temporal Graph Neural Network embedding module.

Based on "TF-TGN: TransFormer-enhanced Temporal Graph Neural Networks
for Link Prediction in Dynamic Graphs" (arXiv: 2409.05477v3).

Replaces graph attention convolution (TransformerConv) with a Transformer
operating on per-node temporal neighbor sequences.

For each node in a batch:
1. Gather its K most recent temporal neighbors with edge features
2. Sort neighbors by time (ascending = past to present)
3. Build sequence: [neighbor_1_feat, ..., neighbor_K_feat, node_self_feat]
4. Apply Transformer Encoder with causal masking
5. Output the self-position embedding as the node's representation

Compared to the original GraphAttentionEmbedding which does O(N*d^2) per layer,
this approach is O(N*K^2) — much faster when K << N.
"""

import math
import torch
import torch.nn as nn
from torch.nn import Linear, LayerNorm, ReLU, Dropout
from torch.nn import TransformerEncoder, TransformerEncoderLayer


class TFTGNEmbedding(nn.Module):
    """
    TF-TGN embedding module.

    Drop-in replacement for GraphAttentionEmbedding.
    Signature: forward(x, last_update, edge_index, t, msg) -> z
    """

    def __init__(self, in_channels, out_channels, msg_dim, time_enc,
                 num_layers=2, nhead=2, dropout=0.1, max_neighbors=10):
        super().__init__()
        self.time_enc = time_enc
        self.max_neighbors = max_neighbors
        edge_dim = msg_dim + time_enc.out_channels
        dim = out_channels

        # Projection: neighbor memory + edge attributes -> transformer dim
        self.neighbor_proj = nn.Sequential(
            Linear(in_channels + edge_dim, dim),
            LayerNorm(dim),
            ReLU(),
        )

        # Projection: self memory -> transformer dim
        self.self_proj = nn.Sequential(
            Linear(in_channels, dim),
            LayerNorm(dim),
            ReLU(),
        )

        # Learned absolute position embeddings
        # Positions 0..K-1 = neighbors (past->present), position K = self
        self.pos_encoding = nn.Embedding(max_neighbors + 1, dim)

        # Transformer Encoder with causal masking
        encoder_layer = TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True,
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, last_update, edge_index, t, msg, **kwargs):
        """
        Args:
            x: (N, in_channels) - node memory states (local n_id indexing)
            last_update: (N,) - last update timestamp per node
            edge_index: (2, E) - neighbor edges [node_idx, neighbor_idx] (local)
            t: (E,) - edge timestamps
            msg: (E, msg_dim) - edge features
        Returns:
            z: (N, out_channels) - node embeddings
        """
        N = x.size(0)
        if edge_index.numel() == 0:
            return self.self_proj(x)

        device = x.device
        K = self.max_neighbors
        dim = self.self_proj[0].out_features

        # 1. Compute edge attributes: time encoding + message
        rel_t = last_update[edge_index[0]] - t
        rel_t_enc = self.time_enc(rel_t.to(x.dtype))  # (E, time_dim)
        edge_attr = torch.cat([rel_t_enc, msg], dim=-1)  # (E, edge_dim)

        # 2. Build neighbor features: neighbor_memory (+) edge_attr
        neighbor_mem = x[edge_index[1]]  # (E, in_channels)
        nfeat = self.neighbor_proj(
            torch.cat([neighbor_mem, edge_attr], dim=-1)
        )  # (E, dim)

        # 3. Group edges by node and sort by time
        nodes = edge_index[0]

        # Sort globally by node ID (stable preserves original order within groups)
        sort_node = torch.argsort(nodes, stable=True)
        sorted_nodes = nodes[sort_node]
        sorted_nfeat = nfeat[sort_node]

        # Unique nodes in sorted order -> consecutive groups
        unique_nodes, counts = torch.unique_consecutive(sorted_nodes, return_counts=True)
        U = unique_nodes.size(0)

        # 4. Init output: self-projection for all nodes (also serves as fallback
        #    for nodes that don't appear in edge_index - they have no neighbors)
        z = self.self_proj(x)  # (N, dim)

        if U == 0:
            return z

        # 5. Build batched neighbor sequences
        # Each sequence: [neighbor_1(oldest), ..., neighbor_K(newest), self]  (K+1 positions)
        # NeighborLoader stores most-recent-first; we reverse to get oldest-first
        batch_seq = torch.zeros(U, K + 1, dim, device=device)
        batch_pad = torch.ones(U, K + 1, dtype=torch.bool, device=device)

        start = 0
        for i in range(U):
            node = unique_nodes[i].item()
            count = counts[i].item()

            # Take up to K most recent neighbors, oldest-first
            n_take = min(count, K)
            if n_take > 0:
                # sorted_nfeat[start:start+count] is most-recent-first
                # we take the last n_take (most recent) and reverse to oldest-first
                batch_seq[i, :n_take] = torch.flip(
                    sorted_nfeat[start+count-n_take:start+count], dims=[0]
                )
            batch_seq[i, K] = z[node]           # self position (always last)
            batch_pad[i, :n_take] = False       # valid neighbors
            batch_pad[i, K] = False             # self is valid

            start += count

        # 6. Add learned position encoding
        positions = torch.arange(K + 1, device=device).unsqueeze(0).expand(U, -1)
        batch_seq = batch_seq + self.pos_encoding(positions)

        # 7. Causal mask: position j sees only positions <= j
        causal_mask = torch.triu(
            torch.full((K + 1, K + 1), float('-inf'), device=device),
            diagonal=1,
        )  # float('-inf') = masked out

        # 8. Run Transformer on full batch
        output = self.transformer(
            batch_seq,                         # (U, K+1, dim)
            mask=causal_mask,                  # (K+1, K+1) - causal
            src_key_padding_mask=batch_pad,    # (U, K+1) - pad
        )  # (U, K+1, dim)

        # 9. Extract self-position embeddings
        z[unique_nodes] = output[:, K, :]

        return z
