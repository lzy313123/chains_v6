# -*- coding: utf-8 -*-
"""Static graph-transformer baseline (UniMP-style) for supply-chain hyperedge
link prediction. Builds a static graph from train+val hyperedges, learns static
node embeddings with TransformerConv layers, and scores candidate (s,b,p)
triples with the same decoder/loss/evaluation protocol as the main pipeline."""
import os
import sys
import json
import glob
import time
import argparse

os.chdir("/root/autodl-tmp/supply-chains-improved/TGB/modules")
sys.path.insert(0, os.getcwd())

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import TransformerConv

import model_experiments_tsc as ME


class GraphTransformer(nn.Module):
    def __init__(self, num_nodes, in_dim=100, hidden=100, num_layers=2,
                 nhead=2, dropout=0.1):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, in_dim)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(TransformerConv(
                in_dim if i == 0 else hidden, hidden, heads=nhead, concat=False,
                beta=True, dropout=dropout))
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.node_emb.weight, std=0.1)

    def forward(self, edge_index):
        x = self.node_emb.weight
        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, edge_index)
            x_new = norm(x_new)
            x = F.relu(x + x_new) if x.shape == x_new.shape else F.relu(x_new)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


def build_static_graph(data, train_mask, val_mask):
    edges = set()
    for mask in (train_mask, val_mask):
        sub = data[mask]
        for u, v, w in zip(sub.src.tolist(), sub.dst.tolist(), sub.prod.tolist()):
            edges.add((u, v))   # supplier -> buyer
            edges.add((u, w))   # supplier -> product
            edges.add((v, w))   # buyer -> product
    ei = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    return ei


def build_candidates(pos_src, pos_dst, pos_prod, neg_batch_list):
    """Returns (bs, K, 3) candidate node triples, first column = positive."""
    bs = len(pos_src)
    cand = []
    for i in range(bs):
        row = [(int(pos_src[i]), int(pos_dst[i]), int(pos_prod[i]))]
        row += [(int(n[0]), int(n[1]), int(n[2])) for n in neg_batch_list[i]]
        cand.append(row)
    return torch.tensor(cand, dtype=torch.long)


def decode_scores(decoder, z, cand):
    bs, K, _ = cand.shape
    zs = z[cand[:, :, 0]].reshape(bs * K, -1)
    zd = z[cand[:, :, 1]].reshape(bs * K, -1)
    zp = z[cand[:, :, 2]].reshape(bs * K, -1)
    y = decoder(zs, zd, zp).reshape(bs, K)
    return y


def eval_mrr(model, decoder, z, data_loader, neg_sampler, split_mode, evaluator, device):
    model.eval()
    decoder.eval()
    perf = 0.0
    n_events = 0
    with torch.no_grad():
        for batch in data_loader:
            negs = neg_sampler.query_batch(batch.src, batch.dst, batch.prod,
                                           batch.t, split_mode=split_mode)
            cand = build_candidates(batch.src, batch.dst, batch.prod, negs).to(device)
            y = decode_scores(decoder, z, cand)  # (bs, K)
            inp = {"y_pred_pos": y[:, :1], "y_pred_neg": y[:, 1:],
                   "eval_metric": ["mrr"]}
            perf += evaluator.eval(inp)["mrr"] * batch.num_events
            n_events += batch.num_events
    return perf / n_events


def run_experiment(dataset_name, seed, device, num_epoch=100, bs=100, lr=1e-4,
                   patience=10, ignore_patience=20):
    saved_argv = sys.argv
    sys.argv = ["baseline_graphtransformer.py"]
    args, defaults, _ = ME.parse_args()
    sys.argv = saved_argv
    args.dataset = dataset_name
    args.use_inventory = False
    args.num_neighbors = 10
    args.bs = bs
    args.num_epoch = num_epoch
    args.lr = lr
    args.seed = seed
    ME.MODEL_NAME = "TGNPL"

    dir_name = dataset_name.replace("-", "_")
    meta_path = glob.glob("/root/autodl-tmp/supply-chains-improved/TGB/tgb/datasets/%s/*_meta.json" % dir_name)[0]
    with open(meta_path) as f:
        metadata = json.load(f)
    num_nodes = len(metadata["id2entity"])
    ME.NUM_FIRMS = metadata["product_threshold"]
    ME.NUM_PRODUCTS = num_nodes - ME.NUM_FIRMS

    dataset = ME.PyGLinkPropPredDatasetHyper(name=dataset_name, root="datasets")
    data = dataset.get_TemporalData().to(device)
    train_loader, val_loader, test_loader = ME.set_up_data(args, data, dataset)
    evaluator = ME.Evaluator(name=dataset_name)
    edge_index = build_static_graph(data, dataset.train_mask, dataset.val_mask).to(device)

    model = GraphTransformer(num_nodes).to(device)
    decoder = ME.DecoderTGNPL(in_channels=100).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(decoder.parameters()), lr=lr)

    early = ME.EarlyStopMonitor(
        save_model_dir="saved_models", save_model_id="graphtransformer_%s_%d" % (dir_name, seed),
        patience=patience, ignore_patience_num_epoch=ignore_patience)

    dataset.load_train_ns()
    neg_sampler = dataset.negative_sampler
    best_val = 0.0
    for epoch in range(1, num_epoch + 1):
        model.train()
        decoder.train()
        t0 = time.time()
        total_loss = 0.0
        n_batch = 0
        for batch in train_loader:
            opt.zero_grad()
            z = model(edge_index)
            negs = neg_sampler.query_batch(batch.src, batch.dst, batch.prod,
                                           batch.t, split_mode="train")
            cand = build_candidates(batch.src, batch.dst, batch.prod, negs).to(device)
            y = decode_scores(decoder, z, cand)  # (bs, K)
            loss = F.cross_entropy(y, torch.zeros(y.size(0), dtype=torch.long, device=device))
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batch += 1
        epoch_loss = total_loss / max(n_batch, 1)

        dataset.load_val_ns()
        with torch.no_grad():
            z = model(edge_index)
        val_mrr = eval_mrr(model, decoder, z, val_loader, neg_sampler, "val", evaluator, device)
        print("epoch %d | loss %.4f | val mrr %.4f | %.0fs"
              % (epoch, epoch_loss, val_mrr, time.time() - t0), flush=True)
        if val_mrr > best_val:
            best_val = val_mrr
        if early.step_check(val_mrr, {"model": model, "decoder": decoder}):
            print("early stop at epoch", epoch, flush=True)
            break

    early.load_checkpoint({"model": model, "decoder": decoder})
    dataset.load_test_ns()
    with torch.no_grad():
        z = model(edge_index)
    test_mrr = eval_mrr(model, decoder, z, test_loader, neg_sampler, "test", evaluator, device)
    print("seed %d | test mrr %.4f" % (seed, test_mrr), flush=True)
    return test_mrr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="tgbl-hypergraph_synthetic_std,tgbl-hypergraph_synthetic_missing,tgbl-hypergraph_synthetic_shocks")
    ap.add_argument("--num_run", type=int, default=3)
    ap.add_argument("--num_epoch", type=int, default=100)
    ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda:%d" % args.gpu if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    results = {}
    for ds in args.datasets.split(","):
        for run in range(args.num_run):
            seed = run + 1
            key = "%s run%d" % (ds, run)
            print("=== %s (seed %d) ===" % (key, seed), flush=True)
            try:
                mrr = run_experiment(ds, seed, device, args.num_epoch, args.bs, args.lr)
                results[key] = {"test_mrr": round(mrr, 4)}
            except Exception as e:
                import traceback
                traceback.print_exc()
                results[key] = {"error": str(e)}
            with open("/root/autodl-tmp/supply-chains-improved/logs/graphtransformer_results.json", "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
    print("DONE", flush=True)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
