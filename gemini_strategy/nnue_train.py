"""RTX 3060 GPU Trainer for GomokuMixNNUE (Strictly D4-Symmetric Dual-Head Incremental NNUE).

Architecture (100% bit-exact with C++ AVX2 gemini_nnue.cpp & nnue_datagen.cpp):
  - Shared Pattern Embeddings: T_own[3321, 32], T_opp[3321, 32], b_cell[32]
      For each active empty cell in near_bb_:
        feat_my = clamp(sum_d T_own[canon_my[d]] + sum_d T_opp[canon_opp[d]] + b_cell, 0, 1)
        feat_op = clamp(sum_d T_own[canon_opp[d]] + sum_d T_opp[canon_my[d]] + b_cell, 0, 1)
  - Global Accumulator:
        acc_my = sum_{pos in near_bb} feat_my[pos] / 16.0   (32 dims)
        acc_op = sum_{pos in near_bb} feat_op[pos] / 16.0   (32 dims)
  - Critic (Value) Head:
        concat([acc_my, acc_op, threat_feats(16)]) -> 80 -> 64 (clamp 0..4) -> 32 (clamp 0..4) -> 1 logit
  - Actor (Move-Ordering Policy) Head:
        concat([feat_my[pos], feat_op[pos]]) -> 64 -> 16 (clamp 0..4) -> 1 logit per active cell

Exports exact binary format "GMN1" v1 (~880 KB) for zero-overhead C++ AVX2 loading!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STRATEGY_DIR = Path(__file__).resolve().parent
FE_DLL_PATH = STRATEGY_DIR / "nnue_fe.dll"

NNUE_NUM_CANON = 3321
NNUE_C = 32
NNUE_THREAT_DIM = 16
NNUE_IN_DIM = NNUE_C * 2 + NNUE_THREAT_DIM  # 80
NNUE_H1 = 64
NNUE_H2 = 32
NNUE_POL_H = 16
NNUE_MAGIC = 0x474D4E31

SAMPLE_DTYPE = np.dtype(
    [
        ("board", np.uint8, 225),
        ("side_to_move", np.uint8),
        ("best_move", np.uint8),
        ("outcome", np.int8),
        ("search_score", np.int32),
        ("game_id", np.int32),
        ("ply", np.uint16),
        ("flags", np.uint16),
        ("pad", np.uint8, 16),
    ],
    align=False,
)
assert SAMPLE_DTYPE.itemsize == 256


def _load_fe_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(FE_DLL_PATH))
    lib.extract_nnue_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.extract_nnue_batch.restype = None
    return lib


class GomokuMixNNUE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.T_own = nn.Parameter(torch.empty(NNUE_NUM_CANON, NNUE_C))
        self.T_opp = nn.Parameter(torch.empty(NNUE_NUM_CANON, NNUE_C))
        self.b_cell = nn.Parameter(torch.zeros(NNUE_C))
        nn.init.normal_(self.T_own, mean=0.0, std=0.08)
        nn.init.normal_(self.T_opp, mean=0.0, std=0.08)

        self.fc1 = nn.Linear(NNUE_IN_DIM, NNUE_H1)
        self.fc2 = nn.Linear(NNUE_H1, NNUE_H2)
        self.fc3 = nn.Linear(NNUE_H2, 1)

        self.pol1 = nn.Linear(NNUE_C * 2, NNUE_POL_H)
        self.pol2 = nn.Linear(NNUE_POL_H, 1)

    def forward(
        self,
        mask: torch.Tensor,       # (B, 225) float32 0/1
        canon_my: torch.Tensor,   # (B, 225, 4) int64
        canon_opp: torch.Tensor,  # (B, 225, 4) int64
        threat: torch.Tensor,     # (B, 16) float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly D4-symmetric & color-symmetric cell feature construction
        sum_own_my = F.embedding(canon_my, self.T_own).sum(dim=2)
        sum_opp_my = F.embedding(canon_opp, self.T_opp).sum(dim=2)
        sum_own_op = F.embedding(canon_opp, self.T_own).sum(dim=2)
        sum_opp_op = F.embedding(canon_my, self.T_opp).sum(dim=2)

        m = mask.unsqueeze(-1)
        feat_my = torch.clamp(sum_own_my + sum_opp_my + self.b_cell, 0.0, 1.0) * m
        feat_op = torch.clamp(sum_own_op + sum_opp_op + self.b_cell, 0.0, 1.0) * m

        acc_my = feat_my.sum(dim=1) * (1.0 / 16.0)
        acc_op = feat_op.sum(dim=1) * (1.0 / 16.0)

        x = torch.cat((acc_my, acc_op, threat), dim=1)
        h1 = torch.clamp(self.fc1(x), 0.0, 4.0)
        h2 = torch.clamp(self.fc2(h1), 0.0, 4.0)
        val_logit = self.fc3(h2).squeeze(1)

        # Lightweight cell policy head (shares feat_my & feat_op!)
        cell_pair = torch.cat((feat_my, feat_op), dim=-1)  # (B, 225, 64)
        ph = torch.clamp(self.pol1(cell_pair), 0.0, 4.0)
        pol_logits = self.pol2(ph).squeeze(-1)  # (B, 225)
        pol_logits = pol_logits.masked_fill(mask < 0.5, -1e9)
        return val_logit, pol_logits

    @torch.no_grad()
    def export_binary(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(struct.pack("<II", NNUE_MAGIC, 1))
            tensors = [
                self.T_own,
                self.T_opp,
                self.b_cell,
                self.fc1.weight,
                self.fc1.bias,
                self.fc2.weight,
                self.fc2.bias,
                self.fc3.weight.squeeze(0),
                self.fc3.bias.squeeze(0),
                self.pol1.weight,
                self.pol1.bias,
                self.pol2.weight.squeeze(0),
                self.pol2.bias.squeeze(0),
            ]
            for t in tensors:
                arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)
                f.write(arr.tobytes())


class FastBatchExtractor:
    """Zero-allocation reusable C++ batch feature extractor."""

    def __init__(self, max_batch: int) -> None:
        self.lib = _load_fe_lib()
        self.max_batch = max_batch
        self.mask = np.empty((max_batch, 225), dtype=np.uint8)
        self.c_my = np.empty((max_batch, 225, 4), dtype=np.uint16)
        self.c_op = np.empty((max_batch, 225, 4), dtype=np.uint16)
        self.threat = np.empty((max_batch, NNUE_THREAT_DIM), dtype=np.float32)

    def extract(self, boards: np.ndarray, sides: np.ndarray, device: torch.device):
        bs = len(boards)
        b_arr = np.ascontiguousarray(boards, dtype=np.uint8)
        s_arr = np.ascontiguousarray(sides, dtype=np.uint8)
        self.lib.extract_nnue_batch(
            bs,
            b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.c_my.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.c_op.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self.threat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        t_mask = torch.from_numpy(self.mask[:bs]).to(device=device, dtype=torch.float32, non_blocking=True)
        t_my = torch.from_numpy(self.c_my[:bs].astype(np.int64)).to(device=device, non_blocking=True)
        t_op = torch.from_numpy(self.c_op[:bs].astype(np.int64)).to(device=device, non_blocking=True)
        t_th = torch.from_numpy(self.threat[:bs]).to(device=device, non_blocking=True)
        return t_mask, t_my, t_op, t_th


def load_datasets(paths: list[str]) -> np.ndarray:
    chunks = []
    game_offset = 0
    for p in paths:
        arr = np.fromfile(p, dtype=SAMPLE_DTYPE)
        if len(arr) == 0:
            continue
        arr = arr.copy()
        arr["game_id"] = arr["game_id"] + game_offset
        game_offset = int(arr["game_id"].max()) + 1
        chunks.append(arr)
        print(f"Loaded {len(arr):,} samples from {p}", flush=True)
    if not chunks:
        raise RuntimeError("No training samples loaded!")
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-pt", default="")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--lambda-search", type=float, default=0.55)
    parser.add_argument("--score-scale", type=float, default=1200.0)
    parser.add_argument("--pol-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training GomokuMixNNUE on {device} | epochs={args.epochs} bs={args.batch_size} lr={args.lr}", flush=True)

    data = load_datasets(args.data)
    # Leakage-free split by game_id (92% train / 8% val)
    gids = np.unique(data["game_id"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(gids)
    n_val_g = max(1, int(len(gids) * 0.08))
    val_gid_set = set(gids[:n_val_g].tolist())
    is_val = np.isin(data["game_id"], list(val_gid_set))
    train_data = data[~is_val]
    val_data = data[is_val]
    print(f"Total: {len(data):,} | Train: {len(train_data):,} ({len(gids)-n_val_g} games) | Val: {len(val_data):,} ({n_val_g} games)", flush=True)

    model = GomokuMixNNUE().to(device)
    if args.init_pt and Path(args.init_pt).is_file():
        model.load_state_dict(torch.load(args.init_pt, map_location=device, weights_only=True))
        print(f"Initialized from checkpoint: {args.init_pt}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GomokuMixNNUE params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)
    extractor = FastBatchExtractor(args.batch_size)

    best_val_loss = float("inf")
    out_bin = Path(args.out)
    out_pt = out_bin.with_suffix(".pt")
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(train_data))
        tr_v_loss = 0.0
        tr_p_loss = 0.0
        tr_cnt = 0

        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            batch = train_data[idx]
            bs = len(batch)
            t_mask, t_my, t_op, t_th = extractor.extract(batch["board"], batch["side_to_move"], device)

            sc = torch.from_numpy(batch["search_score"].astype(np.float32)).to(device)
            out_01 = torch.from_numpy((batch["outcome"].astype(np.float32) + 1.0) * 0.5).to(device)
            sc_prob = torch.sigmoid(sc / args.score_scale)
            target_v = args.lambda_search * sc_prob + (1.0 - args.lambda_search) * out_01
            target_mv = torch.from_numpy(batch["best_move"].astype(np.int64)).to(device)

            val_logit, pol_logits = model(t_mask, t_my, t_op, t_th)
            loss_v = F.binary_cross_entropy_with_logits(val_logit, target_v)

            # Only compute policy loss where best_move is inside near_bb_ mask
            valid_pol = t_mask[torch.arange(bs, device=device), target_mv] > 0.5
            if valid_pol.any():
                loss_p = F.cross_entropy(pol_logits[valid_pol], target_mv[valid_pol], label_smoothing=0.03)
            else:
                loss_p = torch.zeros((), device=device)

            loss = loss_v + args.pol_weight * loss_p
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_v_loss += float(loss_v.item()) * bs
            tr_p_loss += float(loss_p.item()) * bs
            tr_cnt += bs

        scheduler.step()

        # Validation
        model.eval()
        val_v_loss = 0.0
        val_out_bce = 0.0
        val_p_loss = 0.0
        val_out_correct = 0
        val_out_decisive = 0
        val_top1 = 0
        val_top3 = 0
        val_cnt = 0
        with torch.inference_mode():
            for start in range(0, len(val_data), args.batch_size):
                batch = val_data[start : start + args.batch_size]
                bs = len(batch)
                t_mask, t_my, t_op, t_th = extractor.extract(batch["board"], batch["side_to_move"], device)
                sc = torch.from_numpy(batch["search_score"].astype(np.float32)).to(device)
                out_raw = torch.from_numpy(batch["outcome"].astype(np.float32)).to(device)
                out_01 = (out_raw + 1.0) * 0.5
                target_v = args.lambda_search * torch.sigmoid(sc / args.score_scale) + (1.0 - args.lambda_search) * out_01
                target_mv = torch.from_numpy(batch["best_move"].astype(np.int64)).to(device)

                val_logit, pol_logits = model(t_mask, t_my, t_op, t_th)
                val_v_loss += float(F.binary_cross_entropy_with_logits(val_logit, target_v).item()) * bs
                val_out_bce += float(F.binary_cross_entropy_with_logits(val_logit, out_01).item()) * bs

                dec = out_raw != 0
                if dec.any():
                    pred_win = val_logit[dec] > 0.0
                    true_win = out_raw[dec] > 0.0
                    val_out_correct += int((pred_win == true_win).sum().item())
                    val_out_decisive += int(dec.sum().item())

                valid_pol = t_mask[torch.arange(bs, device=device), target_mv] > 0.5
                if valid_pol.any():
                    vp = pol_logits[valid_pol]
                    vm = target_mv[valid_pol]
                    val_p_loss += float(F.cross_entropy(vp, vm).item()) * int(valid_pol.sum().item())
                    val_top1 += int((vp.argmax(dim=-1) == vm).sum().item())
                    top3 = vp.topk(3, dim=-1).indices
                    val_top3 += int((top3 == vm.unsqueeze(-1)).any(dim=-1).sum().item())
                val_cnt += bs

        val_v_avg = val_v_loss / max(1, val_cnt)
        val_out_bce_avg = val_out_bce / max(1, val_cnt)
        val_out_acc = val_out_correct / max(1, val_out_decisive)
        val_t1 = val_top1 / max(1, val_cnt)
        val_t3 = val_top3 / max(1, val_cnt)
        elapsed = time.perf_counter() - t_start

        rec = {
            "epoch": epoch,
            "train_v": round(tr_v_loss / max(1, tr_cnt), 5),
            "train_p": round(tr_p_loss / max(1, tr_cnt), 4),
            "val_v": round(val_v_avg, 5),
            "val_out_bce": round(val_out_bce_avg, 5),
            "val_out_acc": round(val_out_acc, 4),
            "val_pol_top1": round(val_t1, 4),
            "val_pol_top3": round(val_t3, 4),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"Ep {epoch:2d}/{args.epochs} | tr_v={rec['train_v']:.4f} val_v={rec['val_v']:.4f} "
            f"| out_bce={rec['val_out_bce']:.4f} out_acc={rec['val_out_acc']*100:.2f}% "
            f"| pol@1={rec['val_pol_top1']*100:.1f}% pol@3={rec['val_pol_top3']*100:.1f}% | {elapsed:.1f}s",
            flush=True,
        )

        if val_v_avg < best_val_loss:
            best_val_loss = val_v_avg
            model.export_binary(out_bin)
            torch.save(model.state_dict(), out_pt)

    meta_path = out_bin.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "data": args.data,
                "total_samples": int(len(data)),
                "train_samples": int(len(train_data)),
                "val_samples": int(len(val_data)),
                "params": int(n_params),
                "best_val_v": round(best_val_loss, 5),
                "history": history,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved best NNUE weights to {out_bin} ({out_bin.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
