"""
carra2_train.py with PyTorch Lightning: the same network, loss, tiles and
held-out batches, with Lightning handling GPUs, nodes, precision, logging,
checkpoints and Slurm.

    python carra2_train_lightning.py                          # southern Alaska, one GPU
    python carra2_train_lightning.py --data data/carra2_domain --steps 50000 --amp
    sbatch carra2_train_lightning.slurm                       # every GPU of an l40s node

Each GPU draws its own batch of --batch tiles, so the batch per step is --batch
times the number of GPUs. Under Slurm, one task runs per GPU and Lightning reads
the node and GPU counts from Slurm. Shortly before the time limit Slurm sends
SIGUSR1; Lightning then saves a checkpoint and requeues the job, which carries on
from it. Started again by hand, a run continues from the newest checkpoint in
--root unless --fresh is given.

Besides Lightning's checkpoints in --root, the weights are written every
--save-every steps to --out in carra2_train.py's format, for the notebook.
"""

import argparse
import os
import signal
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment

from carra2_train import CHECKPOINT, CHECKPOINT_HOLDOUT, HOLDOUTS, Batches, box, build_model, flow_loss, open_data

# Lightning builds DDP on a side stream, so gradients arrive on another stream than
# the one their accumulator was made on: at most a little synchronization, every step.
if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)


class FlowMatching(L.LightningModule):
    def __init__(self, data="data/carra2_alaska.npz", years=None, holdout=None, batch=24, lr=1e-4,
                 workers=4, seed=0, out=CHECKPOINT):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model("cpu")
        self.beta = torch.distributions.Beta(2.0, 1.0)
        self.history, self.running = [], []

    # Data
    def train_dataloader(self):
        p = self.hparams
        seed = [p.seed, self.global_rank, self.global_step]  # differs by GPU and by restart
        return torch.utils.data.DataLoader(
            Batches(p.data, p.years, p.batch, p.holdout, seed), batch_size=None, num_workers=p.workers,
            pin_memory=True, persistent_workers=p.workers > 0, prefetch_factor=4 if p.workers else None)

    def val_dataloader(self):
        """carra2_train.py's 10 fixed held-out batches with their times; every GPU scores all of them."""
        p = self.hparams
        data = open_data(p.data, p.years)
        self.swe_factor, self.hgt_factor = data.swe_factor, data.hgt_factor
        test_on = {"inside": box(data, p.holdout)} if p.holdout else {}
        state = np.random.get_state()
        np.random.seed(0)
        held_out = [data.sample(24, test_set=True, **test_on) for _ in range(10)]
        np.random.set_state(state)
        with torch.random.fork_rng():
            torch.manual_seed(0)
            held_t = [self.beta.sample((24, 1, 1, 1)) for _ in held_out]
        if self.global_rank == 0:
            print(f"{self.trainer.world_size} GPU(s), {p.batch * self.trainer.world_size} tiles per step, "
                  f"{data.depth()} training and {data.depth(True)} test fields of {data.h} x {data.w} cells",
                  flush=True)
        return torch.utils.data.DataLoader([(*b, t) for b, t in zip(held_out, held_t)], batch_size=None)

    # Steps
    def on_train_start(self):
        torch.manual_seed(self.hparams.seed + 1000 * self.global_rank + self.global_step)

    def training_step(self, batch, _):
        loss = flow_loss(self.model, batch, self.beta.sample((len(batch[0]), 1, 1, 1)).to(self.device))
        self.running.append(loss.detach())
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, index):
        *batch, t = batch
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(1 + index)  # the same noise at every evaluation
            loss = flow_loss(self.model, batch, t)
        self.log("test_loss", loss, sync_dist=True)

    def on_validation_epoch_end(self):
        if not self.running:
            return
        train = self.trainer.strategy.reduce(torch.stack(self.running).mean(), reduce_op="mean").item()
        self.running = []
        test = self.trainer.callback_metrics["test_loss"].item()
        self.history.append((self.global_step, train, test))
        if self.global_rank == 0:
            print(f"{self.global_step:6d}  train {train:.4f}  test {test:.4f}", flush=True)
            out = Path(self.hparams.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": self.model.state_dict(), "history": self.history, "swe_factor": self.swe_factor,
                        "hgt_factor": self.hgt_factor, "data": self.hparams.data}, f"{out}.tmp")
            os.replace(f"{out}.tmp", out)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr)

    # The loss history travels with Lightning's checkpoints.
    def on_save_checkpoint(self, checkpoint):
        checkpoint["history"] = self.history

    def on_load_checkpoint(self, checkpoint):
        self.history = checkpoint.get("history", [])


def newest_checkpoint(root):
    """Lightning's requeue checkpoint or last.ckpt, whichever is newer."""
    found = list(Path(root).glob("hpc_ckpt_*.ckpt")) + list(Path(root).glob("checkpoints/last.ckpt"))
    return str(max(found, key=os.path.getmtime)) if found else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/carra2_alaska.npz", help="Alaska npz, or a whole-domain folder")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=24, help="tiles per GPU and step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--holdout", choices=HOLDOUTS, help="region to withhold; test loss is then inside it")
    parser.add_argument("--years", type=int, nargs="+", help="training years (default: all but the test years)")
    parser.add_argument("--workers", type=int, default=4, help="processes per GPU that cut tiles")
    parser.add_argument("--amp", action="store_true", help="bfloat16 mixed precision (L40S, A100, H100)")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--devices", default="auto", help="GPUs per node (default: all, or Slurm's tasks per node)")
    parser.add_argument("--root", help="Lightning's checkpoints and logs (default: runs/<name of --out>)")
    parser.add_argument("--fresh", action="store_true", help="ignore checkpoints in --root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="weights for the notebook, in carra2_train.py's format")
    args = parser.parse_args()
    out = args.out or (CHECKPOINT_HOLDOUT.format(args.holdout) if args.holdout else CHECKPOINT)
    root = args.root or f"runs/{Path(out).stem}"

    torch.manual_seed(args.seed)  # every process builds the same initial weights
    module = FlowMatching(args.data, args.years, args.holdout, args.batch, args.lr, args.workers, args.seed, out)
    slurm = SLURMEnvironment.detect()
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices if args.devices == "auto" else int(args.devices),
        num_nodes=int(os.environ.get("SLURM_NNODES", 1)) if slurm else 1,
        strategy="auto",
        plugins=[SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR1)] if slurm else None,
        precision="bf16-mixed" if args.amp else "32-true",
        max_steps=args.steps, val_check_interval=args.save_every, check_val_every_n_epoch=None,
        num_sanity_val_steps=0, use_distributed_sampler=False, log_every_n_steps=50,
        default_root_dir=root,
        logger=[CSVLogger(root, name="logs"), TensorBoardLogger(root, name="tensorboard")],
        # Saved after each evaluation: last.ckpt, and the step with the lowest test loss.
        callbacks=[ModelCheckpoint(dirpath=f"{root}/checkpoints", monitor="test_loss", save_top_k=1, save_last=True,
                                   filename="best-step{step}", auto_insert_metric_name=False),
                   LearningRateMonitor()],
        enable_progress_bar=not slurm,
    )
    trainer.fit(module, ckpt_path=None if args.fresh else newest_checkpoint(root))


if __name__ == "__main__":
    main()
