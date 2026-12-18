"""
carra2_train.py with PyTorch Lightning: the same network, loss, tiles and
held-out batches, with Lightning handling GPUs, nodes, precision, logging,
checkpoints and Slurm.

    python carra2_train_lightning.py --data data/carra2.zarr --steps 50000 --amp
    python carra2_train_lightning.py --data data/carra2_alaska.npz   # the notebook's Alaska data
    python carra2_train_lightning.py --data data/carra2_pr_cesm2.zarr --tile 128 --out checkpoints/carra2_pr_cesm2.pt
    sbatch carra2_train_lightning.slurm                       # every GPU of an l40s node

Each GPU draws its own batch of --batch tiles, so the batch per step is --batch
times the number of GPUs. Under Slurm, one task runs per GPU and Lightning reads
the node and GPU counts from Slurm. Shortly before the time limit Slurm sends
SIGUSR1; Lightning then saves a checkpoint and requeues the job, which carries on
from it. Started again by hand, a run continues from the newest checkpoint in
--root unless --fresh is given.

Progress is one bar over --steps: steps done, speed, time left, the running
training loss and the test loss of the last evaluation (every --save-every
steps). It redraws at most every --refresh seconds, so a Slurm log stays small;
`tail -f` on the log shows it live. Losses are also in runs/<name>/logs/ (CSV)
and runs/<name>/tensorboard/.

Data come from carra2_datamodule.CARRA2DataModule. Besides Lightning's checkpoints in --root, the weights are written every
--save-every steps to --out in carra2_train.py's format, for the notebook.
"""

import argparse
import os
import signal
import sys
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from lightning.pytorch.plugins.environments import SLURMEnvironment

from carra2_datamodule import CARRA2DataModule
from carra2_train import CHECKPOINT, CHECKPOINT_HOLDOUT, HOLDOUTS, build_model, flow_loss

# Lightning builds DDP on a side stream, so gradients arrive on another stream than
# the one their accumulator was made on: at most a little synchronization, every step.
if hasattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch"):
    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)


class FlowMatching(L.LightningModule):
    def __init__(self, lr=1e-4, seed=0, out=CHECKPOINT):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model("cpu")
        self.beta = torch.distributions.Beta(2.0, 1.0)
        self.history, self.running = [], []

    # Steps
    def on_train_start(self):
        dm = self.trainer.datamodule
        if self.global_rank == 0:
            print(f"{self.trainer.world_size} GPU(s), {dm.hparams.batch * self.trainer.world_size} tiles per step, "
                  f"{dm.description}", flush=True)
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
            out = Path(self.hparams.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            dm = self.trainer.datamodule
            torch.save({"model": self.model.state_dict(), "history": self.history, "swe_factor": dm.swe_factor,
                        "hgt_factor": dm.hgt_factor, "data": dm.hparams.data, "tile": dm.hparams.tile,
                        "target": dm.target}, f"{out}.tmp")
            os.replace(f"{out}.tmp", out)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr)

    # The loss history travels with Lightning's checkpoints.
    def on_save_checkpoint(self, checkpoint):
        checkpoint["history"] = self.history

    def on_load_checkpoint(self, checkpoint):
        self.history = checkpoint.get("history", [])


class StepProgress(Callback):
    """One tqdm bar over the run's steps, on the first process only.

    Lightning's own bar counts batches within an epoch, which has no end here,
    and adds a bar for every evaluation; this one counts optimizer steps up to
    max_steps and shows the losses beside it.
    """

    def __init__(self, refresh=30.0):
        self.refresh, self.bar, self.loss = refresh, None, None

    def on_train_batch_start(self, trainer, module, batch, index):
        # Made at the first step, after the model's own start-up line.
        if trainer.is_global_zero and self.bar is None:
            from tqdm import tqdm

            self.bar = tqdm(total=trainer.max_steps, initial=trainer.global_step, unit="step", file=sys.stdout,
                            mininterval=self.refresh, maxinterval=max(self.refresh, 10), dynamic_ncols=True,
                            smoothing=0.05, desc="training")

    def on_train_batch_end(self, trainer, module, outputs, batch, index):
        if self.bar is None:
            return
        loss = float(outputs["loss"]) if isinstance(outputs, dict) else float(outputs)
        self.loss = loss if self.loss is None else 0.98 * self.loss + 0.02 * loss
        self.bar.set_postfix_str(self._postfix(module), refresh=False)
        self.bar.update(trainer.global_step - self.bar.n)

    def on_validation_end(self, trainer, module):
        if self.bar is not None:
            self.bar.set_postfix_str(self._postfix(module))  # shown at once, not at the next redraw

    def _postfix(self, module):
        text = f"loss {self.loss:.4f}" if self.loss is not None else ""
        if module.history:
            step, _, test = module.history[-1]
            text += f", test {test:.4f} at {step}"
        return text

    def on_train_end(self, trainer, module):
        if self.bar is not None:
            self.bar.close()


def newest_checkpoint(root):
    """Lightning's requeue checkpoint or last.ckpt, whichever is newer."""
    found = list(Path(root).glob("hpc_ckpt_*.ckpt")) + list(Path(root).glob("checkpoints/last.ckpt"))
    return str(max(found, key=os.path.getmtime)) if found else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/carra2.zarr", help="Zarr store from carra2_prepare.py (or .npz, .npy folder)")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=24, help="tiles per GPU and step")
    parser.add_argument("--tile", type=int, default=64, help="tile side in cells; 128 or more for GCM-sized coarse cells")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--holdout", choices=HOLDOUTS, help="region to withhold; test loss is then inside it")
    parser.add_argument("--years", type=int, nargs="+", help="training years (default: all but the test years)")
    parser.add_argument("--workers", type=int, default=4, help="processes per GPU that cut tiles")
    parser.add_argument("--amp", action="store_true", help="bfloat16 mixed precision (L40S, A100, H100)")
    parser.add_argument("--save-every", type=int, default=500, help="steps between evaluations and saves")
    parser.add_argument("--refresh", type=float, default=None,
                        help="seconds between progress-bar redraws (default: 1 in a terminal, 30 in a log file)")
    parser.add_argument("--devices", default="auto", help="GPUs per node (default: all, or Slurm's tasks per node)")
    parser.add_argument("--root", help="Lightning's checkpoints and logs (default: runs/<name of --out>)")
    parser.add_argument("--fresh", action="store_true", help="ignore checkpoints in --root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="weights for the notebook, in carra2_train.py's format")
    args = parser.parse_args()
    out = args.out or (CHECKPOINT_HOLDOUT.format(args.holdout) if args.holdout else CHECKPOINT)
    root = args.root or f"runs/{Path(out).stem}"

    torch.manual_seed(args.seed)  # every process builds the same initial weights
    module = FlowMatching(args.lr, args.seed, out)
    data = CARRA2DataModule(args.data, args.years, args.holdout, args.batch, args.workers, args.seed, args.tile)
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
                   LearningRateMonitor(), StepProgress(args.refresh or (1.0 if sys.stdout.isatty() else 30.0))],
        enable_progress_bar=False,  # StepProgress instead
    )
    trainer.fit(module, datamodule=data, ckpt_path=None if args.fresh else newest_checkpoint(root))


if __name__ == "__main__":
    main()
