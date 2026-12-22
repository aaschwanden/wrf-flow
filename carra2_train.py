"""
Train the notebook's flow-matching model on CARRA2 (same network, loss, time
sampling, batch size, learning rate and number of steps as wrf_flow_explainer.ipynb).

    python carra2_train.py                     # southern Alaska, one GPU, about 93 MB checkpoint
    python carra2_train.py --holdout st_elias  # no training tile touches that box

Whole CARRA2 domain (first: python carra2_data.py <root> data/carra2_domain --domain),
on every GPU of a node, or across nodes (see carra2_train.slurm):

    torchrun --nproc-per-node 4 carra2_train.py --data data/carra2_domain --steps 50000

Each GPU draws its own batch of --batch tiles, so the batch per step is --batch
times the number of GPUs. Checkpoints are written every --save-every steps and
hold the optimizer, so --resume continues a run that hit its time limit.
"""

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from carra2_data import HOLDOUTS, CARRA2DomainLoader, open_data
from models.unet_models import UNet

SIGMA_0 = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "checkpoints/carra2_snowfall_model.pt"
CHECKPOINT_HOLDOUT = "checkpoints/carra2_snowfall_model_no_{}.pt"
# 1x1 kernels: same memory layout, different strides; DDP's copy is harmless.
warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides")


def build_model(device=DEVICE):
    # time_scale=1000 spreads t in [0, 1] over the sinusoidal embedding's frequency
    # range; checkpoints saved before this change were trained with 1 and must be retrained.
    return UNet(in_channels=4, model_channels=64, out_channels=1, num_res_blocks=2,
                attention_resolutions=(16,), channel_mult=(1, 1, 2, 3, 4), dropout=0.1,
                time_scale=1000).to(device)


def flow_loss(model, batch, t):
    """Flow-matching loss at times t; the batch is moved to t's device."""
    x1, h, c = (f.to(t.device, non_blocking=True) for f in batch)
    x0 = torch.randn_like(x1)
    xt = (1 - (1 - SIGMA_0) * t) * x0 + t * x1
    # CARRA2 has no missing cells, so the mask channel is always zero.
    v = model(torch.cat((xt, h, c, torch.zeros_like(x1)), dim=1), t.view(-1))
    return ((v.float() - (x1 - (1 - SIGMA_0) * x0)) ** 2).mean()


@torch.no_grad()
def generate(model, h, c, n_steps=50, noise=None):
    """Integrate the flow from noise to snowfall with the midpoint rule.

    noise: the starting field, shaped like c; default a fresh draw on c's device.
    Passing it makes the result independent of which device's random numbers ran.
    """
    model.eval()
    x = torch.randn_like(c) if noise is None else noise.to(c.device, c.dtype)
    zero, dt = torch.zeros_like(c), 1 / n_steps
    v = lambda x, t: model(torch.cat((x, h, c, zero), dim=1), torch.full((1,), t, device=x.device))
    for i in range(n_steps):
        x = x + dt * v(x + dt / 2 * v(x, i * dt), (i + 0.5) * dt)
    return x


def box(data, name):
    """A HOLDOUTS box in the data's own rows and columns."""
    return data.box(HOLDOUTS[name]) if isinstance(data, CARRA2DomainLoader) else HOLDOUTS[name]


class Batches(torch.utils.data.IterableDataset):
    """Endless training batches. Each worker opens the data itself, so memory maps are not copied."""

    def __init__(self, path, train_years, batch, holdout, seed, tile=64):
        super().__init__()
        self.args = path, train_years, batch, holdout, seed, tile

    def __iter__(self):
        path, train_years, batch, holdout, seed, tile = self.args
        info = torch.utils.data.get_worker_info()
        np.random.seed([*seed, info.id if info else 0])
        data = open_data(path, train_years)
        where = {"outside": box(data, holdout)} if holdout else {}
        while True:
            yield data.sample(batch, tile, **where)


def setup_distributed():
    """(rank, world size), with one process per GPU as started by torchrun."""
    if int(os.environ.get("WORLD_SIZE", 1)) == 1:
        return 0, 1
    if not torch.cuda.is_available():
        raise SystemExit("carra2_train.py: several processes but no usable GPU; check nvidia-smi inside the job")
    gpus, local = torch.cuda.device_count(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local % gpus)
    # NCCL needs a GPU per process; gloo lets processes share one, for testing.
    dist.init_process_group("nccl" if gpus >= int(os.environ["LOCAL_WORLD_SIZE"]) else "gloo")
    return dist.get_rank(), dist.get_world_size()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/carra2_alaska.npz", help="Zarr store from carra2_prepare.py, Alaska npz, or .npy folder")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=24, help="tiles per GPU and step")
    parser.add_argument("--tile", type=int, default=64, help="tile side in cells; 128 or more for GCM-sized coarse cells")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--holdout", choices=HOLDOUTS, help="region to withhold; test loss is then inside it")
    parser.add_argument("--years", type=int, nargs="+", help="training years (default: all but the test years)")
    parser.add_argument("--workers", type=int, default=4, help="processes per GPU that cut tiles")
    parser.add_argument("--amp", action="store_true", help="bfloat16 mixed precision (A100, H100 and newer)")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint in --out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()
    out = args.out or (CHECKPOINT_HOLDOUT.format(args.holdout) if args.holdout else CHECKPOINT)
    rank, world = setup_distributed()

    torch.manual_seed(args.seed)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, first = [], 1
    if args.resume and Path(out).exists():
        saved = torch.load(out, map_location=DEVICE, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, first = saved["history"], saved["step"] + 1
    net = torch.nn.parallel.DistributedDataParallel(model) if world > 1 else model
    torch.manual_seed(args.seed + 1000 * rank + first)  # noise and times differ by GPU and by restart

    beta = torch.distributions.Beta(2.0, 1.0)
    batches = iter(torch.utils.data.DataLoader(
        Batches(args.data, args.years, args.batch, args.holdout, [args.seed, rank, first], args.tile), batch_size=None,
        num_workers=args.workers, pin_memory=DEVICE == "cuda", persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers else None))
    if rank == 0:
        data = open_data(args.data, args.years)
        test_on = {"inside": box(data, args.holdout)} if args.holdout else {}
        # Fixed held-out batches, reseeded so that every evaluation sees the same noise.
        np.random.seed(0)
        held_out = [data.sample(24, args.tile, test_set=True, **test_on) for _ in range(10)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            held_t = [beta.sample((24, 1, 1, 1)).to(DEVICE) for _ in held_out]
        print(f"{world} GPU(s), {args.batch * world} tiles per step, {data.depth()} training "
              f"and {data.depth(True)} test fields of {data.h} x {data.w} cells", flush=True)

    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp)
    running, start = torch.zeros(2, device=DEVICE), time.time()
    for i in range(first, args.steps + 1):
        net.train()
        with autocast:
            loss = flow_loss(net, next(batches), beta.sample((args.batch, 1, 1, 1)).to(DEVICE))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running += torch.stack([loss.detach(), torch.ones_like(loss)])
        if i % args.save_every == 0 or i == args.steps:
            if world > 1:
                dist.all_reduce(running)
            train = (running[0] / running[1]).item()
            running.zero_()
            if rank == 0:
                model.eval()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if DEVICE == "cuda" else []), torch.no_grad(), autocast:
                    torch.manual_seed(1)
                    test = float(np.mean([flow_loss(model, b, t).item() for b, t in zip(held_out, held_t)]))
                history.append((i, train, test))
                print(f"{i:6d}  train {train:.4f}  test {test:.4f}  {time.time() - start:.0f} s", flush=True)
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": i,
                            "history": history, "swe_factor": data.swe_factor, "hgt_factor": data.hgt_factor,
                            "data": args.data, "world_size": world, "tile": args.tile,
                            "target": getattr(data, "attrs", {}).get("target", "sx3")}, f"{out}.tmp")
                os.replace(f"{out}.tmp", out)  # a job killed while saving leaves the last checkpoint intact
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
