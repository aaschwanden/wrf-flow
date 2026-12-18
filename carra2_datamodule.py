"""
Lightning DataModule for CARRA2 snowfall maxima.

Training batches are random tiles (64 x 64 unless tile is given), drawn without end from the training
months; every GPU's tile workers draw their own. Validation is the 10 fixed
held-out batches of carra2_train.py, which every GPU scores whole. Reads the
Zarr store of carra2_prepare.py, and also the older .npz and .npy layouts.

    dm = CARRA2DataModule("data/carra2.zarr", holdout="st_elias")
    trainer.fit(model, datamodule=dm)

The Zarr store is read with zarr itself, not dask, and each tile worker opens
it on its own, so nothing is shared between processes.
"""


import lightning as L
import numpy as np
import torch

from carra2_data import open_data
from carra2_train import Batches, box


class CARRA2DataModule(L.LightningDataModule):
    """Random training tiles and fixed held-out batches.

    data      Zarr store from carra2_prepare.py (or .npz, or a folder of .npy)
    years     training years (default: all but the test years 2008 and 2009)
    holdout   name in carra2_data.HOLDOUTS: no training tile touches that box, and
              the held-out batches lie inside it
    batch     tiles per GPU and step
    workers   tile-cutting processes per GPU
    tile      tile side in cells
    """

    def __init__(self, data="data/carra2.zarr", years=None, holdout=None, batch=24, workers=4, seed=0, tile=64):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage=None):
        data = open_data(self.hparams.data, self.hparams.years)
        self.swe_factor, self.hgt_factor = data.swe_factor, data.hgt_factor
        self.target = getattr(data, "attrs", {}).get("target", "sx3")
        self.description = (f"{data.depth()} training and {data.depth(True)} test fields of "
                            f"{data.h} x {data.w} cells from {self.hparams.data}")
        self._data = data

    def train_dataloader(self):
        p, trainer = self.hparams, self.trainer
        seed = [p.seed, trainer.global_rank, trainer.global_step]  # differs by GPU and by restart
        return torch.utils.data.DataLoader(
            Batches(p.data, p.years, p.batch, p.holdout, seed, p.tile), batch_size=None, num_workers=p.workers,
            pin_memory=True, persistent_workers=p.workers > 0, prefetch_factor=4 if p.workers else None)

    def val_dataloader(self):
        """carra2_train.py's 10 fixed held-out batches with their flow times."""
        data, p = self._data, self.hparams
        test_on = {"inside": box(data, p.holdout)} if p.holdout else {}
        state = np.random.get_state()
        np.random.seed(0)
        held_out = [data.sample(24, p.tile, test_set=True, **test_on) for _ in range(10)]
        np.random.set_state(state)
        with torch.random.fork_rng(devices=[]):  # t is drawn on the CPU
            torch.manual_seed(0)
            beta = torch.distributions.Beta(2.0, 1.0)
            held_t = [beta.sample((24, 1, 1, 1)) for _ in held_out]
        return torch.utils.data.DataLoader([(*b, t) for b, t in zip(held_out, held_t)], batch_size=None)
