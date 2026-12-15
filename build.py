"""
Writes carra2_flow.ipynb from the cells below; edit here, not in the notebook.

    python build.py && jupyter nbconvert --to notebook --execute --inplace carra2_flow.ipynb
"""

import nbformat as nbf
C=[];md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip()));code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md("""
# WxFlow on CARRA2

Companion to `wrf_flow_explainer.ipynb`: the same conditional flow matching, with the CARRA2 reanalysis (2.5 km) in place of WRF (4 km) as the fine-scale truth. Two experiments:

1. **Transfer**: the released WRF checkpoint, applied unchanged to CARRA2 resampled to 4 km.
2. **Retraining**: the same network trained from scratch on CARRA2 at 2.5 km.

**Data.** Daily CARRA2 precipitation and 2 m temperature for 1986 and 2000-2009 over southern Alaska, prepared by `carra2_data.py`. Daily files have no solid precipitation, so snowfall is precipitation times a linear temperature ramp fitted to monthly CARRA2 solid precipitation. Samples are monthly maxima of 3-day snowfall, September to May; annual maxima, the WRF target, give only 11 fields. Training uses 1986 and 2000-2007 (81 months), testing 2008-2009 (18 months).

**As in the original, the coarse input is the fine field block-averaged over 16 x 16 cells** (40 km here, 64 km for WRF), not output of a real climate model.
""")
code("""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from carra2_data import HOLDOUTS, CARRA2DataLoader
from carra2_train import CHECKPOINT, CHECKPOINT_HOLDOUT, DEVICE, build_model, generate

n_pix = 64
raw = np.load('data/carra2_alaska.npz')
t_snow, t_rain = raw['ramp']
rmse, bias, mean = raw['ramp_fit']
print(f'All snow below {t_snow} C, all rain above {t_rain} C')
print(f'Against monthly CARRA2 solid precipitation: RMSE {rmse:.2f}, bias {bias:.2f}, mean {mean:.2f} mm/day')

data = CARRA2DataLoader()
print('train', tuple(data.rasters.shape), ' test', tuple(data.rasters_test.shape))

# Named test tiles: rows and columns of the 160 km squares around three places.
def tile_at(d, lat, lon):
    dist = (d.lat - lat)**2 + ((d.lon - lon) * np.cos(np.radians(lat)))**2
    r, c = np.unravel_index(int(dist.argmin()), dist.shape)
    return int(np.clip(r - 32, 0, d.h - 64)), int(np.clip(c - 32, 0, d.w - 64))

places = {'Malaspina / St. Elias': (60.2, -140.5), 'Western Chugach': (61.1, -147.5), 'Central Alaska Range': (63.1, -151.0)}
month = list(data.labels_test).index('2009-01')

fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
im = axs[0].imshow(data.hgt * data.hgt_factor, cmap='gist_earth', vmin=-500, vmax=3500)
fig.colorbar(im, ax=axs[0], shrink=0.6, label='Elevation (m)')
im = axs[1].imshow(data.rasters_test[month] * data.swe_factor, cmap='Blues', vmin=0, vmax=200)
fig.colorbar(im, ax=axs[1], shrink=0.6, label='Max 3-day snowfall, January 2009 (mm w.e.)')
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
for name, (lat, lon) in places.items():
    r, c = tile_at(data, lat, lon)
    axs[0].add_patch(plt.Rectangle((c, r), 64, 64, fill=False, ec='k'))
    axs[0].annotate(name, (c, r - 5), fontsize=8)
""")
md("""
### Isolated extremes in CARRA2

Some very large values sit in stripes one cell wide on steep slopes. The largest, near Denali, is in the CARRA2 daily precipitation itself. The count below is of cells with more than 300 mm in 3 days that also exceed three times the median of their 5 x 5 neighbourhood. They are left in the data.
""")
code("""
from scipy.ndimage import median_filter
s = raw['sx3_month']
big = s > 300
spike = big & (s > 3 * np.stack([median_filter(f, 5) for f in s]))
k = np.unravel_index(s.argmax(), s.shape)
print(f"largest: {s[k]:.0f} mm, {raw['months'][k[0]]}, {raw['lat'][k[1:]]:.2f} N {raw['lon'][k[1:]]:.2f} E; across the stripe: {s[k[0], k[1]-3:k[1]+4, k[2]].round()}")
print(f'{spike.sum()} of {big.sum()} cell-months above 300 mm are isolated ({100 * spike.sum() / big.sum():.0f}%), at {spike.any(0).sum()} distinct cells')
""")
md("""
## Evaluation

Random tiles from the held-out years, 20 members each. Three references, all deterministic, so that their CRPS is their mean absolute error:

- **Bicubic + lapse**: the notebook's regression on bicubic coarse snowfall and elevation, fitted on training tiles.
- **Climatology pattern**: coarse snowfall times the training-period ratio of fine to coarse mean snowfall. This knows where snow usually falls at each location, which is what a static training domain also lets the network learn.
- The **ensemble mean** of WxFlow is scored the same way, to separate skill of the centre from credit for spread.
""")
code("""
def crps(ens, obs):
    \"\"\"Fair ensemble CRPS per cell; ens is (member, ...).\"\"\"
    m = len(ens)
    rank = torch.arange(1, m + 1, device=ens.device).view(-1, *[1] * obs.ndim)
    spread = (ens.sort(0).values * (2 * rank - m - 1)).sum(0) / (m * (m - 1))
    return (ens - obs).abs().mean(0) - spread

def draw(d, n, test_set):
    depth = len(d.rasters_test if test_set else d.rasters)
    return [(np.random.randint(depth), np.random.randint(d.h - 63), np.random.randint(d.w - 63)) for _ in range(n)]

def bicubic(c):
    return F.interpolate(c[:, :, ::16, ::16], scale_factor=16, mode='bicubic', align_corners=False)

def references(d, locs, fit_locs=None):
    x, h, c = d.pull(fit_locs or draw(d, 300, False))
    phi = lambda h, c: torch.stack((h.ravel(), bicubic(c).ravel(), torch.ones(h.numel())), 1)
    # Double precision: in single, lstsq can return a badly wrong fit on this many cells.
    w = torch.linalg.lstsq(phi(h, c).double(), x.ravel()[:, None].double()).solution.float()
    x, h, c = d.pull(locs, test_set=True)
    clim = d.rasters.mean(0)
    fine = torch.stack([clim[r:r+64, q:q+64] for _, r, q in locs])[:, None]
    coarse = F.avg_pool2d(fine, 16).repeat_interleave(16, 2).repeat_interleave(16, 3)
    return {'Bicubic + lapse': (phi(h, c) @ w).view_as(x), 'Climatology pattern': c * fine / coarse.clamp(min=1e-6)}

def ensemble(model, d, locs, members=20, scale=1.0, batch=10):
    \"\"\"scale converts the loader's normalisation to the model's.\"\"\"
    out = []
    for i in range(0, len(locs), batch):
        _, h, c = (f.to(DEVICE) for f in d.pull(locs[i:i+batch], test_set=True))
        n = len(h)
        s = generate(model, h.repeat(members, 1, 1, 1), c.repeat(members, 1, 1, 1) * scale, n_steps=25)
        out.append(s.view(members, n, 1, 64, 64).cpu() / scale)
    return torch.cat(out, 1)

def psd(f):
    win = torch.hann_window(64, periodic=False)
    p = torch.fft.fftshift(torch.fft.fft2(f * win[:, None] * win), dim=(-2, -1)).abs()**2
    y, x = torch.meshgrid(torch.arange(64) - 32, torch.arange(64) - 32, indexing='ij')
    r = torch.sqrt((x**2 + y**2).float()).long()
    return torch.stack([p[..., r == k].mean(-1) for k in range(1, 32)], -1)

def evaluate(d, locs, ens, fit_locs=None):
    x, h, c = d.pull(locs, test_set=True)
    k = d.swe_factor
    refs = references(d, locs, fit_locs)
    # Cells on high ground are where downscaling matters.
    high = h * d.hgt_factor > 1000
    fields = {'WxFlow ensemble': crps(ens, x), 'WxFlow ensemble mean': (ens.mean(0) - x).abs(),
              **{n: (f - x).abs() for n, f in refs.items()}}
    print(f"{'':24s}{'all cells':>10s}{'> 1000 m':>10s}   CRPS or MAE, mm")
    for n, e in fields.items():
        print(f'{n:24s}{e.mean() * k:10.2f}{e[high].mean() * k:10.2f}')
    lo, hi = ens.quantile(0.1, 0), ens.quantile(0.9, 0)
    wet = x * k > 10
    print(f'Truth inside 10-90% range, cells > 10 mm: {100 * ((x >= lo) & (x <= hi))[wet].float().mean():.0f}% (ideal about 72% for 20 members)')
    blocks = F.avg_pool2d(ens.flatten(0, 1), 16).view(len(ens), len(x), 4, 4)
    print(f'Mean absolute mismatch of 16 x 16 block means with the input: {(blocks - c[:, 0, ::16, ::16]).abs().mean() * k:.2f} mm (mean input {c.mean() * k:.1f} mm)')
    print(f'Cells below -1 mm: {100 * (ens * k < -1).float().mean():.1f}%')
    return x, refs

def spectra(d, x, ens, refs):
    \"\"\"Geometric-mean spectra; tiles with almost no snow are left out.\"\"\"
    keep = x.mean((1, 2, 3)) * d.swe_factor > 5
    g = lambda p: p.clamp(min=1e-12).log10()
    truth = g(psd(x[keep, 0])).mean(0)
    out = {'CARRA2': truth, 'WxFlow': g(psd(ens[:, keep, 0])).mean((0, 1))}
    out.update({n: g(psd(f[keep, 0])).mean(0) for n, f in refs.items()})
    for n in list(out)[1:]:
        print(f'{n:24s} log10 spectral error {(out[n] - truth).abs().mean():.3f}, bias {(out[n] - truth).mean():+.3f}')
    return out

colors = {'CARRA2': '#333333', 'WxFlow': '#257de0', 'Bicubic + lapse': '#f47230', 'Climatology pattern': '#00b894'}
""")
md("## 1. The WRF checkpoint on CARRA2\n\nAnnual maxima on a 4 km grid, the quantity, spacing and scaling the checkpoint was trained with. The references are fitted to CARRA2, so this is a hard test for a model that has never seen it.")
code("""
wrf_model = torch.load('checkpoints/conditional_snowfall_model_beta.pt', weights_only=False, map_location=DEVICE)
annual = CARRA2DataLoader(kind='year', dx=4000.0, swe_factor=100.0)

np.random.seed(1); torch.manual_seed(1)
locs4 = draw(annual, 100, True)
ens4 = ensemble(wrf_model, annual, locs4)
x4, refs4 = evaluate(annual, locs4, ens4)
spec4 = spectra(annual, x4, ens4, refs4)
""")
md("## 2. Retrained on CARRA2\n\n`python carra2_train.py`: 10,000 steps with the original recipe.")
code("""
saved = torch.load(CHECKPOINT, weights_only=True, map_location=DEVICE)
model = build_model()
model.load_state_dict(saved['model'])
steps, train, test = np.array(saved['history']).T
fig, ax = plt.subplots(figsize=(6, 3), layout='constrained')
ax.plot(steps, train, color='#257de0', lw=2, label='training years')
ax.plot(steps, test, color='#f47230', lw=2, label='held-out years')
ax.set(xlabel='step', ylabel='velocity loss', yscale='log')
ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)

np.random.seed(1); torch.manual_seed(1)
locs = draw(data, 200, True)
ens = ensemble(model, data, locs)
x, refs = evaluate(data, locs, ens)
spec = spectra(data, x, ens, refs)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout='constrained', sharey=False)
for ax, s, dx, title in ((axs[0], spec4, 4.0, 'WRF checkpoint, 4 km annual maxima'), (axs[1], spec, 2.5, 'Retrained, 2.5 km monthly maxima')):
    for n, v in s.items():
        ax.plot(64 * dx / np.arange(1, 32), 10**v, color=colors[n], lw=2, label=n, ls='--' if n == 'CARRA2' else '-', zorder=3 if n == 'CARRA2' else 2)
    ax.set(xscale='log', yscale='log', xlabel='wavelength (km)', title=title)
    ax.invert_xaxis(); ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('power'); axs[0].legend(frameon=False);
""")
md("### Example tiles, January 2009")
code("""
tiles = [(month, *tile_at(data, *p)) for p in places.values()]
torch.manual_seed(2)
e = ensemble(model, data, tiles)
xt, ht, ct = data.pull(tiles, test_set=True)
k = data.swe_factor
cols = {'Coarse input': ct, 'CARRA2': xt, 'WxFlow member 1': e[0], 'WxFlow member 2': e[1], 'Ensemble mean': e.mean(0),
        'Climatology pattern': references(data, tiles)['Climatology pattern'], 'Ensemble std': e.std(0)}
fig, axs = plt.subplots(3, 7, figsize=(16, 7), layout='constrained')
for i, name in enumerate(places):
    vmax = float(xt[i].quantile(0.99)) * k
    for ax, (title, f) in zip(axs[i], cols.items()):
        std = title == 'Ensemble std'
        im = ax.imshow(f[i, 0] * k, cmap='Oranges' if std else 'Blues', vmin=0, vmax=vmax / 3 if std else vmax)
        ax.contour(ht[i, 0] * data.hgt_factor, levels=[1000, 2000, 3000], colors='k', linewidths=0.3)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(title, fontsize=10)
        if title in ('Ensemble mean', 'Ensemble std'): fig.colorbar(im, ax=ax, shrink=0.7)
    axs[i, 0].set_ylabel(name)
fig.suptitle('Maximum 3-day snowfall (mm w.e.); contours at 1000, 2000, 3000 m');
""")
md("""
## 3. Regions the model has never seen

Training and testing above share the same terrain, so the network could have memorised where snow falls. Here models are trained on the same years, but on no tile touching a withheld 400 km box (`python carra2_train.py --holdout st_elias` and `--holdout wrangell`). Each is scored inside its box in the held-out years, on the same tiles as the model that saw the whole domain. The two boxes overlap, so they are not independent tests.

The bicubic regression is fitted outside the box. The climatology pattern is **not** available for an unseen region: it uses fine CARRA2 data from inside the box, and is shown only as a yardstick for what local data gives.
""")
code("""
def cell(d, lat, lon):
    dist = (d.lat - lat)**2 + ((d.lon - lon) * np.cos(np.radians(lat)))**2
    return np.unravel_index(int(dist.argmin()), dist.shape)

marks = {'st_elias': {'Mt Logan': (60.57, -140.41), 'Malaspina': (59.9, -140.5), 'Hubbard': (60.3, -139.4), 'Yakutat': (59.55, -139.73)},
         'wrangell': {'Mt Blackburn': (61.73, -143.43), 'Mt Sanford': (62.21, -144.13), 'Cordova': (60.54, -145.76)}}
for region, names in marks.items():
    r0, r1, c0, c1 = HOLDOUTS[region]
    for name, p in names.items():
        r, c = cell(data, *p)
        assert r0 <= r < r1 and c0 <= c < c1, (region, name)

unseen = {}
for region, where in HOLDOUTS.items():
    unseen[region] = build_model()
    unseen[region].load_state_dict(torch.load(CHECKPOINT_HOLDOUT.format(region), weights_only=True, map_location=DEVICE)['model'])
    np.random.seed(3)
    locs3 = data.locations(200, test_set=True, inside=where)
    fit3 = data.locations(300, outside=where)
    box = {}
    for name, net in (('seen in training', model), ('never seen', unseen[region])):
        torch.manual_seed(3)
        print(f'{region.upper()}, {name}')
        e3 = ensemble(net, data, locs3)
        x3, refs3 = evaluate(data, locs3, e3, fit3)
        spectra(data, x3, e3, refs3)
        box[name] = e3
        print()
    # Month by month, since tiles of one month are not independent.
    when = np.array([i for i, _, _ in locs3])
    by_month = lambda err: np.array([float(err[torch.tensor(when == i)].mean()) for i in np.unique(when)])
    a, centre = by_month(crps(box['never seen'], x3)), by_month((box['never seen'].mean(0) - x3).abs())
    seen = by_month(crps(box['seen in training'], x3))
    ref = {n: by_month((f - x3).abs()) for n, f in refs3.items()}
    print(f'Never-seen model, months out of {len(a)} in which it beats:')
    for n, v in ref.items():
        print(f'  {n}: ensemble {(a < v).sum()}, ensemble mean {(centre < v).sum()}')
    print(f'  the model that saw the region: ensemble {(a < seen).sum()}')
    print()
""")
code("""
spots = {'st_elias': ('Malaspina / St. Elias', (60.2, -140.5)), 'wrangell': ('Wrangell Mountains', (61.8, -143.6))}
fig, axs = plt.subplots(2, 6, figsize=(17, 6), layout='constrained')
for row, (region, (label, p)) in zip(axs, spots.items()):
    r0, r1, c0, c1 = HOLDOUTS[region]
    tile = [(month, *tile_at(data, *p))]
    assert r0 <= tile[0][1] <= r1 - 64 and c0 <= tile[0][2] <= c1 - 64
    xt, ht, ct = data.pull(tile, test_set=True)
    torch.manual_seed(2); seen_e = ensemble(model, data, tile)
    torch.manual_seed(2); new_e = ensemble(unseen[region], data, tile)
    cols = {'Coarse input': ct, 'CARRA2': xt, 'Mean, region seen': seen_e.mean(0), 'Mean, never seen': new_e.mean(0), 'Member, never seen': new_e[0]}
    row[0].imshow(data.hgt * data.hgt_factor, cmap='Greys_r', vmin=0, vmax=3500)
    row[0].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec='#f47230', lw=2))
    row[0].set_title('Withheld box', fontsize=10); row[0].set_ylabel(label)
    vmax = float(xt.quantile(0.99)) * data.swe_factor
    for ax, (title, f) in zip(row[1:], cols.items()):
        im = ax.imshow(f[0, 0] * data.swe_factor, cmap='Blues', vmin=0, vmax=vmax)
        ax.contour(ht[0, 0] * data.hgt_factor, levels=[1000, 2000, 3000], colors='k', linewidths=0.3)
        ax.set_title(title, fontsize=10)
    for ax in row: ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=row[-1], label='mm w.e., January 2009');
""")
nb=nbf.v4.new_notebook(cells=C,metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'}})
nbf.write(nb, 'carra2_flow.ipynb')
