"""E3. Matched-action-budget policy updates. Run with python e3.py."""
from pathlib import Path
from itertools import product
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
SCENES = [
    ("Aligned", .4, 60, 1, .5),
    ("Repairable", .8, 150, .1, 1),
    ("Collision (-)", .4, 180, .25, .25),
    ("Collision (+)", .4, 180, .8125, .5),
    ("Near opposition", .4, 179, .8125, .5),
    ("Binary", .4, 150, 1, 1),
]
METHOD = ["PG", "Core-GRPO", "Stabilized", "Centered (corrected)"]
LR = np.array([.05, .2, .8])
GS = [2, 4, 8]
N, STEPS, ACTIONS = 100, 128, 32
EPS = 1/16


def model(i):
    _, rho, angle, x, y = SCENES[i]
    a = np.deg2rad(angle)
    b = np.array([[1., 0.], [-1., 0.] if angle == 180 else [np.cos(a), np.sin(a)]])
    return np.array([rho, 1-rho]), b, np.array([x, y])


def initial(i, g):
    # Directly enumerate ordered groups, using raw scores and rewards.
    weights, b, d = model(i)
    mean = np.zeros((4, 2))
    second = np.zeros(4)
    for s, w in enumerate(weights):
        for bits in product([0, 1], repeat=g):
            score = np.array(bits)-.5
            r = d[s]*np.array(bits)
            c = r-r.mean()
            std = np.sqrt(np.mean(c*c))
            vals = [r, c/std if std else c, c/(std+EPS), c*g/(g-1)]
            updates = np.mean(vals*score, axis=1)[:, None]*b[s]
            mean += w/2**g * updates
            second += w/2**g * (updates**2).sum(axis=1)
    truth = (weights*d)@b/4
    assert np.allclose(mean[[0, 3]], truth, atol=1e-12, rtol=0)
    if i in [2, 3] and g == 2:
        assert abs(mean[2, 0]+1/30) < 1e-12
    var = second-(mean**2).sum(axis=1)
    assert np.all(var >= 0)
    return mean@truth, var


def train(i, g, seeds):
    weights, b, d = model(i)
    groups = ACTIONS//g
    draws = np.stack([np.random.Generator(np.random.PCG64(int(seed))).random(
        (STEPS, groups, g+1)) for seed in seeds])
    theta = np.zeros((N, len(LR), 4, 2))
    j = np.empty((N, len(LR), 4, STEPS+1))
    for t in range(STEPS+1):
        probs = 1/(1+np.exp(-(theta@b.T)))
        j[..., t] = probs@(weights*d)
        if t == STEPS:
            break
        s = (draws[:, t, :, 0] >= weights[0]).astype(int)
        p = np.where(s[:, None, None, :], probs[..., 1:2], probs[..., :1])
        q = (draws[:, t, None, None, :, 1:] < p[..., None]).mean(axis=-1)
        h = q*(1-q)
        gap = d[s][:, None, :]
        coeff = np.stack([gap*q[:, :, 0]*(1-p[:, :, 0]), np.sqrt(h[:, :, 1]),
                          gap*h[:, :, 2]/(gap*np.sqrt(h[:, :, 2])+EPS),
                          gap*h[:, :, 3]*g/(g-1)], axis=2)
        theta += LR[None, :, None, None]*np.einsum("nrag,ngd->nrad", coeff, b[s])/groups
    assert np.isfinite(j).all() and j.min() >= 0 and j.max() <= np.dot(weights,d)+1e-12
    assert np.allclose(j[..., 0], weights@d/2)
    return j


def stats(x):
    avg = x.mean(axis=0)
    se = x.std(axis=0, ddof=1)/np.sqrt(len(x))
    return avg, se, avg-1.96*se, avg+1.96*se


def report():
    with np.load(OUT/"e3_raw.npz") as raw:
        J = raw["J"]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.3))
    colors = ["#1767A2", "#AC3546", "#D57B09", "#008476"]
    with (OUT/"e3_summary.csv").open("w", newline="") as out, (
            OUT/"e3_curves.csv").open("w", newline="") as curves:
        tab, ct = csv.writer(out), csv.writer(curves)
        key = ["case", "rho1", "angle", "gap1", "gap2", "G", "lr", "method"]
        metrics = ["mean", "se", "low", "high"]
        tab.writerow(key+["J0", "initial_dot", "variance_group", "variance_batch"]+
                     [v+"_"+m for v in ("final", "gain", "vs_PG") for m in metrics])
        ct.writerow(key+["step"]+metrics)
        for i, scene in enumerate(SCENES):
            ax = axes.flat[i]
            for k, g in enumerate(GS):
                dot, var = initial(i, g)
                for a, lr in enumerate(LR):
                    for m, name in enumerate(METHOD):
                        base = [*scene, g, lr, name]
                        runs = J[i, k, :, a, m]
                        end = runs[:, -1]
                        delta = end-J[i, k, :, a, 0, -1]
                        tab.writerow(base+[runs[0,0], dot[m], var[m], var[m]*g/ACTIONS,
                                           *stats(end), *stats(end-runs[:,0]), *stats(delta)])
                        y, se, lo, hi = stats(runs)
                        for t in range(STEPS+1):
                            ct.writerow(base+[t, y[t], se[t], lo[t], hi[t]])
                        if k == 0 and a == 1:
                            if m == 0:
                                ax.axhline(y[0], color="#677685", ls=":", lw=1)
                            ax.fill_between(range(STEPS+1), lo, hi, color=colors[m], alpha=.15)
                            ax.plot(y, label=name, color=colors[m], lw=1.85,
                                    ls=["-", "--", "-.", ":"][m])
            ax.set_title(scene[0], loc="left", fontsize=12, fontweight="bold")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y", color="#E2E7EB")
            ax.set(xticks=[0,32,64,96,128], xlim=(0,128))
            ax.tick_params(labelsize=9)
            if i >= 3:
                ax.set_xlabel("Update")
            if i % 3 == 0:
                ax.set_ylabel("Expected reward")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               ncol=4, frameon=False)
    fig.text(.5,.02,"G = 2   /   Learning rate 0.2   /   32 actions per update   /   "
             "100 runs   /   Pointwise bands: mean ± 1.96 SE", ha="center", fontsize=10)
    fig.tight_layout(rect=[0,.045,1,.935], h_pad=2)
    fig.savefig(OUT/"e3.png", dpi=180)
    fig.savefig(OUT/"e3.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    OUT.mkdir(exist_ok=True)
    seeds = np.arange(5300, 5300+len(SCENES)*len(GS)*N).reshape(len(SCENES),len(GS),N)
    J = np.array([[train(i,g,seeds[i,k]) for k,g in enumerate(GS)] for i in range(len(SCENES))])
    np.savez_compressed(OUT/"e3_raw.npz", J=J, seeds=seeds, G=GS, lr=LR, methods=METHOD,
                        scenes=SCENES, epsilon=EPS, actions=ACTIONS,
                        versions=[sys.version, np.__version__, matplotlib.__version__])
    report()
    print(J.shape, J[:,0,:,1,:,-1].mean(axis=1))

