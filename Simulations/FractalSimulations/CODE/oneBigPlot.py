import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tqdm.auto import tqdm

from scipy.special import jv
from scipy.integrate import simpson

from chris_fractal import fractal_loss


Pt = 100
Gt = 7.3
Hs = np.logspace(np.log10(1000e3), np.log10(25e3), 1000)
lam = 4.996
c = 299792458

backscatter_models = ("Lossless", "CoherentLoss", "SimpleBackscatter")
#backscatter_models = ("Lossless", "CoherentLoss", "CoherentLossSqrt", "SimpleBackscatter")
backscatter_styles = ("solid", "dotted", "dashdot")
#backscatter_styles = ("solid", "dotted", "dashed", "dashdot")

Facet_folders = ["F020", "F050", "F100", "F200"]
facet_colors  = ["blue", "red", "lime", "magenta"]

RMSH_folders  = ["H001152", "H002305", "H003457", "H004610"]
SIGLs         = [0.025, 0.05, 0.075, 0.1]

hfolder = "H40"
RMS_1m = np.array([int(f[1:]) / 1e4 for f in RMSH_folders])


def L(H, sig_l, h_l, N, dx=1e-5):
    x = np.linspace(0.0, 1.0, int(np.ceil(1 / dx)) + 1)
    h_l = np.asarray(h_l)[:, None]
    x2 = x[None, :] ** 2

    integrand = jv(1, 2*np.pi*x[None, :]) * np.exp(
        - (4*np.pi)**(2*(1+H)) * sig_l**2 * (0.5 * h_l * x2)**H
    )

    integral = simpson(integrand, x=x, axis=1)
    return integral / N


def Pr(Pt, G, H, sig_l, h_l):
    N  = (1 - jv(0, 2*np.pi)) / (2*np.pi)
    Ls = L(H, sig_l, h_l, N)
    Fh = (1 / (h_l**2)) * Ls
    return (Pt * (10**(G/10))**2 * Fh) / (4 * np.pi)**2


def Pr_Chris(Pt, G, H, sig_1m, Heights, lam):
    N  = (1 - jv(0, 2*np.pi)) / (2*np.pi)
    Ls = fractal_loss(sig_1m, H, c / lam, Heights, lag=1)
    Fh = (1 / ((Heights / lam)**2)) * Ls
    return (Pt * (10**(G/10))**2 * Fh) / (4 * np.pi)**2


# caches for analytic curves
prana_cache = {}
prana_ch_cache = {}


def extractAndGetDifference(ffolder, hfolder, rfolder, pdir, sig_l, r1m, hurst):
    
    npy_file = os.path.join(pdir, f"{ffolder}{hfolder}{rfolder}.npy")
    cube = np.load(npy_file, mmap_mode="r")

    # middle slice only
    middl = cube[cube.shape[0] // 2]
    PrAVG = np.median(middl, axis=1)
    #PrSTD = (10 * np.log10(middl)).std(axis=1)
    PrSTD = 10 * np.log10(middl.std(axis=1))


    # cache by inputs that affect the result
    prana_key = (Pt, Gt, hurst, sig_l, lam, tuple(Hs))
    if prana_key not in prana_cache:
        prana_cache[prana_key] = Pr(Pt, Gt, hurst, sig_l, Hs / lam)

    prana_ch_key = (Pt, Gt, hurst, r1m, lam, tuple(Hs))
    if prana_ch_key not in prana_ch_cache:
        prana_ch_cache[prana_ch_key] = Pr_Chris(Pt, Gt, hurst, r1m, Hs, lam)

    PrANA_CH = prana_ch_cache[prana_ch_key]

    PrANA = prana_cache[prana_key]
    #PrANA_CH = PrANA

    PrERR = 10 * np.log10(PrAVG) - 10 * np.log10(PrANA_CH)
    return PrERR, np.abs(PrSTD - 10 * np.log10(PrANA_CH))


def addToAxis(ax, ffolder, hfolder, rfolder, PLOT_DIR, 
              sig_l, r1m, hurst, i,
              backscatter_styles, facet_colors):

    PrERR, PrSTD = extractAndGetDifference(
        ffolder=ffolder,
        hfolder=hfolder,
        rfolder=rfolder,
        pdir=PLOT_DIR,
        sig_l=sig_l,
        r1m=r1m,
        hurst=hurst
    )

    ax[i, 0].semilogx(
        Hs, PrERR,
        linewidth=1,
        linestyle=backscatter_styles[k],
        color=facet_colors[j]
    )

    ax[i, 1].semilogx(
        Hs, PrSTD,
        linewidth=1,
        linestyle=backscatter_styles[k],
        color=facet_colors[j]
    )

    return PrERR


def finishSubplot(ax, i, sig_l, hurst):

    ax[i, 0].set_ylabel("Power Error [dB]")
    ax[i, 1].set_ylabel("Power Error Std. [dB]")
    ax[i, 0].axhline(0, linestyle="--", color="black", linewidth=1)

    # Row label to the left of the plots
    ax[i, 0].text(
        -0.16, 0.5,
        f"Fresnel Zone w/ $\\sigma_\\lambda$={sig_l:0.3f} & H={hurst:0.2f}",
        transform=ax[i, 0].transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=10
    )


# produce a dict to hold the average errors for each backscatter model
ERR_0025_0100 = {bmdl:np.zeros((len(SIGLs), len(Facet_folders))) for bmdl in backscatter_models}
ERR_0100_0500 = {bmdl:np.zeros((len(SIGLs), len(Facet_folders))) for bmdl in backscatter_models}
ERR_0500_1000 = {bmdl:np.zeros((len(SIGLs), len(Facet_folders))) for bmdl in backscatter_models}
ERR_AVG       = {bmdl:np.zeros((len(SIGLs), len(Facet_folders))) for bmdl in backscatter_models}

fig, ax = plt.subplots(len(SIGLs), 2, figsize=(12, 15), sharex=True)

total = len(SIGLs) * len(Facet_folders) * len(backscatter_models)
pbar = tqdm(total=total, desc="Generating plots")

for i, (sig_l, rfolder, r1m) in enumerate(zip(SIGLs, RMSH_folders, RMS_1m)):
    hurst = int(hfolder[1:]) / 100

    for j, ffolder in enumerate(Facet_folders):
        for k, bmdl in enumerate(backscatter_models):
            PLOT_DIR = f"Plots/{bmdl}"

            PrERR = addToAxis(ax, ffolder, hfolder, rfolder, PLOT_DIR, \
                      sig_l, r1m, hurst, i, \
                      backscatter_styles, facet_colors)

            ERR_AVG[bmdl][i,j] = np.mean(PrERR)
            ERR_0025_0100[bmdl][i,j] = np.mean(PrERR[Hs<100e3])
            ERR_0100_0500[bmdl][i,j] = np.mean(PrERR[(Hs>=100e3) * (Hs<500e3)])
            ERR_0500_1000[bmdl][i,j] = np.mean(PrERR[(Hs>=500e3)])

            pbar.update(1)

    finishSubplot(ax, i, sig_l, hurst)

pbar.close()

facet_sizes = np.array([2.0, 5.0, 10.0, 20.0])
flambda = facet_sizes / 5

color_handles = [
    Line2D([0], [0], color=facet_colors[j], lw=2, label=f"{flambda[j]:.1f}$\\lambda$")
    for j in range(len(Facet_folders))
]

style_handles = [
    Line2D([0], [0], color="black", linestyle=backscatter_styles[k], lw=2, label=backscatter_models[k])
    for k in range(len(backscatter_models))
]

leg1 = ax[0, 0].legend(handles=color_handles, title="Facet size", loc="upper right")
ax[0, 0].add_artist(leg1)
ax[0, 0].legend(handles=style_handles, title="Backscatter model", loc="upper center")

for i in range(2):
    ax[-1, i].set_xlabel("Altitude [m]")

# Column titles above the two columns
fig.text(0.29, 0.995, "Median Power Error", ha="center", va="top", fontsize=12)
fig.text(0.75, 0.995, "Standard Deviation of Power Error", ha="center", va="top", fontsize=12)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f"Plots/bigPlotComparison{hfolder}.pdf")
plt.close()



# --- plot the summary error dictionaries ---
xlabels = [f"{fs/5:.1f}$\\lambda$" for fs in facet_sizes]
ylabels = [rf"$\sigma_\lambda$={s:0.3f}" for s in SIGLs]

summary_maps = {
    "Average Power Error": ERR_AVG,
    "Mean Error, H < 100 km": ERR_0025_0100,
    "Mean Error, 100 km ≤ H < 500 km": ERR_0100_0500,
}

for title, err_dict in summary_maps.items():
    fig2, axes2 = plt.subplots(1, len(backscatter_models), figsize=(16, 4), sharey=True)

    # common color limits across the row of plots
    all_vals = np.concatenate([err_dict[bmdl].ravel() for bmdl in backscatter_models])
    vmin, vmax = np.min(all_vals), np.max(all_vals)

    for ax2, bmdl in zip(axes2, backscatter_models):
        im = ax2.imshow(
            err_dict[bmdl],
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax
        )

        ax2.set_title(bmdl)
        ax2.set_xticks(np.arange(len(Facet_folders)))
        ax2.set_xticklabels(xlabels)
        ax2.set_yticks(np.arange(len(SIGLs)))
        ax2.set_yticklabels(ylabels)
        ax2.set_xlabel("Facet size")
        ax2.grid(False)

    axes2[0].set_ylabel(r"$\sigma_\lambda$")

    fig2.suptitle(title, y=1.03)
    cbar = fig2.colorbar(im, ax=axes2, shrink=0.9, pad=0.02)
    cbar.set_label("Power Error [dB]")

    plt.tight_layout()
    plt.savefig(f"Plots/{title.replace(' ', '_').replace(',', '').replace('≤', 'le').replace('≥', 'ge')}_{hfolder}.pdf",
                bbox_inches="tight")
    #plt.close(fig2)
    plt.show()