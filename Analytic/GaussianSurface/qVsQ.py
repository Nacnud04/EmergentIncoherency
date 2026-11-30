#!/usr/bin/env python3

import math
import os

import matplotlib.pyplot as plt
import numpy as np

# --- PARAMETERS ---

WAVELENGTH = 15.0          # m
ALTITUDE = 25e3            # m, used for the Fresnel-limited Q band
CORR_LENGTH = 50.0         # m, used for the angle axis and Q band in Fig 1
A_VALUES = [0.1, 1.0, 3.0, 10.0]      # a = q^2 sigma_h^2 for Figs 1 and 2
A_VALUES_SCATTER = [0.2, 1.5, 6.0]    # a values for Fig 3
N_TERMS = 300              # Taylor series terms in Eq. 75
N_SAMPLES = 200000         # phasor samples per panel in Fig 3 (histogram)
N_BINS = 200               # angular bins for the Fig 3 histogram
RING_SCALE = 0.15          # ring thickness per unit of (density / uniform density)
OUTDIR = os.path.dirname(os.path.abspath(__file__))
SEED = 0


# --- MAIN SCRIPT ---

k = 2 * np.pi / WAVELENGTH
q = 2 * k  # nadir: cos(theta) ~ 1
r_F = np.sqrt(WAVELENGTH * ALTITUDE / 2.0)   # first Fresnel zone radius
theta_F = r_F / ALTITUDE                     # rad, edge of Fresnel zone
Q_F = 2 * k * theta_F                        # max Q spanned by the aperture

_LGAMMA = np.array([math.lgamma(n + 1) for n in range(N_TERMS + 1)])


def K_tilde(Q_ell, a, n_terms=N_TERMS):
    """K~(Q)/(pi l^2), as a function of x = Q*l (Eq. 70 without the prefactor)."""
    x = np.atleast_1d(np.asarray(Q_ell, dtype=float))
    n = np.arange(1, n_terms + 1)
    # weights a^n e^{-a} / (n! n), computed in log space for stability
    logw = -a + n * np.log(a) - _LGAMMA[1:n_terms + 1] - np.log(n)
    w = np.exp(logw)
    return (w[None, :] * np.exp(-(x[:, None] ** 2) / (4.0 * n[None, :]))).sum(axis=1)


def K_rho_norm(rho_ell, a):
    """K(rho)/K(0) = expm1(a e^{-x^2}) / expm1(a)  (Eq. 66 normalized)."""
    x = np.asarray(rho_ell, dtype=float)
    return np.expm1(a * np.exp(-x ** 2)) / np.expm1(a)


def fig1_spectrum(ax):
    x = np.linspace(0, 12, 1200)
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(A_VALUES)))

    for a, c in zip(A_VALUES, colors):
        spec = K_tilde(x, a)
        ax.plot(x, spec / spec[0], color=c, lw=2, label=rf"$a={a:g}$  ($\sigma_h={np.sqrt(a)/q:.2f}$ m)")

    xF = Q_F * CORR_LENGTH
    ax.axvspan(0, xF, color="tab:red", alpha=0.15,
               label=rf"Fresnel-limited band, $Q\leq Q_F$ ({ALTITUDE/1e3:.0f} km)")
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$Q\,\ell$")
    ax.set_ylabel(r"$\tilde K_\mathrm{norm}(Q) = \tilde K(Q)\,/\,\tilde K(0)$")
    ax.set_title(rf"Incoherent angular pattern")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.33, 0.05, s="(b)", fontsize=12)

    # secondary axis: scattering angle theta = arcsin(Q / 2k), Q = x / l
    scale = 2 * k * CORR_LENGTH
    sec = ax.secondary_xaxis(
        "top",
        functions=(lambda xv: np.degrees(np.arcsin(np.clip(xv / scale, -1, 1))),
                   lambda th: scale * np.sin(np.radians(th))),
    )
    sec.set_xlabel(r"Scattering angle $\theta$ [deg]  ($Q=2k\sin\theta$)")


def fig2_correlation(ax):
    x = np.linspace(0, 3, 600)
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(A_VALUES)))

    for a, c in zip(A_VALUES, colors):
        ax.plot(x, K_rho_norm(x, a), color=c, lw=2, label=rf"$a={a:g}$")
    #ax.plot(x, np.exp(-x ** 2), "k--", lw=1, label=r"height correlation: $e^{-\rho^2/\ell^2}$")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\rho/\ell$")
    ax.set_ylabel(r"$K_{\mathrm{norm}}(\rho)=K(\rho)/K(0)$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.text(0.09, 0.05, s="(a)", fontsize=12)
    ax.set_title("Normalized phasor covariance")

def wrapped_normal_pdf(phi, a):
    """Pdf of phi = q*h mod 2pi for Gaussian h; Var(q h) = a.
    Fourier series: (1/2pi)[1 + 2 sum_m e^{-m^2 a/2} cos(m phi)]; m=1 term is mu."""
    m = np.arange(1, 60)
    return (1 + 2 * (np.exp(-(m ** 2) * a / 2)[:, None] * np.cos(np.outer(m, phi))).sum(axis=0)) / (2 * np.pi)


def _ring(ax, phi, rel_density, **kw):
    """Fill the region between the unit circle and r = 1 + RING_SCALE*rel_density."""
    r = 1 + RING_SCALE * rel_density
    outer = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    inner = np.column_stack([np.cos(phi), np.sin(phi)])[::-1]
    pts = np.vstack([outer, inner])
    ax.fill(pts[:, 0], pts[:, 1], **kw)


def fig3_phasors():
    rng = np.random.default_rng(SEED)
    n = len(A_VALUES_SCATTER)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 5.0), squeeze=False)
    circ = np.linspace(0, 2 * np.pi, 400)
    edges = np.linspace(-np.pi, np.pi, N_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fine = np.linspace(-np.pi, np.pi, 721)

    # common axis limits so ring thickness is comparable across panels
    LIM = 1 + RING_SCALE * max(2 * np.pi * wrapped_normal_pdf(fine, a).max() for a in A_VALUES_SCATTER) + 0.1

    for ax, a in zip(axes[0], A_VALUES_SCATTER):
        sigma_h = np.sqrt(a) / q
        h = rng.normal(0.0, sigma_h, N_SAMPLES)
        u = np.exp(1j * q * h)
        mu_th = np.exp(-a / 2)                # analytic mean phasor
        K0_th = 1 - np.exp(-a)                # analytic K(0)
        K0_emp = np.mean(np.abs(u - u.mean()) ** 2)

        # empirical distribution of phasor angle, relative to a uniform distribution
        counts, _ = np.histogram(np.angle(u), bins=edges, density=True)
        rel_hist = counts * 2 * np.pi
        # step-shaped ring from the histogram (one wedge per bin)
        for c, rel in zip(centers, rel_hist):
            w = np.linspace(c - np.pi / N_BINS, c + np.pi / N_BINS, 6)
            _ring(ax, w, np.full_like(w, rel), color="tab:blue", alpha=0.55, lw=0)
        # analytic wrapped-normal density
        rel_an = 2 * np.pi * wrapped_normal_pdf(fine, a)
        r_an = 1 + RING_SCALE * rel_an
        ax.plot(r_an * np.cos(fine), r_an * np.sin(fine), color="navy", lw=1.2)
        # plot a uniform PDF to compare to
        val_uniform = 1 + 1 / (2 * np.pi)
        ax.plot(val_uniform * np.cos(fine), val_uniform * np.sin(fine), color="cyan", lw=1, ls="--")

        ax.plot(np.cos(circ), np.sin(circ), color="0.4", lw=1)
        ax.plot(0.85 * np.cos(circ), 0.85 * np.sin(circ), color="0.85", lw=0.8, ls=":")

        # mean vector (coherent)
        ax.annotate("", xy=(mu_th, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=2.5))

        lim = LIM
        ax.set_aspect("equal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color="0.85", lw=0.8)
        ax.axvline(0, color="0.85", lw=0.8)
        ax.set_xlabel("Re")
        ax.set_ylabel("Im")
        ax.set_title(rf"$a={a:g}$ ($\sigma_h={sigma_h:.2f}$ m)" "\n"
                     rf"$|\mu|^2={mu_th**2:.3f}$,  $K(0)={K0_th:.3f}$")

    handles = [
        #plt.Line2D([], [], color="0.4", lw=1, label=r"unit circle ($|u|=1$)"),
        plt.Rectangle((0, 0), 1, 1, color="tab:blue", alpha=0.55, label="Sampled phase PDF (ring thickness)"),
        plt.Line2D([], [], color="navy", lw=1.2, label="Analytic wrapped-normal PDF"),
        plt.Line2D([], [], color="tab:red", lw=2.5, label=r"Mean $\mu$ (coherent)"),
        plt.Line2D([], [], color="cyan", lw=1, ls="--", label="Uniform PDF")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9)
    #fig.suptitle(r"Phasor decomposition: $|\mu|^2+K(0)=1$. "
    #             "Ring thickness = phasor density relative to uniform (uniform = thin ring)", y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(OUTDIR, "phasor_distribution.pdf"), dpi=200, bbox_inches="tight")
    return fig


def main():
    print(f"k={k:.4f} rad/m, q={q:.4f} rad/m, Fresnel radius={r_F:.1f} m, "
          f"theta_F={np.degrees(theta_F):.3f} deg, Q_F={Q_F:.4f} rad/m, "
          f"Q_F*l={Q_F * CORR_LENGTH:.3f}")
    plt.rcParams["text.usetex"] = True
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig1_spectrum(axes[1])
    fig2_correlation(axes[0])
    plt.tight_layout()
    plt.savefig("KSpec_KCorr.pdf")
    plt.show()
    fig3_phasors()
    plt.show()


if __name__ == "__main__":
    main()
