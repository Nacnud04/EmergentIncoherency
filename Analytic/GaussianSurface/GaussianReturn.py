import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import fftconvolve
from scipy.special import expi
from tqdm import tqdm

import roughSynth as rs


# --- SURFACE PARAMETERS --- 

N = 400
M = 400

L_phys = 1000.0

dx = L_phys / N
dy = L_phys / M

sigmas = np.linspace(0, 4, 100)
corr_length = 50.0

lam = 15

# compute gain
G_t = 10**(0.73)
# this just uses the maximum gain of the facet
G_f = (4 * np.pi * dx * dy) / (lam ** 2)

# transmit power 
Pt = 20

# altitude
h = 25e3

# fresnel zone radius
fr = np.sqrt(lam * h / 2)
print(f"Fresnel zone radius: {fr:.2f} m")

def q(th):
    return (4 * np.pi / lam) * np.cos(th)

def friis(P, rho):
    R = np.sqrt(h**2 + rho**2)
    return (P * G_t * G_f * lam**2) / ((4 * np.pi)**2 * R**2)

def w(P, rho):
    R = np.sqrt(h**2 + rho**2)

    P_f = friis(P, rho)
    P_r = friis(P_f, rho)

    # Amplitude attenuation
    w_amp = np.sqrt(P_r)

    # Two-way propagation phase relative to nadir
    phase = -4 * np.pi * (R - h) / lam

    # Complex point-target weight
    w_val = w_amp * np.exp(1j * phase)

    # First Fresnel zone
    w_val[rho > fr] = 0.0

    return w_val


Pcs = []
Pns = []
Pns_norm = []  # Normalized-covariance incoherent power
Prs = []
Fracs = []

realizations = 30

for i, sigma in enumerate(tqdm(sigmas)):

    # --- GENERATE SURFACE ---

    #for j in range(realizations):
    field, psd_theory, cov_theory = rs.gaussian_surface(
        N, M,
        dx, dy,
        sigma=sigma,
        corr_length=corr_length
    )

    # export surface
    #xs = np.linspace(0, L_phys, N)
    #ys = np.linspace(0, L_phys, M)
    #gridX, gridY = np.meshgrid(xs-L_phys/2, ys-L_phys/2)
    #rs.export_grid_to_facet(gridX, gridY, field, f"../../Simulations/GaussianSimulations/GaussianReturnSurfaces/{i:03d}_{j:03d}.fct")

    # flatten covariance to 1D
    rho_theory_pix, cov1d_theory, _ = rs.radial_covariance(cov_theory)
    rho_theory = rho_theory_pix * dx

    # get rms height from covariance
    sig_h_sq = cov1d_theory[0]

    # solve for phase of point target phasors
    thetas = np.arctan(rho_theory / h)
    K = np.exp(-1 * q(thetas)**2 * (sig_h_sq - cov1d_theory)) - np.exp(-1 * q(thetas)**2 * sig_h_sq)


    # --- COMPUTE THEORETICAL PHASOR COVARIANCE ---

    # Use constant q (nadir incidence)
    q0 = q(0.0)

    # Mean phasor
    mu = np.exp(-0.5 * q0**2 * sig_h_sq)

    # Construct full lag grid for the covariance kernel
    lag_x = np.arange(-(N-1), N) * dx
    lag_y = np.arange(-(M-1), M) * dy

    XX_lag, YY_lag = np.meshgrid(lag_x, lag_y)
    rho_lag = np.sqrt(XX_lag**2 + YY_lag**2)

    # Interpolate theoretical surface covariance onto the lag grid
    C_lag = np.interp(
        rho_lag.ravel(),
        rho_theory,
        cov1d_theory,
        left=cov1d_theory[0],
        right=0.0
    ).reshape(rho_lag.shape)

    # Phasor covariance kernel
    K_lag = (
        np.exp(-q0**2 * (sig_h_sq - C_lag))
        - np.exp(-q0**2 * sig_h_sq)
    )

    # --- COMPUTE SPATIAL WEIGHTS ---

    # Physical coordinates of facets
    x = (np.arange(N) - (N-1)/2) * dx
    y = (np.arange(M) - (M-1)/2) * dy

    XX, YY = np.meshgrid(x, y)
    rho_grid = np.sqrt(XX**2 + YY**2)

    # Two-way amplitude weights
    W = w(Pt, rho_grid)

    # --- COHERENT POWER ---

    P_c = np.abs(np.sum(W * mu))**2

    # --- INCOHERENT POWER ---

    # Convolve weights with phasor covariance
    KW = fftconvolve(np.conj(W), K_lag, mode="same")

    P_n = np.real(np.sum(W * KW))

    # --- NORMALIZED INCOHERENT POWER ---

    # Normalize covariance to unit zero-lag variance
    K0 = K_lag[M-1, N-1]

    if K0 > 1e-12:
        K_norm = K_lag / K0

        KW_norm = fftconvolve(
            np.conj(W),
            K_norm,
            mode="same"
        )

        P_n_norm = np.real(np.sum(W * KW_norm))
    else:
        P_n_norm = 0.0

    # --- TOTAL POWER ---

    P_total = P_c + P_n

    Pcs.append(P_c)
    Pns.append(P_n)
    Pns_norm.append(P_n_norm)
    Prs.append(P_total)
    Fracs.append(P_n / P_total if P_total != 0 else 0)



# --- COMPARE ANALYTIC SOL WITH HAYNES ---

P_fresnel = (Pt * G_t * G_t * lam**2) / (2**4 * np.pi**2 * h**2)
P_fresnel_dB = 10 * np.log10(P_fresnel)

print(f"Haynes Fresnel Power: {P_fresnel_dB:.2f} dB")

print(f"Analytic Fresnel Power: {10 * np.log10(np.abs(Prs[0])):.2f} dB")


# --- PLOT POWERS ---

plt.rcParams["text.usetex"] = True
plt.rcParams['lines.linewidth'] = 1.0
plt.rcParams['legend.fontsize'] = 8

PUB = True

if PUB:
    pNxs = 1
    pNys = 2
    figsize = (3, 6)
    sharex = True
    # use times new roman
    plt.rcParams.update({"font.family": "serif", "font.serif": "Times New Roman"})

else:
    pNxs = 2
    pNys = 1
    figsize = (10, 5)
    sharex = False


Pcs_dB = 10 * np.log10(Pcs)
Pns_dB = 10 * np.log10(Pns)
Prs_dB = 10 * np.log10(Prs)

# load in numerical simulation data
C_sim = np.load("../../Simulations/GaussianSimulations/C25km.npy")
I_sim = np.load("../../Simulations/GaussianSimulations/I25km.npy")

I_frac_sim = I_sim / (C_sim + I_sim)


fig, ax = plt.subplots(pNys, pNxs, figsize=figsize, sharex=sharex)

ax[0].plot(sigmas, Pcs_dB, label=r"$P_c$", color="red")
ax[0].plot(sigmas, Pns_dB, label=r"$P_n$", color="blue")
ax[0].plot(sigmas, Prs_dB, label=r"$P_t$", color="black")

ax[0].plot(sigmas, 10 * np.log10(C_sim), "--", label=r"$P_c$ (sim)", color="red")
ax[0].plot(sigmas, 10 * np.log10(I_sim), "--", label=r"$P_n$ (sim)", color="blue")
ax[0].plot(sigmas, 10 * np.log10(C_sim + I_sim), "--", label=r"$P_t$ (sim)", color="black")

ax[0].set_ylabel("Power [dB]")
ax[0].set_ylim(np.min(Prs_dB), np.max(Prs_dB))

ax[1].plot(sigmas, Fracs, label=r"$P_n / P_t$", color="blue")
ax[1].plot(sigmas, 1 - np.array(Fracs), label=r"$P_c / P_t$", color="red")

ax[1].plot(sigmas, I_frac_sim, "--", label=r"$P_n / P_t$ (sim)", color="blue")
ax[1].plot(sigmas, 1 - I_frac_sim, "--", label=r"$P_c / P_t$ (sim)", color="red")

ax[1].set_ylabel("Power Fraction")

for a in ax:   
    a.grid()
    a.legend()
    if PUB and a == ax[1]:
        a.set_xlabel(r"RMS Height [m]")
    if PUB == False:
        a.set_xlabel(r"RMS Height [m]")

plt.xlim(sigmas[0], sigmas[-1])

# add (a) and (b) labels
if PUB:
    ax[0].text(0.05, 0.95, "(a)", transform=ax[0].transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    ax[1].text(0.05, 0.95, "(b)", transform=ax[1].transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    
plt.tight_layout()
plt.savefig("GaussianPowerFraction.pdf")
#plt.show()
plt.close()



# --- EFFECTIVE AREA AND BETA ANALYSIS ---

def RCS(P_t, P_r, G, lam, R):
    return (P_r * (4 * np.pi)**3 * R**4) / (P_t * G**2 * lam**2)


def Aeff_C(rcs, lam):
    return (lam * np.sqrt(rcs)) / np.sqrt(4 * np.pi)


# Convert analytic sim received powers to RCS
RCS_C = RCS(Pt, np.array(Pcs), G_t, lam, h)
RCS_N = RCS(Pt, np.array(Pns), G_t, lam, h)

# Convert numerical sim received powers to RCS
RCS_C_sim = RCS(Pt, C_sim, G_t, lam, h)
RCS_N_sim = RCS(Pt, I_sim, G_t, lam, h)

# --- REFERENCE AREAS ---

# First Fresnel zone
fr = np.sqrt(lam * h / 2 + lam**2 / 16)

# Geometric Fresnel-zone area
A_F_geom = np.pi * fr**2

# Smooth-surface coherent reference area
A_F_c0 = Aeff_C(RCS_C[0], lam)
A_F_c0_sim = Aeff_C(RCS_C_sim[0], lam)

# Incoherent intensity-weighted reference area
# Two-way Friis amplitude weighting: W ~ 1/R^2
A_F_i0 = np.pi * h**2 * fr**2 / (h**2 + fr**2)

print(f"Geometric Fresnel area:          {A_F_geom:.2f} m^2")
print(f"Smooth coherent reference area:  {A_F_c0:.2f} m^2")
print(f"Analytic coherent reference:     {lam*h:.2f} m^2")
print(f"Incoherent reference area:       {A_F_i0:.2f} m^2")


# --- EFFECTIVE AREAS ---

# Gaussian roughness parameter
a = q0**2 * sigmas**2

# Coherent effective area
A_eff_C = A_F_c0 * np.exp(-a / 2)
A_eff_C_sim = Aeff_C(RCS_C_sim, lam)

# Incoherent effective area from normalized covariance power
Pns = np.asarray(Pns)
Pns_norm = np.asarray(Pns_norm)

A_eff_N = np.divide(
    A_F_i0 * Pns,
    Pns_norm,
    out=np.zeros_like(Pns, dtype=float),
    where=Pns_norm > 0
)

A_eff_N_sim = np.divide(
    A_F_i0 * I_sim,
    Pns_norm,
    out=np.zeros_like(I_sim, dtype=float),
    where=Pns_norm > 0
)

# --- NORMALIZED EFFECTIVE AREAS ---

# Coherent amplitude-equivalent area fraction
f_c = A_eff_C / A_F_c0

# Incoherent variance-equivalent area fraction
f_i = A_eff_N / A_F_i0

# numerically simulated effective areas
f_c_sim = A_eff_C_sim / A_F_c0_sim
f_i_sim = A_eff_N_sim / A_F_i0

# --- BETA PARAMETERS ---

# Beta from coherent power loss
beta_c = 1 - (A_eff_C / A_F_c0)**2

# Beta from incoherent variance
beta_i = A_eff_N / A_F_i0

# Theoretical Gaussian beta
beta_theory = 1 - np.exp(-a)

# Beta from numerical simulation
beta_c_sim = 1 - (A_eff_C_sim / A_F_c0_sim)**2
beta_i_sim = A_eff_N_sim / A_F_i0


# --- PLOT AREA and AREA FRACTIONS ---
fig, (ax1, ax2) = plt.subplots(pNys, pNxs, figsize=figsize, sharex=sharex)

# plot analytic sim
for y, label, clr in [(A_eff_C, r"$A_{\mathrm{c,eff}}$", "red"),
                      (A_eff_N, r"$A_{\mathrm{i,eff}}$", "blue")]:
    ax1.plot(sigmas, y/1e6, label=label, color=clr)

# plot numerical sim
for y, label, clr in [(A_eff_C_sim, r"$A_{\mathrm{c,eff}}$ (sim)", "red"),
                      (A_eff_N_sim, r"$A_{\mathrm{i,eff}}$ (sim)", "blue")]:
    ax1.plot(sigmas, y/1e6, "--", label=label, color=clr)

for value, style, color, label in [
    (A_F_c0, ":", "magenta", r"$A_{F,c,0}$"),
    (A_F_i0, ":", "cyan", r"$A_{F,i,0}$"),
]:
    ax1.axhline(value/1e6, linestyle=style, color=color, alpha=0.7, label=label)

ax1.set_ylabel(r"Effective Area [$\mathrm{km}^2$]")
ax1.grid()
ax1.legend(loc="lower right")
if PUB == False:
    ax1.set_xlabel("RMS Height [m]")

ax2.plot(sigmas, f_c, label=r"$f_c$", color="red")
ax2.plot(sigmas, f_i, label=r"$f_i$", color="blue")
ax2.plot(sigmas, f_c_sim, "--", label=r"$f_c$ (sim)", color="red")
ax2.plot(sigmas, f_i_sim, "--", label=r"$f_i$ (sim)", color="blue")
ax2.set(xlabel="RMS Height [m]",
        ylabel="Normalized Effective Area", ylim=(0, 1.05))
ax2.grid()
ax2.legend()

# add (a) and (b) labels
if PUB:
    ax1.text(0.05, 0.95, "(a)", transform=ax1.transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    ax2.text(0.05, 0.95, "(b)", transform=ax2.transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))

for a in (ax1, ax2):
    a.set_xlim(sigmas[0], sigmas[-1])

fig.tight_layout()
fig.savefig("effective_areas.pdf", bbox_inches="tight")
#plt.show()
plt.close()


# --- JOINT PLOT ---

fig, ax = plt.subplots(2, 2, figsize=(5, 7), sharex=True)

# power plot

ax[0, 0].plot(sigmas, Pcs_dB, label=r"$P_c$", color="red")
ax[0, 0].plot(sigmas, Pns_dB, label=r"$P_n$", color="blue")
ax[0, 0].plot(sigmas, Prs_dB, label=r"$P_t$", color="black")

ax[0, 0].plot(sigmas, 10 * np.log10(C_sim), "--", label=r"$P_c$ (sim)", color="red")
ax[0, 0].plot(sigmas, 10 * np.log10(I_sim), "--", label=r"$P_n$ (sim)", color="blue")
ax[0, 0].plot(sigmas, 10 * np.log10(C_sim + I_sim), "--", label=r"$P_t$ (sim)", color="black")

ax[0, 0].set_ylabel("Power [dB]")
ax[0, 0].set_ylim(np.min(Prs_dB), np.max(Prs_dB))

ax[1, 0].plot(sigmas, Fracs, label=r"$P_n / P_t$", color="blue")
ax[1, 0].plot(sigmas, 1 - np.array(Fracs), label=r"$P_c / P_t$", color="red")

ax[1, 0].plot(sigmas, I_frac_sim, "--", label=r"$P_n / P_t$ (sim)", color="blue")
ax[1, 0].plot(sigmas, 1 - I_frac_sim, "--", label=r"$P_c / P_t$ (sim)", color="red")

ax[1, 0].set_ylabel("Power Fraction")

# area plot

# plot analytic sim
for y, label, clr in [(A_eff_C, r"$A_{\mathrm{c,eff}}$", "red"),
                      (A_eff_N, r"$A_{\mathrm{i,eff}}$", "blue")]:
    ax[0, 1].plot(sigmas, y/1e6, label=label, color=clr)

# plot numerical sim
for y, label, clr in [(A_eff_C_sim, r"$A_{\mathrm{c,eff}}$ (sim)", "red"),
                      (A_eff_N_sim, r"$A_{\mathrm{i,eff}}$ (sim)", "blue")]:
    ax[0, 1].plot(sigmas, y/1e6, "--", label=label, color=clr)

for value, style, color, label in [
    (A_F_c0, ":", "magenta", r"$A_{F,c,0}$"),
    (A_F_i0, ":", "cyan", r"$A_{F,i,0}$"),
]:
    ax[0, 1].axhline(value/1e6, linestyle=style, color=color, alpha=0.7, label=label)

ax[0, 1].set_ylabel(r"Effective Area [$\mathrm{km}^2$]")
ax[0, 1].legend(loc="lower right")

ax[1, 1].plot(sigmas, f_c, label=r"$f_c$", color="red")
ax[1, 1].plot(sigmas, f_i, label=r"$f_i$", color="blue")
ax[1, 1].plot(sigmas, f_c_sim, "--", label=r"$f_c$ (sim)", color="red")
ax[1, 1].plot(sigmas, f_i_sim, "--", label=r"$f_i$ (sim)", color="blue")
ax[1, 1].set(xlabel="RMS Height [m]",
        ylabel="Normalized Effective Area", ylim=(0, 1.05))

for a, ltr in zip(ax.flatten(), ["(a)", "(c)", "(b)", "(d)"]):
    a.text(0.05, 0.95, ltr, transform=a.transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    a.text(0.05, 0.95, ltr, transform=a.transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
    a.set_xlim(sigmas[0], sigmas[-1])
    a.grid()
    if "(c)" != ltr:
        a.legend()

for i in range(2):
    ax[1, i].set_xlabel("RMS Height [m]")

plt.tight_layout()
plt.savefig("IGARSSFig1.pdf")

plt.show()


# --- PLOT BETA PARAMETER ---
if PUB:
    fig, ax = plt.subplots(figsize=(3, 3))
else:
    fig, ax = plt.subplots(figsize=(9, 4))
#ax.plot(sigmas, beta_c, label=r"$\beta_c$ (coherent power loss)")
#ax.plot(sigmas, beta_i, "--", label=r"$\beta_i$ (incoherent covariance)")
ax.plot(sigmas, beta_c_sim, label=r"$\beta_c$ (sim)", color="red")
ax.plot(sigmas, beta_i_sim, label=r"$\beta_i$ (sim)", color="blue")
ax.plot(sigmas, beta_theory, ":", color="black", linewidth=2,
        label=r"$\beta=1-e^{-q^2\sigma_h^2}$")
ax.set(xlabel="RMS Height [m]", ylabel=r"$\beta$", ylim=(0, 1.05))
ax.grid(); ax.legend()
plt.xlim(sigmas[0], sigmas[-1])

fig.tight_layout()
fig.savefig("beta_comparison.pdf", bbox_inches="tight")
plt.show()


# --- NUMERICAL CONSISTENCY CHECK ---

print("\nBeta comparison:")
print(f"Maximum |beta_c - beta_i|: "
      f"{np.max(np.abs(beta_c - beta_i)):.6e}")

print(f"Maximum |beta_i - beta_theory|: "
      f"{np.max(np.abs(beta_i - beta_theory)):.6e}")
