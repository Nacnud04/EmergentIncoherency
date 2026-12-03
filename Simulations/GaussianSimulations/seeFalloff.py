import glob
import numpy as np
import matplotlib.pyplot as plt

# used simulation parameters
sigMin = 0; sigMax = 4
Nsigs  = 100
altMin = 25; altMax = 100
Nalts  = 250

lam = 15

sigmas = np.linspace(sigMin, sigMax, Nsigs)


# --- LOAD CUMULATIVE RADARGRAMS ---

# find every single compiled radargram
path = "Radargrams/Cumulative/*/rdrgrm/rdrgrm.npy"
radargram_paths = np.sort(glob.glob(path))

# stack onto new axis
cumu_complex = np.stack([np.load(p) for p in radargram_paths], axis=-1)

# turn into power
cumu_datacube = np.abs(cumu_complex) ** 2

# extract surface return power
sIdx = np.argmax(np.mean(cumu_datacube, axis=(1, 2)))
surface_power_dB = 10 * np.log10(cumu_datacube[sIdx, :, :])

q   = 4*np.pi/lam                      # lam the SIM uses
mu  = np.exp(-0.5 * q**2 * sigmas**2)   # per-surface, see below
E_mean = mu[None, None, :] * cumu_complex[..., 0:1]   # flat run, broadcast over sigma
P_coh  = np.abs(E_mean)**2
P_inc  = np.abs(cumu_complex - E_mean)**2
P_coh_frac = P_coh / (P_coh + P_inc)
P_inc_frac = P_inc / (P_coh + P_inc)

vmax = np.max(surface_power_dB)
vmin = np.min(surface_power_dB) - 50

coh_surface_power_dB  = 10 * np.log10(P_coh[sIdx, :, :])
inco_surface_power_dB = 10 * np.log10(P_inc[sIdx, :, :])


# --- LOAD SEPARATE RADARGRAMS ---

# find every single compiled radargram
path = "Radargrams/Separated/*/rdrgrm/rdrgrm.npy"
radargram_paths = np.sort(glob.glob(path))

# stack onto new axis
split_datacube = np.stack([np.load(p) for p in radargram_paths], axis=-1)

# split into coherent and incoherent
coh_datacube  = np.real(split_datacube)
inco_datacube = np.imag(split_datacube)

# extract surface power
coh_surface_power_dB  = 10 * np.log10(coh_datacube[sIdx, :, :])
inco_surface_power_dB = 10 * np.log10(inco_datacube[sIdx, :, :])

P_coh_frac = coh_datacube / (coh_datacube + inco_datacube)
P_inc_frac = inco_datacube / (coh_datacube + inco_datacube)


# plot
"""
for i in range(surface_power_dB.shape[-1]):
    plt.plot(coh_surface_power_dB[:, i], color="blue", alpha=0.5)
    plt.plot(inco_surface_power_dB[:, i], color="red", alpha=0.5)
plt.ylim(-120, -60)
plt.show()
"""

# Select an appropriate window around the surface return
half_width = 5

r0 = max(0, sIdx - half_width)
r1 = min(coh_datacube.shape[0], sIdx + half_width + 1)

C = coh_datacube[50, :, :]
I = inco_datacube[50, :, :]

# Export power so it can be read by GaussianReturn.py
np.save("C25km.npy", C[0, :])
np.save("I25km.npy", I[0, :])

print(f"Maximum surface power: {10 * np.log10(np.max(coh_datacube)):.2f} dB")

# Average over along-track positions
C_mean = np.mean(C, axis=0)
I_mean = np.mean(I, axis=0)

frac_coh = C_mean / (C_mean + I_mean)
frac_inc = I_mean / (C_mean + I_mean)

plt.rcParams["text.usetex"] = True

"""
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
plt.rcParams['lines.linewidth'] = 1.0

ax[0].plot(sigmas, Pcs_dB, label=r"$P_c$")
ax[0].plot(sigmas, Pns_dB, label=r"$P_n$")
ax[0].plot(sigmas, Prs_dB, label=r"$P_t$")

ax[0].set_ylabel("Power [dB]")
ax[0].set_ylim(np.min(Prs_dB), np.max(Prs_dB))
"""

plt.plot(sigmas, frac_inc, label=r"$P_n / P_t$", color="blue")
plt.plot(sigmas, frac_coh, label=r"$P_c / P_t$", color="red")

plt.ylabel("Power Fraction")

plt.xlabel(r"RMS Height [m]")
plt.grid()
plt.legend()

plt.savefig("GaussianPowerFraction.pdf")
plt.show()


extent = [sigMin, sigMax, altMin, altMax]

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
# plot total power
im1 = ax[0].imshow(surface_power_dB, extent=extent, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
plt.colorbar(im1, ax=ax[0])
# plot coherent power
im2 = ax[1].imshow(coh_surface_power_dB, extent=extent, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
plt.colorbar(im2, ax=ax[1])
# plot incoherent power
im3 = ax[2].imshow(inco_surface_power_dB, extent=extent, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
plt.colorbar(im3, ax=ax[2])
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 6))
# plot total power
im1 = ax[0].imshow(P_coh_frac[sIdx, :, :], extent=extent, aspect="auto", origin="lower", vmin=0, vmax=1)
plt.colorbar(im1, ax=ax[0])
# plot coherent power
im2 = ax[1].imshow(P_inc_frac[sIdx, :, :], extent=extent, aspect="auto", origin="lower", vmin=0, vmax=1)
plt.colorbar(im2, ax=ax[1])
plt.show()
