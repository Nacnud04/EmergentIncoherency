import sys

sys.path.append("../../Utilities/EuropaRaypaths/src/PYTHON")
import param_gen       as pg


# --- MAKE INPUT PARAMETER FILE

# receive window parameters
recpar = {
    "rx_window_m": 0.5e3,         # receive window size [m]
    "rx_sample_rate": 60e6,        # receive sample rate [Hz]
    "rx_window_position_file": "SimInputs/rx_window_positions.txt",
}

# source parameters
sourcepar = {
    "ns": 250,                    # source count            [.]
    "source_path_file": "SimInputs/source_path.txt",
    "aperture": 70,
    
    # system parameters to match analytic solver 
    "power": 20.0,
    "frequency": 20e6,
    "bandwidth": 10e6,
    "surface_gain": 7.3,
    "subsurface_gain": 7.3,
    "polarization": "HH"
}

# domain parameters
L_phys = 1000
N      = 400
fs     = L_phys / N
domainpar = {
    "ox": -L_phys / 2,
    "oy": -L_phys / 2,
    "oz": 0,
    "fs": fs,
    "nx": N,
    "ny": N,
}

# other parameters
otherpar = {
    'lossless': True,
    "fresnel": True,
}

# export simulation parameters
params = pg.gen_params(sourcepar, "planetary_ice", domainpar, recpar, sourcepar, par=otherpar)
pg.export_params(params, f"Cumulative", directory="SimInputs/.")

# switch to export coherent and incoherent separately
otherpar["coherent_incoherent_output"] = True

# export simulation parameters
params = pg.gen_params(sourcepar, "planetary_ice", domainpar, recpar, sourcepar, par=otherpar)
pg.export_params(params, f"Separate", directory="SimInputs/.")


# --- MAKE SOURCE PATH & RX OPENING WINDOW ---

minZ = 25e3
maxZ = 100e3

sz = pg.vert_source_path(params, minZ, maxZ, "source_path", direct="SimInputs/.", log=False)

pg.track_Z_rxwin(sz, 250, "rx_window_positions", direct="SimInputs/.")


# --- MAKE FILE WITH SURFACE ENSEMBLE ---

realizations = 30
for i in range(100):

    filenames = [
        f"GaussianReturnSurfaces/{i:03d}_{j:03d}.fct" for j in range(realizations)
    ]

    # write filenames separated by newlines to textfile
    with open(f"SimInputs/surface_ensemble_{i:03d}.txt", "w") as f:
        f.write("\n".join(filenames))
    print(f"Wrote to SimInputs/surface_ensemble_{i:03d}.txt")