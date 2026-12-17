import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.ndimage import gaussian_filter1d
from perlin_numpy import generate_perlin_noise_2d

plt.rcParams["text.usetex"] = True

N    = 99
seed = 2026
pers = 3

# circular mask
xs = np.arange(N) - N / 2
ys = xs
xxs, yys = np.meshgrid(xs, ys)
rs = np.sqrt(xxs**2 + yys**2)
mask = rs < (N / 2)

# area fraction noise
np.random.seed(seed)
noise = generate_perlin_noise_2d((N, N), (pers, pers))

# turn fraction noise into split coherent and incoherent
binary = np.copy(noise)
binary[noise < 0]  = 0
binary[noise >= 0] = 1

# apply a gaussian blur to get a blend between regions
blurred = gaussian_filter(binary, sigma=0.08 * N)

# use the blend to turn it into discrete areas iwth some probability
# generate a random white noise field across image
randvals = np.random.rand(N, N)
effective = np.copy(blurred)
effective[randvals > blurred] = 0
effective[randvals < blurred] = 1

# mask
binary[mask == False] = None
effective[mask == False] = None


# now generate the profiles for each
x = np.linspace(0, N, N)
binary_profile = np.random.randn(x.size)
binary_profile[binary[N//2, :] == 0] = 0

effective_profile = gaussian_filter1d(binary_profile, sigma=2)


cmap = "Blues_r"

# option 1

fig, ax = plt.subplots(2, 2, height_ratios=[0.3, 1], figsize=(5, 2), sharex=True)
ax[0,0].plot(x, binary_profile)
ax[0,1].plot(x, effective_profile)
ax[1,0].imshow(binary, cmap=cmap, extent=(0, N, 0, N))
ax[1,1].imshow(effective, cmap=cmap, extent=(0, N, 0, N))
for a in ax.flatten(): a.set_axis_off()
for a in ax[0]: a.set_xlim(0, N)
fig.subplots_adjust(wspace=0.7)
fig.canvas.draw()
for col in range(2):
    top, image = ax[0, col], ax[1, col]
    p_top, p_image = top.get_position(), image.get_position()
    top.set_position([p_image.x0, p_top.y0, p_image.width, p_top.height])        
plt.savefig("EffectiveAreaDiagram.pdf", dpi=300)       
plt.savefig("EffectiveAreaDiagram.svg", dpi=300)
plt.show()

"""
fig, ax = plt.subplots(1, 4, width_ratios=[1, 0.2, 1, 0.2], sharey=True, figsize=(6, 2))
ax[1].plot(binary_profile, x)
ax[3].plot(effective_profile, x)
ax[0].imshow(binary, cmap=cmap)
ax[2].imshow(effective, cmap=cmap)
for a in ax.flatten(): a.set_axis_off()
for a in (ax[1], ax[3]): a.set_ylim(0, N)
plt.show()
"""