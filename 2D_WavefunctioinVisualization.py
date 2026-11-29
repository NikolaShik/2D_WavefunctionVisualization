import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm, expm, sinm, cosm
from scipy.sparse.linalg import eigsh, eigs
from skfem import *
try:
	from skfem.helpers import dot, grad
except ImportError:
	from skfem.models.helpers import dot, grad
import os
import logging
from logging.handlers import RotatingFileHandler
from joblib import Parallel, delayed
import multiprocessing
import mpmath as mp
import matplotlib.colors as colors
from tqdm import tqdm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import TwoSlopeNorm

# Setting logger, handler and format
logger = logging.getLogger("BICvisual_log")
logger.setLevel(logging.INFO)  # Writing INFO and above
# file_handler = logging.FileHandler("BICfinder_log.log", encoding="utf-8")
file_handler = RotatingFileHandler("BICvisual_log.log", maxBytes=10**6, backupCount=3, encoding="utf-8")
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
# Logging to console
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(formatter)
logger.addHandler(console)

# Physical constants (SI)
hbar = 1.054571817e-34
e = 1.602176634e-19
m = 0.0665 * (9.1093837139e-31)
nm = 1e-9

# Number of modes
K = 30

# # Strucutre parameters:
# Vattr = -0.1	# Potential in insertion, eV
# h = 4.0			# Insertion width, nm
# H = 8.0			# Waveguide width, nm
# H0 = 10.0		# Insertion region waveguide width, nm
# V0 = 1.0		# Potential outside waveguide, eV
# Delta = 10		# Distance to infinite walls

# Strucutre parameters:
Vattr = 0	# Potential in insertion, eV
h = 4.0			# Insertion width, nm
H = 5.0			# Waveguide width, nm
H0 = 7.0		# Insertion region waveguide width, nm
V0 = 1.0		# Potential outside waveguide, eV
Delta = 10		# Distance to infinite walls

################## TRANSVERSE PROBLEM ##################
# Number of transverse states calculated
nstates = K

scale = hbar**2 / (2 * m * e * nm**2)

logger.info(f"Starting {K}-mode calculation with Vattr = {Vattr} eV.")

# ---------- mesh with breakpoints ----------
dx_max = 0.01 * H          # max element length (can be reduced further)
n1 = max(1, int(np.ceil(Delta / dx_max)))
n2 = max(1, int(np.ceil(h / dx_max)))
n3 = max(1, int(np.ceil((H - h) / dx_max)))
n4 = max(1, int(np.ceil((H0 - H) / dx_max)))
n5 = max(1, int(np.ceil(Delta / dx_max)))

x1 = np.linspace(-Delta, 0, n1 + 1)
x2 = np.linspace(0, h, n2 + 1)[1:]
x3 = np.linspace(h, H, n3 + 1)[1:]
x4 = np.linspace(H, H0, n4 + 1)[1:]
x5 = np.linspace(H0, H0 + Delta, n5 + 1)[1:]
nodes = np.concatenate([x1, x2, x3, x4, x5])

mesh = MeshLine(nodes)

# ---------- higher‑order element (p = 4 here) ----------
p_order = 4                     # <-- change to 5,6,... for even more accuracy
element = ElementLinePp(p_order)
basis = Basis(mesh, element)

# ---------- forms ----------
@BilinearForm
def stiff(u, v, w):
	return dot(grad(u), grad(v))

@BilinearForm
def mass(u, v, w):
	return u * v

def make_potential_form(V_func):
	@BilinearForm
	def pot(u, v, w):
		x = w.x[0]
		return V_func(x) * u * v
	return pot

# Resonator transverse potential
def Vres_func(x):
	return np.where(x <= 0, V0,
					np.where(x <= h, Vattr,
							 np.where(x <= H0, 0.0, V0)))

# Waveguide transverse potential
def Vwav_func(x):
	return np.where((x <= 0) | (x >= H), V0, 0.0)

# ---------- assembly ----------
S = asm(stiff, basis)
M = asm(mass, basis)
M_Vres = asm(make_potential_form(Vres_func), basis)
M_Vwav = asm(make_potential_form(Vwav_func), basis)

A_res = scale * S + M_Vres
A_wav = scale * S + M_Vwav

# Define functions that identify the left / right boundaries by coordinate.
def left(x):
	return np.isclose(x[0], -Delta)          # x == -Delta

def right(x):
	return np.isclose(x[0], H + Delta)       # x == H+Delta

left_dofs = basis.get_dofs(left)    # all DOFs on the left vertex
right_dofs = basis.get_dofs(right)  # all DOFs on the right vertex
boundary_dofs = np.hstack((left_dofs, right_dofs))

A_res_int, M_int = condense(A_res, M, D=boundary_dofs, expand=False)
A_wav_int, _      = condense(A_wav, M, D=boundary_dofs, expand=False)

# interior DOF indices for reconstruction
interior = basis.complement_dofs(boundary_dofs)

# normalise vectors function
def normalize(Mmat, evecs):
	for i in range(evecs.shape[1]):
		v = evecs[:, i]
		nrm = np.sqrt(v @ Mmat @ v)
		evecs[:, i] /= nrm

# Check cache
cache_file = 'BICvisTransverseModesCache.npy'
params = (Vattr, h, H, H0, V0, Delta, nstates)
cache = {}
if os.path.exists(cache_file):
	# allow_pickle=True is required because the file contains a dict
	cache = np.load(cache_file, allow_pickle=True).item()
if params in cache:
	evals_res, evecs_res, evals_wav, evecs_wav = cache[params]
	print(f"Transverse problem was cached.")
else:
	# ---------- solve ----------
	print(f"Transverse problem was NOT cached. Calculating...")
	evals_res, evecs_res = eigsh(A_res_int, k=nstates, M=M_int, which='SA')
	evals_wav, evecs_wav = eigsh(A_wav_int, k=nstates, M=M_int, which='SA')

	normalize(M_int, evecs_res)
	normalize(M_int, evecs_wav)

	cache[params] = (evals_res, evecs_res, evals_wav, evecs_wav)
	np.save(cache_file, cache, allow_pickle=True)

WT = np.array([evals_wav]).T
RT = np.array([evals_res]).T

mu = evecs_res.T @ M_int @ evecs_wav

mu_uK, mu_sK, mu_vhK = np.linalg.svd(mu[0:K, 0:K])

mu = (mu_uK @ mu_vhK)

# logger.info(f"Eigenvalues Vres (gRes)\n{RT[0:nstates]}")
# logger.info(f"Eigenvalues Vwav (gWav)\n{WT[0:nstates]}")
# np.set_printoptions(precision=8, linewidth=250, suppress=False)
# logger.info(f"Matrix mu\n{mu}")

######################################################

def evaluate_all_eigenfunctions(x_val, evecs_matrix, basis_obj, interior_dofs):
	"""
	Evaluate all eigenfunctions at given position(s).

	Parameters
	----------
	x_val : float or array-like
		Coordinate(s) in nm.
	evecs_matrix : ndarray of shape (n_interior_dofs, n_states)
		All eigenvector coefficients (interior DOFs only).
	basis_obj : Basis
		The FEM basis object.
	interior_dofs : ndarray
		Interior DOF indices.

	Returns
	-------
	psi_vals : ndarray of shape (n_states, n_points)
		psi_vals[i, j] = value of eigenfunction i at x_val[j].
	"""
	x_val = np.atleast_1d(x_val)
	x_val = x_val.reshape(1, -1)                 # shape (1, n_points)
	n_points = x_val.shape[1]
	n_states = evecs_matrix.shape[1]

	# Build full coefficient matrix (n_total_dofs, n_states)
	u_full = np.zeros((basis_obj.N, n_states))
	u_full[interior_dofs, :] = evecs_matrix

	# probes returns (n_points, n_total_dofs) => multiply => (n_points, n_states)
	vals = basis_obj.probes(x_val) @ u_full      # shape (n_points, n_states)
	return vals.T                                 # shape (n_states, n_points)

def k(ENERGY):
	return 1e-9 / hbar * np.sqrt(2 * m * e * (ENERGY - WT[0:K,0:1] + 0j), dtype=np.complex128)

def q(ENERGY):
	return 1e-9 / hbar * np.sqrt(2 * m * e * (ENERGY - RT[0:K,0:1] + 0j), dtype=np.complex128)

def k_i(ENERGY, i):
	if (i % 2) == 0:
		return k(ENERGY)
	else:
		return q(ENERGY)

def q_matrix(ENERGY):
	return np.diag(np.transpose(q(ENERGY))[0])

def kk_matrix(ENERGY):
	return np.diag(np.transpose(k(ENERGY))[0])

def ki_matrix(ENERGY, i):
	if (i % 2) == 0:
		return kk_matrix(ENERGY)
	else:
		return q_matrix(ENERGY)

def expk(ENERGY, i, x, x0):
	kk = ki_matrix(ENERGY, i)
	if i == 0:
		return expm(1j * kk * (x - x0[0]))
	else:
		return expm(1j * kk * (x - x0[i - 1]))

def mui(i):
	if (i % 2) == 0:
		return mu
	else:
		return mu.T

def S_matrix(ENERGY, i, x0):
	# Create 2Kx2K matrix by blocks
	S = np.zeros((2 * K, 2 * K), dtype=np.complex128)

	# Precalculation
	ki = ki_matrix(ENERGY, i)
	kip1 = ki_matrix(ENERGY, i + 1)
	expki = expk(ENERGY, i, x0[i], x0)
	Di = np.linalg.inv(ki @ mui(i).T + mui(i).T @ kip1)
	tildeDi = np.linalg.inv(mui(i) @ ki + kip1 @ mui(i))
	Fi = mui(i).T @ kip1 - ki @ mui(i).T
	tildeFi = mui(i) @ ki - kip1 @ mui(i)

	# Top-left block
	S[0:K, 0:K] = 2 * (Di @ ki @ expki)
	
	# Top-right block
	S[0:K, K:(2 * K)] = Di @ Fi
	
	# Bottom-left block
	S[K:(2 * K), 0:K] = (expki @ tildeDi @ tildeFi @ expki)
	
	# Bottom-right block
	S[K:(2 * K), K:(2 * K)] = 2 * (expki @ tildeDi  @ kip1)

	return S

# Structural parameters, nm
Nr = 3	# Number of resonators
N = 2 * Nr	# Number of borders

# L = 1.001349800463
# D1 = 1
# D2 = 3
# D3 = 12.008639875948 - 0.2194
# D4 = 0.363029671073
# E = 0.4377364 # 0.429789649743

# BIC1 (2-mode: D1 = 3 nm, D2 = 1 nm, L = 1.356917362894 nm, E = 0.394195507423 eV, D3 = 1.887536152198 nm, D4 = 14.998794060639 nm)
# L = 1.345035 - 0.061
# D1 = 3
# D2 = 1
# D3 = 1.89252156
# D4 = 14.998794060639 + 0.522
# E = 0.466724 # 0.429789649743

# L = 1.001349800463
# D1 = 1
# D2 = 3
# D3 = 12.008639875948 - 0.2194
# D4 = 0.363029671073
# E = 0.4377364 # 0.429789649743

# 1 Resonator
# L = 11.315 + 1*6e-3
# E = 0.155295 + 1*1e-4

# 2 Resonators (TWIN BIC symmetric)
# L = 11.877861 - 6e-4
# E = 0.332377457 + 0.9e-5
# D1 = 8.02

# L = 12.386 - 1e-3
# E = 0.33026439 - 4e-5
# D1 = 14

# 2 Resonators (TWIN BIC antisymmetric)
# L = 12.239092
# E = 0.33093002
# D1 = 8.02

# L = 12.386 - 15e-3
# E = 0.33024418 + 12e-5
# D1 = 14

# 2 Resonators (FP BIC antisymmetric)
# L = 4
# E = 0.411884 - 9e-4
# D1 = 13.83 - 5e-3

# 2 Resonators (FP BIC symmetric)
# L = 4
# E = 0.411011 - 7e-4
# D1 = 9.316 - 9e-3

# 3 Resonators (FP BIC low L)
# L = 0.2
# E = 0.505347805
# D1 = 2.68463

# L = 0.2
# E = 0.505458918
# D1 = 5.1685

# L = 0.2
# E = 0.505621086
# D1 = 10.6166

L = 0.2
E = 0.505663628
D1 = 12.91686

# Dvect = np.array([D1, D2, D3, D4])
# x0 = np.array([
# 0,
# L,
# L + D1,
# 2 * L + D1,
# 2 * L + D1 + D2,
# 3 * L + D1 + D2,
# 3 * L + D1 + D2 + D3,
# 4 * L + D1 + D2 + D3,
# 4 * L + D1 + D2 + D3 + D4,
# 5 * L + D1 + D2 + D3 + D4
# ])

# Dvect = np.array([])

# x0 = np.array([
# 0,
# L
# ])

# Dvect = np.array([D1])

# x0 = np.array([
# 0,
# L,
# L + D1,
# 2 * L + D1
# ])

Dvect = np.array([D1, D1])

x0 = np.array([
0,
L,
L + D1,
2 * L + D1,
2 * L + 2 * D1,
3 * L + 2 * D1
])

# Longitudinal Wavefunction component (Transmission probllem)
RHS = np.zeros((2 * N * K, 1), dtype=np.complex128)

a0 = np.zeros((K, 1), dtype=np.complex128)
# Left incidence
a0[0, 0] = 1
bN = np.zeros((K, 1), dtype=np.complex128)
# Right incidence
bN[0, 0] = 1

S0 = S_matrix(E, 0, x0)
SNm1 = S_matrix(E, N - 1, x0)
RHS[0:K, 0:1] = S0[K:(2 * K), 0:K] @ a0
RHS[K:(2 * K), 0:1] = S0[0:K, 0:K] @ a0
RHS[((2 * N - 2) * K):((2 * N - 1) * K), 0:1] = SNm1[K:(2 * K), K:(2 * K)] @ bN
RHS[((2 * N - 1) * K):(2 * N * K), 0:1] = SNm1[0:K, K:(2 * K)] @ bN

Matrix = np.eye(2 * N * K, dtype=np.complex128)
for i in range(0, N):
	Si = S_matrix(E, i, x0)
	if i > 0:
		Matrix[(i * (2 * K)):(i * (2 * K) + K), ((2 * i - 1) * K):(2 * i * K)] = -Si[K:(2 * K), 0:K]
		Matrix[(i * (2 * K) + K):((i + 1) * (2 * K)), ((2 * i - 1) * K):(2 * i * K)] = -Si[0:K, 0:K]
	if i < N - 1:
		Matrix[(i * (2 * K)):(i * (2 * K) + K), (2 * (i + 1) * K):((2 * (i + 1) + 1) * K)] = -Si[K:(2 * K), K:(2 * K)]
		Matrix[(i * (2 * K) + K):((i + 1) * (2 * K)), (2 * (i + 1) * K):((2 * (i + 1) + 1) * K)] = -Si[0:K, K:(2 * K)]

# print(f"RHS =\n{RHS}")
# print(f"Matrix =\n{Matrix[-10:-1,-10:-1]}")

AB = np.linalg.solve(Matrix, RHS)
ABext = np.vstack((a0, AB, bN))

# print(f"AB =\n{ABext}")

nx = 1501
ny = 201
x = np.linspace(-7 * Delta, Nr * L + np.sum(Dvect) + 7 * Delta, nx)
y = np.linspace(-Delta, H+Delta, ny)
x_mesh, y_mesh = np.meshgrid(x, y)

def Wavefunction_2D(x, y):
	i = np.searchsorted(x0, x)
	Psix = expk(E, i, x, x0) @ ABext[(i * (2 * K)):(i * (2 * K) + K), 0:1] + np.linalg.inv(expk(E, i, x, x0)) @ ABext[(i * (2 * K) + K):((i + 1) * (2 * K)), 0:1]
	Psiy_wav = evaluate_all_eigenfunctions(y, evecs_wav, basis, interior)
	Psiy_res = evaluate_all_eigenfunctions(y, evecs_res, basis, interior)
	if (i % 2) == 0:
		# return np.abs((Psix.T @ Psiy_wav)[0, 0])**2
		return np.real((Psix.T @ Psiy_wav)[0, 0])**1
	else:
		# return np.abs((Psix.T @ Psiy_res)[0, 0])**2
		return np.real((Psix.T @ Psiy_res)[0, 0])**1

# Flatten the mesh for parallel processing
x_flat = x_mesh.flatten()
y_flat = y_mesh.flatten()

# Parallel computation of Potential energy plot values
Wavefunction_flat = Parallel(n_jobs=-1, backend='loky')(
	delayed(Wavefunction_2D)(x, y) 
	for x, y in tqdm(zip(x_flat, y_flat), total=len(x_flat), desc="Computing wavefunction") # zip(x_flat, y_flat)
)

# Reshape back to 2D
Wavefunction = np.array(Wavefunction_flat).reshape(x_mesh.shape)

fig3, ax3 = plt.subplots(figsize=(10, 6))
norm = colors.TwoSlopeNorm(vmin=-np.max(np.abs(Wavefunction_flat)), vcenter=0, vmax=np.max(np.abs(Wavefunction_flat)))
cmap = LinearSegmentedColormap.from_list('blue_black_red', ['blue', 'black', 'red'])
norm = TwoSlopeNorm(vcenter=0, vmin=Wavefunction.min(), vmax=Wavefunction.max())
# mesh = ax3.pcolormesh(x_mesh, y_mesh, Wavefunction, cmap=cmap, norm=norm, shading='auto')
mesh = ax3.pcolormesh(x_mesh, y_mesh, Wavefunction, cmap='bwr', norm=norm, shading='auto')
# norm = colors.TwoSlopeNorm(vmin=0, vcenter=0.5*np.max(np.abs(Wavefunction_flat)), vmax=np.max(np.abs(Wavefunction_flat)))
# mesh = ax3.pcolormesh(x_mesh, y_mesh, Wavefunction, cmap='inferno', norm=norm, shading='auto')
cbar = plt.colorbar(mesh)
cbar.set_label('Wavefunction Amplitude', fontsize=12)
# ax3.plot([x[0], x[-1]], [H, H], 'k-', linewidth=2)

ax3.plot([x[0], x[-1]], [0, 0], 'k-', linewidth=2)
ax3.plot([x[0], x0[0]], [H, H], 'k-', linewidth=2)
ax3.plot([x0[-1], x[-1]], [H, H], 'k-', linewidth=2)

# ax3.plot([x[0], 0], [H, H], 'w-', linewidth=2)
# ax3.plot([0, 0], [H, H0], 'w-', linewidth=2)
# ax3.plot([0, L], [H0, H0], 'w-', linewidth=2)
# ax3.plot([L, L], [H0, H], 'w-', linewidth=2)
# ax3.plot([L, x[-1]], [H, H], 'w-', linewidth=2)
# ax3.plot([x[0], x[-1]], [0, 0], 'w-', linewidth=2)

for i in range(0, Nr):
	ax3.plot([x0[2 * i], x0[2 * i]], [H, H0], 'k-', linewidth=2)
	ax3.plot([x0[2 * i], x0[2 * i + 1]], [H0, H0], 'k-', linewidth=2)
	ax3.plot([x0[2 * i + 1], x0[2 * i + 1]], [H0, H], 'k-', linewidth=2)
	
	if i < (Nr - 1):
		ax3.plot([x0[2 * i + 1], x0[2 * (i + 1)]], [H, H], 'k-', linewidth=2)

	# ax3.plot([x0[2 * i], x0[2 * i]], [0, h], 'k-', linewidth=2)
	# ax3.plot([x0[2 * i + 1], x0[2 * i + 1]], [0, h], 'k-', linewidth=2)
	# ax3.plot([x0[2 * i], x0[2 * i + 1]], [h, h], 'k-', linewidth=2)

	# ax3.plot([x0[2 * i], x0[2 * i]], [0, h], 'w-', linewidth=2)
	# ax3.plot([x0[2 * i + 1], x0[2 * i + 1]], [0, h], 'w-', linewidth=2)
	# ax3.plot([x0[2 * i], x0[2 * i + 1]], [h, h], 'w-', linewidth=2)

plt.show()