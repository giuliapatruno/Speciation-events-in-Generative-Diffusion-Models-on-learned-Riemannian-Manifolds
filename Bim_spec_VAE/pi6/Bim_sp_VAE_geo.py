# %%
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sympy as sp

# librerie per calcolo dello score
from torch.func import grad, jacrev, jacfwd, vmap
import torch.distributions as dist
from torch.func import jvp
from torch.func import functional_call
from sklearn.cluster import KMeans



# %% [markdown]
# # VAE

# %%
class VAE(nn.Module):

    def __init__(self):
        super(VAE, self).__init__()

        # Encoder: Comprime da 3D a 2D (latente)
        self.encoder = nn.Sequential(
            nn.Linear(3, 128),   # Layer 1
            nn.SiLU(),
            nn.Linear(128, 128), # Layer 2
            nn.SiLU(),
            nn.Linear(128, 64),  # Layer 3
            nn.SiLU(),
            nn.Linear(64, 32),   # Layer 4
            nn.SiLU()
        ) 

        # produco parametri di distribuzione gaussiana: media mu e log-varianza logvar, entrambi vettori di dim 2 quindi spazio pantente è 2D
        self.fc_mu = nn.Linear(32, 2)
        self.fc_logvar = nn.Linear(32, 2)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(2, 32),    # Layer 1
            nn.SiLU(),
            nn.Linear(32, 64),   # Layer 2
            nn.SiLU(),
            nn.Linear(64, 128),  # Layer 3
            nn.SiLU(),
            nn.Linear(128, 128), # Layer 4
            nn.SiLU(),
            nn.Linear(128, 3)    # Output finale (3D)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar) # deviazione standard
        eps = torch.randn_like(std) # genera rumore gaussiano
        return mu + eps * std # restituisce campione latente

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# %%
# VAE addestrata

model = VAE()

path = "/Users/giulia/Desktop/Tesi/Sfera/model_weights_sfera.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

state_dict = torch.load(path, map_location=device)

model.load_state_dict(state_dict)

model.to(device)
model.eval()

# %%
# __Coefficienti__

def coefficent_elem(z_s, surface_fn):
    latent_dim = z_s.shape[0]
    eps_g = 1e-3

    # Funzione interna per calcolare la metrica localmente
    def get_g(z_local):
        J = jacrev(surface_fn)(z_local)
        g = torch.matmul(J.t(), J)
        return g + torch.eye(latent_dim, device=z_local.device) * eps_g

    # 1. Metrica e inversa per il singolo punto
    g_stable = get_g(z_s)
    g_inv = torch.inverse(g_stable)
    L = torch.linalg.cholesky(g_inv)

    # 2. Parte A del drift: Gradiente del log-determinante
    def log_det_fn(z_loc):
        g_loc = get_g(z_loc)
        return 0.5 * torch.log(torch.linalg.det(g_loc))

    grad_log_det = jacrev(log_det_fn)(z_s)
    drift_A = torch.matmul(g_inv, grad_log_det)

    # 3. Parte B del drift: Divergenza della metrica inversa
    drift_B = torch.zeros_like(z_s)
    for k in range(latent_dim):
        for j in range(latent_dim):
            def g_inv_elem_fn(z_loc):
                g_loc = get_g(z_loc)
                return torch.inverse(g_loc)[k, j]
            
            grad_g_inv = jacrev(g_inv_elem_fn)(z_s)
            drift_B[k] += grad_g_inv[j]

    drift_total = 0.5 * drift_A + 0.5 * drift_B
    return drift_total, L

def coefficenti(z_batch, surface_fn):
    # Vettorizziamo il calcolo su tutto il batch usando vmap (come fatto per lo score)
    vmap_coeff = vmap(coefficent_elem, in_dims=(0, None))
    return vmap_coeff(z_batch, surface_fn)


# %% [markdown]
# ## Funzioni per calcolo score

# %%
# voglio s(t,x), con x variabili latenti
# rete deve essere time-dependent: sapere quanto rumore è stato aggiunto al punto (rappresentato dal punto t)

class ScoreNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128), # z (2) e t (1)
            nn.SiLU(),  
            nn.Linear(128,128),
            nn.SiLU(),
            nn.Linear(128, 2)  # Output: Score s_j (2 componenti)
        )
        
    def forward(self, z, t): # passo self istanza della classe ScoreNetwork, coordinate dello spazio latente [z1, z2] per ogni punto della batch, 
        # t tempo di diffusione 
        if t.dim() == 1: t = t.view(-1, 1) # per unire t a z, che è [128, 2], t deve diventare [128,1]
        # t.view(-1, 1) trasforma da riga a colonna verticale
        if t.device != z.device: t = t.to(z.device)
        x = torch.cat([z, t], dim=1) # concateno per colonna: tutte info z1, z2 e t in unico tensore
        return self.net(x)

# %%
# device
score_model = ScoreNetwork()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
score_model.to(device)

# %%
score_model = ScoreNetwork()

path_score = "/Users/giulia/Desktop/Tesi/Sfera/Bim_spec_VAE/score_VAE_spec_3_24_1em3.pth"

state_dict_score = torch.load(path_score, map_location=device)

score_model.load_state_dict(state_dict_score)

score_model.to(device)
score_model.eval()

# %%
def single_decode(z_s, model_decoder): # prende un singolo punto delle coord latenti e mi restituisce il relativo singolo punto 3d
    return model_decoder(z_s.unsqueeze(0)).squeeze(0)

# %%
def div_and_norm_elem(z_s, t_s, model_decoder, score_net):
    eps_g = 1e-3
    v = torch.randn_like(z_s) 

    # 1. Estraiamo parametri e buffer della ScoreNetwork per renderla funzionale
    params = dict(score_net.named_parameters())
    buffers = dict(score_net.named_buffers())

    # Definiamo la funzione interna includendo params e buffers nel contesto
    def compute_all(z_local):
        # 1. Jacobiano e Metrica
        J = jacrev(single_decode, argnums=0)(z_local, model_decoder)
        g = torch.matmul(J.t(), J)
        g_stable = g + torch.eye(2, device=z_local.device) * eps_g
        
        # 2. Determinante e Score tramite functional_call
        sqrt_g = torch.sqrt(torch.linalg.det(g_stable))
        t_local = t_s.to(z_local.device) if isinstance(t_s, torch.Tensor) else torch.tensor(t_s, device=z_local.device)
        
        # Chiamata funzionale obbligatoria per preservare il flusso dei gradienti con torch.func
        s = functional_call(score_net, (params, buffers), (z_local.unsqueeze(0), t_local.unsqueeze(0))).squeeze(0)
        
        # 3. Risoluzione sistema lineare (g_inv_s)
        g_inv_s = torch.linalg.solve(g_stable, s)
        B = sqrt_g * g_inv_s
        
        return B, sqrt_g, s, g_inv_s

    # Eseguiamo il JVP
    out, jvp_out = jvp(compute_all, (z_s,), (v,))
    
    B_val, sqrt_g_val, s_val, g_inv_s_val = out
    jvp_B = jvp_out[0] 

    # Calcolo Divergenza (Hutchinson)
    div_B_hutchinson = torch.dot(v, jvp_B)

    # Calcolo Norma Riemanniana al quadrato
    norm_sq = torch.dot(s_val, g_inv_s_val)
    
    return div_B_hutchinson, sqrt_g_val, norm_sq



# %% [markdown]
# ## Distribuzione bimodale

# %%
def sample_vmf_axis(mu, kappa, n_points):
    u = np.random.uniform(0, 1, n_points)
    sign = np.sign(mu[2]) if mu[2] != 0 else 1 
    
    w = 1 + (np.log(u + (1 - u) * np.exp(-2 * kappa))) / kappa
    w = sign * w
    
    phi_init = np.random.uniform(0, 2 * np.pi, n_points)
    r = np.sqrt(1 - w**2)
    
    x = r * np.cos(phi_init)
    y = r * np.sin(phi_init)
    z = w
    
    return np.vstack((x, y, z)).T

def generate_bimodal_vmf(kappa1, kappa2, w1, theta1, theta2, n_points = 1000):
    w2 = 1 - w1
    n1 = np.random.binomial(n_points, w1)
    n2 = n_points - n1
    
    # -------------------------------------------------------------
    # POPOLAZIONE 
    # -------------------------------------------------------------
    mu1 = np.array([-np.sin(theta1), 0.0, np.cos(theta1)])
    raw_samples1 = sample_vmf_axis(np.array([0.0, 0.0, 1.0]), kappa1, n1)
    
    # Matrice di rotazione speculare per orientare la media a phi = pi
    R_y1 = np.array([
        [np.cos(theta1),  0, -np.sin(theta1)],
        [0,               1,  0             ],
        [np.sin(theta1),  0,  np.cos(theta1)]
    ])
    samples1 = raw_samples1 @ R_y1.T

    # -------------------------------------------------------------
    # POPOLAZIONE 
    # -------------------------------------------------------------
    mu2 = np.array([-np.sin(theta2), 0.0, np.cos(theta2)])
    raw_samples2 = sample_vmf_axis(np.array([0.0, 0.0, 1.0]), kappa2, n2)
    
    R_y2 = np.array([
        [np.cos(theta2),  0, -np.sin(theta2)],
        [0,               1,  0             ],
        [np.sin(theta2),  0,  np.cos(theta2)]
    ])
    samples2 = raw_samples2 @ R_y2.T
    
    # -------------------------------------------------------------
    # UNIONE
    # -------------------------------------------------------------
    all_samples_xyz = np.vstack((samples1, samples2))
    
    return all_samples_xyz, mu1, mu2



# %%
# parametri
KAPPA1 = 8.0   # Concentrazione polo nord
KAPPA2 = 8.0    # Concentrazione secondo polo
PESO_1 = 0.5    # PESO_1 dei punti sul Polo Nord, 1 - PESO_1 sul secondo punto
THETA1 = np.pi/6
THETA2 = 5 * np.pi /6  # Angolo di inclinazione del secondo polo lungo il meridiano (in radianti) (np.pi -> Polo Sud; np.pi/4 -> Inclinato di 45 gradi)

# Generazione dati
np.random.seed(42) 
dati_generati, m1, m2 = generate_bimodal_vmf(KAPPA1, KAPPA2, PESO_1, THETA1, THETA2, n_points=10000)

print(f"Centro prima vMF: {m1}")
print(f"Centro seconda vMF: {np.round(m2, 4)}")

# %%
# griglia ottenuta con minimum bounding box

xmin = -6.5149 
xmax = 6.0987
ymin = -5
ymax = 8
n_grid = 300

x_grid = np.linspace(xmin, xmax, n_grid) # LAT1
y_grid = np.linspace(ymin, ymax, n_grid) # LAT2

XX, YY = np.meshgrid( x_grid, y_grid, indexing='ij')

grid = np.column_stack([ XX.ravel(), YY.ravel()])

# %% [markdown]
# Calcolo gli zeri minimizzando $||S(t)||^2$.

# %%
def trovo_zeri(t_fixed, P = False):

    zeros = []

    grid_flat = np.stack(
        [XX.ravel(), YY.ravel()],
        axis=1
    )

    t_tensor = torch.tensor(
        [[t_fixed]],
        dtype=torch.float32,
        device=device
    )
    with torch.no_grad():

        # trasformo griglia in tensore (shape (N,2))
        z_grid = torch.tensor(
            grid_flat,
            dtype=torch.float32,
            device=device
        )

        # Shape (N,1)
        t_grid = torch.full(
            (len(grid_flat), 1),
            t_fixed,
            dtype=torch.float32,
            device=device
        )

        # calcolo score su tutta griglia
        S = score_model(z_grid, t_grid)

        # norma euclidea dello score
        score_norm = torch.norm(
            S,
            dim=1
        ).cpu().numpy()

    n_start = 200

    # ordino indici dal valore più piccolo al più grande
    idx = np.argsort(score_norm)[:n_start]

    # coordinate dei punti selezionati sopra
    starts = grid_flat[idx]

    zeros = []

    # ciclo for per ottimizzare le coordinate di z con Gradient Descent
    for z0_np in starts: # prendo uno dei 20 candidati

        z = torch.tensor(
            z0_np[None,:],   # shape (1,2)
            dtype=torch.float32,
            device=device,
            requires_grad=True
        )

        opt = torch.optim.Adam([z], lr=1e-2) 


        for _ in range(500):

            opt.zero_grad()

            s = score_model(z, t_tensor)

            loss = torch.sum(s**2) # voglio minimizzare la norma^2 dello score 

            # grandiente della loss
            loss.backward()

            opt.step()

        with torch.no_grad():

            s = score_model(z, t_tensor)

            zeros.append([
                z[0,0].item(),
                z[0,1].item(),
                torch.norm(s).item()
            ])
    zeros = np.array(zeros)

    t = torch.tensor(
        [[t_fixed]],
        dtype=torch.float32,
        device=device
    )

    true_zeros = []

    for k, row in enumerate(zeros):

        z = torch.tensor(
            row[:2][None, :],
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            s = score_model(z, t)

        norm_s = torch.norm(s).item()

        if norm_s < 1e-6:
                true_zeros.append(row[:2])

    # ---- rimozione duplicati ----

    true_zeros = np.array(true_zeros)

    unique_zeros = []

    tol = 1e-2

    for z in true_zeros:

        is_new = True

        for u in unique_zeros:

            if np.linalg.norm(z - u) < tol:
                is_new = False
                break

        if is_new:
            unique_zeros.append(z)

    unique_zeros = np.array(unique_zeros)

    for k, z_np in enumerate(unique_zeros):

        z = torch.tensor(
            z_np[None, :],
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            s = score_model(z, t)

        norm_s = torch.norm(s).item()

        if(P == True):
            print(
                f"{k:2d} | "
                f"x = {z_np[0]:.5f} | "
                f"y = {z_np[1]:.5f} | "
                f"|S| = {norm_s:.6e}"
            )
    return unique_zeros

# %%
trovo_zeri(0.7, P = True)

# %% [markdown]
# $t=0.7$
# 
#  0 | x = -5.03510 | y = 0.21779 | |S| = 6.322027e-08
#  1 | x = 1.76929 | y = 3.65703 | |S| = 4.842877e-08
#  2 | x = 3.55895 | y = -0.23355 | |S| = 4.165001e-08
#  3 | x = 2.06837 | y = -1.66864 | |S| = 8.330002e-09
#  4 | x = -0.74801 | y = 0.71379 | |S| = 5.372690e-08

# %% [markdown]
# Per $t=0.85$ risultano $5$ zeri distinti:
# - $x = 2.78317, y = -1.23584, \quad ||S|| = 1.535977e-08$
# - $x = -4.86334, y = 0.57747, \quad ||S|| = 4.485844e-08$
# - $x = 2.57705, y = 3.21478, \quad ||S|| = 3.743870e-08$
# - $x = 3.21116, y = -0.82886, ||S|| = 3.725290e-09$
# - $x = -0.53615, y = 0.84177, \quad ||S|| = 1.490116e-07$
# 
# Per $t=0.86$ risultano $3$ zeri distinti:
# - $x = 2.67692, y = 3.15882, \quad ||S| = 2.405049e-07$
# - $x = -4.84880, y = 0.59523, \quad ||S| = 3.799066e-08$
# - $x = -0.52579, y = 0.85192, \quad ||S| = 5.372690e-08$
# 

# %% [markdown]
# ## Baricentro della geodetica

# %%
def metric_tensor(z, decoder):

    J = jacrev(single_decode, argnums=0)(
        z,
        decoder
    )

    g = J.T @ J

    return g

# %%
def en_discreta(path, decoder):

    E = torch.zeros(
        (),
        dtype=path.dtype,
        device=path.device
    )

    for i in range(path.shape[0] - 1):

        z0 = path[i]
        z1 = path[i + 1]

        dz = z1 - z0

        # Punto medio del segmento
        z_mid = 0.5 * (z0 + z1)

        # Full pullback metric
        g = metric_tensor(
            z_mid,
            decoder
        )

        # Energia del segmento
        E = E + 0.5 * (
            dz @ g @ dz
        )

    return E

# %%
def segment_length(
    z0,
    z1,
    decoder,
    n_quad=10
):
    """
    Lunghezza Riemanniana di un segmento
    della poligonale usando la full pullback metric.

    g(z) = J(z)^T J(z)

    L = integral_0^1 sqrt(
            dz^T g(z(t)) dz
        ) dt

    con

        z(t) = (1-t) z0 + t z1
    """

    dz = z1 - z0

    # Nodi e pesi Gauss-Legendre su [-1, 1]
    nodes, weights = np.polynomial.legendre.leggauss(
        n_quad
    )

    # Trasformazione [-1,1] -> [0,1]
    ts = torch.tensor(
        (nodes + 1.0) / 2.0,
        dtype=z0.dtype,
        device=z0.device
    )

    weights = torch.tensor(
        weights / 2.0,
        dtype=z0.dtype,
        device=z0.device
    )

    L = torch.zeros(
        (),
        dtype=z0.dtype,
        device=z0.device
    )

    for t, w in zip(ts, weights):

        # Punto del segmento
        z = (
            (1.0 - t) * z0
            +
            t * z1
        )

        # Full pullback metric
        g = metric_tensor(
            z,
            decoder
        )

        # ||dz/dt||_g
        integrand_sq = (
            dz @ g @ dz
        )

        # contro errori numerici negativi
        integrand = torch.sqrt(
            torch.clamp(
                integrand_sq,
                min=0.0
            )
        )

        L = L + w * integrand

    return L

# %%
# zero da considerare

# tempo circa della biforcazione t=0.85
x_zero_85 = 3.21116
y_zero_85 = -0.82886

# t = 0.1
x_zero = 3.95206 
y_zero = 0.23339

# t= 0.0
# x_zero_00 = 4.07129
# y_zero_00 = 0.27447

z_zero_85 = torch.tensor(
    [
        x_zero_85,
        y_zero_85
    ],
    dtype=torch.float32,
    device=device
)

z_zero = torch.tensor(
    [
        x_zero,
        y_zero
    ],
    dtype=torch.float32,
    device=device
)

# %% [markdown]
# ## Interpretazione 1: baricentro della geodetica tra gli zeri in coord latenti

# %% [markdown]
# Inizializzazione

# %%
# versione con estremi i 2 zeri in coord latenti a t =0.1 e t=0.0

# t = 0.1
z_start = torch.tensor(
    [1.6887, 4.48359],
    dtype=torch.float32,
    device=device
)

z_end = torch.tensor(
    [1.43509, -2.38459],
    dtype=torch.float32,
    device=device
)

"""
# t=0.0

z_start = torch.tensor(
    [1.76355,  4.60744],
    dtype=torch.float32,
    device=device
)

z_end = torch.tensor(
    [1.44786, -2.52836],
    dtype=torch.float32,
    device=device
)
"""

# %%
# Numero totale di punti della poligonale
n_points = 25

ts = torch.linspace(
    0.0,
    1.0,
    n_points,
    dtype=z_start.dtype,
    device=device
)

# Inizializzazione con il segmento rettilineo
init_path = (
    (1.0 - ts[:, None]) * z_start[None, :]
    +
    ts[:, None] * z_end[None, :]
)

# I 23 punti interni sono le variabili ottimizzabili.
# I due estremi rimangono fissi.
internal = torch.nn.Parameter(
    init_path[1:-1].clone()
)

print("init_path:", init_path.shape)
print("internal :", internal.shape)

# %% [markdown]
# Ottimizzazione

# %%
optimizer = torch.optim.Adam(
    [internal],
    lr=1e-4
)

n_epochs = 2500

for epoch in range(n_epochs):

    optimizer.zero_grad()

    # Ricostruisco la poligonale completa
    path = torch.cat(
        [
            z_start[None, :],
            internal,
            z_end[None, :]
        ],
        dim=0
    )

    # Energia discreta con full pullback metric
    E = en_discreta(
        path,
        model.decode
    )

    E.backward()

    optimizer.step()

    if epoch % 250 == 0:
        print(
            f"epoch {epoch:4d} | "
            f"E = {E.item():.8f}"
        )


# Geodetica finale
path_star = torch.cat(
    [
        z_start[None, :],
        internal.detach(),
        z_end[None, :]
    ],
    dim=0
).detach()

print(
    "path_star shape:",
    path_star.shape
)

# %% [markdown]
# Salvataggio

# %%
torch.save(
    path_star,
    "/Users/giulia/Desktop/Tesi/Sfera/Bim_spec_VAE/geo_zeri_01_1em4.pt"
)

# %% [markdown]
# Caricamento

# %%
path_star = torch.load(
    "/Users/giulia/Desktop/Tesi/Sfera/Bim_spec_VAE/geo_zeri_01_1em4.pt"
)

# %% [markdown]
# Verifica analitica

# %%
with torch.no_grad():

    X = model.decode(
        path_star
    )

norms = torch.norm(
    X,
    dim=1
)

print(
    "norm minimo:",
    norms.min().item()
)

print(
    "norm massimo:",
    norms.max().item()
)

# %% [markdown]
# Baricentro

# %%
lengths = []

for i in range(
    path_star.shape[0] - 1
):

    L_i = segment_length(
        path_star[i],
        path_star[i + 1],
        model.decode,
        n_quad=10
    )

    lengths.append(
        L_i.item()
    )

lengths = np.asarray(
    lengths
)

# Lunghezza cumulativa.
# cum[0] = 0
# cum[i] = lunghezza fino al punto i
cum = np.concatenate(
    [
        np.array([0.0]),
        np.cumsum(lengths)
    ]
)

Ltot = cum[-1]

Lhalf = 0.5 * Ltot

print(
    "Numero segmenti:",
    len(lengths)
)

print(
    "Lunghezza totale:",
    Ltot
)

print(
    "Metà lunghezza:",
    Lhalf
)

# %%
# Indice del segmento contenente L/2
idx = np.searchsorted(
    cum,
    Lhalf,
    side="right"
) - 1

# Sicurezza numerica
idx = max(
    0,
    min(
        idx,
        len(lengths) - 1
    )
)

# Lunghezza cumulativa prima del segmento
prev_len = cum[idx]

# Frazione del segmento necessaria
alpha = (
    Lhalf - prev_len
) / lengths[idx]

# Midpoint lungo la poligonale
z_mid = (
    (1.0 - alpha) * path_star[idx]
    +
    alpha * path_star[idx + 1]
)

print(
    "segmento midpoint:",
    idx
)

print(
    "alpha:",
    alpha
)

print(
    "z_mid:",
    z_mid.detach().cpu().numpy()
)

print(
    "lunghezza prima:",
    prev_len
)

print(
    "lunghezza dopo:",
    prev_len + lengths[idx] * alpha
)

# %% [markdown]
# Confronto con lo zero

# %%
# confronto con lo zero direttamente nello spazio latente

z_mid_latent = z_mid.detach()

print(
    "Midpoint latente:",
    z_mid_latent.cpu().numpy()
)

# %%
dist_mid_zero = torch.norm(
    z_mid - z_zero
)

print(
    "z_mid  =",
    z_mid.cpu().numpy()
)

print(
    "z_zero =",
    z_zero.cpu().numpy()
)

print(
    "distanza midpoint-zero =",
    dist_mid_zero.item()
)

# %%
plt.figure(
    figsize=(7, 7)
)

# Geodetica
plt.plot(
    path_star[:, 0].cpu(),
    path_star[:, 1].cpu(),
    "-o",
    ms=4,
    label="geodetica"
)

# Estremo iniziale
plt.scatter(
    z_start[0].cpu(),
    z_start[1].cpu(),
    s=120,
    label="zero iniziale"
)

# Estremo finale
plt.scatter(
    z_end[0].cpu(),
    z_end[1].cpu(),
    s=120,
    label="zero finale"
)

# Midpoint Riemanniano
plt.scatter(
    z_mid[0].cpu(),
    z_mid[1].cpu(),
    c="red",
    s=250,
    marker="*",
    label="midpoint Riemanniano"
)

# Zero centrale
plt.scatter(
    z_zero[0].cpu(),
    z_zero[1].cpu(),
    c="black",
    s=150,
    label="zero centrale"
)

# Segmento visivo tra midpoint e zero
plt.plot(
    [
        z_mid[0].cpu(),
        z_zero[0].cpu()
    ],
    [
        z_mid[1].cpu(),
        z_zero[1].cpu()
    ],
    "--",
    lw=1.5,
    label="midpoint - zero"
)

plt.xlabel("lat1")
plt.ylabel("lat2")

plt.legend()

plt.axis("equal")

plt.grid(
    alpha=0.3
)

plt.show()

# %%
t_fixed = 0.1

z_grid = torch.tensor(grid, dtype=torch.float32, device=device)
score_model.eval()

fig, ax = plt.subplots(figsize=(6, 5))

# Crea il tensore del tempo per tutta la griglia
t_grid = torch.full((len(grid),), t_fixed, dtype=torch.float32, device=device) 

with torch.no_grad():
    S = score_model(z_grid, t_grid)

S = S.cpu().numpy()

# Norma euclidea e reshape sulla griglia 2D
score_norm = np.linalg.norm(S, axis=1).reshape(n_grid, n_grid)

# log10 della norma 
log_score_norm = np.log10(score_norm + 1e-8)

# Plot del contour dello score
im = ax.contourf(XX, YY, log_score_norm, levels=100, cmap="viridis")

# 2. Sovrapponi la geodetica (path_centers)
pc = path_star.detach().cpu().numpy()
ax.plot(pc[:, 0], pc[:, 1], color='red', linewidth=2, label='Geodetica')
ax.scatter(pc[0, 0], pc[0, 1], color='white', edgecolor='black', s=50, zorder=5, label='Inizio')
ax.scatter(pc[-1, 0], pc[-1, 1], color='orange', edgecolor='black', s=50, zorder=5, label='Fine')

# BARICENTRO
baricentro_x, baricentro_y = z_mid[0], z_mid[1]
ax.scatter(baricentro_x, baricentro_y, color='cyan', marker='X', s=120, zorder=6, label='Baricentro')

# Configurazione assi e titoli
ax.set_title(f"Score Norm at $t = {t_fixed}$")
ax.set_xlabel(r"lat1") 
ax.set_ylabel(r"lat2") 

# Colorbar dedicata per il singolo plot
fig.colorbar(im, ax=ax, label=r"$\log_{10}\|S_t\|$")
ax.legend(loc='upper right', framealpha=0.7)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Interpretazione 2: estremi sono le coordinate latenti dei centri della bimodale

# %%
# estremi della geodetica (poli della bimodale) caso siano VERI POLI DELLA BIMODALE

with torch.no_grad():

    m1_t = torch.tensor(
        m1[None, :],
        dtype=torch.float32,
        device=device
    )

    m2_t = torch.tensor(
        m2[None, :],
        dtype=torch.float32,
        device=device
    )

    z_start = model.encode(m1_t)[0].squeeze()
    z_end   = model.encode(m2_t)[0].squeeze()

# %% [markdown]
# Inizializzazione

# %%
# Numero totale di punti della geodetica
n_points = 25

ts = torch.linspace(
    0.0,
    1.0,
    n_points,
    dtype=z_start.dtype,
    device=device
)

# Retta latente usata come inizializzazione

init_path_centers = (
    (1.0 - ts[:, None]) * z_start[None, :]
    +
    ts[:, None] * z_end[None, :]
)

# 23 punti interni ottimizzabili
internal_centers = torch.nn.Parameter(
    init_path_centers[1:-1].clone()
)

print(
    "Numero punti:",
    init_path_centers.shape[0]
)

print(
    "Numero punti interni:",
    internal_centers.shape[0]
)

# %%
optimizer_centers = torch.optim.Adam(
    [internal_centers],
    lr=5e-3
)

n_epochs = 2500

for epoch in range(n_epochs):

    optimizer_centers.zero_grad()

    path_centers = torch.cat(
        [
            z_start[None, :],
            internal_centers,
            z_end[None, :]
        ],
        dim=0
    )

    E = en_discreta(
        path_centers,
        model.decode
    )

    E.backward()

    grad_norm = internal_centers.grad.norm().item()

    optimizer_centers.step()

    if epoch % 250 == 0:

        print(
            f"epoch {epoch:4d} | "
            f"E = {E.item():.8f}"
            f"E = {E.item():.8f} | "
            f"||grad|| = {grad_norm:.3e}"
        )


# Geodetica finale

path_centers = torch.cat(
    [
        z_start[None, :],
        internal_centers.detach(),
        z_end[None, :]
    ],
    dim=0
).detach()

print()
print(
    "path_centers shape:",
    path_centers.shape
)

# %%
torch.save(
    path_centers,
    "/Users/giulia/Desktop/Tesi/Sfera/Bim_spec_VAE/geo_centri_DEF.pt"
)

# %%
path_centers = torch.load( "/Users/giulia/Desktop/Tesi/Sfera/Bim_spec_VAE/geo_centri_DEF.pt"
)

# %% [markdown]
# Decodifica geodetica

# %%
with torch.no_grad():

    X_centers = model.decode(
        path_centers
    )

norms_centers = torch.norm(
    X_centers,
    dim=1
)

print(
    "norm minima:",
    norms_centers.min().item()
)

print(
    "norm massima:",
    norms_centers.max().item()
)

print(
    "norm media:",
    norms_centers.mean().item()
)

# %% [markdown]
# Baricentro

# %%
lengths_centers = []

for i in range(
    path_centers.shape[0] - 1
):

    L_i = segment_length(
        path_centers[i],
        path_centers[i + 1],
        model.decode,
        n_quad=10
    )

    lengths_centers.append(
        L_i.item()
    )

lengths_centers = np.asarray(
    lengths_centers
)

cum_centers = np.concatenate(
    [
        np.array([0.0]),
        np.cumsum(lengths_centers)
    ]
)

Ltot_centers = cum_centers[-1]

Lhalf_centers = 0.5 * Ltot_centers

print(
    "Numero segmenti:",
    len(lengths_centers)
)

print(
    "Lunghezza totale:",
    Ltot_centers
)

print(
    "Metà lunghezza:",
    Lhalf_centers
)

# %%
idx_centers = np.searchsorted(
    cum_centers,
    Lhalf_centers,
    side="right"
) - 1

idx_centers = max(
    0,
    min(
        idx_centers,
        len(lengths_centers) - 1
    )
)

prev_len_centers = cum_centers[
    idx_centers
]

alpha_centers = (
    Lhalf_centers - prev_len_centers
) / lengths_centers[
    idx_centers
]

z_mid_centers = (
    (1.0 - alpha_centers)
    * path_centers[idx_centers]
    +
    alpha_centers
    * path_centers[idx_centers + 1]
)

print(
    "segmento del midpoint:",
    idx_centers
)

print(
    "Midpoint Riemanniano:"
)

print(
    z_mid_centers.cpu().numpy()
)

# %%
plt.figure(
    figsize=(7, 7)
)

# Geodetica
plt.plot(
    path_centers[:, 0].cpu(),
    path_centers[:, 1].cpu(),
    "-o",
    ms=4,
    label="geodetica"
)

# Estremo iniziale
plt.scatter(
    z_start[0].cpu(),
    z_start[1].cpu(),
    s=120,
    label="zero iniziale"
)

# Estremo finale
plt.scatter(
    z_end[0].cpu(),
    z_end[1].cpu(),
    s=120,
    label="zero finale"
)

# Midpoint Riemanniano
plt.scatter(
    z_mid_centers[0].cpu(),
    z_mid_centers[1].cpu(),
    c="red",
    s=250,
    marker="*",
    label="midpoint Riemanniano"
)

# Zero centrale
plt.scatter(
    z_zero[0].cpu(),
    z_zero[1].cpu(),
    c="black",
    s=150,
    label="zero centrale"
)

# Segmento visivo tra midpoint e zero
plt.plot(
    [
        z_mid_centers[0].cpu(),
        z_zero[0].cpu()
    ],
    [
        z_mid_centers[1].cpu(),
        z_zero[1].cpu()
    ],
    "--",
    lw=1.5,
    label="midpoint - zero"
)

plt.xlabel("lat1")
plt.ylabel("lat2")

plt.legend()

plt.axis("equal")

plt.grid(
    alpha=0.3
)

plt.show()

# %%
t_fixed = 0.1

z_grid = torch.tensor(grid, dtype=torch.float32, device=device)
score_model.eval()

fig, ax = plt.subplots(figsize=(6, 5))

# Crea il tensore del tempo per tutta la griglia
t_grid = torch.full((len(grid),), t_fixed, dtype=torch.float32, device=device) 

with torch.no_grad():
    S = score_model(z_grid, t_grid)

S = S.cpu().numpy()

# Norma euclidea e reshape sulla griglia 2D
score_norm = np.linalg.norm(S, axis=1).reshape(n_grid, n_grid)

# log10 della norma 
log_score_norm = np.log10(score_norm + 1e-8)

# Plot del contour dello score
im = ax.contourf(XX, YY, log_score_norm, levels=100, cmap="viridis")

# 2. Sovrapponi la geodetica (path_centers)
pc = path_centers.detach().cpu().numpy()
ax.plot(pc[:, 0], pc[:, 1], color='red', linewidth=2, label='Geodetica')
ax.scatter(pc[0, 0], pc[0, 1], color='white', edgecolor='black', s=50, zorder=5, label='Inizio')
ax.scatter(pc[-1, 0], pc[-1, 1], color='orange', edgecolor='black', s=50, zorder=5, label='Fine')

# BARICENTRO
baricentro_x, baricentro_y = z_mid[0], z_mid[1]
ax.scatter(baricentro_x, baricentro_y, color='cyan', marker='X', s=120, zorder=6, label='Baricentro')

# Configurazione assi e titoli
ax.set_title(f"Score Norm at $t = {t_fixed}$")
ax.set_xlabel(r"lat1") 
ax.set_ylabel(r"lat2") 

# Colorbar dedicata per il singolo plot
fig.colorbar(im, ax=ax, label=r"$\log_{10}\|S_t\|$")
ax.legend(loc='upper right', framealpha=0.7)

plt.tight_layout()
plt.show()

# %%
dist_mid_zero = torch.norm(
    z_mid_centers - z_zero
)

print(
    "z_mid  =",
    z_mid_centers.cpu().numpy()
)

print(
    "z_zero =",
    z_zero.cpu().numpy()
)

print(
    "distanza midpoint-zero =",
    dist_mid_zero.item()
)

# %% [markdown]
# ## Interpretazione 3: geodetica analitica tra i centri

# %%
def compute_analytical_geodesic(mu_1, mu_2, n_steps=25):
    """
    Calcola la geodetica analitica (SLERP) tra due centri vMF in 3D (vettori unitari).
    """
    # rendo vettori unitari per evitare inaccuratezze nuemriche
    mu_1 = mu_1 / torch.norm(mu_1)
    mu_2 = mu_2 / torch.norm(mu_2)
    
    # coseno dell'angolo tra i due vettori
    dot = torch.sum(mu_1 * mu_2)
    dot = torch.clamp(dot, -1.0, 1.0) # Per evitare errori numerici con arccos
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    
    # se i punti praticamente identici, uso un'interpolazione lineare
    if sin_omega.item() < 1e-3:
        t = torch.linspace(0, 1, n_steps, device=mu_1.device)[:, None]
        path = (1 - t) * mu_1 + t * mu_2
        return path

    # Formula SLERP
    t = torch.linspace(0, 1, n_steps, device=mu_1.device)[:, None]
    path = (torch.sin((1 - t) * omega) / sin_omega) * mu_1 + (torch.sin(t * omega) / sin_omega) * mu_2
    return path

# %%
mu_start = torch.as_tensor(m1, dtype=torch.float32, device=device)
mu_end = torch.as_tensor(m2, dtype=torch.float32, device=device)      
path_analytical = compute_analytical_geodesic(mu_start, mu_end, n_steps=25)

with torch.no_grad():
    model.eval()
    
    # model.encode restituisce una tupla, prendiamo il primo elemento (mu)
    encoded_analytical_tuple = model.encode(path_analytical)
    encoded_analytical = encoded_analytical_tuple[0]  # oencoded_analytical[0]

# %%
# barcientro  3d sfera

baricentro_3d = path_analytical[len(path_analytical) // 2]
bar_enc = model.encode(baricentro_3d)
zero_dec = model.decode(z_zero)

# %%
zero_dec

# %%
torch.norm(zero_dec-baricentro_3d)

# %%
lengths_an = []

for i in range(
    encoded_analytical.shape[0] - 1
):

    L_i = segment_length(
        encoded_analytical[i],
        encoded_analytical[i + 1],
        model.decode,
        n_quad=10
    )

    lengths_an.append(
        L_i.item()
    )

lengths_an = np.asarray(
    lengths_an
)

cum_an = np.concatenate(
    [
        np.array([0.0]),
        np.cumsum(lengths_an)
    ]
)

Ltot_an = cum_an[-1]

Lhalf_an = 0.5 * Ltot_an

print(
    "Numero segmenti:",
    len(lengths_an)
)

print(
    "Lunghezza totale:",
    Ltot_an
)

print(
    "Metà lunghezza:",
    Lhalf_an
)

# %%
idx_an = np.searchsorted(
    cum_an,
    Lhalf_an,
    side="right"
) - 1

idx_an = max(
    0,
    min(
        idx_an,
        len(lengths_an) - 1
    )
)

prev_len_an = cum_an[
    idx_an
]

alpha_an = (
    Lhalf_an - prev_len_an
) / lengths_an[
    idx_an
]

z_mid_an = (
    (1.0 - alpha_an)
    * encoded_analytical[idx_an]
    +
    alpha_an
    * encoded_analytical[idx_an + 1]
)

print(
    "segmento del midpoint:",
    idx_an
)

print(
    "Midpoint Riemanniano:"
)

print(
    z_mid_an.cpu().numpy()
)

# %%
model.decode(z_mid_an)

# %%
plt.figure(
    figsize=(7, 7)
)

# Geodetica
plt.plot(
    encoded_analytical[:, 0].cpu(),
    encoded_analytical[:, 1].cpu(),
    "-o",
    ms=4,
    label="geodetica"
)


# Midpoint Riemanniano
plt.scatter(
    z_mid_an[0].cpu(),
    z_mid_an[1].cpu(),
    c="red",
    s=250,
    marker="*",
    label="midpoint Riemanniano"
)

# Zero centrale
plt.scatter(
    z_zero[0].cpu(),
    z_zero[1].cpu(),
    c="black",
    s=150,
    label="zero centrale"
)

# Segmento visivo tra midpoint e zero
plt.plot(
    [
        z_mid_an[0].cpu(),
        z_zero[0].cpu()
    ],
    [
        z_mid_an[1].cpu(),
        z_zero[1].cpu()
    ],
    "--",
    lw=1.5,
    label="midpoint - zero"
)

plt.xlabel("lat1")
plt.ylabel("lat2")

plt.legend()

plt.axis("equal")

plt.grid(
    alpha=0.3
)

plt.show()

# %%
dist_an = torch.norm(
    z_mid_an - z_zero
)

print(
    "z_mid  =",
    z_mid_an.cpu().numpy()
)

print(
    "z_zero =",
    z_zero.cpu().numpy()
)

print(
    "distanza midpoint-zero =",
    dist_an.item()
)

# %%
t_fixed = 0.85

z_grid = torch.tensor(grid, dtype=torch.float32, device=device)
score_model.eval()

fig, ax = plt.subplots(figsize=(6, 5))

# Crea il tensore del tempo per tutta la griglia
t_grid = torch.full((len(grid),), t_fixed, dtype=torch.float32, device=device) 

with torch.no_grad():
    S = score_model(z_grid, t_grid)

S = S.cpu().numpy()

# Norma euclidea e reshape sulla griglia 2D
score_norm = np.linalg.norm(S, axis=1).reshape(n_grid, n_grid)

# log10 della norma 
log_score_norm = np.log10(score_norm + 1e-8)

# Plot del contour dello score
im = ax.contourf(XX, YY, log_score_norm, levels=100, cmap="viridis")

# 2. Sovrapponi la geodetica (path_centers)
pc = encoded_analytical.detach().cpu().numpy()
ax.plot(pc[:, 0], pc[:, 1], color='red', linewidth=2, label='Geodetica')
ax.scatter(pc[0, 0], pc[0, 1], color='white', edgecolor='black', s=50, zorder=5, label='Inizio')
ax.scatter(pc[-1, 0], pc[-1, 1], color='orange', edgecolor='black', s=50, zorder=5, label='Fine')

# BARICENTRO
baricentro_x, baricentro_y = z_mid_an[0], z_mid_an[1]
ax.scatter(baricentro_x, baricentro_y, color='cyan', marker='X', s=120, zorder=6, label='Baricentro')

# Configurazione assi e titoli
ax.set_title(f"Score Norm at $t = {t_fixed}$")
ax.set_xlabel(r"lat1") 
ax.set_ylabel(r"lat2") 

# Colorbar dedicata per il singolo plot
fig.colorbar(im, ax=ax, label=r"$\log_{10}\|S_t\|$")
ax.legend(loc='upper right', framealpha=0.7)

plt.tight_layout()
plt.show()

# %% [markdown]
# Analizzando il comportamento del modello, emerge che l'utilizzo di una singola VAE imponga una restrizione topologica incompatibile con la natura intrinseca del manifold sferico. La distorsione metrica causata dal tentativo di mappare una topologia non-banale in uno spazio piatto impedisce alla geodetica e ai punti critici dello score di rispettare le condizioni di convessità della Proposition 5, confermando la necessità di modelli più complessi per preservare la coerenza geometrica.


