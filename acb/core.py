"""u_core for the PET family (exec-ed by u_core.py when PET_GEN=1): the same globals the core-test scripts use
(m, P, KEYS, ORIG, fwd3, NL, H, SC, xh_graph, DIRS, ROW2, ROW3, NVAL, CAP, DFIX, RS, F, Atoms), backed by pet_gen.PETGen
(verified per checkpoint against official metatrain: verify_gen_<name>.json). "Layers" are attention blocks
(NL = num_gnn_layers x num_attention_layers). Conditioned checkpoints (pet-omol) get charge 0 and the lowest spin
multiplicity allowed by the electron count (singlet / doublet), as a user would run them. Only the amod / rec / idshift
hooks exist here; other u_core hooks raise."""
import numpy as np, torch, math, os, json
import torch.nn.functional as F
from ase import Atoms
from .pet import PETGen
_CK = os.environ.get('PET_CKPT', 'checkpoints/pet-mad-s-v1.6.0.ckpt'); _name = os.path.basename(_CK).replace('.ckpt', '')
_G = PETGen(_CK, 'cuda'); P = _G.P; H = _G.H; NL = _G.NL_ATT
_HERE = os.path.dirname(os.path.abspath(__file__))
SC = json.load(open(os.path.join(_HERE, '..', 'results', 'verify', f'{_name}.json')))['scale']
dev = 'cuda'
KEYS = [k_ for k_ in ['node_embedders.0.weight', 'edge_embedder.weight'] + [f'gnn_layers.{l}.neighbor_embedder.weight' for l in range(1, _G.L)] if k_ in P]
ORIG = {k_: P[k_].clone() for k_ in KEYS}
class _M:
    def graph(self, atoms): return _G.graph(atoms)
    def __call__(self, g): _G.meta(g); self.meta = _G.meta_; return None
m = _M()
geoms = {1: [[0, 0, 1]], 2: [[np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))], [-np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))]],
         3: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0]], 4: [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
         5: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0], [0, 0, 1], [0, 0, -1]], 6: [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]}
DIRS = {k: np.array(v, float) / np.linalg.norm(np.array(v, float), axis=1, keepdims=True) for k, v in geoms.items()}
ROW2 = ['Li', 'Be', 'B', 'C', 'N', 'O', 'F']; ROW3 = ['Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl']
NVAL = {e: i + 1 for i, e in enumerate(ROW2)} | {e: i + 1 for i, e in enumerate(ROW3)}
CAP = {e: min(n, 8 - n) for e, n in NVAL.items()}
DFIX = {e: (1.10 if e in ROW2 else 1.45) for e in NVAL}
RS = np.r_[np.arange(0.80, 2.001, 0.05), 4.5]
def xh_graph(X, k, r, Y='H', d0=None):
    d0 = DFIX[X] if d0 is None else d0
    return m.graph(Atoms(X + Y * k, positions=np.r_[[[0, 0, 0]], [DIRS[k][0] * r], DIRS[k][1:] * d0]))
SPIN_SHIFT = [0]
def fwd3(g, amod=None, rec=None, idshift=None, kmod=None, kgeo=None, hmod=None, omod=None, emod=None, wrec=None, imod=None, cmod=None, **kw):
    bad = [k_ for k_, v in kw.items() if v is not None]
    if bad: raise NotImplementedError(f'u_core_gen: hooks {bad} not available')
    spin = 1 + int((int(g['Z'].sum().item()) + SPIN_SHIFT[0]) % 2)     # SPIN_SHIFT: matched-spin steering (FAM2); 0 = by electron parity
    E = _G.fwd(g, amod=amod, rec=rec, idshift=idshift, charge=0, spin=spin, kmod=kmod, kgeo=kgeo, hmod=hmod, omod=omod, emod=emod, wrec=wrec, imod=imod, cmod=cmod)
    m.meta = _G.meta_
    if rec is not None and 'en' in rec: rec['en'] = rec['en'] * SC
    return E * SC
def set_sigma(l_target, sig_new):
    def amod(l, A):
        if l not in sig_new: return A
        row = A[0, :, 0, :]; s = 1 - row[:, 0]; sn = sig_new[l].clamp(1e-4, 1 - 1e-4)
        newrow = torch.cat([(1 - sn)[:, None], row[:, 1:] * (sn / s.clamp_min(1e-12))[:, None]], 1)
        A = A.clone(); A[0, :, 0, :] = newrow; return A
    return amod
