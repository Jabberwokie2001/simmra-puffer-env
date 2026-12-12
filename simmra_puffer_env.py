import ctypes, os, pathlib, shutil, subprocess
import numpy as np
class SimmraVec(ctypes.Structure):
    _fields_ = [('n_envs', ctypes.c_size_t), ('seed', ctypes.c_uint64), ('step', ctypes.c_uint64), ('obs', ctypes.POINTER(ctypes.c_float)), ('term_obs', ctypes.POINTER(ctypes.c_float)), ('actions', ctypes.POINTER(ctypes.c_int32)), ('rewards', ctypes.POINTER(ctypes.c_float)), ('terminals', ctypes.POINTER(ctypes.c_uint8))]
class PpoStats(ctypes.Structure):
    _fields_ = [('sps', ctypes.c_double), ('uptime_ms', ctypes.c_double), ('ep_return', ctypes.c_float), ('v_loss', ctypes.c_float), ('entropy', ctypes.c_float), ('kl', ctypes.c_float), ('clipfrac', ctypes.c_float)]
def load_simmra_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    here = pathlib.Path(__file__).resolve().parent
    ext = '.dll' if os.name == 'nt' else '.so'
    src_p, lib_p = here / 'simmra_puffer.rs', here / ('libsimmra_kernel' + ext)
    if force_rebuild or (not lib_p.exists()) or (src_p.exists() and src_p.stat().st_mtime > lib_p.stat().st_mtime):
        rustc = shutil.which('rustc') or str(pathlib.Path.home() / '.cargo' / 'bin' / ('rustc.exe' if os.name == 'nt' else 'rustc'))
        subprocess.run([rustc, '-O', '-C', 'target-cpu=native', '--crate-type=cdylib', str(src_p), '-o', str(lib_p)], check=True)
    lib = ctypes.CDLL(str(lib_p))
    lib.c_reset.argtypes, lib.c_reset.restype = [ctypes.POINTER(SimmraVec)], None
    lib.c_step.argtypes, lib.c_step.restype = [ctypes.POINTER(SimmraVec)], None
    lib.c_train_ppo.argtypes, lib.c_train_ppo.restype = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, ctypes.POINTER(PpoStats)], None
    lib.c_filter_nav_segments.argtypes, lib.c_filter_nav_segments.restype = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8)], ctypes.c_size_t
    lib.c_emit_multi_prism_stl.argtypes, lib.c_emit_multi_prism_stl.restype = [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t], ctypes.c_size_t
    return lib
class SimmraPufferEnv:
    def __init__(self, num_envs: int = 4096, seed: int = 2026):
        self.num_envs, self.lib = int(num_envs), load_simmra_lib()
        self.obs, self.term_obs = np.zeros((self.num_envs, 6), np.float32), np.zeros((self.num_envs, 6), np.float32)
        self.actions, self.rewards, self.terminals = np.zeros(self.num_envs, np.int32), np.zeros(self.num_envs, np.float32), np.zeros(self.num_envs, np.uint8)
        self.vec = SimmraVec(n_envs=self.num_envs, seed=ctypes.c_uint64(seed), step=ctypes.c_uint64(0), obs=self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), term_obs=self.term_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), actions=self.actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), rewards=self.rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), terminals=self.terminals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    def reset(self): self.lib.c_reset(ctypes.byref(self.vec)); return self.obs, {}
    def step(self, actions): np.copyto(self.actions, np.asarray(actions, np.int32)); self.lib.c_step(ctypes.byref(self.vec)); return self.obs, self.rewards, self.terminals, np.zeros(self.num_envs, np.uint8), {'terminal_observation': self.term_obs}
