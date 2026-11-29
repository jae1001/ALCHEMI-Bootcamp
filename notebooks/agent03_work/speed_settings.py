# Turn the knobs: ten L-BFGS steps on the same 50 crystals with cuEquivariance and compilation on and off
import gc
import time

import pandas as pd
import torch
from nvalchemi.dynamics import LBFGS
from nvalchemi.models.mace import MACEWrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_speed_crystals = 50   # the same 50 in every case: without cuEquivariance the full batch needs far more memory
n_speed_steps = 10      # L-BFGS steps per timed run

# Every fourth crystal: 50 that span the whole batch (the first 50 alone are mostly small cells)
speed_index = list(range(0, crystal_batch.num_graphs, crystal_batch.num_graphs // n_speed_crystals))[:n_speed_crystals]
speed_batch = crystal_batch.index_select(speed_index)   # rattled start, the same 50 in every case
print(f"{n_speed_crystals} crystals, {speed_batch.num_nodes:,} atoms; {n_speed_steps} L-BFGS steps per run")


def run_steps(model):
    """Ten L-BFGS steps on a fresh copy of the 50 crystals; wall seconds, waiting for the GPU to finish."""
    work = speed_batch.clone()
    opt = LBFGS(model=model, n_steps=n_speed_steps, device_type=device.type)   # no convergence hook: always 10 steps
    for hook in model.make_neighbor_hooks():
        opt.register_hook(hook)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with opt:
        opt.run(work)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


rows = []
for cueq in (False, True):
    for compile_model in (False, True):
        torch._dynamo.reset()        # forget compiled code from earlier cases, so each first call starts cold
        gc.collect()
        torch.cuda.empty_cache()
        model = MACEWrapper.from_checkpoint("medium-mpa-0", device=device, dtype=torch.float32,
                                            enable_cueq=cueq, compile_model=compile_model)
        first = run_steps(model)     # a freshly loaded model: includes kernel set-up and any compilation
        repeat = run_steps(model)    # the same call again: the steady-state cost
        rows.append({"cueq": cueq, "compile": compile_model, "first_call_s": first, "repeat_s": repeat})
        print(f"  cueq={str(cueq):5s} compile={str(compile_model):5s}  first call {first:6.2f} s   repeat {repeat:5.2f} s")
        del model

speed_table = pd.DataFrame(rows)

setting_roles = {
    "cueq": ("cuEquivariance replaces MACE's equivariant tensor products, the bulk of its arithmetic, "
             "with NVIDIA's fused GPU kernels, so every model call is cheaper."),
    "compile": ("torch.compile traces the model once and fuses the remaining PyTorch operations into "
                "optimised kernels; the tracing makes the first call slower, and later calls gain only "
                "what the fusion saves."),
}
speed_table
