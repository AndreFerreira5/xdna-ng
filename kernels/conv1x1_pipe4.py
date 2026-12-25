import os
import numpy as np
from aie import iron
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

N_COLS = 8
N_LAYERS = 4
TILES_PER_COL = 1024 # 1024 * 2048 B = 2 MiB per column
COL_BYTES = TILES_PER_COL * 2048  # 2 MiB
FULL_BYTES = N_COLS * COL_BYTES # 16 MiB (524,288 pixels x 32 ch)

tile_a_ty = np.ndarray[(2048,), np.dtype[np.int8]]
tile_b_ty = np.ndarray[(1024,), np.dtype[np.int8]]
tile_c_ty = np.ndarray[(2048,), np.dtype[np.int8]]
all_b_ty = np.ndarray[(N_LAYERS * 1024,), np.dtype[np.int8]]
full_a_ty = np.ndarray[(FULL_BYTES,), np.dtype[np.int8]]
full_c_ty = full_a_ty

dev = iron.device.from_name("npu2", n_cols=N_COLS)

conv1x1 = iron.Kernel(
    "conv1x1_i8",
    os.path.abspath("../build/kernels/conv1x1.o"),
    [tile_a_ty, tile_b_ty, tile_c_ty],
)

def core_fn(fifo_in, fifo_w, fifo_out, kernel):
    w = fifo_w.acquire(1)
    for _ in range_(TILES_PER_COL):
        x = fifo_in.acquire(1)
        y = fifo_out.acquire(1)
        kernel(x, w, y)
        fifo_in.release(1)
        fifo_out.release(1)
    fifo_w.release(1)

a_prods, b_prods, c_cons_list, taps, workers = [], [], [], [], []
for c in range(N_COLS):
    # 4-stage vertical on-chip chain: Shim -> of_0 -> L0 -> of_1 -> L1 -> of_2 -> L2 -> of_3 -> L3 -> of_4 -> Shim
    chain = [iron.ObjectFifo(tile_a_ty, name=f"of_c{c}_s{s}") for s in range(N_LAYERS + 1)]

    # 4 KB of weights (4 x 1 KB) split in MemTile so each layer core gets its own W_l
    of_b_col = iron.ObjectFifo(all_b_ty, name=f"of_b_{c}")
    of_b_layers = of_b_col.cons().split(
        [0, 1024, 2048, 3072],
        obj_types=[tile_b_ty] * N_LAYERS,
        names=[f"of_b_{c}_{l}" for l in range(N_LAYERS)],
    )

    tap = TensorAccessPattern(
        tensor_dims=[FULL_BYTES],
        offset=c * COL_BYTES,
        sizes=[1, 1, TILES_PER_COL, 2048],   # 1024 tiles x 2048 B = 2 MiB
        strides=[0, 0, 2048, 1],
    )

    a_prods.append(chain[0].prod())
    b_prods.append(of_b_col.prod())
    c_cons_list.append(chain[N_LAYERS].cons())
    taps.append(tap)

    for l in range(N_LAYERS):
        workers.append(iron.Worker(
            core_fn,
            fn_args=[chain[l].cons(), of_b_layers[l].cons(), chain[l + 1].prod(), conv1x1],
        ))

def seq_fn(*args):
    a_p = args[0:N_COLS]
    b_p = args[N_COLS:2 * N_COLS]
    c_c = args[2 * N_COLS:3 * N_COLS]
    buf_a, buf_b, buf_c = args[3 * N_COLS:]
    tg = iron.TaskGroup()
    for c in range(N_COLS):
        b_p[c].fill(buf_b, group=tg)
        a_p[c].fill(buf_a, tap=taps[c], group=tg)
        c_c[c].drain(buf_c, tap=taps[c], wait=True, group=tg)
    tg.finish()

rt = iron.Runtime(seq_fn, fn_args=[*a_prods, *b_prods, *c_cons_list, full_a_ty, all_b_ty, full_c_ty])
module = iron.Program(dev, rt, workers).resolve_program()
print(module)
