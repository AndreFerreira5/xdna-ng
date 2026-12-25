import os
import numpy as np
from aie import iron
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

N_COLS = 8
CORES_PER_COL = 4
TILES_PER_CORE = 256                        # 32 cores * 256 = 8192 output tiles (524,288 pixels)
TILE_A_BYTES = 6 * 4 * 18 * 8               # 3,456 B (6x18 x 32 ch with 1-px halo)
TILE_W_BYTES = 9 * 4 * 4 * 64               # 9,216 B (9 taps x 32x32)
TILE_C_BYTES = 4 * 4 * 16 * 8               # 2,048 B (4x16 x 32 ch)

COL_A_CHUNK = CORES_PER_COL * TILE_A_BYTES  # 13,824 B
COL_C_CHUNK = CORES_PER_COL * TILE_C_BYTES  # 8,192 B
COL_A_BYTES = TILES_PER_CORE * COL_A_CHUNK
COL_C_BYTES = TILES_PER_CORE * COL_C_CHUNK
FULL_A_BYTES = N_COLS * COL_A_BYTES         # 27 MiB
FULL_C_BYTES = N_COLS * COL_C_BYTES         # 16 MiB

tile_a_ty = np.ndarray[(TILE_A_BYTES,), np.dtype[np.int8]]
tile_w_ty = np.ndarray[(TILE_W_BYTES,), np.dtype[np.int8]]
tile_c_ty = np.ndarray[(TILE_C_BYTES,), np.dtype[np.int8]]
col_a_ty = np.ndarray[(COL_A_CHUNK,), np.dtype[np.int8]]
col_c_ty = np.ndarray[(COL_C_CHUNK,), np.dtype[np.int8]]
full_a_ty = np.ndarray[(FULL_A_BYTES,), np.dtype[np.int8]]
full_c_ty = np.ndarray[(FULL_C_BYTES,), np.dtype[np.int8]]

dev = iron.device.from_name("npu2", n_cols=N_COLS)

conv3x3 = iron.Kernel(
    "conv3x3_i8",
    os.path.abspath("../build/kernels/conv3x3.o"),
    [tile_a_ty, tile_w_ty, tile_c_ty],
)

def core_fn(fifo_a, fifo_w, fifo_c, kernel):
    w = fifo_w.acquire(1)
    for _ in range_(TILES_PER_CORE):
        a = fifo_a.acquire(1)
        c = fifo_c.acquire(1)
        kernel(a, w, c)
        fifo_a.release(1)
        fifo_c.release(1)
    fifo_w.release(1)

a_prods, w_prods, c_cons_list, a_taps, c_taps, workers = [], [], [], [], [], []
for c in range(N_COLS):
    of_a_col = iron.ObjectFifo(col_a_ty, name=f"of_a_{c}")
    of_a_cores = of_a_col.cons().split(
        [r * TILE_A_BYTES for r in range(CORES_PER_COL)],
        obj_types=[tile_a_ty] * CORES_PER_COL,
        names=[f"of_a_{c}_{r}" for r in range(CORES_PER_COL)],
    )

    of_w_col = iron.ObjectFifo(tile_w_ty, depth=1, name=f"of_w_{c}")

    of_c_col = iron.ObjectFifo(col_c_ty, name=f"of_c_{c}")
    of_c_cores = of_c_col.prod().join(
        [r * TILE_C_BYTES for r in range(CORES_PER_COL)],
        obj_types=[tile_c_ty] * CORES_PER_COL,
        names=[f"of_c_{c}_{r}" for r in range(CORES_PER_COL)],
    )

    a_taps.append(TensorAccessPattern(
        tensor_dims=[FULL_A_BYTES],
        offset=c * COL_A_BYTES,
        sizes=[1, 1, TILES_PER_CORE, COL_A_CHUNK],
        strides=[0, 0, COL_A_CHUNK, 1],
    ))
    c_taps.append(TensorAccessPattern(
        tensor_dims=[FULL_C_BYTES],
        offset=c * COL_C_BYTES,
        sizes=[1, 1, TILES_PER_CORE, COL_C_CHUNK],
        strides=[0, 0, COL_C_CHUNK, 1],
    ))

    a_prods.append(of_a_col.prod())
    w_prods.append(of_w_col.prod())
    c_cons_list.append(of_c_col.cons())
    for r in range(CORES_PER_COL):
        workers.append(iron.Worker(
            core_fn,
            fn_args=[of_a_cores[r].cons(), of_w_col.cons(), of_c_cores[r].prod(), conv3x3],
        ))

def seq_fn(*args):
    a_p = args[0:N_COLS]
    w_p = args[N_COLS:2 * N_COLS]
    c_c = args[2 * N_COLS:3 * N_COLS]
    buf_a, buf_w, buf_c = args[3 * N_COLS:]
    tg = iron.TaskGroup()
    for c in range(N_COLS):
        w_p[c].fill(buf_w, group=tg)
        a_p[c].fill(buf_a, tap=a_taps[c], group=tg)
        c_c[c].drain(buf_c, tap=c_taps[c], wait=True, group=tg)
    tg.finish()

rt = iron.Runtime(seq_fn, fn_args=[*a_prods, *w_prods, *c_cons_list, full_a_ty, tile_w_ty, full_c_ty])
module = iron.Program(dev, rt, workers).resolve_program()
print(module)
