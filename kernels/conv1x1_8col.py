import os
import numpy as np
from aie import iron
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

N_COLS = 8
CORES_PER_COL = 4
TILES_PER_CORE = 256
COL_BYTES = TILES_PER_CORE * 4 * 2048
FULL_BYTES = N_COLS * COL_BYTES
tile_a_ty = np.ndarray[(2048,), np.dtype[np.int8]]
tile_b_ty = np.ndarray[(1024,), np.dtype[np.int8]]
tile_c_ty = np.ndarray[(2048,), np.dtype[np.int8]]
col_chunk_ty = np.ndarray[(4 * 2048,), np.dtype[np.int8]]
full_a_ty = np.ndarray[(FULL_BYTES,), np.dtype[np.int8]]
full_b_ty = tile_b_ty
full_c_ty = full_a_ty

dev = iron.device.from_name("npu2", n_cols=8)


conv1x1 = iron.Kernel(
    "conv1x1_i8",
    os.path.abspath("../build/kernels/conv1x1.o"),
    [tile_a_ty, tile_b_ty, tile_c_ty],
)

def core_fn(fifo_a, fifo_b, fifo_c, kernel):
    elem_b = fifo_b.acquire(1)
    for _ in range_(TILES_PER_CORE):
        elem_a = fifo_a.acquire(1)
        elem_c = fifo_c.acquire(1)
        kernel(elem_a, elem_b, elem_c)
        fifo_a.release(1)
        fifo_c.release(1)
    fifo_b.release(1)

a_prods, b_prods, c_cons_list, taps, workers = [], [], [], [], []
for c in range(N_COLS):
    of_a_col = iron.ObjectFifo(col_chunk_ty, name=f"of_a_{c}")
    of_a_cores = of_a_col.cons().split(
        [0, 2048, 4096, 6144],
        obj_types=[tile_a_ty] * 4,
        names=[f"of_a_{c}_{r}" for r in range(4)],
    )

    of_b_col = iron.ObjectFifo(tile_b_ty, name=f"of_b_{c}")

    of_c_col = iron.ObjectFifo(col_chunk_ty, name=f"of_c_{c}")
    of_c_cores =	of_c_col.prod().join(
        [0, 2048, 4096, 6144],
        obj_types=[tile_c_ty] * 4,
        names=[f"of_c_{c}_{r}" for r in range(4)],
    )

    tap = TensorAccessPattern(
        tensor_dims=[FULL_BYTES],
        offset=c * COL_BYTES,
        sizes=[1, 1, TILES_PER_CORE, 4 * 2048],   # 256 chunks × 8192 B = 2 MiB
        strides=[0, 0, 4 * 2048, 1],
    )

    a_prods.append(of_a_col.prod())
    b_prods.append(of_b_col.prod())
    c_cons_list.append(of_c_col.cons())
    taps.append(tap)
    for r in range(CORES_PER_COL):
        workers.append(iron.Worker(
            core_fn,
            fn_args=[of_a_cores[r].cons(), of_b_col.cons(), of_c_cores[r].prod(), conv1x1],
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

rt = iron.Runtime(seq_fn, fn_args=[*a_prods, *b_prods, *c_cons_list, full_a_ty, full_b_ty, full_c_ty])
module = iron.Program(dev, rt, workers).resolve_program()
print(module)