import os
import numpy as np
from aie import iron
from aie.iron.controlflow import range_

N_TILES = 4
tile_a_ty = np.ndarray[(2048,), np.dtype[np.int8]]
tile_b_ty = np.ndarray[(1024,), np.dtype[np.int8]]
tile_c_ty = np.ndarray[(2048,), np.dtype[np.int8]]
full_a_ty = np.ndarray[(N_TILES * 2048,), np.dtype[np.int8]]
full_b_ty = tile_b_ty
full_c_ty = full_a_ty

dev = iron.device.from_name("npu2", n_cols=1)

of_a = iron.ObjectFifo(tile_a_ty, name="of_a")
of_b = iron.ObjectFifo(tile_b_ty, name="of_b")
of_c = iron.ObjectFifo(tile_c_ty, name="of_c")

conv1x1 = iron.Kernel(
    "conv1x1_i8",
    os.path.abspath("../build/kernels/conv1x1.o"),
    [tile_a_ty, tile_b_ty, tile_c_ty],
)

def core_fn(fifo_a, fifo_b, fifo_c, kernel):
    elem_b = fifo_b.acquire(1)
    for _ in range_(N_TILES):
        elem_a = fifo_a.acquire(1)
        elem_c = fifo_c.acquire(1)
        kernel(elem_a, elem_b, elem_c)
        fifo_a.release(1)
        fifo_c.release(1)
    fifo_b.release(1)

worker = iron.Worker(core_fn, fn_args=[of_a.cons(), of_b.cons(), of_c.prod(), conv1x1])

def seq_fn(a_prod, b_prod, c_cons, buf_a, buf_b, buf_c):
    b_prod.fill(buf_b)
    a_prod.fill(buf_a)
    c_cons.drain(buf_c, wait=True)

rt = iron.Runtime(seq_fn, fn_args=[of_a.prod(), of_b.prod(), of_c.cons(), full_a_ty, full_b_ty, full_c_ty])
module = iron.Program(dev, rt, [worker]).resolve_program()
print(module)