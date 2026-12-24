import numpy as np
from aie import iron
from aie.iron.controlflow import range_

N = 4096
TILE = 1024
full_ty = np.ndarray[(N,), np.dtype[np.int8]]
tile_ty = np.ndarray[(TILE,), np.dtype[np.int8]]

dev = iron.device.from_name("npu2", n_cols=1)

of_in = iron.ObjectFifo(tile_ty, name="of_in")
of_out = iron.ObjectFifo(tile_ty, name="of_out")

def core_fn(fifo_in, fifo_out):
    elem_in = fifo_in.acquire(1)  # wait for 1 full input tile
    elem_out = fifo_out.acquire(1)  # wait for 1 empty output tile
    for i in range_(TILE):  # range_ emits a hardware loop (not Python unroll)
        elem_out[i] = elem_in[i] + 1
    fifo_in.release(1)  # hand input slot back to DMA
    fifo_out.release(1)  # mark output tile ready for DMA

worker = iron.Worker(core_fn, fn_args=[of_in.cons(), of_out.prod()])

def seq_fn(in_prod, out_cons, in_buf, out_buf):
    in_prod.fill(in_buf)  # stream DDR in_buf -> of_in (4 x 1024 B)
    out_cons.drain(out_buf, wait=True)  # stream of_out -> DDR out_buf and wait

rt = iron.Runtime(seq_fn, fn_args=[of_in.prod(), of_out.cons(), full_ty, full_ty])
module = iron.Program(dev, rt, [worker]).resolve_program()
print(module)