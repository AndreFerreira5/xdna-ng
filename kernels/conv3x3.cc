#include <aie_api/aie.hpp>
#include <cstdint>

// 3x3 INT8 Conv2D + ReLU on AIE2P using native 8x8x8 MMUL (512 MACs/cycle).
// Output tile: H_out=4, W_out=16 (64 pixels), C_out=32 -> [4][4][16][8] = 2,048 B
// Input tile:  H_in=6,  W_in=18  (1-px halo), C_in=32  -> [6][4][18][8] = 3,456 B
// Weights:     9 taps (ky*3 + kx) x [4][4][8][8]                        = 9,216 B
using MMUL = aie::mmul<8, 8, 8, int8_t, int8_t>;

extern "C" void conv3x3_i8(const int8_t *__restrict A,
                           const int8_t *__restrict W,
                           int8_t *__restrict C) {
    constexpr int H_OUT = 4;
    constexpr int K_BLKS = 4;      // 32 / 8
    constexpr int N_BLKS = 4;      // 32 / 8
    constexpr int W_IN = 18;       // 16 + 2 halo
    constexpr int ROW_STRIDE = W_IN * 8; // 144 bytes per (row, k_blk)
    constexpr int OUT_STRIDE = 16 * 8;   // 128 bytes per (row, n_blk)

    for (int y = 0; y < H_OUT; y++) {
        for (int n = 0; n < N_BLKS; n += 2) {
            MMUL acc00, acc01, acc10, acc11;

            // Peel (ky=0, kx=0, k=0) to initialize accumulators with .mul()
            {
                const int8_t *ra = A + (y * K_BLKS + 0) * ROW_STRIDE;
                auto a0 = aie::load_unaligned_v<64>(ra + 0, 8);
                auto a1 = aie::load_unaligned_v<64>(ra + 64, 8);
                auto b0 = aie::load_v<64>(W + (0 * N_BLKS + n) * 64);
                auto b1 = aie::load_v<64>(W + (0 * N_BLKS + n + 1) * 64);
                acc00.mul(a0, b0);
                acc01.mul(a0, b1);
                acc10.mul(a1, b0);
                acc11.mul(a1, b1);

                #pragma clang loop unroll(full)
                for (int k = 1; k < K_BLKS; k++) {
                    const int8_t *rk = A + (y * K_BLKS + k) * ROW_STRIDE;
                    auto ak0 = aie::load_unaligned_v<64>(rk + 0, 8);
                    auto ak1 = aie::load_unaligned_v<64>(rk + 64, 8);
                    auto bk0 = aie::load_v<64>(W + (k * N_BLKS + n) * 64);
                    auto bk1 = aie::load_v<64>(W + (k * N_BLKS + n + 1) * 64);
                    acc00.mac(ak0, bk0);
                    acc01.mac(ak0, bk1);
                    acc10.mac(ak1, bk0);
                    acc11.mac(ak1, bk1);
                }
            }

            // Remaining 8 taps of the 3x3 stencil
            for (int tap = 1; tap < 9; tap++) {
                const int ky = tap / 3;
                const int kx = tap % 3;
                const int8_t *w_tap = W + tap * K_BLKS * N_BLKS * 64;
                #pragma clang loop unroll(full)
                for (int k = 0; k < K_BLKS; k++) {
                    const int8_t *ra = A + ((y + ky) * K_BLKS + k) * ROW_STRIDE + kx * 8;
                    auto a0 = aie::load_unaligned_v<64>(ra + 0, 8);
                    auto a1 = aie::load_unaligned_v<64>(ra + 64, 8);
                    auto b0 = aie::load_v<64>(w_tap + (k * N_BLKS + n) * 64);
                    auto b1 = aie::load_v<64>(w_tap + (k * N_BLKS + n + 1) * 64);
                    acc00.mac(a0, b0);
                    acc01.mac(a0, b1);
                    acc10.mac(a1, b0);
                    acc11.mac(a1, b1);
                }
            }

            auto out00 = aie::max(acc00.to_vector<int8_t>(0), (int8_t)0);
            auto out01 = aie::max(acc01.to_vector<int8_t>(0), (int8_t)0);
            auto out10 = aie::max(acc10.to_vector<int8_t>(0), (int8_t)0);
            auto out11 = aie::max(acc11.to_vector<int8_t>(0), (int8_t)0);

            int8_t *c0 = C + (y * N_BLKS + n) * OUT_STRIDE;
            int8_t *c1 = C + (y * N_BLKS + n + 1) * OUT_STRIDE;
            aie::store_v(c0 + 0, out00);
            aie::store_v(c0 + 64, out10);
            aie::store_v(c1 + 0, out01);
            aie::store_v(c1 + 64, out11);
        }
    }
}
