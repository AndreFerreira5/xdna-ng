#include <aie_api/aie.hpp>
#include <cstdint>

using MMUL = aie::mmul<4, 8, 8, int8_t, int8_t>;

extern "C" void conv1x1_i8(const int8_t *__restrict A, const int8_t *__restrict B, int8_t *__restrict C) {
    for (int m=0; m<16; m+=2) {
        for (int n=0; n<4; n+=2) {
            MMUL acc00, acc01, acc10, acc11;

            auto a0 = aie::load_v<32>(A + (m * 4 + 0) * 32);
            auto a1 = aie::load_v<32>(A + ((m+1) * 4 + 0) * 32);
            auto b0 = aie::load_v<64>(B + (0 * 4 + n) * 64);
            auto b1 = aie::load_v<64>(B + (0 * 4 + (n+1)) * 64);
            acc00.mul(a0,b0);
            acc01.mul(a0,b1);
            acc10.mul(a1,b0);
            acc11.mul(a1,b1);

            #pragma clang loop unroll(full)
            for (int k=1; k<4; k++) {
                auto a0 = aie::load_v<32>(A + (m * 4 + k) * 32);
                auto a1 = aie::load_v<32>(A + ((m+1) * 4 + k) * 32);
                auto b0 = aie::load_v<64>(B + (k * 4 + n) * 64);
                auto b1 = aie::load_v<64>(B + (k * 4 + (n+1)) * 64);
                acc00.mac(a0, b0);
                acc01.mac(a0, b1);
                acc10.mac(a1, b0);
                acc11.mac(a1, b1);
            }
            auto out00 = aie::max(acc00.to_vector<int8_t>(0), (int8_t)0);
            auto out01 = aie::max(acc01.to_vector<int8_t>(0), (int8_t)0);
            auto out10 = aie::max(acc10.to_vector<int8_t>(0), (int8_t)0);
            auto out11 = aie::max(acc11.to_vector<int8_t>(0), (int8_t)0);
            aie::store_v(C + (m * 4 + n) * 32, out00);
            aie::store_v(C + (m * 4 + (n+1)) * 32, out01);
            aie::store_v(C + ((m+1) * 4 + n) * 32, out10);
            aie::store_v(C + ((m+1) * 4 + (n+1)) * 32, out11);
        }
    }
}