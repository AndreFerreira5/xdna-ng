#include <aie_api/aie.hpp>
#include <cstdint>

using MMUL = aie::mmul<4, 8, 8, int8_t, int8_t>;

extern "C" void conv1x1_i8(const int8_t *__restrict A, const int8_t *__restrict B, int8_t *__restrict C) {
    for (int m=0; m<16; m++) {
        for (int n=0; n<4; n++) {
            MMUL acc;
            for (int k=0; k<4; k++) {
                auto a = aie::load_v<32>(A + (m * 4 + k) * 32);
                auto b = aie::load_v<64>(B + (k * 4 + n) * 64);

                if (k == 0) acc.mul(a, b); else acc.mac(a, b);
            }
            auto out = aie::max(acc.to_vector<int8_t>(0), (int8_t)0);
            aie::store_v(C + (m * 4 + n) * 32, out);
        }
    }
}