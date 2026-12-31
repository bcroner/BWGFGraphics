#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// The IGDC word stream BWGFGPU's DMA engine decodes (rtl/mem/igdc_dma_decoder.sv):
//   64-bit words. A word whose top byte is not 0x01 is a literal. Otherwise it is a run:
//   bits 55..40 hold the length and bits 39..0 the repeated value.
// This is the hardware's streaming format. BriansDB's archival IGDC codec is a separate,
// much stronger compressor that lives in the BriansDB repository.
namespace bwgf::igdc {

constexpr uint64_t RUN_TAG = 0x01;
constexpr uint64_t RUN_VALUE_MASK = (uint64_t{1} << 40) - 1;
constexpr uint64_t MAX_RUN = 0xFFFF;

inline std::vector<uint64_t> encode_words(std::span<const uint64_t> words) {
    std::vector<uint64_t> out;
    for (size_t i = 0; i < words.size();) {
        const uint64_t w = words[i];
        if ((w >> 56) == RUN_TAG) {
            throw std::invalid_argument("IGDC word streams cannot carry a word whose top byte is 0x01");
        }
        size_t run = 1;
        while (run < MAX_RUN && i + run < words.size() && words[i + run] == w) ++run;
        if (run >= 2 && w <= RUN_VALUE_MASK) {
            out.push_back((RUN_TAG << 56) | (static_cast<uint64_t>(run) << 40) | w);
        } else {
            out.insert(out.end(), run, w);
        }
        i += run;
    }
    return out;
}

// max_words bounds the output, so a corrupt stream cannot exhaust memory.
inline std::vector<uint64_t> decode_words(std::span<const uint64_t> stream, uint64_t max_words) {
    std::vector<uint64_t> out;
    for (const uint64_t w : stream) {
        const bool run = (w >> 56) == RUN_TAG;
        const uint64_t count = run ? (w >> 40) & 0xFFFF : 1;
        if (count > max_words - out.size()) throw std::runtime_error("IGDC stream decodes past its destination");
        out.insert(out.end(), static_cast<size_t>(count), run ? (w & RUN_VALUE_MASK) : w);
    }
    return out;
}

} // namespace bwgf::igdc
