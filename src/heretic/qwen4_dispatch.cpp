// SPDX-License-Identifier: AGPL-3.0-or-later
// CPU-side dispatcher for a bounded window of already routed experts. All
// arithmetic stays in the same eager ATen operators on the caller's stream.
#include <torch/library.h>
#include <ATen/ops/index.h>
#include <ATen/ops/linear.h>
#include <ATen/ops/silu.h>
#include <cstring>
#include <vector>

namespace {
using Indices = std::vector<int64_t>;

// Decode a stable route and produce a single ordered list of pages to fetch.
// For each lane return active ids, end offsets, resident ids / ranges, and
// ranges indexed by the shared miss list. A missing lane has a zero length.
std::vector<Indices> page_plan(at::TensorList metadata, at::IntArrayRef sizes) {
    TORCH_CHECK(metadata.size() >= 1 && metadata.size() <= 2 &&
                sizes.size() == metadata.size(), "Invalid Qwen4 lane count");
    const auto count = metadata[0].numel() - 2;
    TORCH_CHECK(count > 0, "Invalid Qwen4 page count");
    std::vector<Indices> plan(1 + 5 * metadata.size());
    auto& missing = plan[0];
    Indices position(count, -1);
    for (size_t lane = 0; lane < metadata.size(); ++lane) {
        const auto& meta = metadata[lane];
        TORCH_CHECK(meta.device().is_cpu() && meta.scalar_type() == at::kInt &&
                    meta.is_contiguous() && meta.numel() == count + 2,
                    "Invalid Qwen4 host route vector");
        const auto* counts = meta.const_data_ptr<int32_t>();
        TORCH_CHECK(counts[0] == 0 && counts[count+1] == sizes[lane], "Invalid Qwen4 router index");
        const auto base = 1 + 5 * lane;
        auto& ends = plan[base+1];
        ends.push_back(0);
        for (int64_t id = 0; id < count; ++id) {
            const int64_t value = counts[1+id];
            if (!value) continue;
            const auto len = value > 0 ? value : -value;
            const auto start = ends.back();
            TORCH_CHECK(start + len <= sizes[lane], "Invalid Qwen4 expert count");
            plan[base].push_back(id);
            ends.push_back(start + len);
            if (value > 0) {
                plan[base+2].push_back(id);
                plan[base+3].insert(plan[base+3].end(), {start, len});
            } else {
                if (position[id] < 0) {
                    position[id] = static_cast<int64_t>(missing.size());
                    missing.push_back(id);
                }
                auto& spans = plan[base+4];
                const auto at = static_cast<size_t>(2 * position[id]);
                if (spans.size() < at+2) spans.resize(at+2, 0);
                spans[at] = start;
                spans[at+1] = len;
            }
        }
    }
    for (size_t lane = 0; lane < metadata.size(); ++lane)
        plan[5 + lane * 5].resize(missing.size() * 2, 0);
    return plan;
}

// Each worker exclusively owns its subrange of the pinned window. No ATen
// intra-op pool or dtype conversion for these immutable BF16 page copies.
void stage_pages(at::Tensor buffer, at::TensorList rows, at::IntArrayRef slots) {
    TORCH_CHECK(buffer.device().is_cpu() && buffer.scalar_type() == at::kBFloat16 &&
                buffer.dim() == 2 && buffer.is_contiguous() && rows.size() == slots.size(),
                "Invalid Qwen4 staging window");
    auto* dst = buffer.mutable_data_ptr<at::BFloat16>();
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& row = rows[i];
        TORCH_CHECK(slots[i] >= 0 && slots[i] < buffer.size(0) &&
                    row.device().is_cpu() && row.is_contiguous() &&
                    ((row.scalar_type() == at::kBFloat16 && row.numel() == buffer.size(1)) ||
                     (row.scalar_type() == at::kByte && row.dim() == 1 &&
                      row.numel() < 2 * buffer.size(1))),
                    "Invalid Qwen4 RAM page");
        std::memcpy(dst + slots[i] * buffer.size(1), row.const_data_ptr(), row.nbytes());
    }
}

// The encoded bytes occupy a prefix of each pinned row. ATen tracks pinned
// allocation lifetimes on the DMA stream even if the window is interrupted.
void send_encoded(const at::Tensor& buffer, at::Tensor scratch,
                  at::IntArrayRef slots, at::IntArrayRef lengths) {
    TORCH_CHECK(buffer.device().is_cpu() && buffer.dim() == 2 && buffer.is_contiguous() &&
                scratch.is_cuda() && scratch.dim() == 2 && scratch.is_contiguous() &&
                buffer.scalar_type() == at::kByte && scratch.scalar_type() == at::kByte &&
                slots.size() == lengths.size() && slots.size() <= scratch.size(0),
                "Invalid compressed expert window");
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto n = lengths[i];
        TORCH_CHECK(slots[i] >= 0 && slots[i] < buffer.size(0) && n > 0 &&
                    n <= buffer.size(1) && n <= scratch.size(1), "Invalid compressed expert page");
        scratch.select(0, i).narrow(0, 0, n).copy_(
            buffer.select(0, slots[i]).narrow(0, 0, n), true);
    }
}

// One host submission for each transfer window on the caller's copy stream.
// The caller records one completion event for the entire window.
void send_pages(const at::Tensor& buffer, at::TensorList targets, at::IntArrayRef slots) {
    TORCH_CHECK(buffer.device().is_cpu() && buffer.dim() == 2 &&
                targets.size() == slots.size(), "Invalid Qwen4 H2D window");
    for (size_t i = 0; i < targets.size(); ++i) {
        const auto& page = targets[i];
        TORCH_CHECK(page.is_cuda() && page.dim() == 1 && page.size(0) == buffer.size(1) &&
                    page.scalar_type() == buffer.scalar_type() &&
                    slots[i] >= 0 && slots[i] < buffer.size(0), "Invalid Qwen4 H2D page");
        page.copy_(buffer.select(0, slots[i]), true);
    }
}

// Per-expert arithmetic is shared by serial and overlapped dispatch. No grouped
// or padded GEMMs: in particular each ATen linear sees its original M dimension.
at::Tensor project(const at::Tensor& page, const at::Tensor& hidden,
                   const at::Tensor& weights, const at::Tensor& tokens,
                   const at::Tensor& pos, int64_t mid) {
    const auto width = hidden.size(1);
    const auto split = 2 * mid * width;
    auto up = page.narrow(0, 0, split).view({2 * mid, width});
    auto down = page.narrow(0, split, mid * width).view({width, mid});
    auto pair = at::linear(at::index(hidden, {tokens}), up).chunk(2, -1);
    auto part = at::linear(at::silu(pair[0]).mul(pair[1]), down);
    return part.mul(at::index(weights.unsqueeze(-1), {tokens, pos})).to(hidden.scalar_type());
}

void run_window(at::Tensor output, const at::Tensor& hidden, const at::Tensor& coords,
                const at::Tensor& weights, at::TensorList pages, at::IntArrayRef offsets,
                int64_t mid) {
    TORCH_CHECK(offsets.size() == pages.size() + 1 && coords.size(0) == 2,
                "Invalid expert window");
    for (size_t i = 0; i < pages.size(); ++i) {
        const auto& page = pages[i];
        const auto start = offsets[i];
        const auto length = offsets[i+1] - start;
        TORCH_CHECK(length > 0 && start >= 0 && offsets[i+1] <= coords.size(1),
                    "Invalid expert offsets");
        auto segment = coords.narrow(1, start, length);
        auto pos = segment.select(0, 0);
        auto tokens = segment.select(0, 1);
        output.index_add_(0, tokens, project(page, hidden, weights, tokens, pos, mid));
    }
}

// Resident and streamed experts write disjoint regions. Only reduce_ordered
// writes the output, so the completion order of the streams is irrelevant.
void project_ranges(at::Tensor parts, const at::Tensor& hidden, const at::Tensor& coords,
                    const at::Tensor& weights, at::TensorList pages, at::IntArrayRef ranges,
                    int64_t mid) {
    TORCH_CHECK(ranges.size() == pages.size() * 2 && coords.size(0) == 2,
                "Invalid projection ranges");
    for (size_t i = 0; i < pages.size(); ++i) {
        const auto start = ranges[2*i], length = ranges[2*i+1];
        TORCH_CHECK(length > 0 && start >= 0, "Invalid projection range");
        auto segment = coords.narrow(1, start, length);
        parts.narrow(0, start, length).copy_(project(pages[i], hidden, weights,
            segment.select(0, 1), segment.select(0, 0), mid));
    }
}

void reduce_ordered(at::Tensor output, const at::Tensor& coords,
                    const at::Tensor& parts, at::IntArrayRef offsets) {
    auto tokens = coords.select(0, 1);
    for (size_t i = 1; i < offsets.size(); ++i) {
        const auto start = offsets[i-1], length = offsets[i] - start;
        output.index_add_(0, tokens.narrow(0, start, length), parts.narrow(0, start, length));
    }
}
}  // namespace

TORCH_LIBRARY(heretic_qwen4, m) {
    m.def("page_plan(Tensor[] metadata, int[] sizes) -> int[][]", &page_plan);
    m.def("stage_pages(Tensor(a!) buffer, Tensor[] rows, int[] slots) -> ()", &stage_pages);
    m.def("send_encoded(Tensor buffer, Tensor(a!) scratch, int[] slots, int[] lengths) -> ()", &send_encoded);
    m.def("send_pages(Tensor buffer, Tensor(a!)[] targets, int[] slots) -> ()", &send_pages);
    m.def("run_window(Tensor(a!) output, Tensor hidden, Tensor coords, Tensor weights, "
          "Tensor[] pages, int[] offsets, int mid) -> ()", &run_window);
    m.def("project_ranges(Tensor(a!) parts, Tensor hidden, Tensor coords, Tensor weights, "
          "Tensor[] pages, int[] ranges, int mid) -> ()", &project_ranges);
    m.def("reduce_ordered(Tensor(a!) output, Tensor coords, Tensor parts, int[] offsets) -> ()",
          &reduce_ordered);
}
