// Ramo's single-position Qwen3 expert path. Slots are owned by the Python
// cache manager. All MLX operations use the current generation stream.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <mlx/compile.h>
#include <mlx/ops.h>
#include <mlx/version.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace {
using Inputs = std::vector<mx::array>;
using Mapping = nb::ndarray<nb::numpy, const uint32_t, nb::shape<1, 1, -1>,
                            nb::c_contig, nb::device::cpu>;

void require(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

size_t index_of(nb::handle value) {
    require(PyLong_CheckExact(value.ptr()), "Expected an integer index.");
    size_t result = PyLong_AsSize_t(value.ptr());
    if (PyErr_Occurred())
        throw nb::python_error();
    return result;
}

// Hold a real buffer export, including on partial registration failure.
// This keeps the read-only mmap and writable NumPy allocation alive.
struct Bytes {
    Py_buffer view{};
    Bytes() = default;
    Bytes(const Bytes&) = delete;
    Bytes& operator=(const Bytes&) = delete;
    ~Bytes() {
        if (view.obj)
            PyBuffer_Release(&view);
    }

    void bind(nb::handle owner, bool writable) {
        int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(owner.ptr(), &view, flags))
            throw nb::python_error();
        require(view.buf && view.len > 0 && view.itemsize == 1 && view.format &&
                std::strcmp(view.format, "B") == 0 && bool(view.readonly) != writable,
                "Expected a contiguous byte buffer with the specified access.");
    }

    size_t size() const { return static_cast<size_t>(view.len); }
    uint8_t* data() const { return static_cast<uint8_t*>(view.buf); }
};

struct Row {
    Bytes file, table;
    size_t offset, width;
};

Inputs swiglu(const Inputs& a) {
    return {(a[0] * mx::sigmoid(a[0])) * a[1]};
}

class Bank {
    std::array<Row, 9> rows;
    Bytes packed;
    size_t packed_base = 0, stride = 0;
    Inputs weights;
    size_t count, slots;
    static constexpr int hidden = 2048;
    static constexpr int inner = 768;

    mx::array projection(int p, const mx::array& x, const mx::array& ids) const {
        return mx::gather_qmm(x, weights[p], weights[p + 1], weights[p + 2],
                              std::nullopt, ids, true, 64, 4);
    }

public:
    Bank(nb::object source, nb::list tables, nb::list tensors, size_t experts) : count(experts) {
        require(count > 0 && count <= 128 && tables.size() == 9 && tensors.size() == 9,
                "Invalid expert layout.");
        // A tuple is one contiguous packed layer. A list is the original
        // field-major checkpoint with nine independently mapped planes.
        const bool interleaved = PyTuple_CheckExact(source.ptr());
        nb::list spans;
        if (interleaved) {
            auto span = nb::borrow<nb::tuple>(source);
            require(span.size() == 3, "Invalid packed expert mapping.");
            packed.bind(span[0], false);
            packed_base = index_of(span[1]);
            stride = index_of(span[2]);
            require(stride && packed_base <= packed.size() &&
                    count <= (packed.size() - packed_base) / stride,
                    "Packed expert rows exceed the mapped weights.");
        } else {
            require(PyList_Check(source.ptr()), "Expected expert tensor spans.");
            spans = nb::borrow<nb::list>(source);
            require(spans.size() == 9, "Invalid expert layout.");
        }
        size_t field_offset = 0;
        weights.reserve(9);
        for (size_t j = 0; j < 9; ++j) {
            Row& row = rows[j];
            row.table.bind(tables[j], true);
            int output = j < 6 ? inner : hidden;
            int input = j < 6 ? hidden : inner;
            int columns = input / (j % 3 ? 64 : 8);
            auto dtype = j % 3 ? mx::bfloat16 : mx::uint32;
            size_t bytes = size_t(output) * columns * (j % 3 ? 2 : 4);
            row.width = bytes;
            if (interleaved) {
                row.offset = field_offset;
                field_offset += bytes;
            } else {
                auto span = nb::cast<nb::tuple>(spans[j]);
                require(span.size() == 3, "Invalid expert mapping.");
                row.file.bind(span[0], false);
                row.offset = index_of(span[1]);
                require(index_of(span[2]) == bytes && row.offset <= row.file.size() &&
                        count <= (row.file.size() - row.offset) / bytes,
                        "Expert rows exceed the mapped weights.");
            }
            if (!j)
                slots = row.table.size() / bytes;
            require(slots > 0 && slots <= 48 * 128 && row.table.size() == slots * bytes,
                    "Invalid destination table size.");
            auto& w = weights.emplace_back(nb::cast<mx::array>(tensors[j]));
            require(w.dtype() == dtype && w.shape() == mx::Shape{int(slots), output, columns},
                    "Expected the Qwen3 affine 4-bit group-64 tables.");
            w.eval();
            require(w.flags().row_contiguous && w.data<uint8_t>() == row.table.data(),
                    "MLX and the destination must share the same row storage.");
        }
        require(field_offset == stride, "Invalid packed expert row size.");
    }

    void read(nb::dict fresh) const {
        // Check the whole assignment before the first write. The owner
        // reserved these slots after draining all earlier MLX references.
        require(fresh.size() <= count, "Too many rows in an expert batch.");
        std::array<std::pair<size_t, size_t>, 128> batch;
        size_t used = 0;
        for (auto [key, value] : fresh) {
            size_t id = index_of(key), slot = index_of(value);
            require(id < count && slot < slots, "Expert ID or slot out of range.");
            for (size_t i = 0; i < used; ++i)
                require(batch[i].second != slot, "Duplicate expert slot.");
            batch[used++] = {id, slot};
        }
        // The asynchronous reader can overlap demand copies with hit dispatch.
        nb::gil_scoped_release release;
        if (stride) {
            for (size_t i = 0; i < used; ++i) {
                auto [id, slot] = batch[i];
                const uint8_t* expert = packed.data() + packed_base + id * stride;
                for (const Row& row : rows)
                    std::memcpy(row.table.data() + slot * row.width, expert + row.offset, row.width);
            }
            return;
        }
        for (const Row& row : rows) {
            const uint8_t* base = row.file.data() + row.offset;
            for (size_t i = 0; i < used; ++i) {
                auto [id, slot] = batch[i];
                std::memcpy(row.table.data() + slot * row.width, base + id * row.width, row.width);
            }
        }
    }

    mx::array run(const mx::array& x, const Mapping& mapping) const {
        require(x.dtype() == mx::bfloat16 && x.shape() == mx::Shape{1, 1, hidden},
                "Expected a single BF16 Qwen3 position.");
        const size_t k = mapping.shape(2);
        require(k >= 1 && k <= 8, "Expected one to eight selected experts.");
        std::array<uint32_t, 8> indices;
        std::memcpy(indices.data(), mapping.data(), k * sizeof(uint32_t));
        for (size_t i = 0; i < k; ++i)
            require(indices[i] < slots, "Selected slot out of range.");
        // The iterator constructor copies the tiny route. The weight tables
        // remain shared and the result stays lazy, including mixed batches.
        auto ids = mx::array(indices.begin(), {1, 1, int(k)}, mx::uint32);
        auto input = mx::reshape(x, {1, 1, 1, 1, hidden});
        auto up = projection(3, input, ids);
        auto gate = projection(0, input, ids);
        static auto activate = mx::compile(swiglu, true);
        auto activated = activate({gate, up})[0];
        return mx::squeeze(projection(6, activated, ids), -2);
    }
};
}  // namespace

NB_MODULE(_ramo_native, module) {
    static_assert(MLX_VERSION_NUMERIC == 33000);
    module.attr("api") = 2;
    module.attr("source_hash") = RAMO_SOURCE_HASH;
    module.attr("mlx_version") = mx::version();
    nb::class_<Bank>(module, "Bank")
        .def(nb::init<nb::object, nb::list, nb::list, size_t>())
        .def("read", &Bank::read)
        .def("run", &Bank::run, nb::arg("x"), nb::arg("mapping").noconvert());
}
