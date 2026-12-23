// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "amiom/loader/gguf.hpp"
#include "gguf_writer.hpp"
#include "temp_dir.hpp"

using amiom::gguf::Reader;
using amiom::gguf::Type;
using amiom::gguf::ValueType;
using amiom::test::GgufWriter;
using amiom::test::TempDir;

namespace {

const std::vector<Type> all_types{
    Type::F32,     Type::F16,    Type::Q4_0,    Type::Q4_1,  Type::Q5_0,   Type::Q5_1,  Type::Q8_0,
    Type::Q8_1,    Type::Q2_K,   Type::Q3_K,    Type::Q4_K,  Type::Q5_K,   Type::Q6_K,  Type::Q8_K,
    Type::IQ2_XXS, Type::IQ2_XS, Type::IQ3_XXS, Type::IQ1_S, Type::IQ4_NL, Type::IQ3_S, Type::IQ2_S,
    Type::IQ4_XS,  Type::I8,     Type::I32,     Type::I64,   Type::IQ1_M,  Type::BF16,  Type::MXFP4,
};

template <class Action>
void check_error(Action&& action, std::initializer_list<std::string> words) {
    try {
        action();
        FAIL("no gguf::Error");
    } catch (const amiom::gguf::Error& e) {
        const std::string what = e.what();
        for (const auto& word : words) {
            CHECK_MESSAGE(what.find(word) != std::string::npos, "'" << word << "' not in: " << what);
        }
    }
}

GgufWriter make_rich_writer(std::uint32_t alignment, bool emit_alignment) {
    GgufWriter w;
    if (emit_alignment) {
        w.set_alignment(alignment);
    }
    w.add_u8("test.uint8", 42);
    w.add_i8("test.int8", -7);
    w.add_u16("test.uint16", 1025);
    w.add_i16("test.int16", -1025);
    w.add_u32("test.uint32", 123456);
    w.add_i32("test.int32", -123456);
    w.add_u64("test.uint64", 1234567890123ULL);
    w.add_i64("test.int64", -1234567890123LL);
    w.add_f32("test.float32", 1.5F);
    w.add_f64("test.float64", -2.25);
    w.add_bool("test.bool", true);
    w.add_string("test.string", "amiom");

    const std::vector<std::int32_t> arr_i32{-1, 0, 7};
    const std::vector<std::int64_t> arr_i64{-10, 20};
    const std::vector<std::string> arr_str{"alpha", "", "beta"};
    const std::vector<bool> arr_bool{true, false, true};
    const std::vector<float> arr_empty{};
    w.add_array_i32("test.arr.int32", arr_i32);
    w.add_array_i64("test.arr.int64", arr_i64);
    w.add_array_string("test.arr.string", arr_str);
    w.add_array_bool("test.arr.bool", arr_bool);
    w.add_array_f32("test.arr.empty", arr_empty);

    w.add_tensor("t.f32", Type::F32, {4, 2});
    w.add_tensor("t.f16", Type::F16, {8});
    w.add_tensor("t.mxfp4", Type::MXFP4, {64, 2});
    w.add_tensor("t.q8_1", Type::Q8_1, {32});
    w.add_tensor("t.q8_k", Type::Q8_K, {256});
    return w;
}

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void write_file(const std::filesystem::path& path, const std::vector<char>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void update_file(const std::filesystem::path& path, const std::vector<char>& bytes) {
    if (!std::filesystem::exists(path)) {
        write_file(path, bytes);
        return;
    }
    const std::vector<char> old = read_file(path);
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    constexpr std::size_t block = 4096;
    for (std::size_t at = 0; at < bytes.size(); at += block) {
        const std::size_t n = std::min(block, bytes.size() - at);
        const auto first = static_cast<std::ptrdiff_t>(at);
        const auto last = static_cast<std::ptrdiff_t>(at + n);
        if (at + n > old.size() || !std::equal(bytes.begin() + first, bytes.begin() + last, old.begin() + first)) {
            f.seekp(static_cast<std::streamoff>(at));
            f.write(bytes.data() + at, static_cast<std::streamsize>(n));
        }
    }
    f.close();
    REQUIRE(f);
    std::filesystem::resize_file(path, bytes.size());
}

template <class T>
T load(const std::vector<char>& bytes, std::size_t pos) {
    T value;
    std::memcpy(&value, bytes.data() + pos, sizeof value);
    return value;
}

template <class T>
void store(std::vector<char>& bytes, std::size_t pos, T value) {
    std::memcpy(bytes.data() + pos, &value, sizeof value);
}

struct Fields {
    std::vector<std::size_t> counts;
    std::vector<std::size_t> lengths;
    std::vector<std::size_t> value_types;
    std::vector<std::size_t> element_types;
    std::vector<std::size_t> tensor_types;
    std::vector<std::size_t> n_dims;
    std::vector<std::size_t> ne;
    std::vector<std::size_t> tensor_offsets;
    std::size_t alignment = 0;
    std::size_t header_end = 0;
};

Fields walk(const std::vector<char>& b) {
    constexpr std::size_t sizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    Fields f;
    std::size_t pos = 8;
    f.counts.push_back(pos);
    const auto n_tensors = load<std::uint64_t>(b, pos);
    f.counts.push_back(pos + 8);
    const auto n_kv = load<std::uint64_t>(b, pos + 8);
    pos += 16;
    auto skip_string = [&] {
        f.lengths.push_back(pos);
        pos += 8 + load<std::uint64_t>(b, pos);
    };
    auto skip_value = [&](std::uint32_t type) {
        if (type == 8) {
            skip_string();
        } else {
            pos += sizes[type];
        }
    };
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key(b.data() + pos + 8, load<std::uint64_t>(b, pos));
        skip_string();
        f.value_types.push_back(pos);
        const auto type = load<std::uint32_t>(b, pos);
        pos += 4;
        if (type == 9) {
            f.element_types.push_back(pos);
            const auto element = load<std::uint32_t>(b, pos);
            f.counts.push_back(pos + 4);
            const auto count = load<std::uint64_t>(b, pos + 4);
            pos += 12;
            for (std::uint64_t j = 0; j < count; ++j) {
                skip_value(element);
            }
        } else {
            if (key == "general.alignment") {
                f.alignment = pos;
            }
            skip_value(type);
        }
    }
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        skip_string();
        f.n_dims.push_back(pos);
        const auto dims = load<std::uint32_t>(b, pos);
        pos += 4;
        for (std::uint32_t d = 0; d < dims; ++d) {
            f.ne.push_back(pos);
            pos += 8;
        }
        f.tensor_types.push_back(pos);
        f.tensor_offsets.push_back(pos + 4);
        pos += 12;
    }
    f.header_end = pos;
    return f;
}

template <class T>
T uniform(std::mt19937_64& rng, T lo, T hi) {
    return std::uniform_int_distribution<T>(lo, hi)(rng);
}

std::size_t pick(std::mt19937_64& rng, const std::vector<std::size_t>& positions) {
    REQUIRE(!positions.empty());
    return positions[uniform<std::size_t>(rng, 0, positions.size() - 1)];
}

bool is_type(std::uint32_t id) { return std::ranges::find(all_types, static_cast<Type>(id)) != all_types.end(); }

std::string break_one_rule(
    std::mt19937_64& rng,
    const std::vector<char>& a32,
    const Fields& a32_fields,
    const std::vector<char>& a4096,
    const Fields& a4096_fields,
    std::vector<char>& out) {
    const std::uint64_t max64 = std::numeric_limits<std::uint64_t>::max();
    const std::uint32_t max32 = std::numeric_limits<std::uint32_t>::max();
    out = a32;
    const auto beyond_file = [&] { return uniform<std::uint64_t>(rng, a32.size() + 1, max64); };
    switch (uniform(rng, 0, 8)) {
        case 0: out.resize(uniform<std::size_t>(rng, 0, a32_fields.header_end - 1)); return "cut";
        case 1: store(out, pick(rng, a32_fields.counts), beyond_file()); return "count";
        case 2: store(out, pick(rng, a32_fields.lengths), beyond_file()); return "string length";
        case 3: store(out, pick(rng, a32_fields.ne), beyond_file()); return "ne";
        case 4:
            store(out, pick(rng, a32_fields.value_types), uniform<std::uint32_t>(rng, 13, max32));
            return "value type";
        case 5: {
            const std::uint32_t value = uniform(rng, 0, 1) ? 9U : uniform<std::uint32_t>(rng, 13, max32);
            store(out, pick(rng, a32_fields.element_types), value);
            return "element type";
        }
        case 6: {
            std::uint32_t value;
            do {
                value = uniform<std::uint32_t>(rng, 0, max32);
            } while (is_type(value) || (value < 64 && uniform(rng, 0, 1)));
            store(out, pick(rng, a32_fields.tensor_types), value);
            return "tensor type";
        }
        case 7: {
            if (uniform(rng, 0, 1)) {
                store(out, pick(rng, a32_fields.n_dims), uniform<std::uint32_t>(rng, 5, max32));
                return "n_dims";
            }
            const std::size_t at = pick(rng, a32_fields.tensor_offsets);
            const auto stored = load<std::uint64_t>(a32, at);
            std::uint64_t value;
            do {
                value = uniform(rng, 0, 1) ? uniform<std::uint64_t>(rng, 0, max64) : stored + uniform(rng, -64, 64);
            } while (value == stored);
            store(out, at, value);
            return "tensor offset";
        }
        default: {
            out = a4096;
            std::uint32_t value;
            do {
                value = uniform<std::uint32_t>(rng, 0, max32);
            } while (value != 0 && (value & (value - 1)) == 0);
            store(out, a4096_fields.alignment, value);
            return "alignment";
        }
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf: traits and type names cover all 28 known types including Q8_1 and Q8_K") {
        CHECK(amiom::gguf::traits(Type::Q8_1).block_elems == 32);
        CHECK(amiom::gguf::traits(Type::Q8_1).block_bytes == 36);
        CHECK(amiom::gguf::type_name(Type::Q8_1) == "Q8_1");
        CHECK(amiom::gguf::traits(Type::Q8_K).block_elems == 256);
        CHECK(amiom::gguf::traits(Type::Q8_K).block_bytes == 292);
        CHECK(amiom::gguf::type_name(Type::Q8_K) == "Q8_K");
        CHECK(amiom::gguf::traits(Type::MXFP4).block_elems == 32);
        CHECK(amiom::gguf::traits(Type::MXFP4).block_bytes == 17);
        CHECK(amiom::gguf::type_name(Type::MXFP4) == "MXFP4");
        for (const Type t : all_types) {
            CHECK(amiom::gguf::traits(t).block_elems > 0);
            CHECK(amiom::gguf::traits(t).block_bytes > 0);
            CHECK_FALSE(amiom::gguf::type_name(t).empty());
        }
        for (std::uint32_t id : {4U, 5U, 25U, 28U, 31U, 1000U}) {
            CHECK_THROWS_AS(amiom::gguf::traits(static_cast<Type>(id)), std::invalid_argument);
            CHECK_THROWS_AS(amiom::gguf::type_name(static_cast<Type>(id)), std::invalid_argument);
        }
    }

    TEST_CASE("gguf: reads all scalar/array value types and tensors with default 32 and custom 4096 alignment") {
        const TempDir dir;
        for (const auto [alignment, emit] : std::vector<std::pair<std::uint32_t, bool>>{{32, false}, {4096, true}}) {
            const auto path = dir.root() / ("rich-" + std::to_string(alignment) + ".gguf");
            make_rich_writer(alignment, emit).write(path);
            const Reader reader(path);

            CHECK(reader.alignment() == alignment);
            CHECK(reader.data_offset() % alignment == 0);
            CHECK(reader.get<std::uint8_t>("test.uint8") == 42);
            CHECK(reader.get<std::int8_t>("test.int8") == -7);
            CHECK(reader.get<std::uint16_t>("test.uint16") == 1025);
            CHECK(reader.get<std::int16_t>("test.int16") == -1025);
            CHECK(reader.get<std::uint32_t>("test.uint32") == 123456);
            CHECK(reader.get<std::int32_t>("test.int32") == -123456);
            CHECK(reader.get<std::uint64_t>("test.uint64") == 1234567890123ULL);
            CHECK(reader.get<std::int64_t>("test.int64") == -1234567890123LL);
            CHECK(reader.get<float>("test.float32") == 1.5F);
            CHECK(reader.get<double>("test.float64") == -2.25);
            CHECK(reader.get<bool>("test.bool") == true);
            CHECK(reader.get<std::string>("test.string") == "amiom");

            CHECK(reader.get_array<std::int32_t>("test.arr.int32") == std::vector<std::int32_t>{-1, 0, 7});
            CHECK(reader.get_array<std::int64_t>("test.arr.int64") == std::vector<std::int64_t>{-10, 20});
            CHECK(reader.get_array<std::string>("test.arr.string") == std::vector<std::string>{"alpha", "", "beta"});
            CHECK(reader.get_array<bool>("test.arr.bool") == std::vector<bool>{true, false, true});
            CHECK(reader.get_array<float>("test.arr.empty").empty());
            CHECK_FALSE(reader.has("no.such.key"));
            CHECK_FALSE(reader.value_info("no.such.key").has_value());

            REQUIRE(reader.tensors().size() == 5);
            const auto* mxfp4 = reader.find("t.mxfp4");
            REQUIRE(mxfp4 != nullptr);
            CHECK(mxfp4->type == Type::MXFP4);
            CHECK(mxfp4->size == 68);
            CHECK(mxfp4->offset % alignment == 0);
            const auto* q8_1 = reader.find("t.q8_1");
            REQUIRE(q8_1 != nullptr);
            CHECK(q8_1->size == 36);
            const auto* q8_k = reader.find("t.q8_k");
            REQUIRE(q8_k != nullptr);
            CHECK(q8_k->size == 292);
            CHECK(reader.find("no.such.tensor") == nullptr);
        }
    }

    TEST_CASE("gguf: opens a file with zero tensors and supports copying") {
        const TempDir dir;
        const auto path = dir.root() / "no-tensors.gguf";
        GgufWriter w;
        w.add_string("test.string", "amiom");
        w.write(path);

        const Reader original(path);
        CHECK(original.tensors().empty());
        const Reader copy = original;  // NOLINT(performance-unnecessary-copy-initialization)
        CHECK(copy.get<std::string>("test.string") == "amiom");
    }

    TEST_CASE("gguf: get and get_array misuse throws Error naming the key and both types") {
        const TempDir dir;
        const auto path = dir.root() / "types.gguf";
        make_rich_writer(32, false).write(path);
        const Reader reader(path);
        const std::string pstr = reader.path().string();

        check_error([&] { reader.get<std::uint32_t>("no.such.key"); }, {pstr, "'no.such.key'", "missing", "UINT32"});
        check_error([&] { reader.get_array<float>("no.such.key"); }, {"'no.such.key'", "missing", "FLOAT32"});
        check_error([&] { reader.get<std::int32_t>("test.uint32"); }, {pstr, "'test.uint32'", "UINT32", "INT32"});
        check_error([&] { reader.get<std::string>("test.uint8"); }, {"'test.uint8'", "UINT8", "STRING"});
        check_error([&] { reader.get<bool>("test.int8"); }, {"'test.int8'", "INT8", "BOOL"});
        check_error(
            [&] { reader.get<std::int32_t>("test.arr.int32"); }, {"'test.arr.int32'", "INT32 array", "an array"});
        check_error(
            [&] { reader.get_array<std::uint32_t>("test.uint32"); }, {"'test.uint32'", "UINT32", "not an array"});
        check_error(
            [&] { reader.get_array<std::uint64_t>("test.arr.int64"); }, {"'test.arr.int64'", "INT64 array", "UINT64"});
    }

    TEST_CASE("gguf: rejects missing, bad magic, bad version, and truncated files") {
        const TempDir dir;
        const auto missing = dir.root() / "no-such-file.gguf";
        check_error([&] { Reader{missing}; }, {missing.string()});

        const auto valid_path = dir.root() / "valid.gguf";
        make_rich_writer(4096, true).write(valid_path);
        const std::vector<char> valid = read_file(valid_path);

        const auto bad_magic = dir.root() / "bad-magic.gguf";
        auto bytes = valid;
        bytes[0] = 'X';
        write_file(bad_magic, bytes);
        check_error([&] { Reader{bad_magic}; }, {bad_magic.string(), "magic"});

        const auto bad_ver = dir.root() / "bad-ver.gguf";
        bytes = valid;
        store<std::uint32_t>(bytes, 4, 2);
        write_file(bad_ver, bytes);
        check_error([&] { Reader{bad_ver}; }, {bad_ver.string(), "version 2"});

        const auto trunc = dir.root() / "trunc.gguf";
        bytes = valid;
        bytes.resize(valid.size() - 4);
        write_file(trunc, bytes);
        check_error([&] { Reader{trunc}; }, {trunc.string(), "past the file end"});
    }

    TEST_CASE("gguf: fuzz with 500 headers each breaking one checked rule all throw Error") {
        const TempDir dir;
        const auto p32 = dir.root() / "a32.gguf";
        const auto p4096 = dir.root() / "a4096.gguf";
        make_rich_writer(32, false).write(p32);
        make_rich_writer(4096, true).write(p4096);

        const auto a32 = read_file(p32);
        const auto a4096 = read_file(p4096);
        const Fields a32_fields = walk(a32);
        const Fields a4096_fields = walk(a4096);
        REQUIRE(a4096_fields.alignment != 0);
        REQUIRE(load<std::uint32_t>(a4096, a4096_fields.alignment) == 4096);

        const auto path = dir.root() / "fuzz-targeted.gguf";
        std::mt19937_64 rng(20261103);
        std::map<std::string, int> broken;
        std::vector<char> bytes;
        for (int i = 0; i < 500; ++i) {
            const std::string rule = break_one_rule(rng, a32, a32_fields, a4096, a4096_fields, bytes);
            ++broken[rule];
            update_file(path, bytes);
            CAPTURE(i);
            CAPTURE(rule);
            CHECK_THROWS_AS(Reader{path}, amiom::gguf::Error);
        }
        CHECK(broken.size() == 10);
    }

    TEST_CASE("gguf: fuzz with 500 headers with random bytes replaced opens consistently or throws Error") {
        const TempDir dir;
        const auto p32 = dir.root() / "a32.gguf";
        make_rich_writer(32, false).write(p32);
        const Reader base(p32);
        const auto a32 = read_file(p32);
        const auto data_offset = static_cast<std::size_t>(base.data_offset());

        const auto path = dir.root() / "fuzz-random.gguf";
        std::mt19937_64 rng(31102026);
        for (int i = 0; i < 500; ++i) {
            std::vector<char> bytes = a32;
            const int n = uniform(rng, 1, 8);
            for (int j = 0; j < n; ++j) {
                bytes[uniform<std::size_t>(rng, 0, data_offset - 1)] = static_cast<char>(uniform(rng, 0, 255));
            }
            update_file(path, bytes);
            CAPTURE(i);
            try {
                const Reader reader(path);
                for (const auto& t : reader.tensors()) {
                    CAPTURE(t.name);
                    CHECK(t.offset % reader.alignment() == 0);
                    CHECK(t.offset + t.size <= reader.file_size());
                }
            } catch (const amiom::gguf::Error&) {  // NOLINT(bugprone-empty-catch): rejecting it is correct
            } catch (const std::exception& e) {
                FAIL("not a gguf::Error: " << e.what());
            }
        }
    }

    TEST_CASE("gguf: metadata-only shard with unaligned file size clamps data_offset to file_size") {
        const TempDir dir;
        const auto path = dir.root() / "meta-only-unaligned.gguf";
        GgufWriter w;
        w.add_string("general.architecture", "deepseek41");
        w.add_string("general.name", "unaligned");
        w.write(path);

        // Trim any trailing alignment padding so the metadata-only shard ends right after the header
        // (not a multiple of 32 bytes, matching Unsloth UD-IQ3_XXS shard 00001-of-00007).
        std::vector<char> bytes = read_file(path);
        const Reader before(path);
        REQUIRE(before.tensors().empty());
        // Strip trailing zero padding bytes down to an unaligned length (keep at least 1 byte below alignment).
        while (!bytes.empty() && bytes.back() == '\0' && (bytes.size() % 32 == 0 || bytes.size() % 32 > 29)) {
            bytes.pop_back();
        }
        REQUIRE(bytes.size() % 32 != 0);
        update_file(path, bytes);

        const Reader reader(path);
        CHECK(reader.tensors().empty());
        CHECK(reader.file_size() == bytes.size());
        CHECK(reader.data_offset() <= reader.file_size());
    }
}
