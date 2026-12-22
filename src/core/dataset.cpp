#include "core/dataset.h"

#include "core/json.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace dt {

namespace {

// The CSV (or a .f32 file) is read with pread() through a small buffer per
// thread, never mapped or read whole: the loader holds at most a few MiB of
// the file at a time, so the process's peak memory is the dataset and the
// training structures, not a copy of the file as well.
class InputFile {
public:
  explicit InputFile(const std::string &path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("Could not open dataset file: " + path);
    }
    struct stat info {};
    if (::fstat(fd_, &info) != 0 || info.st_size == 0) {
      ::close(fd_);
      throw std::runtime_error("Dataset file is empty: " + path);
    }
    size_ = static_cast<std::size_t>(info.st_size);
    ::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
  }
  ~InputFile() { ::close(fd_); }
  InputFile(const InputFile &) = delete;
  InputFile &operator=(const InputFile &) = delete;

  std::size_t size() const { return size_; }

  // Up to `length` bytes from `offset` into `out`; fewer only at the end of the file.
  std::size_t read(std::size_t offset, char *out, std::size_t length) const {
    std::size_t done = 0;
    while (done < length) {
      const ssize_t got =
          ::pread(fd_, out + done, length - done, static_cast<off_t>(offset + done));
      if (got < 0 && errno == EINTR) {
        continue;
      }
      if (got < 0) {
        throw std::runtime_error("Could not read dataset file");
      }
      if (got == 0) {
        break;
      }
      done += static_cast<std::size_t>(got);
    }
    return done;
  }

  // Drops bytes [offset, offset + length) from the page cache (a hint).
  void forget(std::size_t offset, std::size_t length) const {
    ::posix_fadvise(fd_, static_cast<off_t>(offset), static_cast<off_t>(length),
                    POSIX_FADV_DONTNEED);
  }

  // The offset just past the first '\n' at or after `offset` (the file size if none).
  std::size_t nextLineStart(std::size_t offset) const {
    char block[4096];
    while (offset < size_) {
      const std::size_t got = read(offset, block, std::min(sizeof block, size_ - offset));
      if (const void *newline = std::memchr(block, '\n', got)) {
        return offset + static_cast<std::size_t>(static_cast<const char *>(newline) - block) + 1;
      }
      offset += got;
    }
    return size_;
  }

private:
  int fd_ = -1;
  std::size_t size_ = 0;
};

// Calls visit(begin, end) on the bytes [first, last) of the file, in pieces
// that hold whole lines only (`last` must be a line start or the file size).
// A line longer than the buffer grows it. 64 KiB stays below glibc's mmap
// threshold: freeing a bigger buffer would raise that threshold, and the
// training's later allocations would then stay on the heap (+28 MiB peak RSS
// on SUSY).
template <class Visit>
void forEachLines(const InputFile &file, std::size_t first, std::size_t last, bool forget,
                  Visit &&visit) {
  constexpr std::size_t kForgetBytes = std::size_t{64} << 20;
  std::vector<char> buffer(std::size_t{64} << 10);
  std::size_t kept = 0; // bytes of an unfinished line at the front of the buffer
  std::size_t offset = first;
  std::size_t forgotten = first; // the page cache holds no bytes before this
  while (offset < last) {
    if (kept == buffer.size()) {
      buffer.resize(buffer.size() * 2);
    }
    const std::size_t got =
        file.read(offset, buffer.data() + kept, std::min(buffer.size() - kept, last - offset));
    if (got == 0) {
      throw std::runtime_error("Dataset file changed while it was read");
    }
    offset += got;
    const std::size_t filled = kept + got;
    std::size_t whole = filled; // at `last` every line is complete
    if (offset < last) {
      whole = 0;
      for (std::size_t index = filled; index > 0; --index) {
        if (buffer[index - 1] == '\n') {
          whole = index;
          break;
        }
      }
    }
    visit(buffer.data(), buffer.data() + whole);
    kept = filled - whole;
    std::memmove(buffer.data(), buffer.data() + whole, kept);
    if (forget && (offset - forgotten >= kForgetBytes || offset == last)) {
      file.forget(forgotten, offset - forgotten);
      forgotten = offset;
    }
  }
}

// One line without its '\n' and optional trailing '\r'.
std::string_view lineAt(const char *&cursor, const char *end) {
  const char *lineBegin = cursor;
  const char *newline = static_cast<const char *>(
      std::memchr(cursor, '\n', static_cast<std::size_t>(end - cursor)));
  const char *lineEnd = newline ? newline : end;
  cursor = newline ? newline + 1 : end;
  if (lineEnd > lineBegin && lineEnd[-1] == '\r') {
    --lineEnd;
  }
  return {lineBegin, static_cast<std::size_t>(lineEnd - lineBegin)};
}

std::vector<std::string_view> splitFields(std::string_view line) {
  std::vector<std::string_view> fields;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = line.find(',', start);
    if (comma == std::string_view::npos) {
      fields.push_back(line.substr(start));
      return fields;
    }
    fields.push_back(line.substr(start, comma - start));
    start = comma + 1;
  }
}

bool isIdColumn(std::string_view name) {
  return name.size() == 2 && (name[0] == 'I' || name[0] == 'i') &&
         (name[1] == 'D' || name[1] == 'd');
}

// A contiguous byte range of the file that starts at a line start.
struct Chunk {
  std::size_t begin = 0; // file offsets
  std::size_t end = 0;
  std::size_t firstRow = 0;
  std::size_t rowCount = 0;
  std::vector<std::string> labelNames; // chunk-local label id -> text
};

std::size_t countRows(const char *begin, const char *end) {
  std::size_t rows = 0;
  const char *cursor = begin;
  while (cursor < end) {
    const std::string_view line = lineAt(cursor, end);
    if (!line.empty()) {
      ++rows;
    }
  }
  return rows;
}

// The offset just past the first `rows` rows from `bodyStart` (a line start).
// The file is counted on the pool in pieces, a window of one piece per thread
// at a time, so a small prefix of a big file (sorel_4m: 43 of SOREL's 136 GB)
// is read only up to about one window past its end.
std::size_t endOfRows(const std::string &filePath, const InputFile &file, std::size_t bodyStart,
                      std::size_t rows, ThreadPool *pool) {
  constexpr std::size_t kPieceBytes = std::size_t{32} << 20;
  const unsigned threadCount = pool ? pool->workerCount() + 1 : 1;
  std::size_t counted = 0;
  std::size_t begin = bodyStart;
  while (begin < file.size()) {
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    for (unsigned index = 0; index < threadCount && begin < file.size(); ++index) {
      const std::size_t end = file.nextLineStart(std::min(file.size(), begin + kPieceBytes) - 1);
      pieces.emplace_back(begin, end);
      begin = end;
    }
    std::vector<std::size_t> counts(pieces.size(), 0);
    parallelFor(pool, pieces.size(), [&](std::size_t index) {
      const InputFile pieceFile(filePath);
      forEachLines(pieceFile, pieces[index].first, pieces[index].second, false,
                   [&](const char *lines, const char *end) {
                     counts[index] += countRows(lines, end);
                   });
    });
    for (std::size_t index = 0; index < pieces.size(); ++index) {
      if (counted + counts[index] < rows) {
        counted += counts[index];
        continue;
      }
      // Row `rows` ends in this piece: walk its lines to the end of that row.
      std::size_t left = rows - counted;
      std::size_t offset = pieces[index].first;
      forEachLines(file, pieces[index].first, pieces[index].second, false,
                   [&](const char *lines, const char *end) {
                     const char *cursor = lines;
                     while (left > 0 && cursor < end) {
                       left -= !lineAt(cursor, end).empty();
                     }
                     offset += static_cast<std::size_t>(cursor - lines);
                   });
      return offset;
    }
  }
  throw std::runtime_error("--rows " + std::to_string(rows) + ": " + filePath + " has only " +
                           std::to_string(counted) + " rows");
}

// Parse the whole lines in [begin, end); `row` is the dataset row of the first one.
void parseLines(const char *begin, const char *end, Chunk &chunk, std::size_t &row,
                std::size_t columnCount, bool skipFirstColumn, std::size_t rowCount,
                float *values, std::uint16_t *labels) {
  const char *cursor = begin;

  while (cursor < end) {
    const std::string_view line = lineAt(cursor, end);
    if (line.empty()) {
      continue;
    }

    const char *field = line.data();
    const char *lineEnd = line.data() + line.size();
    std::size_t column = 0;
    std::size_t feature = 0;
    while (true) {
      const char *fieldEnd = static_cast<const char *>(
          std::memchr(field, ',', static_cast<std::size_t>(lineEnd - field)));
      if (!fieldEnd) {
        fieldEnd = lineEnd;
      }
      if (column + 1 == columnCount) {
        // Last column: the class label.
        if (fieldEnd != lineEnd) {
          throw std::runtime_error("Malformed CSV row " + std::to_string(row + 2) +
                                   ": too many columns");
        }
        const std::string_view label(field, static_cast<std::size_t>(fieldEnd - field));
        auto found = std::find(chunk.labelNames.begin(), chunk.labelNames.end(), label);
        if (found == chunk.labelNames.end()) {
          if (chunk.labelNames.size() >= 65535) {
            throw std::runtime_error("Too many distinct class labels");
          }
          chunk.labelNames.emplace_back(label);
          found = chunk.labelNames.end() - 1;
        }
        labels[row] = static_cast<std::uint16_t>(found - chunk.labelNames.begin());
        break;
      }
      if (column > 0 || !skipFirstColumn) {
        float value = 0.0f;
        const auto result = std::from_chars(field, fieldEnd, value);
        if (result.ec != std::errc{} || result.ptr != fieldEnd || !std::isfinite(value)) {
          throw std::runtime_error("Could not parse numeric value '" +
                                   std::string(field, fieldEnd) + "' on CSV row " +
                                   std::to_string(row + 2));
        }
        values[feature * rowCount + row] = value;
        ++feature;
      }
      if (fieldEnd == lineEnd) {
        throw std::runtime_error("Malformed CSV row " + std::to_string(row + 2) +
                                 ": too few columns");
      }
      field = fieldEnd + 1;
      ++column;
    }
    ++row;
  }
}

Dataset loadCsv(const std::string &filePath, ThreadPool *pool, std::size_t maxRows) {
  const InputFile file(filePath);

  // Header: feature names. The last column is the label; "Id" is skipped.
  const std::size_t bodyStart = file.nextLineStart(0);
  std::string headerLine(bodyStart, '\0');
  file.read(0, headerLine.data(), bodyStart);
  const char *headerCursor = headerLine.data();
  const std::vector<std::string_view> header =
      splitFields(lineAt(headerCursor, headerLine.data() + headerLine.size()));
  const bool skipFirstColumn = isIdColumn(header.front());
  const std::size_t columnCount = header.size();
  const std::size_t featureColumns = columnCount - 1 - (skipFirstColumn ? 1 : 0);
  if (columnCount < 2 || featureColumns == 0) {
    throw std::runtime_error("CSV needs at least one feature column and a label column");
  }

  Dataset dataset;
  for (std::size_t column = skipFirstColumn ? 1 : 0; column + 1 < columnCount; ++column) {
    dataset.featureNames.emplace_back(header[column]);
  }

  // Cut the body (its first maxRows rows) into one chunk per thread, each
  // starting at a line start.
  const std::size_t bodyEnd =
      maxRows > 0 ? endOfRows(filePath, file, bodyStart, maxRows, pool) : file.size();
  const unsigned threadCount = pool ? pool->workerCount() + 1 : 1;
  const std::size_t bodySize = bodyEnd - bodyStart;
  std::vector<Chunk> chunks;
  std::size_t chunkBegin = bodyStart;
  for (unsigned index = 0; index < threadCount && chunkBegin < bodyEnd; ++index) {
    std::size_t chunkEnd = bodyEnd;
    if (index + 1 < threadCount) {
      chunkEnd = std::min(chunkEnd, bodyStart + bodySize * (index + 1) / threadCount);
    }
    if (chunkEnd < bodyEnd) {
      chunkEnd = std::min(bodyEnd, file.nextLineStart(std::max(chunkEnd, chunkBegin)));
    }
    if (chunkEnd > chunkBegin) {
      chunks.push_back({chunkBegin, chunkEnd, 0, 0, {}});
    }
    chunkBegin = chunkEnd;
  }

  // Each chunk reads its own bytes through its own descriptor (so the kernel
  // sees one sequential stream per thread and reads ahead for each).
  auto runOnChunks = [&](auto &&work) {
    parallelFor(pool, chunks.size(), [&](std::size_t index) {
      const InputFile chunkFile(filePath);
      work(chunkFile, chunks[index]);
    });
  };

  // Pass 1: count rows per chunk so each chunk knows where its rows go.
  runOnChunks([](const InputFile &chunkFile, Chunk &chunk) {
    forEachLines(chunkFile, chunk.begin, chunk.end, false, [&](const char *begin, const char *end) {
      chunk.rowCount += countRows(begin, end);
    });
  });
  std::size_t rowCount = 0;
  for (Chunk &chunk : chunks) {
    chunk.firstRow = rowCount;
    rowCount += chunk.rowCount;
  }
  if (rowCount == 0) {
    throw std::runtime_error("Dataset has no rows: " + filePath);
  }
  if (rowCount > 0xFFFFFFFFull) {
    throw std::runtime_error("Datasets are limited to 2^32 - 1 rows");
  }

  // Pass 2: parse straight into the column-major arrays, and drop the text
  // from the page cache once parsed. Pass 1 read it from disk and pass 2 reads
  // it from the cache, but kept to the end the cache is as large as the file:
  // with one thread, SOREL's 136 GB of text and 121 GB of values fill a
  // 256 GB NUMA node and can push part of the values to the other socket.
  // Dropped as it goes, the cache shrinks while the values grow.
  dataset.rowCount = rowCount;
  dataset.values.resize(featureColumns * rowCount);
  dataset.labels.resize(rowCount);
  runOnChunks([&](const InputFile &chunkFile, Chunk &chunk) {
    std::size_t row = chunk.firstRow;
    forEachLines(chunkFile, chunk.begin, chunk.end, true, [&](const char *begin, const char *end) {
      parseLines(begin, end, chunk, row, columnCount, skipFirstColumn, rowCount,
                 dataset.values.data(), dataset.labels.data());
    });
  });

  // Merge chunk-local label ids into global ids ordered by label text.
  std::vector<std::string> names;
  for (const Chunk &chunk : chunks) {
    names.insert(names.end(), chunk.labelNames.begin(), chunk.labelNames.end());
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  dataset.classNames = names;

  std::unordered_map<std::string_view, std::uint16_t> globalId;
  for (std::size_t id = 0; id < dataset.classNames.size(); ++id) {
    globalId[dataset.classNames[id]] = static_cast<std::uint16_t>(id);
  }
  parallelFor(pool, chunks.size(), [&](std::size_t index) {
    const Chunk &chunk = chunks[index];
    std::vector<std::uint16_t> remap;
    for (std::string_view name : chunk.labelNames) {
      remap.push_back(globalId.at(name));
    }
    for (std::size_t row = chunk.firstRow; row < chunk.firstRow + chunk.rowCount; ++row) {
      dataset.labels[row] = remap[dataset.labels[row]];
    }
  });

  return dataset;
}

// A binary dataset's names from its meta.json, exactly as loadCsv reads them
// from the dataset's train.csv, so that both inputs give the same tree:
// csv_features / csv_classes when train.csv is a link to a source with names
// of its own, else features / classes. A train.csv without its own names is
// written by Arrow, which quotes every name in the header (not the labels),
// and loadCsv keeps the quotes: the features are then "f0", "f1", ...
struct BinaryNames {
  std::vector<std::string> features;
  std::vector<std::string> classes; // class index in the .y.i32 file -> label text
};

BinaryNames readBinaryNames(const std::string &metaPath) {
  std::ifstream input(metaPath, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Could not open " + metaPath +
                             " (a .f32 dataset needs the meta.json next to it)");
  }
  const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  Json meta;
  try {
    meta = parseJson(text);
  } catch (const std::runtime_error &error) {
    throw std::runtime_error(metaPath + ": " + error.what());
  }
  auto names = [&](const char *csvKey, const char *key) {
    if (meta.find(csvKey)) {
      key = csvKey;
    }
    const Json *list = meta.find(key);
    const std::string error = metaPath + ": \"" + key + "\" must be a list of names";
    if (!list || list->type != Json::Type::Array || list->items.empty()) {
      throw std::runtime_error(error);
    }
    std::vector<std::string> out;
    for (const Json &item : list->items) {
      if (item.type != Json::Type::String) {
        throw std::runtime_error(error);
      }
      out.push_back(item.text);
    }
    return out;
  };
  BinaryNames binary{names("csv_features", "features"), names("csv_classes", "classes")};
  if (!meta.find("csv_features")) {
    for (std::string &name : binary.features) {
      name = '"' + name + '"';
    }
  }
  return binary;
}

// A buffer straight from mmap, not from the heap: freeing a heap block of a
// few MiB would raise glibc's mmap threshold, and the training's later
// allocations would then stay on the heap (see forEachLines).
class MappedBuffer {
public:
  explicit MappedBuffer(std::size_t bytes) : bytes_(bytes) {
    data_ = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data_ == MAP_FAILED) {
      throw std::bad_alloc();
    }
  }
  ~MappedBuffer() { ::munmap(data_, bytes_); }
  MappedBuffer(const MappedBuffer &) = delete;
  MappedBuffer &operator=(const MappedBuffer &) = delete;

  char *data() const { return static_cast<char *>(data_); }

private:
  void *data_ = nullptr;
  std::size_t bytes_ = 0;
};

// Exactly `length` bytes from `offset`, or an error naming the file.
void readExactly(const InputFile &file, const std::string &path, std::size_t offset, char *out,
                 std::size_t length) {
  if (file.read(offset, out, length) != length) {
    throw std::runtime_error("Dataset file changed while it was read: " + path);
  }
}

// Copy `count` rows of row-major `rows` (`featureCount` floats each) into the
// column-major `values` from row `firstRow` on. In tiles of 64 rows: a tile's
// source rows stay in L1/L2 while each column receives 64 values, whole cache
// lines, in a run.
void scatterRows(const float *rows, std::size_t count, std::size_t featureCount,
                 std::size_t firstRow, std::size_t rowCount, float *values) {
  constexpr std::size_t kTile = 64;
  for (std::size_t tile = 0; tile < count; tile += kTile) {
    const std::size_t tileRows = std::min(kTile, count - tile);
    const float *source = rows + tile * featureCount;
    for (std::size_t feature = 0; feature < featureCount; ++feature) {
      float *target = values + feature * rowCount + firstRow + tile;
      for (std::size_t row = 0; row < tileRows; ++row) {
        target[row] = source[row * featureCount + feature];
      }
    }
  }
}

// A dataset as bench/tools/prepare.py writes it: `path` (X.f32) holds the features,
// row-major little-endian float32; X.y.i32 the class index of each row,
// little-endian int32; X.meta.json, or else meta.json in the same folder, the
// names (several datasets may share a folder, each with its own X.meta.json).
// Gives exactly what loadCsv gives on the CSV of the same float32 values and
// labels.
Dataset loadBinary(const std::string &path, ThreadPool *pool, std::size_t maxRows) {
  static_assert(std::endian::native == std::endian::little,
                "the .f32 / .y.i32 files are little-endian");
  const std::string stem = path.substr(0, path.size() - 4); // without ".f32"
  const std::string labelPath = stem + ".y.i32";
  const std::size_t slash = path.rfind('/');
  const std::string ownMeta = stem + ".meta.json";
  const std::string metaPath =
      std::ifstream(ownMeta).good()
          ? ownMeta
          : (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "meta.json";

  BinaryNames names = readBinaryNames(metaPath);
  const std::size_t featureCount = names.features.size();
  const std::size_t rowBytes = featureCount * sizeof(float);
  if (names.classes.size() > 65535) {
    throw std::runtime_error("Too many distinct class labels");
  }

  std::size_t fileRows = 0;
  {
    const InputFile valueFile(path);
    const InputFile labelFile(labelPath);
    if (valueFile.size() % rowBytes != 0) {
      throw std::runtime_error(path + ": " + std::to_string(valueFile.size()) +
                               " bytes is not a whole number of rows of " +
                               std::to_string(featureCount) + " float32 features (" + metaPath +
                               ")");
    }
    fileRows = valueFile.size() / rowBytes;
    if (labelFile.size() != fileRows * sizeof(std::int32_t)) {
      throw std::runtime_error(labelPath + " has " +
                               std::to_string(labelFile.size() / sizeof(std::int32_t)) +
                               " labels, " + path + " " + std::to_string(fileRows) + " rows");
    }
  }
  if (maxRows > fileRows) {
    throw std::runtime_error("--rows " + std::to_string(maxRows) + ": " + path + " has only " +
                             std::to_string(fileRows) + " rows");
  }
  const std::size_t rowCount = maxRows > 0 ? maxRows : fileRows;
  if (rowCount > 0xFFFFFFFFull) {
    throw std::runtime_error("Datasets are limited to 2^32 - 1 rows");
  }

  Dataset dataset;
  dataset.featureNames = std::move(names.features);
  dataset.rowCount = rowCount;
  dataset.values.resize(featureCount * rowCount);
  dataset.labels.resize(rowCount);

  // One contiguous range of rows per thread, read through its own
  // descriptors (one sequential stream per thread for the kernel's
  // read-ahead) in blocks of about 4 MiB, scattered into the columns and
  // dropped from the page cache: as for the CSV, the process never holds a
  // copy of the file, and the cache does not grow next to the values.
  constexpr std::size_t kBlockBytes = std::size_t{4} << 20;
  constexpr std::size_t kForgetBytes = std::size_t{64} << 20;
  const std::size_t blockRows = std::max<std::size_t>(1, kBlockBytes / rowBytes);
  const std::size_t classCount = names.classes.size();
  const unsigned threadCount = pool ? pool->workerCount() + 1 : 1;
  const std::size_t chunkCount = std::min<std::size_t>(threadCount, rowCount);
  std::vector<std::vector<std::uint8_t>> present(chunkCount); // class indices seen, per chunk
  parallelFor(pool, chunkCount, [&](std::size_t chunk) {
    const std::size_t first = rowCount * chunk / chunkCount;
    const std::size_t last = rowCount * (chunk + 1) / chunkCount;
    const InputFile valueFile(path);
    const InputFile labelFile(labelPath);
    const MappedBuffer buffer(blockRows * (rowBytes + sizeof(std::int32_t)));
    float *rows = reinterpret_cast<float *>(buffer.data());
    std::int32_t *labels = reinterpret_cast<std::int32_t *>(buffer.data() + blockRows * rowBytes);
    std::vector<std::uint8_t> &seen = present[chunk];
    seen.assign(classCount, 0);
    std::size_t forgotten = first; // the page cache holds none of the rows before this
    for (std::size_t row = first; row < last;) {
      const std::size_t count = std::min(blockRows, last - row);
      readExactly(valueFile, path, row * rowBytes, buffer.data(), count * rowBytes);
      readExactly(labelFile, labelPath, row * sizeof(std::int32_t),
                  reinterpret_cast<char *>(labels), count * sizeof(std::int32_t));
      // The CSV loader rejects NaN (no split could place it) and infinities (the
      // midpoint next to one is no threshold: x <= inf holds for every row); so
      // does this one.
      bool anyBad = false;
      for (std::size_t index = 0; index < count * featureCount; ++index) {
        anyBad |= !std::isfinite(rows[index]);
      }
      if (anyBad) {
        const float *bad = std::find_if(rows, rows + count * featureCount,
                                        [](float value) { return !std::isfinite(value); });
        const std::size_t index = static_cast<std::size_t>(bad - rows);
        throw std::runtime_error(path + (std::isnan(*bad) ? ": NaN" : ": infinite value") +
                                 " in row " +
                                 std::to_string(row + index / featureCount) + ", feature " +
                                 std::to_string(index % featureCount));
      }
      scatterRows(rows, count, featureCount, row, rowCount, dataset.values.data());
      for (std::size_t index = 0; index < count; ++index) {
        const std::int32_t label = labels[index];
        if (label < 0 || static_cast<std::size_t>(label) >= classCount) {
          throw std::runtime_error(labelPath + ": class index " + std::to_string(label) +
                                   " in row " + std::to_string(row + index) + ", but " +
                                   metaPath + " lists " + std::to_string(classCount) +
                                   " classes");
        }
        seen[static_cast<std::size_t>(label)] = 1;
        dataset.labels[row + index] = static_cast<std::uint16_t>(label);
      }
      row += count;
      if ((row - forgotten) * rowBytes >= kForgetBytes || row == last) {
        valueFile.forget(forgotten * rowBytes, (row - forgotten) * rowBytes);
        labelFile.forget(forgotten * sizeof(std::int32_t),
                         (row - forgotten) * sizeof(std::int32_t));
        forgotten = row;
      }
    }
  });

  // Class ids as loadCsv numbers them: the label texts of the loaded rows in
  // text order ("c10" before "c2"), so a class absent from the rows (--rows)
  // has no id, and two indices with the same text share one.
  std::vector<std::string> classNames;
  for (std::size_t index = 0; index < classCount; ++index) {
    for (const std::vector<std::uint8_t> &seen : present) {
      if (seen[index]) {
        classNames.push_back(names.classes[index]);
        break;
      }
    }
  }
  std::sort(classNames.begin(), classNames.end());
  classNames.erase(std::unique(classNames.begin(), classNames.end()), classNames.end());
  std::vector<std::uint16_t> idOf(classCount, 0);
  for (std::size_t index = 0; index < classCount; ++index) {
    idOf[index] = static_cast<std::uint16_t>(
        std::lower_bound(classNames.begin(), classNames.end(), names.classes[index]) -
        classNames.begin());
  }
  dataset.classNames = std::move(classNames);
  parallelFor(pool, chunkCount, [&](std::size_t chunk) {
    const std::size_t first = rowCount * chunk / chunkCount;
    const std::size_t last = rowCount * (chunk + 1) / chunkCount;
    for (std::size_t row = first; row < last; ++row) {
      dataset.labels[row] = idOf[dataset.labels[row]];
    }
  });
  return dataset;
}

} // namespace

Dataset loadDataset(const std::string &filePath, ThreadPool *pool, std::size_t maxRows) {
  constexpr std::string_view kBinary = ".f32";
  if (filePath.size() > kBinary.size() &&
      std::string_view(filePath).substr(filePath.size() - kBinary.size()) == kBinary) {
    return loadBinary(filePath, pool, maxRows);
  }
  return loadCsv(filePath, pool, maxRows);
}

namespace {

// Copy the given rows (in order) into a new dataset with the same schema.
Dataset selectRows(const Dataset &dataset, const std::vector<std::uint32_t> &rows,
                   ThreadPool *pool) {
  Dataset subset;
  subset.featureNames = dataset.featureNames;
  subset.classNames = dataset.classNames;
  subset.rowCount = rows.size();
  subset.values.resize(dataset.featureCount() * rows.size());
  subset.labels.resize(rows.size());
  parallelFor(pool, dataset.featureCount(), [&](std::size_t feature) {
    const float *source = dataset.column(feature);
    float *target = subset.values.data() + feature * rows.size();
    for (std::size_t index = 0; index < rows.size(); ++index) {
      target[index] = source[rows[index]];
    }
  });
  for (std::size_t index = 0; index < rows.size(); ++index) {
    subset.labels[index] = dataset.labels[rows[index]];
  }
  return subset;
}

// Count the classes of rows [begin, end) (`label(index)`) and write them to
// `counts` once. The counting happens in a local histogram, with few classes
// four interleaved ones: `++counts[label]` through memory waits for the
// previous row's store whenever the labels repeat, and the chunks' counters
// next to each other (8 bytes each for 2 classes) shared cache lines between
// threads. At 1G rows (CUDA root) that took 0.96 / 1.21 s on one thread of
// an H100 / A100 server and 0.45 / 1.97 s on four, now 0.35 / 0.50 s and
// 0.10 / 0.13 s.
template <typename Label>
void countLabels(std::size_t begin, std::size_t end, std::size_t classes, Label label,
                 std::uint32_t *counts) {
  constexpr std::size_t kLanes = 4;
  constexpr std::size_t kMaxClasses = 16;
  if (classes > kMaxClasses) {
    std::vector<std::uint32_t> local(classes, 0);
    for (std::size_t index = begin; index < end; ++index) {
      ++local[label(index)];
    }
    std::copy(local.begin(), local.end(), counts);
    return;
  }
  std::array<std::uint32_t, kLanes * kMaxClasses> local{};
  std::size_t index = begin;
  for (; index + kLanes <= end; index += kLanes) {
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
      ++local[lane * kMaxClasses + label(index + lane)];
    }
  }
  for (; index < end; ++index) {
    ++local[label(index)];
  }
  for (std::size_t k = 0; k < classes; ++k) {
    std::uint32_t sum = 0;
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
      sum += local[lane * kMaxClasses + k];
    }
    counts[k] = sum;
  }
}

} // namespace

std::vector<std::uint32_t> countClasses(const Dataset &dataset, ThreadPool *pool) {
  const std::size_t classes = dataset.classCount();
  const std::size_t count = dataset.rowCount;
  constexpr std::size_t kChunk = std::size_t{1} << 20;
  const std::size_t chunks = (count + kChunk - 1) / kChunk;
  std::vector<std::uint32_t> perChunk(chunks * classes, 0);
  parallelFor(pool, chunks, [&](std::size_t chunk) {
    const std::size_t begin = chunk * kChunk;
    const std::size_t end = std::min(count, begin + kChunk);
    std::uint32_t *counts = perChunk.data() + chunk * classes;
    countLabels(begin, end, classes, [&](std::size_t index) { return dataset.labels[index]; },
                counts);
  });
  std::vector<std::uint32_t> total(classes, 0);
  for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
    for (std::size_t k = 0; k < classes; ++k) {
      total[k] += perChunk[chunk * classes + k];
    }
  }
  return total;
}

DistinctValues distinctValues(const Dataset &dataset) {
  DistinctValues distinct;
  distinct.offsets.assign(1, 0);
  for (std::size_t feature = 0; feature < dataset.featureCount(); ++feature) {
    const float *column = dataset.column(feature);
    std::vector<float> sorted(column, column + dataset.rowCount);
    for (float &value : sorted) {
      value += 0.0f; // -0.0 becomes 0.0: one value, as in the presorts
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    distinct.values.insert(distinct.values.end(), sorted.begin(), sorted.end());
    distinct.offsets.push_back(distinct.values.size());
  }
  return distinct;
}

void splitHoldout(const Dataset &dataset, double testFraction, std::uint64_t seed,
                  Dataset &train, Dataset &test, ThreadPool *pool) {
  std::vector<std::uint32_t> order(dataset.rowCount);
  std::iota(order.begin(), order.end(), 0u);
  // The seed's two halves and a 1 (which keeps the splits of earlier versions).
  std::seed_seq seeds{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                      1u};
  std::mt19937_64 random(seeds);
  std::shuffle(order.begin(), order.end(), random);

  const std::size_t testRows =
      static_cast<std::size_t>(std::llround(testFraction * static_cast<double>(order.size())));
  // Both parts keep the original row order (nicer for debugging, and the
  // reads in selectRows stay sequential).
  std::vector<std::uint8_t> inTest(order.size(), 0);
  for (std::size_t index = 0; index < testRows; ++index) {
    inTest[order[index]] = 1;
  }
  std::vector<std::uint32_t> testIndex;
  std::vector<std::uint32_t> trainIndex;
  testIndex.reserve(testRows);
  trainIndex.reserve(order.size() - testRows);
  for (std::uint32_t row = 0; row < order.size(); ++row) {
    (inTest[row] ? testIndex : trainIndex).push_back(row);
  }
  train = selectRows(dataset, trainIndex, pool);
  test = selectRows(dataset, testIndex, pool);
}

std::size_t matchTrainingSchema(const Dataset &train, Dataset &test) {
  if (test.featureNames != train.featureNames) {
    throw std::runtime_error("The test set's columns differ from the training set's: both need "
                             "the same header (features in the same order, label last)");
  }
  std::vector<std::string> names = train.classNames;
  std::vector<std::uint16_t> idOf(test.classNames.size());
  std::size_t unseenClasses = 0;
  for (std::size_t id = 0; id < test.classNames.size(); ++id) {
    const auto found = std::find(train.classNames.begin(), train.classNames.end(),
                                 test.classNames[id]);
    if (found == train.classNames.end()) {
      if (names.size() >= 65535) {
        throw std::runtime_error("Too many distinct class labels");
      }
      ++unseenClasses;
      names.push_back(test.classNames[id]);
      idOf[id] = static_cast<std::uint16_t>(names.size() - 1);
    } else {
      idOf[id] = static_cast<std::uint16_t>(found - train.classNames.begin());
    }
  }
  std::size_t unseenRows = 0;
  for (std::uint16_t &label : test.labels) {
    label = idOf[label];
    unseenRows += label >= train.classCount();
  }
  test.classNames = std::move(names);
  return unseenClasses > 0 ? unseenRows : 0;
}

void splitTail(const Dataset &dataset, std::size_t testRows, Dataset &train, Dataset &test,
               ThreadPool *pool) {
  if (testRows >= dataset.rowCount) {
    throw std::runtime_error("--test-last " + std::to_string(testRows) + ": the file has only " +
                             std::to_string(dataset.rowCount) + " rows");
  }
  const std::size_t trainRows = dataset.rowCount - testRows;
  std::vector<std::uint32_t> trainIndex(trainRows);
  std::vector<std::uint32_t> testIndex(testRows);
  std::iota(trainIndex.begin(), trainIndex.end(), 0u);
  std::iota(testIndex.begin(), testIndex.end(), static_cast<std::uint32_t>(trainRows));
  train = selectRows(dataset, trainIndex, pool);
  test = selectRows(dataset, testIndex, pool);
}

void releaseValues(Dataset &dataset, std::size_t first, std::size_t last) {
  constexpr std::uintptr_t kPage = 4096;
  std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(dataset.values.data() + first);
  std::uintptr_t end = reinterpret_cast<std::uintptr_t>(dataset.values.data() + last);
  begin = (begin + kPage - 1) / kPage * kPage;
  end = end / kPage * kPage;
  if (end > begin) {
    madvise(reinterpret_cast<void *>(begin), end - begin, MADV_DONTNEED);
  }
}

} // namespace dt
