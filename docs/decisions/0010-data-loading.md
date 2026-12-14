# 0010. Loading data for training

Date: 2026-12-13. Status: proposed.

## Context

Training a model is a loop over batches: read rows from files, shuffle them, put a batch of them into tensors, run a
step, repeat. If the loop that feeds the batches is slower than the step, the processor (or later the accelerator)
waits. PyTorch splits this into a `Dataset` (`len` and `get(i)`) and a `DataLoader` (batching, shuffling, worker
processes, collation). Lightning AI's `litdata` adds an optimized file format: a dataset is written once into chunk
files of about 64 MB with an index, read back by memory mapping or by streaming from object storage, and shuffled in
two levels (chunk order, then rows within the chunks held in memory) so reads stay sequential.

Other tools show the same few ideas:

- **NumPy `memmap`.** A file of raw fixed-size elements is mapped into memory with `mmap`, and an array is a view of
  the mapping. Nothing is read until a page is touched; the operating system reads pages in on first use and keeps
  them in its page cache, shared by every process that maps the same file. Data larger than memory works, because
  clean pages can be dropped and read again.
- **Apache Arrow IPC (Feather).** Columnar: each column is one contiguous buffer, aligned to 64 bytes, with an array
  of offsets for variable-length values such as strings. A reader maps the file and every column is a view, with no
  parsing and no copy.
- **Parquet.** Columnar too, but compressed and encoded per page, so it must be decoded and cannot be used in place.
  Good for storage and exchange, not for random access during training.
- **WebDataset.** Samples stored in tar shards read from start to end; shuffling is by shard order plus a buffer of a
  few thousand samples. Fast on network storage, but only approximately shuffled.
- **CSV.** The common input. Text, so every value has to be parsed, and the cost of parsing numbers is most of the
  cost of reading it.

Neuralese has what this needs underneath: buffered files and `bytes` (`std.io`), threads (`spawn`, `join`, channels),
and `Tensor<D>` (record 0008). This record decides the dataset file format, the reader for CSV, and the loader that
turns rows into batches of tensors.

## Decision

### Three pieces

```
import std.data

data.convert_csv("train.csv", "train.nld")?            # once: text to a binary columnar file
let ds = data.open("train.nld")?                       # memory-mapped, reads nothing yet
print(ds.rows(), ds.columns())                         # 60000 ["pixels", "label"]

var o = data.options()                                 # defaults, then change what is needed
o.shuffle = true
o.seed = 42
let loader = data.loader(ds, 256, o)?
for epoch in 0..10 {
    loader.start(epoch)
    for i in 0..loader.batches() {
        let b = loader.batch(i)?
        let x: Tensor<f32> = b.f32("pixels")?          # shape [256, 784]
        let y: Tensor<i64> = b.i64("label")?           # shape [256]
        ...
    }
}
```

1. `std.data` reads CSV into a `Table` of typed columns, and writes a table to the binary format.
2. The binary format, `.nld`, is opened by memory mapping. A `Dataset` is one `.nld` file or a directory of them
   (shards), seen as one table.
3. A `Loader` makes batches from a dataset: shuffled with a seed, gathered by worker threads ahead of the loop, each
   column of a batch delivered as a tensor.

### Typed columns

A column has a name, an element type and a shape per row. Element types are the tensor element types of record 0008
(`f64 f32 i64 i32` first; `f16 bf16 i8 u8` and the rest as the tensor type gains them), plus `str` and `bytes` for
variable-length values. The shape per row is fixed for a column: `[]` for one number per row, `[784]` for a flattened
image, `[3, 32, 32]` for an image with channels. A batch of `n` rows of a column shaped `[3, 32, 32]` is a tensor
shaped `[n, 3, 32, 32]`. Because `Tensor<D>` has the element type in its static type and a file's column types are
known only when it is read, a batch column is taken with the method for its type (`b.f32("x")`), which returns an
error naming the column's actual type when they differ.

### The binary format: `.nld`

```
offset 0      header: magic "NLDATA\0\1", format version, row count, column count, header length, checksum
              column table: per column its name, element type, rank and shape per row, data offset and length,
              and for variable-length columns the offset of its offsets array
              (all integers little-endian)
aligned 4096  column 0 data
aligned 4096  column 1 data
...
```

- **Columnar.** Each column is one contiguous array, row after row: row `r` of a fixed-size column is at
  `data + r * row_bytes`. A variable-length column (`str`, `bytes`) is an array of `rows + 1` 64-bit offsets and
  one data buffer, as in Arrow, so row `r` is `data[off[r] .. off[r + 1]]`.
- **Aligned.** Every column starts on a 4096-byte boundary: on a page, so the reader can give the operating system
  hints for one column without touching another, and on a 64-byte boundary as tensor storage needs (record 0008).
- **Uncompressed.** Values are stored as they will be used, so a row can be read in place with no decoding. Files
  are larger than Parquet; compression is a property of storage, not of the training loop. A compressed form for
  moving datasets over networks can come later as a separate container.
- **Checked.** The header carries a checksum of the header and column table. Opening a file checks the magic, the
  version, the checksum, and that every column's offset and length fall inside the file, so a truncated or
  corrupted file is an error when it is opened, never a read past the end of the mapping later.
- **Written once.** `.nld` files are not updated in place. Writing goes to a temporary name and is renamed at the
  end, so a reader never sees half a file.

### Shards

A large dataset is a directory of `.nld` files with the same columns, plus `dataset.json` listing the shards in
order with their row counts. `data.open(dir)` maps every shard and numbers the rows across them: global row `g` is
found by a binary search over the shards' starting rows. Shards keep each file a manageable size (the writer starts a
new shard after a set number of bytes, 256 MB by default), let datasets be written in parallel, and give the loader
a unit for shard-level shuffling. A single file is the same as a directory with one shard.

### Memory mapping

- `open` maps each file once with `mmap(PROT_READ, MAP_SHARED)` and reads nothing. Pages come in on first touch and
  stay in the operating system's page cache, where they are shared with every other process reading the same file
  and kept across runs of the program while memory allows. A dataset larger than memory works: pages that have not
  been used for a while are dropped and read again when needed. They do not count toward the program's own memory,
  and they are never written, so dropping them costs nothing.
- One mapping is shared by every worker thread. It is read-only, so threads read it at the same time with no locks.
  The mapping and the shard table belong to the dataset, which is reference-counted; a loader holds the dataset, and
  the mapping is unmapped when the last holder lets go.
- Hints: a loader reading in order calls `madvise(MADV_SEQUENTIAL)` on the columns it uses, so the kernel reads ahead
  in large pieces. (Amended after measuring, see `docs/performance.md`: `MADV_RANDOM` made a cold shuffled epoch
  13 times slower, and `MADV_WILLNEED` filled under 1 percent of the pages it named. A shuffling loader keeps normal
  read-ahead instead, and a reader thread of its own reads the file ahead when it fits in half the free memory, or the
  next groups of files under `shard_shuffle`.)
- Only the columns a loader is asked for are touched; a model that uses two of fifty columns reads two.
- Mapping is the default, not a settled winner. Its weak case is random access to pages that are not cached yet:
  each first touch stalls the thread on one small read, and network file systems handle that badly. So the reader
  also has a second mode, `io: "read"`, which maps nothing: workers read with `pread` into their own buffers, in
  large pieces (whole runs of rows for in-order loading, one range per row or per run of nearby rows when
  shuffling), several requests ahead of the loop. Both modes sit behind the same `Dataset` and `Loader`, so a
  program changes one option. The benchmarks in stage 3 measure both on the same files: in order and shuffled,
  with the page cache warm and cold (dropped between runs where the machine allows it), and on a file that fits in
  memory and one larger than free memory. The default for each case is whatever those numbers show, and the results
  go in `docs/performance.md`.
- The format and the reader assume a little-endian machine, which covers every target Neuralese builds for today.
  Opening an `.nld` file on a big-endian machine is an error rather than a slow conversion.

### Zero copy, and when a copy is made

- `ds.column("x")` gives the whole column as one tensor. A shuffled batch is rows from all over the file, so it is
  gathered: copied row by row into a new contiguous tensor, as PyTorch's collation does. An unshuffled batch of
  fixed-size rows is one contiguous range of the mapping.
- A tensor that views the mapping directly, with no copy, needs a tensor storage that does not own its memory: one
  whose release lets go of the dataset instead of freeing the data. Record 0008's storage always owns its data.
  The first version copies (one `memcpy` per contiguous range, done by the workers ahead of the loop), and the
  data loading code asks the tensor runtime for an external-storage kind; with it, `ds.column` and unshuffled
  batches become views of the mapping. Views of a mapping are read-only: writing through one is an error.

### CSV

- `data.read_csv(path)` returns a `Table`; `data.read_csv_with(path, schema)` takes the column types instead of
  guessing them. Without a schema, a column is `i64` if every value in it parses as an integer, `f64` if every value
  parses as a number, and `str` otherwise, decided over the whole file. Empty fields are missing values: a missing
  number is an error unless the schema gives a fill value, and a missing string is `""`.
- The format is RFC 4180: comma-separated (another one-byte separator can be given), double-quoted fields that may
  hold separators, newlines and doubled quotes, `\n` or `\r\n` line ends, the first line as the header.
- The file is memory-mapped and split into pieces at line ends, and the pieces are parsed by worker threads in
  parallel. A piece boundary is only safe outside quotes, so the splitter counts quotes from the start of the file;
  this pass runs at the speed of memory.
- Numbers are parsed exactly: an integer that does not fit in 64 bits is an error, and a decimal number is rounded
  to the nearest `f64`, the same value `float("...")` gives. The fast path handles the common case (up to 19 digits
  and a small exponent, where the result is one exact multiplication or division) and falls back to the C library's
  correctly rounded parser for the rest.
- Errors name the file, the line and the column: `train.csv line 1042, column "age": "4x" is not a number`.
- `data.convert_csv(src, dst)` reads a CSV and writes it as `.nld` (or as shards, for a directory destination).

### The loader

- `data.loader(ds, batch_size, options)` with options `shuffle` (default `false`), `seed`, `workers` (default:
  the number of processors, at most 8), `prefetch` (batches gathered ahead, default `2 * workers`), `drop_last`
  (drop a short final batch), `columns` (default: all) and `shard_shuffle` (below).
- `loader.start(epoch)` begins an epoch. The order of rows for an epoch depends only on the seed and the epoch
  number: a Fisher-Yates permutation of all rows driven by a counter-based generator seeded from both. It does not
  depend on the number of workers or on timing, so a run can be repeated exactly and resumed from any epoch.
- `loader.batches()` is the number of batches in an epoch; `loader.batch(i)` gives batch `i`. Batch `i` is always
  rows `i * batch_size` up to `(i + 1) * batch_size` of the epoch's order. Batches are meant to be taken in order;
  the workers are already gathering the next `prefetch` of them. Taking one out of order works and is gathered on
  the calling thread.
- **Workers.** Gathering is copying bytes from the mapping into batch buffers, so the workers are threads of the
  data runtime written in C, not language threads: they share the read-only mapping and need nothing copied into
  them. There is a ring of `prefetch` slots; each worker takes the next batch number with an atomic counter, gathers
  its rows into that slot's buffers, and marks it ready. `loader.batch(i)` waits until slot `i` is ready, wraps its
  buffers as tensors and hands the slot back for batch `i + prefetch`. Batches come out in order whatever order the
  workers finish in.
- **Shard shuffling.** For datasets much larger than memory, a full permutation reads pages from everywhere and
  defeats the page cache. With `shard_shuffle: n`, an epoch shuffles the order of the shards, then takes them `n` at a
  time and shuffles rows within each group of `n` shards, the way `litdata` shuffles chunks. Each group is read once
  and stays in the page cache while it is used. This is an approximate shuffle, like WebDataset's buffer, and it is
  off unless asked for.
- **Custom datasets.** A `Dataset` trait (`fn len(self) -> int`, `fn get(self, i: int, out: Batch)`) lets a program
  build rows itself, from images on disk or generated data. Those run on language threads (`spawn`), with the
  copying rules of threads. It comes after the file-based loader.

### Memory use

A loader holds `prefetch` batches: `prefetch * batch_size * row_bytes` for the columns asked for, plus one `i64`
per row for the epoch's permutation (8 MB for a million rows). The mapping's pages are the operating system's page
cache, not the program's memory, and are dropped under memory pressure. Reading a CSV holds the parsed table in
memory (the typed columns, about the size of the binary file), which is why large CSVs are converted once and then
opened as `.nld`.

### Stages

1. CSV reader into typed columns, the `.nld` writer, and the reader in both modes (mapped and `pread`), single
   files and shards.
2. The loader: batches into tensors, seeded shuffling, worker threads, prefetch.
3. Benchmarks on the same data and machine: reading CSV against Python's `csv` module and pandas `read_csv`; a
   training-style epoch (shuffled batches of 256 from a dataset of a million rows) against the PyTorch `DataLoader`
   over a `TensorDataset` and over a NumPy `memmap`, with 0 and 4 workers; and the mapped and `pread` modes against
   each other, in order and shuffled, warm and cold, fitting in memory and not.
4. Zero-copy views once tensors have external storage; the custom `Dataset` trait; more element types as tensors
   gain them.
5. Later: reading from object storage in chunks (the `litdata` streaming model: download chunks ahead of use into a
   local cache of bounded size), and moving batches to accelerators when GPU work starts.

## Options considered

- **Arrow IPC as the file format.** It has the same layout ideas and existing readers in many languages. Reading it
  fully means supporting its flatbuffer metadata, dictionary and nested types, and several buffer layouts, most of
  which a training loop never uses. `.nld` keeps the parts that matter here (columnar, aligned, in-place), and a
  converter from Arrow and Parquet can be added later without changing the loader.
- **Rows instead of columns** (one record after another, like `litdata` chunks or WebDataset samples). Reading one
  whole sample is one range instead of one per column, which suits large samples such as images. Columns win for
  tabular data and when only some fields are used, and an image column with a fixed shape per row is still one
  contiguous range per row. Variable-size samples (raw encoded images) can be a `bytes` column.
- **Only reading with `pread`, or only mapping.** Reading into the program's own buffers works the same on every
  file system and does well on cold and network storage, but costs a copy into those buffers and duplicates the page
  cache when data is warm. Mapping is what NumPy, Arrow and `litdata` use locally and costs nothing on warm data, but
  stalls on cold random reads. Neither wins every case, so both are built and measured (see Memory mapping).
- **Worker processes, as PyTorch does.** PyTorch needs processes because of Python's global lock. Neuralese has no
  such lock, so threads that share one mapping avoid sending every batch between processes.

## Consequences

- A new standard library module, `std.data`, over a new runtime header, `nls_data.h`, pasted in only when a program
  uses it. Programs that do not load data compile as before.
- The loader depends on `Tensor<D>` (record 0008) and returns tensors; the CSV reader and the file format do not.
- Batches are copies until tensors can hold external storage; that change is asked of the tensor runtime and does not
  change the loader's interface.
- The `.nld` format is versioned from its first file, so it can change later without misreading old files.
