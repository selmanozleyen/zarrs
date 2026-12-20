//! Spike (2026-12-20): read a selection of uncompressed chunks three ways.
//!
//! - `whole`: read the chunk's whole encoded extent and copy the selection out (zarrs-python #49).
//! - `partial`: zarrs' partial decoder (the bytes codec reads one range per contiguous run).
//! - `gap=N`: the partial decoder over `CoalescingStorageAdapter` with a max gap of N bytes.
//!
//! Usage: `spike_uncompressed_partial <dir> [reps] [cold|check]`. `cold` evicts the page cache before
//! each pass: `sudo -n purge` on macOS; on Linux `sync; echo 3 > /proc/sys/vm/drop_caches` (directly
//! as root, else through `sudo -n`), falling back to `posix_fadvise(POSIX_FADV_DONTNEED)` on every
//! file under `<dir>`. `check` times a read of every file under `<dir>` warm, then right after an
//! eviction, and exits. Prints one TSV line per (layout, selection, method, rep).
#![allow(missing_docs, clippy::cast_possible_truncation, clippy::too_many_lines)]

use std::sync::Arc;
use std::time::Instant;

use zarrs::array::{Array, ArrayBuilder, ArraySubset, data_type};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::storage_adapter::coalescing::CoalescingStorageAdapter;
use zarrs::storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
use zarrs::storage::{SyncReadableStorageTraits as ReadableStorageTraits, StoreKey};
use zarrs::array::Resources;

const ROWS: u64 = 8192;
const COLS: u64 = 2048;
const INNER: u64 = 128; // rows per inner chunk: 128 x 2048 f32 = 1 MiB, 8 KiB per row
const SHARD: u64 = 1024;

type Metrics = PerformanceMetricsStorageAdapter<FilesystemStore>;

fn seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
        | 1
}

/// Rows of one inner chunk a selection reads, drawn fresh for each pass (no fixed seed).
fn rows(selection: &str, state: &mut u64) -> Vec<u64> {
    match selection {
        "elem" | "row" => vec![5],
        "rows::8" => (0..INNER).step_by(8).collect(),
        "rows::2" => (0..INNER).step_by(2).collect(),
        "rand16" => {
            let mut picked = std::collections::BTreeSet::new();
            while picked.len() < 16 {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                picked.insert(*state % INNER);
            }
            picked.into_iter().collect()
        }
        "all" => (0..INNER).collect(),
        _ => unreachable!(),
    }
}

fn cols(selection: &str) -> std::ops::Range<u64> {
    if selection == "elem" { 7..8 } else { 0..COLS }
}

/// Evict the files under `root` from the page cache. Returns the mechanism that worked.
fn evict(root: &std::path::Path) -> Result<&'static str, Box<dyn std::error::Error>> {
    use std::process::{Command, Stdio};
    if cfg!(target_os = "macos") {
        Command::new("sudo").args(["-n", "/usr/sbin/purge"]).status()?;
        return Ok("purge");
    }
    let drop = "sync; echo 3 > /proc/sys/vm/drop_caches";
    let quiet = |c: &mut Command| c.stderr(Stdio::null()).status().is_ok_and(|s| s.success());
    if quiet(Command::new("sh").args(["-c", drop])) {
        return Ok("drop_caches");
    }
    if quiet(Command::new("sudo").args(["-n", "sh", "-c", drop])) {
        return Ok("sudo drop_caches");
    }
    let fadvise = "import os, sys\n\
        for d, _, fs in os.walk(sys.argv[1]):\n\
        \x20   for f in fs:\n\
        \x20       fd = os.open(os.path.join(d, f), os.O_RDONLY)\n\
        \x20       os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)\n";
    let ok = Command::new("python3").args(["-c", fadvise]).arg(root).status()?.success();
    if ok { Ok("fadvise") } else { Err("no page-cache eviction worked".into()) }
}

/// Read every file under `root` whole; returns (ms, MiB).
fn read_all(root: &std::path::Path) -> (f64, f64) {
    let start = Instant::now();
    let mut bytes = 0usize;
    for e in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if e.file_type().is_file() {
            bytes += std::fs::read(e.path()).unwrap().len();
        }
    }
    (start.elapsed().as_secs_f64() * 1e3, bytes as f64 / (1 << 20) as f64)
}

fn write(dir: &std::path::Path, sharded: bool) -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(FilesystemStore::new(dir)?);
    let mut builder = ArrayBuilder::new(
        vec![ROWS, COLS],
        vec![if sharded { SHARD } else { INNER }, COLS],
        data_type::float32(),
        0f32,
    );
    builder.bytes_to_bytes_codecs(vec![]);
    if sharded {
        builder.subchunk_shape(vec![INNER, COLS]);
    }
    let array = builder.build(store, "/a")?;
    array.store_metadata()?;
    let data: Vec<f32> = (0..ROWS * COLS).map(|i| i as f32).collect();
    array.store_array_subset(&array.subset_all(), data, &Resources::default())?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let root = std::path::PathBuf::from(&args[1]);
    let reps: usize = args.get(2).map_or(5, |r| r.parse().unwrap());
    let cold = args.get(3).is_some_and(|c| c == "cold");
    let check = args.get(3).is_some_and(|c| c == "check");
    let resources = Resources::default();
    let mut state = seed();

    if check {
        for layout in ["unsharded", "sharded"] {
            let dir = root.join(layout);
            if !dir.join("a/zarr.json").exists() {
                write(&dir, layout == "sharded")?;
            }
        }
        println!("layout\tstate\trep\tms\tmib\tmib_per_s");
        for rep in 0..reps {
            for layout in ["unsharded", "sharded"] {
                let dir = root.join(layout);
                read_all(&dir); // make sure it is resident
                let (ms, mib) = read_all(&dir);
                println!("{layout}\twarm\t{rep}\t{ms:.2}\t{mib:.2}\t{:.0}", mib / ms * 1e3);
                let how = evict(&root)?;
                let (ms, mib) = read_all(&dir);
                println!("{layout}\tevicted:{how}\t{rep}\t{ms:.2}\t{mib:.2}\t{:.0}", mib / ms * 1e3);
            }
        }
        return Ok(());
    }

    println!("layout\tselection\tmethod\trep\tms\treads\tmib_read");
    for layout in ["unsharded", "sharded"] {
        let dir = root.join(layout);
        if !dir.join("a/zarr.json").exists() {
            write(&dir, layout == "sharded")?;
        }
        let metrics = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
            FilesystemStore::new(&dir)?,
        )));
        let gaps: [(&str, Option<u64>); 5] = [
            ("partial", None),
            ("gap=0", Some(0)),
            ("gap=16K", Some(16 << 10)),
            ("gap=64K", Some(64 << 10)),
            ("gap=span", Some(u64::MAX)),
        ];
        let arrays: Vec<(&str, Array<dyn ReadableStorageTraits>)> = gaps
            .iter()
            .map(|(name, gap)| {
                let store: Arc<dyn ReadableStorageTraits> = match gap {
                    None => metrics.clone(),
                    Some(g) => Arc::new(CoalescingStorageAdapter::new(metrics.clone(), *g)),
                };
                Ok((*name, Array::open(store, "/a")?))
            })
            .collect::<Result<_, Box<dyn std::error::Error>>>()?;
        let plain: Array<Metrics> = Array::open(metrics.clone(), "/a")?;

        // The whole-unit method knows every inner chunk's extent up front, as #49's index cache does.
        let n_inner = ROWS / INNER;
        let per_shard = if layout == "sharded" { SHARD / INNER } else { 1 };
        let mut extents: Vec<(StoreKey, ByteRange)> = Vec::new();
        for i in 0..n_inner {
            let chunk = [i / per_shard, 0];
            let key = plain.chunk_key(&chunk)?;
            if layout == "sharded" {
                // The shard index is the value's last per_shard * 16 bytes + a 4-byte crc32c.
                let n = per_shard as usize;
                let index = metrics
                    .get_partial(&key, ByteRange::Suffix(n as u64 * 16 + 4))?
                    .expect("written");
                let at = (i % per_shard) as usize * 16;
                let word = |o: usize| u64::from_le_bytes(index[o..o + 8].try_into().unwrap());
                extents.push((key, ByteRange::FromStart(word(at), Some(word(at + 8)))));
            } else {
                extents.push((key, ByteRange::FromStart(0, None)));
            }
        }
        // Partial decoders are held per outer chunk, as a cache would (the shard index is read once).
        let decoders: Vec<Vec<_>> = arrays
            .iter()
            .map(|(_, a)| {
                (0..n_inner / per_shard)
                    .map(|c| a.partial_decoder(&[c, 0], &resources))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()?;

        for selection in ["elem", "row", "rows::8", "rows::2", "rand16", "all"] {
            for rep in 0..reps {
                let picked = rows(selection, &mut state);
                let c = cols(selection);
                let n = picked.len() * (c.end - c.start) as usize;
                // Rotate the method order each rep so no method always runs first.
                let mut methods: Vec<usize> = (0..=arrays.len() + 1).collect();
                let k = rep % methods.len();
                methods.rotate_left(k);
                for m in methods {
                    if cold {
                        evict(&root)?;
                    }
                    metrics.reset();
                    let start = Instant::now();
                    let mut checksum = 0f64;
                    for i in 0..n_inner {
                        let mut out = vec![0f32; n];
                        if m == arrays.len() + 1 {
                            // One partial_decode per contiguous box, on the plain partial decoder.
                            let base = (i % per_shard) * INNER;
                            let decoder = &decoders[0][(i / per_shard) as usize];
                            let w = (c.end - c.start) as usize;
                            for (k, r) in picked.iter().enumerate() {
                                let b = ArraySubset::new_with_ranges(&[base + r..base + r + 1, c.clone()]);
                                let bytes = decoder.partial_decode(&b, &zarrs::array::CodecOptions::default(), &resources)?.into_fixed()?;
                                out[k * w..(k + 1) * w].copy_from_slice(bytemuck::cast_slice(&bytes));
                            }
                        } else if m == 0 {
                            let (key, range) = &extents[i as usize];
                            let bytes = metrics.get_partial(key, *range)?.expect("written");
                            let chunk: &[f32] = bytemuck::cast_slice(&bytes);
                            let w = (c.end - c.start) as usize;
                            for (k, r) in picked.iter().enumerate() {
                                let at = (*r * COLS + c.start) as usize;
                                out[k * w..(k + 1) * w].copy_from_slice(&chunk[at..at + w]);
                            }
                        } else {
                            let base = (i % per_shard) * INNER;
                            let indexer: Vec<ArraySubset> = picked
                                .iter()
                                .map(|r| ArraySubset::new_with_ranges(&[base + r..base + r + 1, c.clone()]))
                                .collect();
                            let decoder = &decoders[m - 1][(i / per_shard) as usize];
                            let bytes = decoder.partial_decode(&indexer, &zarrs::array::CodecOptions::default(), &resources)?;
                            let bytes = bytes.into_fixed()?;
                            out.copy_from_slice(bytemuck::cast_slice(&bytes));
                            
                        }
                        checksum += f64::from(out[0]) + f64::from(out[n - 1]);
                        // Correctness: the first selected element.
                        let want = ((i * INNER + picked[0]) * COLS + c.start) as f32;
                        assert_eq!(out[0], want, "{layout} {selection} method {m}");
                    }
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    let name = if m == 0 { "whole" } else if m == arrays.len() + 1 { "perbox" } else { arrays[m - 1].0 };
                    println!(
                        "{layout}\t{selection}\t{name}\t{rep}\t{ms:.2}\t{}\t{:.2}\t{checksum}",
                        metrics.reads(),
                        metrics.bytes_read() as f64 / (1 << 20) as f64
                    );
                }
            }
        }
    }
    Ok(())
}
