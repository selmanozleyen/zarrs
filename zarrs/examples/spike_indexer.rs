//! Spike: one orthogonal indexer per chunk against one (chunk box, output box) pair per contiguous piece.
//!
//! (A) is zarrs-python #50: every combination of per-axis runs is a box pair, proven disjoint by a sweep on axis 0,
//! and each chunk is decoded whole into scratch and copied out box by box.
//! (B) passes the per-axis runs to zarrs as one `OrthogonalIndexer` and decodes it into one output box with the
//! chunk's partial decoder. (B2) decodes whole into scratch like (A) and extracts with the indexer.

use std::error::Error;
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::time::Instant;

use itertools::Itertools;
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::ZstdCodec;
use zarrs::array::iterators::ContiguousLinearisedIndices;
use zarrs::array::{
    Array, ArrayBuilder, ArrayBytes, ArrayBytesFixedDisjointView, ArrayBytesTarget,
    ArrayCodecTraits, ArraySubset, ArrayToBytesCodecDecodeIntoExt, CowBytes, OrthogonalIndexer,
    Resources, SyncArrayPartialDecoderDecodeIntoExt, data_type,
};
use zarrs::storage::store::MemoryStore;

const N: u64 = 1024;
const SIZE: usize = 4;

/// Per axis: `(lo, len, out)` runs, as zarrs-python's `_axis_runs` gives them.
type Runs = Vec<Vec<(u64, u64, u64)>>;
type Boxes = Vec<(ArraySubset, ArraySubset)>;

/// Runs of sorted positions: a run continues while both the read and the write step by one.
fn runs_of(positions: &[u64]) -> Vec<(u64, u64, u64)> {
    let mut runs: Vec<(u64, u64, u64)> = Vec::new();
    for (out, &p) in positions.iter().enumerate() {
        match runs.last_mut() {
            Some((lo, len, o)) if *lo + *len == p && *o + *len == out as u64 => *len += 1,
            _ => runs.push((p, 1, out as u64)),
        }
    }
    runs
}

fn sample(count: usize, seed: &mut u64) -> Vec<u64> {
    let mut picked = std::collections::BTreeSet::new();
    while picked.len() < count {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        picked.insert(*seed % N);
    }
    picked.into_iter().collect()
}

fn selections(seed: &mut u64) -> Vec<(&'static str, Runs)> {
    let all = vec![(0, N, 0)];
    let every_other: Vec<u64> = (0..N).step_by(2).collect();
    vec![
        ("[:, ::2]", vec![all.clone(), runs_of(&every_other)]),
        (
            "oindex[64 rows, 64 cols]",
            vec![runs_of(&sample(64, seed)), runs_of(&sample(64, seed))],
        ),
        ("oindex[64 rows, :]", vec![runs_of(&sample(64, seed)), all]),
    ]
}

fn out_shape(runs: &Runs) -> Vec<u64> {
    runs.iter()
        .map(|axis| axis.iter().map(|r| r.1).sum())
        .collect()
}

/// #50's `push_inner_chunk`: the product of every axis's pieces.
fn boxes(runs: &Runs) -> Boxes {
    runs.iter()
        .map(|axis| axis.iter().map(|&(lo, len, out)| (lo..lo + len, out)))
        .multi_cartesian_product()
        .map(|axes| {
            let (ranges, starts): (Vec<_>, Vec<_>) = axes.into_iter().unzip();
            let shape: Vec<u64> = ranges.iter().map(|r| r.end - r.start).collect();
            (
                ArraySubset::new_with_ranges(&ranges),
                ArraySubset::new_with_start_shape(starts, shape).unwrap(),
            )
        })
        .collect()
}

/// #50's `prove_boxes`: a sweep on axis 0, every open box compared with the next.
fn prove(out_boxes: &[&ArraySubset], output_elements: u64) {
    let total: u64 = out_boxes.iter().map(|b| b.num_elements()).sum();
    assert_eq!(total, output_elements);
    let end = |b: &ArraySubset, k: usize| b.start()[k] + b.shape()[k];
    let mut boxes = out_boxes.to_vec();
    boxes.sort_unstable_by_key(|b| b.start()[0]);
    let mut open: Vec<usize> = Vec::new();
    for i in 0..boxes.len() {
        let start = boxes[i].start();
        open.retain(|&j| end(boxes[j], 0) > start[0]);
        assert!(!open.iter().any(|&j| {
            (0..start.len())
                .all(|k| start[k] < end(boxes[j], k) && boxes[j].start()[k] < end(boxes[i], k))
        }));
        open.push(i);
    }
}

/// (B)'s plan: the chunk side as one indexer, and the output one box when each axis lands on consecutive positions
/// in order (any sorted orthogonal selection). Otherwise it is declined.
fn indexer_plan(runs: &Runs) -> Option<(OrthogonalIndexer, ArraySubset)> {
    let mut out_ranges = Vec::new();
    for axis in runs {
        let first = axis.first()?.2;
        let mut next = first;
        for &(_, len, out) in axis {
            if out != next {
                return None;
            }
            next += len;
        }
        out_ranges.push(first..next);
    }
    let indexer = OrthogonalIndexer::new(
        runs.iter()
            .map(|axis| axis.iter().map(|&(lo, len, _)| lo..lo + len).collect())
            .collect(),
    );
    Some((indexer, ArraySubset::new_with_ranges(&out_ranges)))
}

fn view<'a>(
    out: &'a mut [u8],
    shape: &[u64],
    subset: ArraySubset,
) -> ArrayBytesFixedDisjointView<'a> {
    // SAFETY: each call writes `out` through views of disjoint subsets.
    unsafe { ArrayBytesFixedDisjointView::new(UnsafeCellSlice::new(out), SIZE, shape, subset) }
        .unwrap()
}

fn run_a(array: &Array<MemoryStore>, runs: &Runs, out: &mut [u8], scratch: &mut Vec<u8>) -> usize {
    let shape = out_shape(runs);
    let boxes = boxes(runs);
    prove(
        &boxes.iter().map(|(_, o)| o).collect::<Vec<_>>(),
        shape.iter().product(),
    );
    let encoded = array.retrieve_encoded_chunk(&[0, 0]).unwrap().unwrap();
    let whole = ArraySubset::new_with_shape([N, N]);
    scratch.resize((N * N) as usize * SIZE, 0);
    let chunk_shape = array.chunk_shape(&[0, 0]).unwrap();
    array
        .codecs_bound()
        .decode_into(
            CowBytes::from(&encoded[..]).into(),
            &chunk_shape,
            &mut ArrayBytesTarget::Fixed(view(scratch, &[N, N], whole)),
            array.codec_options(),
            Resources::default().compute(),
        )
        .unwrap();
    let decoded = ArrayBytes::new_flen(CowBytes::from(&scratch[..]));
    let out_cell = UnsafeCellSlice::new(out);
    for (chunk_box, out_box) in &boxes {
        let runs = ContiguousLinearisedIndices::new(chunk_box, &[N, N]).unwrap();
        // SAFETY: proven disjoint above.
        let v =
            unsafe { ArrayBytesFixedDisjointView::new(out_cell, SIZE, &shape, out_box.clone()) }
                .unwrap();
        decoded
            .extract_runs_into(&runs, &mut ArrayBytesTarget::Fixed(v))
            .unwrap();
    }
    boxes.len()
}

fn run_b(array: &Array<MemoryStore>, runs: &Runs, out: &mut [u8]) -> usize {
    let shape = out_shape(runs);
    let (indexer, out_box) = indexer_plan(runs).expect("a sorted selection");
    prove(&[&out_box], shape.iter().product());
    let decoder = array
        .partial_decoder(&[0, 0], &Resources::default())
        .unwrap();
    decoder
        .partial_decode_into(
            &indexer,
            &mut ArrayBytesTarget::Fixed(view(out, &shape, out_box)),
            array.codec_options(),
            &Resources::default(),
        )
        .unwrap();
    1
}

fn run_b2(array: &Array<MemoryStore>, runs: &Runs, out: &mut [u8]) -> usize {
    let shape = out_shape(runs);
    let (indexer, out_box) = indexer_plan(runs).expect("a sorted selection");
    prove(&[&out_box], shape.iter().product());
    let decoded: ArrayBytes<'static> = array
        .retrieve_chunk(&[0, 0], &Resources::default())
        .unwrap();
    let picked = decoded
        .extract_array_subset(&indexer, &[N, N], array.data_type())
        .unwrap();
    view(out, &shape, out_box)
        .copy_from_slice(picked.into_fixed().unwrap().as_ref())
        .unwrap();
    1
}

fn reference(values: &[f32], runs: &Runs) -> Vec<u8> {
    let rows: Vec<u64> = runs[0].iter().flat_map(|r| r.0..r.0 + r.1).collect();
    let cols: Vec<u64> = runs[1].iter().flat_map(|r| r.0..r.0 + r.1).collect();
    rows.iter()
        .flat_map(|&i| cols.iter().map(move |&j| values[(i * N + j) as usize]))
        .flat_map(f32::to_ne_bytes)
        .collect()
}

fn median_spread(mut t: Vec<f64>) -> (f64, f64, f64) {
    t.sort_by(f64::total_cmp);
    (t[t.len() / 2], t[0], t[t.len() - 1])
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut seed = RandomState::new().hash_one(0u8) | 1;
    let values: Vec<f32> = (0..N * N).map(|i| i as f32).collect();
    let reps = 15;
    println!("codec | selection | arm | boxes or indexers | median us | min us | max us");
    for zstd in [false, true] {
        let store = Arc::new(MemoryStore::new());
        let mut builder = ArrayBuilder::new(vec![N, N], vec![N, N], data_type::float32(), 0f32);
        if zstd {
            builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(3, false))]);
        }
        let array = builder.build(store, "/a")?;
        array.store_chunk(&[0, 0], values.clone(), &Resources::default())?;
        let codec = if zstd { "zstd" } else { "uncompressed" };
        for (name, runs) in selections(&mut seed) {
            let n_out = out_shape(&runs).iter().product::<u64>() as usize * SIZE;
            let expected = reference(&values, &runs);
            let mut scratch = Vec::new();
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut objects = [0; 3];
            // Interleaved arms, one warm-up round.
            for rep in 0..=reps {
                for arm in 0..3 {
                    let mut out = vec![0u8; n_out];
                    let t = Instant::now();
                    objects[arm] = match arm {
                        0 => run_a(&array, &runs, &mut out, &mut scratch),
                        1 => run_b(&array, &runs, &mut out),
                        _ => run_b2(&array, &runs, &mut out),
                    };
                    let us = t.elapsed().as_secs_f64() * 1e6;
                    assert!(out == expected, "{codec} {name} arm {arm} wrong");
                    if rep > 0 {
                        times[arm].push(us);
                    }
                }
            }
            for (arm, label) in [
                "A boxes (#50)",
                "B indexer, partial decoder",
                "B2 indexer, whole decode",
            ]
            .iter()
            .enumerate()
            {
                let (m, lo, hi) = median_spread(times[arm].clone());
                println!(
                    "{codec} | {name} | {label} | {} | {m:.0} | {lo:.0} | {hi:.0}",
                    objects[arm]
                );
            }
        }
    }

    // Planning only, at scale: `[:, ::2]` over a 1024 x W array of 1024 x 1024 chunks.
    println!(
        "\nprove only, [:, ::2] over 1024 x W, 1024 x 1024 chunks | boxes A | ms A | boxes B | ms B"
    );
    for w in [10_240u64, 102_400] {
        let a: Vec<ArraySubset> = (0..w / 2)
            .map(|k| ArraySubset::new_with_start_shape(vec![0, k], vec![N, 1]).unwrap())
            .collect();
        let b: Vec<ArraySubset> = (0..w / N)
            .map(|c| ArraySubset::new_with_start_shape(vec![0, c * N / 2], vec![N, N / 2]).unwrap())
            .collect();
        let t = Instant::now();
        prove(&a.iter().collect::<Vec<_>>(), N * w / 2);
        let ta = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        prove(&b.iter().collect::<Vec<_>>(), N * w / 2);
        let tb = t.elapsed().as_secs_f64() * 1e3;
        println!("W={w} | {} | {ta:.1} | {} | {tb:.3}", a.len(), b.len());
    }
    Ok(())
}
