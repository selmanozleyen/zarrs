# Spike (c): shard-index cache, `spike_shard_index_cache`

- Commit: `3aefeec2` (`spike/2026-12-20-cache`)
- Run: `LOOKUPS=200000 REPS=7 ./target/release/examples/spike_shard_index_cache`
- Machine: 4 vCPU Intel Xeon @ 2.30GHz (KVM guest), 15 GiB RAM, TMPDIR on local ext4 (not tmpfs). Idle apart from
  the bench. Full details are in `machine.txt`.
- Raw output: `raw_stdout.txt` (the table), `raw_stderr.txt` (rep and arm order), `wall.txt` (wall clock 3.2 s)
- Working set: 1000 shards x 64 subchunks, 1024 B `size_held` per shard decoder (+256 B struct estimate), 1250.0 KiB
  unbounded total

All four arms gave the same answers (the startup assertion passed). All timings below come from this one process,
with the arm order rotated each rep.

## ns per lookup, median [min, max] over 7 reps

| arm | cold (build every shard) | warm (200k random lookups) | warm / hashmap | cold / hashmap |
|---|---|---|---|---|
| `hashmap` (zarrs-python #49 today) | 2727 [2554, 2852] | 73.0 [69.8, 77.0] | 1.00 | 1.00 |
| `locator` (`SubchunkLocator`, full size) | 2687 [2546, 2837] | 201.4 [199.8, 227.0] | 2.76 | 0.99 |
| `locator_small` (quarter size, evicts) | 2705 [2575, 3051] | 1775.7 [1722.4, 1819.7] | 24.3 | 0.99 |
| `zarrs_pd` (`SyncChunkCachePartialDecoder`) | 2636 [2512, 2760] | 53.3 [43.1, 73.2] | 0.73 | 0.97 |

## Memory held

The example does not measure memory for each arm. It prints only the per-shard `size_held`. The figures below are
each arm's configured bound or, for `hashmap`, the entry count times the per-shard estimate. They are not
measurements.

| arm | bound | held at end of a rep |
|---|---|---|
| `hashmap` | none: grows with every shard ever touched | all 1000 decoders, about 1250 KiB (1024 B `size_held` + 256 B estimate each) |
| `locator` | 1250 KiB (`per_shard * n`) | sized to hold all 1000 shards, about 1250 KiB |
| `locator_small` | 312.5 KiB (`per_shard * n / 4`) | at most 312.5 KiB, about 250 shards |
| `zarrs_pd` | 1250 KiB size limit, 1280 B per entry | sized to hold all 1000 shards, about 1250 KiB |

## Reading

- Cold cost is about the same in every arm (0.97 to 0.99 of `hashmap`). Building the shard decoder, which means
  reading and decoding the index, dominates the cold pass.
- On warm lookups, `SubchunkLocator` costs 2.76x the `HashMap`, about 128 ns more per lookup. So as prototyped it
  does **not** match the HashMap on lookup speed. The cold arms are equal, so the overhead is probably somewhere in `locate`'s per-call
  path, not in the index decode. This run does not show where.
- `zarrs_pd`, which is also a bounded `quick_cache` keyed by chunk indices, is 0.73x the HashMap. So a bounded
  cache can match the HashMap here, and the locator's extra cost comes from something in its own path.
- The evicting quarter-size locator is 24x the HashMap, because about 3 in 4 random lookups rebuild a shard index.
  The whole run took 3.2 s, not the minutes the task predicted.
