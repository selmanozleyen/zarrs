# Spike results, 2026-12-20

One run per bench, on one machine (see `machine.txt`): 4-vCPU Xeon @ 2.30GHz KVM guest, 15 GiB RAM,
data on local ext4 (`/var/tmp/spike`, virtio disk), nothing else running while timing. No fixed seeds:
every rep draws fresh rows. Compare arms only within this run.

Raw: `ab-warm.tsv`, `ab-cold.tsv` (spike_uncompressed_partial, 5 reps each; 8th column is a checksum),
`async.txt` (spike_async_index, REPS=15), `indexer.txt` (spike_indexer, 15 reps, fixed in code),
`evict-check.tsv`.

## Headline, sharded rows::8 and rand16 (median ms; whole / partial / perbox / gap=0 / gap=span)

- warm sharded rows::8: whole 11.8 / partial 678.7 / perbox 5.2 / gap=0 235.2 / gap=span 266.2 ms
- warm sharded rand16: whole 9.9 / partial 610.1 / perbox 5.0 / gap=0 174.0 / gap=span 181.4 ms
- cold sharded rows::8: whole 42.0 / partial 772.9 / perbox 54.4 / gap=0 271.3 / gap=span 285.8 ms
- cold sharded rand16: whole 43.2 / partial 760.8 / perbox 59.1 / gap=0 229.0 / gap=span 221.3 ms

Observation from the reads column, not a conclusion: on the sharded layout the plain `partial` arm
(one `partial_decode` with a `Vec<ArraySubset>` of row boxes) issues one store read per element
(rows::8: 2,097,152 reads = 64 inner chunks x 16 rows x 2048 cols; row: 131,072 = 64 x 2048).
`gap=0` merges those back to 1024 reads but still costs ~175-235 ms warm, which suggests the time
goes into producing and merging the per-element ranges rather than into the reads. `perbox` (one
`partial_decode` per row box on the same decoder) reads 1024 ranges; it is the fastest arm warm on
the sharded rows::8 and rand16 cells, while cold `whole` (64 reads, 64 MiB) edges it out. On the unsharded layout
`partial` reads one range per row (1024) and does not show this.

## Eviction check

`cold` evicts before every method pass with `sync; echo 3 > /proc/sys/vm/drop_caches` (run as root;
the mechanism is printed in the state column). Check: read every file under the layout dir once to
make it resident, time a second warm read, evict, time a read again. 3 reps, run right before the
warm bench:

```
layout	state	rep	ms	mib	mib_per_s
unsharded	warm	0	11.95	64.00	5355
unsharded	evicted:drop_caches	0	50.21	64.00	1275
sharded	warm	0	13.60	64.00	4705
sharded	evicted:drop_caches	0	38.26	64.00	1673
unsharded	warm	1	15.30	64.00	4182
unsharded	evicted:drop_caches	1	48.39	64.00	1323
sharded	warm	1	13.80	64.00	4638
sharded	evicted:drop_caches	1	33.57	64.00	1906
unsharded	warm	2	14.10	64.00	4540
unsharded	evicted:drop_caches	2	50.13	64.00	1277
sharded	warm	2	14.28	64.00	4480
sharded	evicted:drop_caches	2	40.87	64.00	1566
```

Eviction takes the read from ~4.5 GB/s to ~1.3-1.9 GB/s, so the guest page cache is emptied. The
evicted rate is still high for a disk: the VM's host may cache the virtio disk, which no command in
the guest can drop. Cold numbers here are "guest page cache empty", not necessarily "from the device".
The `posix_fadvise(DONTNEED)` fallback (used when drop_caches is not writable) was checked by hand
too: `cat` of the unsharded files 15-21 ms warm, 50-52 ms after fadvise.

## (a)+(b) warm, 5 reps

| layout | selection | method | median ms | min–max ms | reads | MiB |
|---|---|---|--:|--:|--:|--:|
| unsharded | elem | whole | 11.93 | 11.22–54.40 | 64 | 64.00 |
| unsharded | elem | partial | 0.22 | 0.13–0.40 | 64 | 0.00 |
| unsharded | elem | perbox | 0.11 | 0.10–0.12 | 64 | 0.00 |
| unsharded | elem | gap=0 | 0.14 | 0.11–0.27 | 64 | 0.00 |
| unsharded | elem | gap=16K | 0.12 | 0.11–0.15 | 64 | 0.00 |
| unsharded | elem | gap=64K | 0.13 | 0.11–0.28 | 64 | 0.00 |
| unsharded | elem | gap=span | 0.12 | 0.11–0.13 | 64 | 0.00 |
| unsharded | row | whole | 10.91 | 10.83–11.92 | 64 | 64.00 |
| unsharded | row | partial | 0.28 | 0.18–0.32 | 64 | 0.50 |
| unsharded | row | perbox | 0.17 | 0.16–0.21 | 64 | 0.50 |
| unsharded | row | gap=0 | 0.23 | 0.17–0.32 | 64 | 0.50 |
| unsharded | row | gap=16K | 0.18 | 0.17–0.25 | 64 | 0.50 |
| unsharded | row | gap=64K | 0.18 | 0.16–0.18 | 64 | 0.50 |
| unsharded | row | gap=span | 0.18 | 0.16–0.18 | 64 | 0.50 |
| unsharded | rows::8 | whole | 11.05 | 10.82–12.46 | 64 | 64.00 |
| unsharded | rows::8 | partial | 2.52 | 2.37–2.76 | 1024 | 8.00 |
| unsharded | rows::8 | perbox | 3.57 | 3.32–4.07 | 1024 | 8.00 |
| unsharded | rows::8 | gap=0 | 2.40 | 2.23–2.82 | 1024 | 8.00 |
| unsharded | rows::8 | gap=16K | 2.17 | 1.97–2.27 | 1024 | 8.00 |
| unsharded | rows::8 | gap=64K | 11.57 | 11.21–12.66 | 64 | 60.50 |
| unsharded | rows::8 | gap=span | 11.76 | 11.17–14.05 | 64 | 60.50 |
| unsharded | rows::2 | whole | 13.60 | 13.28–14.24 | 64 | 64.00 |
| unsharded | rows::2 | partial | 12.03 | 11.72–12.97 | 4096 | 32.00 |
| unsharded | rows::2 | perbox | 13.41 | 13.31–14.67 | 4096 | 32.00 |
| unsharded | rows::2 | gap=0 | 12.34 | 11.44–14.15 | 4096 | 32.00 |
| unsharded | rows::2 | gap=16K | 44.14 | 43.31–45.90 | 64 | 63.50 |
| unsharded | rows::2 | gap=64K | 45.60 | 42.94–47.18 | 64 | 63.50 |
| unsharded | rows::2 | gap=span | 43.20 | 42.62–48.63 | 64 | 63.50 |
| unsharded | rand16 | whole | 11.25 | 11.01–11.69 | 64 | 64.00 |
| unsharded | rand16 | partial | 2.59 | 2.44–2.66 | 1024 | 8.00 |
| unsharded | rand16 | perbox | 3.64 | 3.37–4.17 | 1024 | 8.00 |
| unsharded | rand16 | gap=0 | 2.68 | 2.57–3.01 | 768–1024 | 8.00 |
| unsharded | rand16 | gap=16K | 2.60 | 2.42–3.12 | 576–768 | 10.00–11.00 |
| unsharded | rand16 | gap=64K | 4.84 | 3.24–7.44 | 320–512 | 15.50–24.00 |
| unsharded | rand16 | gap=span | 12.67 | 10.11–13.84 | 64 | 53.50–62.50 |
| unsharded | all | whole | 41.70 | 40.64–43.87 | 64 | 64.00 |
| unsharded | all | partial | 73.94 | 71.32–79.49 | 8192 | 64.00 |
| unsharded | all | perbox | 26.53 | 26.15–27.70 | 8192 | 64.00 |
| unsharded | all | gap=0 | 57.52 | 55.76–59.78 | 64 | 64.00 |
| unsharded | all | gap=16K | 57.33 | 54.93–64.59 | 64 | 64.00 |
| unsharded | all | gap=64K | 56.07 | 54.82–58.57 | 64 | 64.00 |
| unsharded | all | gap=span | 55.76 | 55.01–60.48 | 64 | 64.00 |
| sharded | elem | whole | 10.79 | 10.42–15.54 | 64 | 64.00 |
| sharded | elem | partial | 0.26 | 0.17–0.64 | 64 | 0.00 |
| sharded | elem | perbox | 0.23 | 0.17–0.58 | 64 | 0.00 |
| sharded | elem | gap=0 | 0.17 | 0.15–0.25 | 64 | 0.00 |
| sharded | elem | gap=16K | 0.17 | 0.15–0.26 | 64 | 0.00 |
| sharded | elem | gap=64K | 0.17 | 0.15–0.18 | 64 | 0.00 |
| sharded | elem | gap=span | 0.16 | 0.15–0.19 | 64 | 0.00 |
| sharded | row | whole | 11.24 | 10.58–12.15 | 64 | 64.00 |
| sharded | row | partial | 36.84 | 36.49–37.00 | 131072 | 0.50 |
| sharded | row | perbox | 0.30 | 0.28–0.34 | 64 | 0.50 |
| sharded | row | gap=0 | 9.98 | 9.90–10.82 | 64 | 0.50 |
| sharded | row | gap=16K | 9.94 | 9.85–9.97 | 64 | 0.50 |
| sharded | row | gap=64K | 9.89 | 9.85–9.94 | 64 | 0.50 |
| sharded | row | gap=span | 9.90 | 9.84–10.07 | 64 | 0.50 |
| sharded | rows::8 | whole | 11.75 | 11.07–13.60 | 64 | 64.00 |
| sharded | rows::8 | partial | 678.72 | 658.95–704.57 | 2097152 | 8.00 |
| sharded | rows::8 | perbox | 5.24 | 5.03–5.52 | 1024 | 8.00 |
| sharded | rows::8 | gap=0 | 235.19 | 226.57–244.63 | 1024 | 8.00 |
| sharded | rows::8 | gap=16K | 235.23 | 226.09–251.73 | 1024 | 8.00 |
| sharded | rows::8 | gap=64K | 257.19 | 249.74–277.26 | 64 | 60.50 |
| sharded | rows::8 | gap=span | 266.17 | 254.31–276.70 | 64 | 60.50 |
| sharded | rows::2 | whole | 11.61 | 11.39–16.65 | 64 | 64.00 |
| sharded | rows::2 | partial | 2925.49 | 2860.74–3199.95 | 8388608 | 32.00 |
| sharded | rows::2 | perbox | 18.94 | 18.64–19.43 | 4096 | 32.00 |
| sharded | rows::2 | gap=0 | 1052.34 | 973.12–1213.58 | 4096 | 32.00 |
| sharded | rows::2 | gap=16K | 1003.93 | 956.51–1268.09 | 64 | 63.50 |
| sharded | rows::2 | gap=64K | 1027.02 | 960.64–1301.92 | 64 | 63.50 |
| sharded | rows::2 | gap=span | 1039.58 | 939.73–1218.50 | 64 | 63.50 |
| sharded | rand16 | whole | 9.86 | 9.79–10.49 | 64 | 64.00 |
| sharded | rand16 | partial | 610.09 | 599.34–613.52 | 2097152 | 8.00 |
| sharded | rand16 | perbox | 4.98 | 4.92–5.09 | 1024 | 8.00 |
| sharded | rand16 | gap=0 | 174.03 | 173.42–174.68 | 832–896 | 8.00 |
| sharded | rand16 | gap=16K | 173.69 | 173.53–174.13 | 576–768 | 8.50–11.50 |
| sharded | rand16 | gap=64K | 175.66 | 174.73–177.04 | 192–448 | 19.50–32.00 |
| sharded | rand16 | gap=span | 181.37 | 178.92–185.29 | 64 | 52.50–59.50 |
| sharded | all | whole | 16.24 | 15.56–16.76 | 64 | 64.00 |
| sharded | all | partial | 5968.72 | 5879.19–6160.69 | 16777216 | 64.00 |
| sharded | all | perbox | 38.12 | 38.00–38.30 | 8192 | 64.00 |
| sharded | all | gap=0 | 2380.42 | 2282.84–2498.49 | 64 | 64.00 |
| sharded | all | gap=16K | 2487.04 | 2288.17–2624.30 | 64 | 64.00 |
| sharded | all | gap=64K | 2376.06 | 2354.18–2652.39 | 64 | 64.00 |
| sharded | all | gap=span | 2405.40 | 2315.36–2441.86 | 64 | 64.00 |

## (a)+(b) cold, 5 reps

| layout | selection | method | median ms | min–max ms | reads | MiB |
|---|---|---|--:|--:|--:|--:|
| unsharded | elem | whole | 50.14 | 43.93–63.53 | 64 | 64.00 |
| unsharded | elem | partial | 5.87 | 4.61–7.96 | 64 | 0.00 |
| unsharded | elem | perbox | 6.39 | 5.36–6.54 | 64 | 0.00 |
| unsharded | elem | gap=0 | 5.15 | 4.92–5.46 | 64 | 0.00 |
| unsharded | elem | gap=16K | 6.65 | 5.24–10.23 | 64 | 0.00 |
| unsharded | elem | gap=64K | 7.08 | 4.60–8.76 | 64 | 0.00 |
| unsharded | elem | gap=span | 6.85 | 5.59–8.14 | 64 | 0.00 |
| unsharded | row | whole | 49.07 | 44.70–66.05 | 64 | 64.00 |
| unsharded | row | partial | 7.39 | 5.72–10.54 | 64 | 0.50 |
| unsharded | row | perbox | 7.15 | 6.76–7.37 | 64 | 0.50 |
| unsharded | row | gap=0 | 7.31 | 6.23–7.55 | 64 | 0.50 |
| unsharded | row | gap=16K | 7.51 | 7.16–8.04 | 64 | 0.50 |
| unsharded | row | gap=64K | 9.06 | 6.76–9.62 | 64 | 0.50 |
| unsharded | row | gap=span | 7.52 | 7.39–9.51 | 64 | 0.50 |
| unsharded | rows::8 | whole | 53.21 | 45.59–58.44 | 64 | 64.00 |
| unsharded | rows::8 | partial | 55.09 | 34.99–56.44 | 1024 | 8.00 |
| unsharded | rows::8 | perbox | 56.70 | 49.42–67.63 | 1024 | 8.00 |
| unsharded | rows::8 | gap=0 | 54.42 | 53.66–57.02 | 1024 | 8.00 |
| unsharded | rows::8 | gap=16K | 55.96 | 32.02–59.81 | 1024 | 8.00 |
| unsharded | rows::8 | gap=64K | 48.54 | 45.82–60.24 | 64 | 60.50 |
| unsharded | rows::8 | gap=span | 52.03 | 44.98–59.58 | 64 | 60.50 |
| unsharded | rows::2 | whole | 55.87 | 52.25–68.91 | 64 | 64.00 |
| unsharded | rows::2 | partial | 204.49 | 185.28–233.52 | 4096 | 32.00 |
| unsharded | rows::2 | perbox | 208.12 | 145.19–232.50 | 4096 | 32.00 |
| unsharded | rows::2 | gap=0 | 192.03 | 142.53–212.81 | 4096 | 32.00 |
| unsharded | rows::2 | gap=16K | 107.85 | 97.69–108.57 | 64 | 63.50 |
| unsharded | rows::2 | gap=64K | 107.87 | 100.71–115.67 | 64 | 63.50 |
| unsharded | rows::2 | gap=span | 109.70 | 105.12–115.30 | 64 | 63.50 |
| unsharded | rand16 | whole | 47.67 | 44.50–60.24 | 64 | 64.00 |
| unsharded | rand16 | partial | 55.61 | 51.82–56.82 | 1024 | 8.00 |
| unsharded | rand16 | perbox | 58.31 | 44.57–60.15 | 1024 | 8.00 |
| unsharded | rand16 | gap=0 | 53.32 | 45.54–54.44 | 960–1024 | 8.00 |
| unsharded | rand16 | gap=16K | 46.73 | 43.54–48.14 | 704–768 | 9.50–12.00 |
| unsharded | rand16 | gap=64K | 36.98 | 35.73–42.66 | 192–384 | 25.50–34.50 |
| unsharded | rand16 | gap=span | 48.39 | 43.79–60.69 | 64 | 47.00–63.50 |
| unsharded | all | whole | 99.09 | 91.92–100.82 | 64 | 64.00 |
| unsharded | all | partial | 472.05 | 436.22–504.97 | 8192 | 64.00 |
| unsharded | all | perbox | 419.85 | 375.13–426.45 | 8192 | 64.00 |
| unsharded | all | gap=0 | 105.22 | 102.56–124.79 | 64 | 64.00 |
| unsharded | all | gap=16K | 111.26 | 100.50–117.02 | 64 | 64.00 |
| unsharded | all | gap=64K | 107.62 | 103.99–117.30 | 64 | 64.00 |
| unsharded | all | gap=span | 113.78 | 101.63–118.32 | 64 | 64.00 |
| sharded | elem | whole | 39.20 | 38.63–41.62 | 64 | 64.00 |
| sharded | elem | partial | 3.34 | 3.17–3.76 | 64 | 0.00 |
| sharded | elem | perbox | 3.50 | 3.26–4.29 | 64 | 0.00 |
| sharded | elem | gap=0 | 3.59 | 3.12–4.13 | 64 | 0.00 |
| sharded | elem | gap=16K | 3.19 | 2.90–4.22 | 64 | 0.00 |
| sharded | elem | gap=64K | 3.26 | 3.15–4.14 | 64 | 0.00 |
| sharded | elem | gap=span | 3.49 | 3.11–4.21 | 64 | 0.00 |
| sharded | row | whole | 40.86 | 38.23–48.22 | 64 | 64.00 |
| sharded | row | partial | 41.14 | 40.95–45.74 | 131072 | 0.50 |
| sharded | row | perbox | 3.45 | 3.09–4.50 | 64 | 0.50 |
| sharded | row | gap=0 | 13.35 | 12.84–14.19 | 64 | 0.50 |
| sharded | row | gap=16K | 13.39 | 12.94–15.74 | 64 | 0.50 |
| sharded | row | gap=64K | 13.46 | 12.83–15.16 | 64 | 0.50 |
| sharded | row | gap=span | 13.05 | 12.93–15.08 | 64 | 0.50 |
| sharded | rows::8 | whole | 41.98 | 38.20–46.57 | 64 | 64.00 |
| sharded | rows::8 | partial | 772.90 | 730.13–796.31 | 2097152 | 8.00 |
| sharded | rows::8 | perbox | 54.44 | 45.60–59.37 | 1024 | 8.00 |
| sharded | rows::8 | gap=0 | 271.33 | 261.45–275.04 | 1024 | 8.00 |
| sharded | rows::8 | gap=16K | 273.68 | 266.69–275.17 | 1024 | 8.00 |
| sharded | rows::8 | gap=64K | 283.03 | 278.45–315.78 | 64 | 60.50 |
| sharded | rows::8 | gap=span | 285.78 | 284.12–299.62 | 64 | 60.50 |
| sharded | rows::2 | whole | 44.25 | 43.66–49.24 | 64 | 64.00 |
| sharded | rows::2 | partial | 3473.23 | 3330.85–3508.66 | 8388608 | 32.00 |
| sharded | rows::2 | perbox | 175.64 | 170.90–236.93 | 4096 | 32.00 |
| sharded | rows::2 | gap=0 | 1336.23 | 1276.54–1391.62 | 4096 | 32.00 |
| sharded | rows::2 | gap=16K | 1147.29 | 1035.59–1184.37 | 64 | 63.50 |
| sharded | rows::2 | gap=64K | 1134.51 | 1067.16–1149.39 | 64 | 63.50 |
| sharded | rows::2 | gap=span | 1100.19 | 1048.85–1202.33 | 64 | 63.50 |
| sharded | rand16 | whole | 43.22 | 42.17–45.32 | 64 | 64.00 |
| sharded | rand16 | partial | 760.77 | 724.01–784.41 | 2097152 | 8.00 |
| sharded | rand16 | perbox | 59.06 | 57.19–61.72 | 1024 | 8.00 |
| sharded | rand16 | gap=0 | 228.97 | 225.07–238.06 | 832–960 | 8.00 |
| sharded | rand16 | gap=16K | 222.38 | 217.51–226.38 | 640–832 | 8.50–11.50 |
| sharded | rand16 | gap=64K | 211.28 | 208.46–217.59 | 320–448 | 18.00–30.00 |
| sharded | rand16 | gap=span | 221.33 | 212.97–234.95 | 64 | 51.50–60.50 |
| sharded | all | whole | 49.25 | 48.49–58.01 | 64 | 64.00 |
| sharded | all | partial | 6773.74 | 6715.54–6854.60 | 16777216 | 64.00 |
| sharded | all | perbox | 418.28 | 373.37–453.07 | 8192 | 64.00 |
| sharded | all | gap=0 | 2579.53 | 2417.82–2610.11 | 64 | 64.00 |
| sharded | all | gap=16K | 2506.97 | 2404.10–2682.00 | 64 | 64.00 |
| sharded | all | gap=64K | 2501.09 | 2291.45–2606.61 | 64 | 64.00 |
| sharded | all | gap=span | 2612.75 | 2248.08–2684.43 | 64 | 64.00 |

## (d) async index (spike_async_index, REPS=15, defaults: in-memory store, 64 in flight)

```
latency  arm           median_ms  min_ms  max_ms  requests
1 ms     spy (#55)          15.8    14.2    18.9  272
1 ms     zarrs-index        15.6    13.7    16.9  272
1 ms     zarrs-decode       15.6    14.6    17.0  272
5 ms     spy (#55)          36.1    33.8    37.2  272
5 ms     zarrs-index        36.0    33.6    39.2  272
5 ms     zarrs-decode       36.5    35.2    37.9  272
```

## (e) indexer (spike_indexer, 15 reps)

```
codec | selection | arm | boxes or indexers | median us | min us | max us
uncompressed | [:, ::2] | A boxes (#50) | 512 | 18642 | 18093 | 21979
uncompressed | [:, ::2] | B indexer, partial decoder | 1 | 26626 | 25911 | 33585
uncompressed | [:, ::2] | B2 indexer, whole decode | 1 | 14497 | 13299 | 17121
uncompressed | oindex[64 rows, 64 cols] | A boxes (#50) | 3717 | 3030 | 2940 | 3681
uncompressed | oindex[64 rows, 64 cols] | B indexer, partial decoder | 1 | 179 | 175 | 226
uncompressed | oindex[64 rows, 64 cols] | B2 indexer, whole decode | 1 | 92 | 90 | 142
uncompressed | oindex[64 rows, :] | A boxes (#50) | 62 | 513 | 463 | 715
uncompressed | oindex[64 rows, :] | B indexer, partial decoder | 1 | 57 | 45 | 96
uncompressed | oindex[64 rows, :] | B2 indexer, whole decode | 1 | 24 | 19 | 52
zstd | [:, ::2] | A boxes (#50) | 512 | 20221 | 18234 | 31613
zstd | [:, ::2] | B indexer, partial decoder | 1 | 70049 | 63482 | 91826
zstd | [:, ::2] | B2 indexer, whole decode | 1 | 19189 | 18415 | 24432
zstd | oindex[64 rows, 64 cols] | A boxes (#50) | 3584 | 5218 | 5162 | 5442
zstd | oindex[64 rows, 64 cols] | B indexer, partial decoder | 1 | 3637 | 3540 | 3729
zstd | oindex[64 rows, 64 cols] | B2 indexer, whole decode | 1 | 2829 | 2787 | 2893
zstd | oindex[64 rows, :] | A boxes (#50) | 58 | 2803 | 2722 | 2896
zstd | oindex[64 rows, :] | B indexer, partial decoder | 1 | 3376 | 3260 | 3504
zstd | oindex[64 rows, :] | B2 indexer, whole decode | 1 | 2743 | 2672 | 3154

prove only, [:, ::2] over 1024 x W, 1024 x 1024 chunks | boxes A | ms A | boxes B | ms B
W=10240 | 5120 | 179.1 | 10 | 0.009
W=102400 | 51200 | 18531.2 | 100 | 0.069
```

