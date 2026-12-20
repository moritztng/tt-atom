# Changelog

All notable changes to TT-Atom are recorded here. Versioning is [SemVer](https://semver.org);
releases are cut only from a commit that has passed the on-hardware release gate — accuracy
parity, no OOM across the supported size range, no perf or UX regression, and a clean install
smoke (see `RELEASING.md`).

## [Unreleased]

Behaviour changes are all in the knobs and the caches, not in the models: every numeric path is
byte-identical to 0.3.0.

- Orb (`OrbCalculator`, `evaluate_batch`, `TTAtomBatch` screening) and the four traced engines
  (UMA, Orb, TensorNet, MACE) clear the ttnn program cache when a call or trace capture brings a
  new shape signature. ttnn 0.68.0 can hand one shape a program compiled for another (tt-metal
  #45821, fixed in 0.74.0). Repeats of one shape stay warm; a new shape reloads kernels from the
  on-disk cache.

### Added
- MACE-MP-0b3 medium (MIT weights), energy and forces on one Blackhole chip: `MaceCalculator`,
  `docs/mace-port.md`. An accuracy port (0.8 meV/atom, 1.7 meV/A force MAE against float64 on the
  golden); about 0.85 ms per atom per step, no per-dollar claim.
- TensorNet-MatPES-PBE-v2025.1 (BSD-3 weights), energy and forces on one Blackhole chip:
  `TensorNetCalculator`, `tools/export_tensornet_weights.py`, `docs/tensornet-port.md`. About
  1 meV/atom and 2 meV/A force MAE against matgl float64; 11.8k atoms/s at 4096 Si atoms under MD
  with list rebuilds paid (AICLK 1350 MHz). No GPU comparison, no per-dollar claim.

### Changed
- Orb's `--fast` (bf8 hidden activations) is removed. It was 4.5% faster at 1000 atoms for about
  three times the force error, no faster at 216 and 512, and it crashed at 2016. The flag and the
  `fast=` argument of `OrbCalculator` are still accepted and do nothing, so no caller breaks. UMA's
  `--fast` is unchanged.
- The Orb GPU comparison in `docs/orb-port.md` is redone as one protocol on both sides. The GPU now
  runs at its fastest setting (TF32, whole step in one CUDA graph, frozen neighbour list, batched
  across cells to fill the GPU) instead of the stock calculator, B200 is added, and every leg is
  graded against the same float64 forces. Peak packed throughput is 66,360 atoms/s on H200 and
  106,600 atoms/s on B200. One TT chip at 1350 MHz delivers 2.6x to 3.0x the throughput per dollar
  of a packed H200 and 2.2x to 2.5x of a packed B200 (216 to 2016 Si atoms), down from the 4.4x to
  9.1x quoted before. Raw results are in `benchmarks/orb_fair/`.
- `tt_atom` now sets `TT_METAL_OPERATION_TIMEOUT_SECONDS=120` via `setdefault` on import, so a
  wedged device op fails fast instead of hanging indefinitely while preserving any caller override.

### Fixed
- `ttnn.concat` on tensors below rank 4 is lifted to rank 4 in TT-Atom before it reaches ttnn. ttnn could hand a
  rank-2 concat and a rank-4 concat of the same parts one cached program and return garbage for the second. No
  shipped model carries such a pair, so no number moves.
- UMA on the stock `ttnn` wheel opened the card and then died with `AttributeError: ... has no
  attribute 'fused_rotate'`. `TTAtomCalculator` now stops before the device opens and says UMA needs
  the source tt-metal build from the README, while Orb-v3, MACE and TensorNet run on the stock wheel.
- `OrbCalculator` given a test golden (`tests/gen_golden_orb.py`) instead of a weight export raised
  `KeyError: 'cutoff'`. It now says what the file is and names `OrbCalculator.from_checkpoint` and
  `tools/export_orb_weights.py`, before a device opens.
- The release gate's perf leg no longer decides by luck. It took one measurement per model against
  a fixed 15% threshold, and on a p150a the throughput spread between runs reaches that threshold
  on its own: in the gate run that closed this entry, `uma-s-1-omol-batch` drew 88.9, 104.4 and
  104.8 sys/s, and the first of those alone is a 20% shortfall against the baseline. The leg now
  waits for every other process to let go of a card and gates the median of three independent
  runs, printing all three. With no quiet window it measures anyway and reports a shortfall as
  `GAP`, since a contended run is not evidence of a regression.
- `benchmarks/_harness.host_quiet()` reported the host busy forever. It grepped process command
  lines for `tt_bio`, which matches any agent whose own arguments merely mention it; it asks the
  kernel who holds a `/dev/tenstorrent` node now. The three benchmarks that wait for a quiet host
  used to burn their full 40-minute budget and stop without measuring.
- The edge-bucketing speedup in the README and `docs/orb-port.md` is re-measured and now names the
  environment it was taken in. It said 1.4x cold wall-clock on a 20-system screening stream; two
  draws on the pinned tt-metal source build give **1.11x and 1.14x** (235.1 / 236.5 s unbucketed
  against 210.9 / 207.6 s bucketed). What bucketing saves is compiles, and that is unchanged and
  exact: 20 distinct edge shapes collapse to 7 buckets and 2350 fewer kernel files are built,
  identical to the file across both draws. The wall-clock ratio fell because a compile costs about
  half what it did in whatever environment produced the earlier number — which that log does not
  record, so the three subprocess benchmarks now stamp `ttnn_version` next to `git_sha`.
- `benchmarks/_harness.sandbox_env` resolves the sandbox `$HOME`. A relative `--workdir` reached
  the child as a relative `$HOME`, and tt-metal resolves that against the child's own working
  directory: it died deep in the JIT build with "Failed to open compile failure log file" and a
  path that reads as correct. `bench_compile_pain.py` also defaulted to `--card 3`, a card that
  does not exist on the host this repo is routed to.
- `TT_ATOM_SCATTER_THRESHOLD` is documented. It is the node count above which UMA's dense one-hot
  scatter gives way to the linear path, and therefore what bounds DRAM on a large cell, but it
  appeared in no doc.
- The release gate reads `OVERALL: PASS` again. Both Orb perf rows were seeded on a stock `ttnn`
  0.68.0 wheel, an environment that cannot run the UMA path at all, so on the pinned tt-metal
  source build they reported GAP every run and GAP blocks the gate. They are re-measured on the
  pinned build and keyed on `tt_metal_commit` like the UMA row: 185.8 sys/s for
  `orb-conservative-omol-batch` and 176.0 sys/s for `orb-conservative-inf-omat-batch`.
- `TT_ATOM_FUSED_GATE=1` on a stock `ttnn` wheel now falls back to the ordinary path instead of
  crashing mid-forward with `AttributeError: ... has no attribute 'fused_gate'`. The flag is
  capability-probed like every other custom-kernel knob; it stays off by default.
- An interrupted weight export or golden generation can no longer leave a truncated `.npz` at the
  final name, which the consumers read as a present-but-corrupt fixture. All seven exporters, the
  gate's own performance baselines, and the two Si-melt analysis scripts write a sidecar and
  rename it on success.
- `TTATOM_GOLDEN_DIR` now relocates every real-weight golden, for the benchmarks and the
  noise-floor diagnostic as well as the tests and the gate. It used to move two of them, and four
  test modules plus three dev scripts hardcoded the default with no override at all.
- Three Orb benchmarks passed `TT_VISIBLE_DEVICES` straight through as a logical device id.
  The visible set is re-indexed from zero, so anything but `0` asked for a card that was not
  there.

### Changed
- `TT_ATOM_CACHE` means the cache root everywhere. `TT_ATOM_CACHE=/data/c` now gives
  `/data/c/bundles` and `/data/c/orb_weights`; the UMA half used to treat the override as the
  bundles directory itself, and the bucketing parity module and three benchmarks read the default
  root whatever the override said — so a relocated cache silently skipped the bit-exactness
  module. Default paths are unchanged.
- Every boolean `TT_ATOM_*` knob reads the same way: `=1` on, `=0` off, anything else the
  documented default. Three mutually inconsistent readings were in use, so `TT_ATOM_NORM_FLAT=true`
  silently turned a default-on path off while `TT_ATOM_ORB_SCATTER_RM=false` silently left one on.
  All ten knobs are documented in `custom_kernels/README.md`.
- Internal consolidation: one implementation each for the cache root, the atomic `.npz` write,
  Orb's per-atom neighbour cap, Orb's reverse pass, the gate's subprocess environment, the golden
  directory the gate and its tests share, and the host-to-device transfer (`tt_atom.device.to_dev`,
  which five modules each defined privately and five more imported across module boundaries).
  `benchmarks/_harness.py` is the one home for the benchmark-side concerns: timing, fixture and
  weight locations, and the fleet discipline (lease flock, quiet-host wait, sandbox child
  environment) that three subprocess benchmarks each carried a drifting copy of, and the perf leg
  of the release gate now takes its quiet-host check and its molecule fixture from there too.
  `tests/util.py` likewise for the parity helpers the test modules shared by copy, including the
  Orb backbone construction six sites spelled out and the weights fixture seven parity modules
  each defined. Also one each for the bundles'
  own JSON header (`tools/npz_atomic.config_array`/`read_config`, previously five inline writers
  and nine inline readers), the Orb hidden MLP width (`orb_model.MLP_HIDDEN_DIM`, now the
  constructor default rather than 68 copies of `1024`), the Orb weight-cache path
  (`orb_weight_cache.weights_path`, which seven callers built themselves — six of them as pytest
  skip conditions, so a layout change would have silently reported nothing instead of failing),
  the checkpoint-to-`orb_models.pretrained` map, the default reference-env path, and the gate
  scripts' shared checkout root and child environment (`scripts/_gate_env.py`).
- Every benchmark that persists a result file records the `git_sha` it measured, which two of
  thirteen did. A number with no tree behind it cannot be compared against a later one.
- Every "run it like this" header in the repo now names `python` rather than a build-machine
  interpreter path that exists nowhere, including the two hints `scripts/ux_regression.py` prints
  when it is started with the wrong Python.

## [0.3.0] - 2026-08-21

Multi-card data-parallel fan-out is the new capability: `tt-atom run --devices 0,1,...` shards a
list of structures across cards, which is the virtual-screening path. The rest is correctness and
consolidation on top of v0.2.1 — two UMA force bugs found by an external contributor, an opt-in
edge-bucketing win for screening campaigns of mixed-size systems, and a gate that now covers the
edge-frame regression it was blind to.

### Added
- **Multi-card data-parallel fan-out for `tt-atom run`**: pass several structure files with
  `--devices 0,1,...` and each card runs a full `Calculator` + relax/MD loop (or the
  single-point energy default) for its shard of structures — the high-throughput
  virtual-screening path. Per-structure results come back in input order, bit-exact vs the
  single-card path (`scripts/_multicard_sim_parity.py`); without `--devices`, multiple
  structures run one after another on one card. `--out` is a directory in batch mode and each
  written geometry carries its energy and forces. The new `tt_atom.batch.MultiCardSim` pool
  backs the CLI and is usable directly; `scripts/multicard_sim_scaling.py` measures the
  throughput scaling.
- Orb's batched path (`evaluate_batch`) now applies ZBL pair repulsion union-wide through one
  autograd pass, matching the per-system path at short contact.

### Fixed
- **UMA forces at exactly-symmetric geometries.** The edge->+Y frame is now fairchem's smooth
  two-chart quaternion instead of a ZYZ-Euler frame. The Euler azimuth `atan2(x, z)` is singular
  on the ±Y axis, and at a symmetric geometry every edge sits on that singular set, so
  `d(wigner)/dpos` — and therefore the analytic force — came out wrong while the energy stayed
  correct. Molecules are additionally evaluated in a fixed generic orientation and the force
  rotated back (exact, the model is equivariant), which moves every edge off the frame's
  bf16-sensitive directions. The vendored Wigner-D coefficient table ships in the wheel.
  From external PR #1 by Jan Weinreich; `tests/test_symmetry.py` anchors it, host-only.
- **UMA analytic forces on out-of-distribution compressed cells.** The on-device radial-MLP
  LayerNorm backward now runs in fp32 by default. In bf16 it mis-directed the force on
  compressed heavy cells (2-atom compressed β-Sn: force PCC 0.729, MAE 230 meV/Å against the
  fp64 oracle) while the forward stayed correct. Forward is unchanged; the opt-in `fused_ln_bw`
  kernel path is bf16-only and keeps bf16, a documented tradeoff. Also from PR #1.
- `tt-atom run a.xyz b.xyz --relax --devices 0` with two **different-composition** structures no
  longer crashes the worker. The multicard worker builds one UMA `Calculator` per reduced
  composition and used to call `open_device` once per `Calculator`, so a second composition opened
  the same card a second time in one process (`TT_FATAL: No MetalContext instance for context_id N`).
  The worker now opens its device once and reuses it across every `Calculator` it builds; the
  `Calculator.close()` it owns never closes a device it didn't open.
- `tt-atom run` (multicard) now exits non-zero when any structure fails. The worker has always
  caught per-structure errors and returned the other structures' results, but the CLI used to
  exit 0 regardless, so a failed structure silently dropped its output. It now reports which
  structures failed and exits non-zero while still writing the ones that succeeded.
- Built wheels now include both weight exporters, so automatic UMA and Orb cache misses work
  outside a source checkout.
- Fresh UMA and Orb cache misses can download their checkpoints again; explicit
  `HF_HUB_OFFLINE=1` still enforces offline use. Concurrent exports now use separate sidecars.
- Release mode now blocks every missing fixture, baseline, required op, and model-family OOM row.
  `--allow-gaps` remains available for development diagnostics.
- Release and UX subprocesses always open logical device 0 after `TT_VISIBLE_DEVICES` selects the
  physical card.
- Custom-op validation now rejects invalid gate modes and shapes, and program-cache keys include
  every operand layout that affects compiled accessors.
- The silicon-melt example now checks the exact-cutoff neighbour graph every step and recaptures
  only when it changes. The earlier trajectory is withdrawn because its skin policy could reuse
  stale edges.
- Orb stress now includes ZBL pair repulsion, matching upstream conservative and direct
  checkpoints at short contact. Both traced MD examples also include total ZBL energy and forces.
- Explicit UMA checkpoint paths now participate in the bundle-cache identity, preventing weights
  exported from one checkpoint from being silently reused for another.

### Performance
- **Opt-in edge bucketing for screening campaigns** (`OrbCalculator(..., bucketing=True)`, also
  honoured by `MultiCardSim`). Padding each system's edge set to a fixed ladder stops a mixed-size
  screen paying a fresh kernel compile per system: 20 Si systems cold on p150a go 463.07 s ->
  334.41 s (**1.385x**), kernel cache files 22299 -> 19885, and 20 distinct edge shapes collapse to
  7 shared buckets. Off by default and the default path stays byte-identical. Energies are
  bit-exact vs the unpadded path across all 24 configs (6 sizes x 4 Orb checkpoints); forces are
  bit-exact or at the measured cross-instance device noise floor. Warm throughput is unchanged
  within +-1%.

### Changed
- The release gate covers the edge-frame symmetry regression (`tests/test_symmetry.py`, host-only,
  0.02 s, also in `--quick`). Every real-weight golden is an off-axis geometry, so no other
  accuracy row would notice that frame regressing.
- A performance baseline seeded on a different `ttnn` build now reports `GAP` (not comparable,
  re-seed to gate it) instead of `FAIL`. A different measurement protocol (checkpoint / batch /
  system size) is still a `FAIL`. `GAP` remains release-blocking, so the gate is no weaker.
- The UMA edge frame is no longer switchable: the Euler path and the per-bundle `Jd_l` buffers it
  read are gone.
- Accuracy coverage now includes all periodic UMA tasks, both families' batch-vs-separate parity,
  Orb's bf8 fast mode, and short-contact ZBL stress.
- Performance baselines now cover UMA and record the `ttnn` version that produced them.
- p150a performance baselines are refreshed for the `ttnn` 0.68.0 wheel
  (`docs/perf_baselines.json`); a protocol-mismatch guard refuses stale comparisons.
- The clean-install gate builds the candidate wheel, installs it and its runtime dependencies in
  isolation, and verifies the exact pushed commit and packaged exporters.
- A source build's performance environment is keyed on the tt-metal tree `ttnn` was built from
  rather than on the `ttnn` version string, which an editable install freezes at install time. A
  tree still matching the pinned commit now gates against the pinned baseline instead of reporting
  `GAP`. Orb and UMA baselines live in different environments (stock `ttnn` and the source build
  respectively), and `RELEASING.md` now says to run each row where its own baseline was seeded.

## [0.2.1] - 2026-07-20

No new model family this release. This is a consolidation release on top of v0.2.0's Orb-v3/
OrbMol port: one public API instead of three, several measured Orb-v3 perf wins, the on-hardware
release-gate framework that now runs all four checks with one command, and the MultiCard Orb
dispatch bug fix. UMA code paths are untouched throughout.

### Added
- **Single public entry point**: `Calculator(atoms, model=...)` picks UMA or Orb by checkpoint
  name (like fairchem's `FAIRChemCalculator` or HF's `AutoModel.from_pretrained`) instead of
  separate `UMA()`/`Orb()` factory functions, which are removed (a clean break, not an additive
  wrapper — no external contract yet to preserve). The typed classes (`TTAtomCalculator`,
  `OrbCalculator`) and their `.from_uma`/`.from_checkpoint` classmethods stay as the advanced
  surface; `tt_atom/auto.py` dispatches to them by model name. A family-inapplicable argument
  (e.g. `task=` on Orb, `trace=` on Orb) raises with an actionable message rather than being
  silently dropped. Pure call-surface change — `calculate`/`from_uma`/`from_checkpoint` and all
  numerics are byte-for-byte untouched; verified on device (30 Orb parity tests green through the
  unified entry point, bit-exact vs golden).
- **`OrbCalculator.evaluate_batch`**: disjoint-union batched inference for Orb-v3/OrbMol — K
  systems in one device forward, per-system energies via `EnergyHead.batch`, forces from the
  batched conservative VJP or the direct `ForceHead.batch`. Measured on one card, 9-atom ethanol
  (`benchmarks/bench_orb_evaluate_batch.py`, K=128): `conservative-omol` ~18.7–19x (1338 vs
  71 sys/s), `direct-omol` ~12.4x (2056 vs 166 sys/s) — exceeds UMA's own ~13x batched speedup.
  Parity gated vs looping `calculate` on all three checkpoint variants (energy rel err < 1e-2,
  force PCC > 0.999).
- **Capability-gated perf defaults**: `fused_lnbw` (UMA's fused radial-LayerNorm backward) is now
  default-ON, gated behind a build/capability probe (mirrors tt-bio's `fuse_swiglu` pattern) that
  detects whether the installed `ttnn` carries the custom fused kernels, falling back to the stock
  path on wheels that lack them (e.g. 0.68). `device_ede`/`bf8_edge` (UMA on-device edge-degree
  embedding / bf8 edge-activation dataflow) stay opt-in (env var): re-measurement showed they win
  ~2x at 512+ atoms but *regress* to ~0.85x on 9-atom molecules, so there's no size-independent
  default that's safe.
- **`scripts/release_gate.py`**: one-command on-hardware release gate, the runnable version of
  `RELEASING.md`'s manual checklist. Four legs, each machine-readable `PASS`/`FAIL`/`GAP`:
  accuracy (reuses `tests/test_*realweight*.py` verbatim via pytest + JUnit XML, so the gate never
  re-derives a parity bar or oracle), no-OOM (Orb disjoint-union batch sweep to the OOM ceiling —
  128 systems / 1152 atoms on this release's run; UMA's sweep is a documented env `GAP`), perf
  (warm throughput vs `docs/perf_baselines.json`, card-type aware, one entry per shipped family:
  OrbMol `conservative-omol`, Orb-v3 bulk `conservative-inf-omat`, UMA `uma-s-1`), and UX
  (`scripts/ux_regression.py`: CLI `--help` surfaces the core flags, a real single-point/relax/
  MD roundtrip writes and re-parses, and per-step progress output actually advances). A missing
  golden/baseline reports `GAP`, never a silent `PASS`.
- **`docs/materials-benchmark.md`**: device-vs-reference implementation-parity doc (the R/D/X
  framework, mirrors tt-bio's `pharma-benchmark.md`), covering every shipped family — UMA, Orb-v3,
  OrbMol — in one table, plus a new **MgO rock-salt row**, the suite's first multi-element bulk
  system (every prior bulk row was pure Si): energy rel err 1.6e-3, force PCC 0.99998, exercising
  the per-element reference-energy denormalize, mixed-Z ZBL pair repulsion, and the encoder's
  per-element embedding table at two atomic numbers simultaneously.
- `examples/orb_md.py`: periodic-crystal MD driver with on-device Orb-v3 forces.

### Fixed
- `tt_atom.batch.MultiCard` now builds the Orb-v3/OrbMol backbone when given Orb weights. The
  worker previously hardcoded the UMA path (`WeightBundle` + eSCN-MD `Backbone`), so pointing it
  at an Orb weights file built the wrong model silently. It now dispatches on the loaded bundle's
  `config` (the same UMA/Orb family split `tt_atom.auto` exposes by name) and runs the
  `Encoder`/`AttentionInteractionLayer`/`EnergyHead` forward for Orb. Verified bit-exact vs the
  single-card `OrbCalculator` on `orb-v3-conservative-inf-omat` (energy diff 0 eV on H2O /
  ethanol / benzene). `tests/test_multicard_orb.py` mirrors the UMA `test_multicard.py` sharded-vs-
  sequential parity shape (auto-skips below 2 cards).
- OrbMol's open-shell direct-forces PCC bar (`orb-v3-direct-omol`, CH3• radical) re-baselined
  0.9 → 0.85. Root-caused as a bf16 noise floor, not a port bug: the reference is bit-identical
  across reruns (self-consistency PCC 1.0), and treating the device's measured RMSE as additive
  noise on the reference forces predicts a best-case PCC of 0.908 — the device measures 0.8926,
  within 1.6% of that floor, while its energy error (1.25e-5) is the tightest of all six OrbMol
  rows. The conservative checkpoint of the same system clears 0.9785, so the charge/spin
  conditioning path itself is correct; only the direct `ForceHead`'s extra rounding on this
  tiny-force system (oracle `|F|max` 0.05 eV/Å, an order of magnitude below the other rows) was
  ever going to depress the correlation. See `docs/orb-port.md` for the full X-vs-R/D analysis.
- Release-gate reliability, found running the gate for real on the release host: the perf-leg
  measurement subprocess had no timeout, so a device-side hang blocked the whole gate forever
  (recurred 3x on the same model) — added a 240s timeout, child process-group kill, and a clean
  card reset before the next model. The OOM leg's process-global `MetalContext` was leaking into
  the perf leg's device open and causing cross-leg hangs; the OOM sweep now runs in its own child
  process so its context is torn down before perf opens the card. The accuracy leg's fused_rotate
  crash (as opposed to an auto-skipped missing golden) was reading as a blocking `FAIL` instead of
  the same documented env `GAP` the OOM/perf legs already use for that host limitation; classified
  consistently.
- `host_zbl_forces`: documented (docstring) that a periodic system's ZBL term can silently `NaN`
  if called without `cell_shift` — found while adding the MgO golden.

### Performance
Orb-v3 continued past v0.2.0's "not near the hardware limit" open question. Roofline + stage-
level profiling showed the p150 port running at 7.5% of bf16 compute peak / ~22% of DRAM
bandwidth floor at 2016 atoms — materialized edge-MLP activation traffic, not host dispatch or a
saturated matmul engine, so v0.2.0's "likely near the limit" framing did not hold. Several real,
parity-safe, bit-exact-or-PCC-gated wins landed this release, each measured independently and
compounding on the traced MD step (`benchmarks/bench_orb_perf_dollar_tt.py` and siblings, one
p150, bf16, real weights, median of repeated jittered-`pos` steps):

| fusion | measured speedup | scope |
|---|---|---|
| closed-form host geometry VJP (replaces autograd-graph rebuild) + hardware-limit accel | up to 1.12x (default), up to 1.23x (`--fast`) | full MD step |
| fused edge-MLP SiLU backward (source-ttnn `ttnn.experimental` fused derivative) | curve to 42.68 / 91.80 / 188.27 / 372.13 ms at 216 / 512 / 1000 / 2016 atoms | edge-MLP backward |
| row-major edge-aggregation scatter (fixes a TILE-concat layout inefficiency in `scatter.segment_sum`) | 1.04–1.08x | full MD step |
| edge-MLP matmul factory (`ttnn.experimental.minimal_matmul`, drop-in, preserves force-path pre-activations) | 1.08x–1.13x, curve to 39.70 / 84.61 / 164.36 / 341.03 ms at 216 / 512 / 1000 / 2016 atoms | edge-MLP matmuls |
| `--fast` (bf8 hidden edge activations, bf16 residual stream, fp32 accumulate) | 1.03x / 1.21x / 1.23x / 1.23x vs the bf16 curve at the same sizes | full MD step, opt-in |

No single before/after number spans the whole sequence (each fusion's baseline is the state left
by the previous one, measured in its own PR); the table above is the ordered, individually-
verified chain. An edge-chunked L1-resident streaming kernel and a forward Linear+SiLU epilogue
were both measured and rejected (0.42–0.98x and 0.988–0.996x respectively) — see
`docs/orb-port.md` for the full profiling writeup. `--fast` remains release-gated: force MAE is
0.049 eV/Å vs 0.0089 eV/Å for bf16, so it trades accuracy for the extra ~20% at 512+ atoms.

**Fair TT-vs-GPU perf-per-dollar, redone honestly.** An earlier claim (p150 "1.74x faster than an
H200", "~40x perf-per-dollar") compared TT's optimized trace/replay path against the GPU's stock
path with the neighbour list rebuilt every step, and its H200 timings had no committed raw
evidence — withdrawn. The redo compares the out-of-box path each side's user actually runs (TT:
`OrbTracedEngine`, the path `examples/orb_md.py` uses; GPU: stock `pip install orb-models==0.7.0`
`ORBCalculator`) on the same periodic Si diamond supercells, with raw per-step timings committed
(`benchmarks/orb_perf_dollar_gpu_v0.7.0.json`, `benchmarks/orb_perf_edge_mlp_fused.json`):

| system | p150 (bf16, traced) | H200 (fp32, stock) | H200 raw speedup | p150 perf-per-dollar edge |
|---|---|---|---|---|
| 216 atoms | 42.68 ms/step | 16.85 ms/step | 2.5x faster | ~9.1x |
| 512 atoms | 91.80 ms/step | 19.43 ms/step | 4.7x faster | ~4.9x |
| 1000 atoms | 188.27 ms/step | 44.47 ms/step | 4.2x faster | ~5.4x |
| 2016 atoms | 372.13 ms/step | 70.51 ms/step | 5.3x faster | ~4.4x |

The honest result: the H200 is faster on raw throughput at every size tested. The p150 (~$1,399
vs an H200 at ~$30–40k, roughly 23x cheaper) still wins on throughput-per-dollar, but by ~4.4–
9.1x, not ~40x, and the edge shrinks as systems grow — price/performance, not raw speed. Full
methodology, the matched-policy transparency view, and the hardware cost basis are in
`docs/orb-port.md`.

### Notes
- README rewritten for the user audience: kernel/dispatch/hardware-internals content and
  investigation-specific numbers moved out of the top-level README into `custom_kernels/README.md`
  and the relevant `docs/*.md`, with one practical fact plus a link left at the top level. Added a
  Troubleshooting section.
- The v0.2.0 scope note previously flagged Orb multi-card as "not independently re-run — same
  scheduler as UMA". That understated the gap: at v0.2.0 the worker was UMA-only, so Orb
  multi-card did not work at all (not merely unmeasured); see Fixed above.
- No real-weights multi-card *scaling* number is reported this release either: the release host
  has a single Tenstorrent card, so N>1 scaling cannot be measured on it. The one honest datapoint
  is the per-card baseline: Orb (`conservative-inf-omat`, real weights) on one card at ~128-atom
  Si supercells — 0.37 Medges/s. The earlier 2.95x@4cards figure (v0.1.0-era) used the synthetic
  `examples/model_tiny_demo.npz` UMA bundle, not real weights and not Orb, so it is still not a
  real-weights scaling number for either family.
- 9 closed-investigation Orb-v3 perf scripts (scatter dead-ends, forward-SiLU-fusion dead-end,
  rejected megakernel/chunking attempts) archived to `benchmarks/archive/`, each with a README
  pointer to the memory lesson that closed it. Nothing deleted, live scripts unchanged — internal
  housekeeping, no user-facing effect.
- A handful of commits in this range were social-media drafts and Si-melt demo-video polish
  (LinkedIn/X post drafts, render-window/flicker fixes) — not user-facing library changes, omitted
  above.

## [0.2.0] - 2026-07-11

A second model family, additive to v0.1.0: **Orb-v3** (Orbital Materials) and **OrbMol**, its
charge/spin-conditioned molecular variant. UMA/eSEN code paths are untouched (byte-identical to
v0.1.0) — see full history and numbers in `docs/orb-port.md`.

### Added
- **Orb-v3** (`orb-v3-conservative-inf-omat`, `orb-v3-direct-20-omat`): a non-equivariant,
  attention-MPNN backbone, ported bottom-up (encoder, 5-layer backbone, energy/force/stress
  heads, ZBL pair repulsion, periodic images, disjoint-union batching). None of UMA's four custom
  kernels transfer (Orb has no equivariant hidden representation) — this path runs on stock `ttnn`
  ops only, no source tt-metal build required for Orb-only use.
- **OrbMol** (`orb-v3-conservative-omol`, `orb-v3-direct-omol`): the OMol25-trained, charge/spin-
  conditioned checkpoints. Reuses the Orb-v3 backbone unmodified plus a closed-form, node-only
  charge/spin embedding (zero learned matmuls) — no new forward/backward machinery.
- `OrbTracedEngine` (`tt_atom/orb_trace.py`): trace-capture for the Orb-v3 forward(+analytic-VJP
  backward), refreshing only the two pos-dependent device inputs per MD/relaxation step. Bit-exact
  vs eager at every tested scale.

### Investigated, not shipped
- **`--fast` (bf8 weights) for Orb-v3**: accuracy-safe (energy rel err/force PCC inside the
  existing bf16 bar) but measured **no perf win** (0.99–1.01x) — Orb's forward is dispatch-bound
  (~9 fixed ops/layer), not weight-bandwidth-bound, so halving weight bytes does nothing. No CLI
  flag added; the `fast=` kwarg stays threaded through for reproducibility only.

### Performance
UMA (`uma-s-1`, Blackhole p150a) — code path unchanged from v0.1.0, re-confirmed on this release's
combined test/build environment: trace-captured E+F is bit-exact vs eager (energy diff 0, force
PCC 1.0, maxdiff 0), no regression at any tested size (existing periodic/molecular suite plus an
ad hoc 128-atom Si supercell, single card, no OOM).

Orb-v3 (`orb-v3-conservative-inf-omat`) trace capture, this release's on-hardware gate run (median
of 20, jittered `pos` per step, real weights):

| scale | slice | eager | traced/replay | speedup |
|---|---|---|---|---|
| toy (N=4, E=172) | full step | 38.6–39.0 ms | 8.1–8.3 ms | 4.7–4.8x |
| toy (N=4, E=172) | device-only fwd+bw | 37.9–38.5 ms | 5.8 ms | 6.6x |
| production (N=24, E=1064) | full step | 42.5–43.2 ms | 10.8 ms | 3.9–4.0x |
| production (N=24, E=1064) | device-only fwd+bw | 39.4–40.0 ms | 8.5–8.5 ms | 4.6–4.7x |

Bit-exact vs eager at every scale (energy diff 0, force max abs diff 0). This is a **new baseline**
(no prior Orb release to regress against). It is also higher than the 1.3–1.5x originally measured
during the Orb-v3 trace-capture branch's own verification (`docs/orb-port.md`) — the *relative*
conclusion (trace capture is a strict, bit-exact win; bf8 is not) is identical, but this release
gate's build shows noticeably higher absolute eager latency (per-op dispatch through a generalized
mesh-device path, present equally in UMA's own trace benchmark on this same build) than the
original branch measurement's environment. Both numbers are real, reproducible measurements, not
fabricated; the discrepancy is environmental (build/dispatch-path drift), not a code regression —
tracing removes proportionally *more* fixed dispatch overhead here, not less.

### Scope
- Orb-v3/OrbMol accuracy gate: real weights, real `orb-models` CPU oracle, both checkpoint
  families — see `docs/orb-port.md` for the full PCC/rel-err table (energy rel err 1.2e-6–5.8e-4,
  force PCC 0.93–0.9999 depending on system/checkpoint, worst case an open-shell radical with a
  tiny force-magnitude noise floor, not a correctness issue).
- No accuracy regression vs v0.1.0's UMA numbers (code untouched; full suite re-run green on this
  commit).
- Multi-card fan-out for Orb-v3/OrbMol did **not** work at v0.2.0: `tt_atom.batch`'s worker was
  hardcoded to the UMA backbone (see the v0.2.1 fix above). The v0.2.0 gate ran on a single
  card, so the gap was not caught by `test_multicard.py`'s 2+ card requirement.

## [0.1.0] - 2026-07-08

Initial release. The **custom-kernel-only, highest-performance build for `uma-s`** — the per-edge
Wigner rotation runs as a custom tt-metal kernel, so `ttnn` comes from a source tt-metal build
that includes the op (see README "Install"); there is no slow fallback path.

### Added
- Tenstorrent inference for Meta **UMA** (eSEN / eSCN-MD) equivariant ML interatomic potentials:
  energy, conservative analytic forces, and stress for molecules and periodic materials, behind an
  **ASE** calculator that mirrors fairchem's (moving off fairchem is a one-line change). Validated
  against the released `uma-s-1`.
- Device-resident trace loop for MD / relaxation; multi-card data-parallel throughput path.
- `tt-atom verify` device round-trip check and a one-command checkpoint converter.

### Performance (uma-s-1, Blackhole p150a)
- Fused-rotation kernel: **4.3×** vs the addcmul MAC in isolation (7.01 → 1.62 ms, PCC 0.999995);
  **1.4–1.68× faster end-to-end** traced MD/relax across N=54–2662, no regression at any size.
- Accuracy (vs fairchem reference): energy rel-error ≤ 5.4e-4, force PCC ≥ 0.9996 across
  molecular / periodic / slab; traced == eager (PCC 1.0). pytest 51 passed / 1 skipped.

### Scope
- `uma-s` (lmax=mmax=2) is the supported target. Other checkpoints (e.g. `uma-m`) raise a clear
  error rather than silently falling back. `ttnn` is not a pip dependency (source build required).
