# Strata — Linux x86-64 / RTX 3000 fork

A specialized fork of the Strata inference engine for hybrid CPU+GPU serving of
Mixture-of-Experts GGUF models.  This tree is trimmed to exactly one target:

- **OS/CPU:** Linux x86-64, modern Intel and AMD desktop/server parts (the
  kernel dispatch probes AVX2 / AVX-512 / VNNI / VBMI at run time).
- **GPU:** NVIDIA GeForce RTX 3000 (Ampere, `sm_86`), 6–24 GB of VRAM.

Nothing else is supported: Windows, Apple Metal, ROCm, Intel GPUs, and other
NVIDIA generations are out of scope and their paths are not maintained here.
Every default, kernel and test in this repository is built and verified against
that target.

## Build

```sh
python3 configure.py
```

`configure.py` probes the machine, configures, and builds into `build-config/`
(`--no-build` to stop after configuration, `--clean` to start over, `--jobs` to
bound the build).  The result is `build-config/strata`.

For a profile-guided build, add the training artifact:

```sh
python3 configure.py --pgo --model /path/to/model.gguf
```

## Tune the flags for your card

The engine carries a few hundred opt-in switches; which ones pay off depends on
the model and the exact GPU.  `tools/tune_sm86.py` owns the server lifecycle,
sweeps a curated configuration table, and gates every run on character-identical
temperature-0 output before it will recommend anything:

```sh
python3 tools/tune_sm86.py --exe build-config/strata --profile run.json --model /path/to/model.gguf
```

`run.json` is the serving profile `strata serve` consumes; `--model` is recorded
in the report (the profile carries the model the server actually loads).  Useful
modes: `--list` prints the sweep table, `--only`/`--skip` narrow it, `--url`
attaches to an already-running server to measure its baseline.

## Serving

```sh
./build-config/strata serve --profile run.json
```

## Runtime knobs worth knowing

All of these are opt-in; with them unset the engine behaves exactly as its
defaults prescribe, and draft-side features cannot change a temperature-0
answer (the model verifies every drafted token).

| Variable | Effect |
| --- | --- |
| `STRATA_BASINKV=1` | Cap the resident KV working set by a VRAM budget (default 128 MiB, `STRATA_BASINKV_BUDGET_MIB`): attention-sink prefix and recent window first, then the highest-value older blocks. |
| `STRATA_MTP_EXPERTS_HOST=1` | Keep the MTP drafter's routed experts in pinned, mapped host RAM instead of VRAM; the draft graphs read them zero-copy. |
| `STRATA_SUFFIX_CORPUS=<path>` | Persist the speculative suffix drafter's token history across sessions (`STRATA_SUFFIX_CORPUS_MAX_TOKENS`, default 32768, bounds the file). |
| `STRATA_NVFP4_REPACK` | On by default: NVFP4 expert blocks are rewritten once at load time into the layout the AVX2/AVX-512 kernels load without shuffle chains.  `=0` restores the original layout. |
| `STRATA_KV_NVME_DIR=<path>` | Park cold KV chunks on NVMe (atomic writes, CRC-32 verified on every read) instead of letting them occupy host RAM. |

`STRATA_SEALKV` (SealKV-style 2/3-bit KV row format) and `STRATA_INK_VISION_KEEP`
(vision weights resident after the turn) exist as well; `tools/tune_sm86.py --list`
is the authoritative current table of everything the sweep knows about.

## Scope and guarantees

Bit-exactness is the house rule: a change that moves floating-point accumulation
order does not ship.  Optimizations land as new gated paths with parity tests
next to them, or not at all.  GPU-side behavior on real Ampere cards is measured
by the operator, not assumed by this document.

MIT — see `LICENSE`.
