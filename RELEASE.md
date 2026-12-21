# Release dossier — GPU-Accelerated AI-RAN PHY Lab v0.1.0

> Historical release dossier: records the planning state of v0.1.0, not current validation or publication instructions. Do not rerun the tag/publish commands below. See [README.md](README.md), [the technical guide](docs/TECHNICAL_GUIDE.md) and the repository's Releases page for the current state.

**Status: ready to tag for the CPU half; the CUDA half is measured but unvalidated on hardware.**

| | |
|---|---|
| Version | v0.1.0 |
| Branch | `main` |
| Commit | tagged from `main` at release time |
| License | MIT (`LICENSE`) |
| Tests | **70 passed / 11 skipped (GPU, CUDA and Sionna self-skip without hardware)** |

## 1. What is being released

A wireless-PHY research stack: OFDM link, channel estimation with a hand-written CUDA
kernel plus cuSolver/cuBLAS, a Sionna 5G BLER link, and link adaptation.

This release is honest about what it has *not* shown. Three previously published claims
are withdrawn with their evidence (`results/BENCHMARK_DISCREPANCY.md`,
`results/GROUND_TRUTH_FIX.md`), and the ground-truth bug that invalidated every
channel-MSE number in the repository is documented rather than quietly patched.

## 2. Code and tests

`airan_phy_lab/` (OFDM, channel, estimators incl. the new DFT and MMSE interpolation,
CUDA kernels), `benchmarks/` (CPU-vs-GPU with three baselines, MSE vs SNR, the full chain
audit), `csrc/` (standalone CUDA binary), `notebooks/colab_gpu_benchmark.ipynb`.

```bash
pip install -r requirements.txt && pytest -q
```

## 3. Results shipped

`results/chain_audit.json` (every convention checked against a closed form),
`results/mse_vs_snr.json`, `results/end_to_end_run.md`, `results/figures/`.
`results/windows_cpu_run.md` is kept but **marked invalid**.

## 4. Documentation

`README.md`, `docs/NVIDIA_REVIEW.md` (claim-by-claim, with withdrawals), `ROADMAP.md`.

## 5. Demonstration

No interactive demo. The entry point is `notebooks/colab_gpu_benchmark.ipynb`, which
runs the CUDA path end to end on a free GPU: detects the device, selects the architecture,
compiles, executes the GPU tests that otherwise self-skip, and records hardware and
software versions with every number.

## 6. Installation

```bash
pip install -r requirements.txt            # CPU
pip install -r requirements-gpu.txt        # + CuPy, needs CUDA
```

## 7. Reproduction

```bash
python benchmarks/verify_chain.py --json results/chain_audit.json
python benchmarks/mse_vs_snr.py --json results/mse_vs_snr.json
python benchmarks/benchmark_cpu_gpu.py --json results/cuda_benchmark.json   # needs a GPU
```

## 8. Limitations, stated up front

- **The speedup claim is withdrawn.** Two committed records of the same RTX 4090
  measurement disagree 5.3x at N=1024 (24.81x vs 133.6x). Unresolved.
- **No CUDA measurement in this release was taken on hardware by this session.** The
  four GPU tests self-skip without a device.
- The MMSE interpolation gain of up to +27 dB is the value at 40 dB SNR in one
  configuration; absolute MSE per SNR and the conditions are in `GROUND_TRUTH_FIX.md`.
- SISO, single codeword, synthetic channel, simplified MCS table.

## 9. Publication procedure

```bash
git checkout main && pytest -q
git tag -a v0.1.0 -m "GPU-Accelerated AI-RAN PHY Lab v0.1.0"
git push origin main --tags
gh release create v0.1.0 --title "GPU-Accelerated AI-RAN PHY Lab v0.1.0" --notes-file RELEASE.md
```

**Requires explicit authorisation:** PyPI, public Hugging Face assets,
repository visibility changes, paid deployment.

## Release acceptance criteria — language

English is the default language of every public-facing and technical artifact
in this repository: source and comments, docstrings, README, technical
documentation, research reports, experimental protocols, benchmark reports,
tables, figures, notebooks, model cards, interfaces, Hugging Face assets,
commit messages, pull requests, changelogs, release notes, and installation
and deployment guides.

**Gate, run before tagging:**

```bash
python scripts/check_english.py --commits     # must print PASS
```

Audited 2026-12-15: **no French prose found** in any tracked file or in this
branch's commit messages. Git history is not rewritten to change its language.

## 10. Blockers

| item | blocks? |
|---|---|
| RTX 4090 on the university server, unreachable | **no** for the tag; yes for 4090 figures |
| A free GPU run of the Colab notebook | **no**, but it is the first thing to do after tagging |
| Push access (GitHub App not installed) | **yes, mechanically** |
