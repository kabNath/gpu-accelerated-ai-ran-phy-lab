# GPU-Accelerated AI-RAN PHY Lab

[![tests](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
[![PyPI](https://img.shields.io/pypi/v/airan-phy-lab.svg)](https://pypi.org/project/airan-phy-lab/)
[![Release](https://img.shields.io/github/v/release/kabNath/gpu-accelerated-ai-ran-phy-lab)](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/releases/latest)

A wireless PHY engineering lab connecting OFDM channel estimation, CUDA implementations of MMSE, Sionna link-level simulation and link adaptation.

**What it demonstrates:** CPU reference implementations, custom CUDA kernels, cuSolver/cuBLAS, standards-based link simulation, performance measurement, numerical correctness and regression testing.

## Try it

```bash
pip install airan-phy-lab
```

From a clone, run the CPU end-to-end check:

```bash
pip install -r requirements.txt
pip install -e .
pytest -v
python benchmarks/run_end_to_end.py
```

- [Browser OFDM laboratory](spaces-static/): CPU-only, with Python reference vectors.
- [CUDA benchmark notebook](notebooks/colab_gpu_benchmark.ipynb): run on a GPU and record its identity.
- [PyPI](https://pypi.org/project/airan-phy-lab/) · [Releases](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/releases)

## Results and limitations

The corrected CPU experiments report a **+2.4 to +3.9 dB** MMSE gain with linear pilot interpolation over the stated SNR sweep. The larger gain from band-limited interpolation depends on its exactness conditions.

The RTX 4090 records are retained, but the headline GPU speedup is **withdrawn pending re-measurement**: two records disagree and the original CPU baseline was inefficient. GitHub CI compiles CUDA without a GPU; it does not validate GPU performance. The Sionna and link-adaptation records without hardware or software provenance remain labelled as such.

- [Technical guide: hardware provenance, setup and results](docs/TECHNICAL_GUIDE.md)
- [Design and verification guide](docs/NVIDIA_REVIEW.md)
- [GPU benchmark discrepancy](results/BENCHMARK_DISCREPANCY.md) · [Ground-truth correction](results/GROUND_TRUTH_FIX.md)
- [Roadmap](ROADMAP.md)

## Project map

| Path | Purpose |
|---|---|
| `airan_phy_lab/` | PHY, estimators, CUDA integration and link adaptation |
| `csrc/` | CUDA C++ implementation |
| `benchmarks/`, `experiments/` | Evaluation and performance measurement |
| `tests/`, `notebooks/` | Regression tests and GPU procedure |
| `results/` | Benchmarks, figures and provenance |
| `spaces-static/`, `app.py` | Interactive CPU demonstrations |
| [RELEASE.md](RELEASE.md) | Historical v0.1.0 release dossier |

[MIT license](LICENSE).
