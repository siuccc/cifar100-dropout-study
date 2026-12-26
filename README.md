# Dropout on CIFAR-100

A Fall 2026 COMP4163 group project. We adapted the two hidden-width rules from Figure 9 of Srivastava et al. to CIFAR-100 and ran a separate controlled comparison of where to apply dropout in a three-layer MLP.

[Final report (PDF)](report.pdf) · [Frozen run protocol](project/study/original-width-registration.md) · [Result table (CSV)](project/evidence/GPU_300epoch_summary.csv)

| Experiment | Comparison | Mean test error |
| --- | --- | --- |
| Fixed width, 2,048 hidden units per layer | Keep 50% vs. keep 100% | 67.29% vs. 73.88% |
| Placement, 512 hidden units per layer | First layer vs. last layer, keep 50% | 69.21% vs. 78.27% |

The fixed-width network did best at 50% retention among the five retention settings in that sweep. In the placement experiment, the paired difference between last-layer and first-layer test error was 9.07 percentage points averaged across three seeds. The placement result applies to this architecture and training protocol.

The final evidence covers 42 condition-seed outcomes. Each used the same CIFAR-100 split and a 300-epoch endpoint. The archive includes code, settings, metrics, and learning histories.

**Project team:** Jinteng Zhou, Jingxing Li, Fanyu Liu, and Junjie Huang. Jinteng presented the motivation, Figure 9's width rules, and the study design.

## Check the submitted results

Run from the folder containing this README.

    python project/check_results.py

This uses only the Python standard library. It checks all 42 formal run
records, the 300 epochs and 52,800 updates per record, the shared data
identity and source fingerprint, the final error counts, the 14 grouped
means and sample standard deviations, and the three placement pairs.

Each project/evidence/records/<run_id>/ contains results.json, the
300-epoch history, and verification.json. That file records the original
training machine's reload check and weight hash. The saved weight files
are not part of this package. The recorded verification and results can
be inspected offline. To regenerate a checkpoint, repeat training.

The files under evidence/historical/ document the submitted Milestone 2
numbers and a prior validation-only diagnostic. They are separate from
the 42 formal runs and do not enter the final statistics.

## Recreate the main figure

    python -m pip install "matplotlib>=3.7,<4"
    python project/plot_results.py --output figure9_cifar100.pdf

This reads the final manifest. Figure 1 and Table III of the report use
all three formal seeds for each panel and retention probability.

## Repeat training

The formal runs used Windows, Python 3.11.9, PyTorch 2.8.0+cu126, CUDA
12.6 and an NVIDIA GeForce RTX 4090 Laptop GPU. On a compatible NVIDIA
machine, use a Python 3.11 environment and install the dependencies.

    python -m pip install "numpy>=1.23,<3"
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126

Print the plan and exact hidden widths without loading data.

    python project/scripts/run_matrix.py --scope all --plan

Train the 42 conditions using new output paths.

    python project/scripts/run_matrix.py --scope all --backend cuda --workers 1 --data-dir data --download --runs repeat/runs --evidence repeat/evidence

Use --scope a, --scope b, or --scope extension for a smaller scope.
Repeat the same command and output paths on the same machine to resume.
The dataset is the official CIFAR-100 binary archive. The loader checks
its MD5. You can also place cifar-100-binary.tar.gz in data/ in advance.

Run a single final-protocol condition with the same CUDA dependencies.

    python project/scripts/run_original.py --panel a --keep 0.5 --seed 2026 --device cuda --data-dir data --download --output example/runs

For a CPU rerun, use a platform-appropriate PyTorch 2.8.0 build and
--backend cpu in the matrix command. Use fresh output paths when changing
backends. Numerical values can vary across hardware and library builds.

## Data and paper

Paper and Figure 9
https://www.jmlr.org/papers/v15/srivastava14a.html

Official CIFAR-100 data and binary layout
https://www.cs.toronto.edu/~kriz/cifar.html
