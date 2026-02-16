This project needs gated delta-net implementation in cuda (for parallel, not sequential processing).

# LLM Research Kit

A high-performance codebase for LLM research, pretraining, and optimization.

## 🗺️ Project Goals

This repository provides a clean, efficient, and reproducible environment for experimenting with Large Language Models. Whether you are testing new architectures, optimizers, or data strategies, this kit is designed to scale from small experiments to large-scale pretraining.

---

## 🚀 Getting Started

To set up your environment and start training, please follow the **[Full Setup Guide](docs/SETUP_INSTRUCTIONS.md)**.

We follow scientifically rigorous research practices. See **[Contributing Guidelines](docs/CONTRIBUTING.md)** for more details.

---

## 🛠 Features

- **High-Performance Training**: Optimized for speed and efficiency using modern PyTorch features.
- **Reproducibility**: Built-in tools to ensure experiments are consistent across different runs.
- **Modular Design**: Easily swap out models, optimizers, and datasets.
- **Benchmarking**: Standardized benchmarks to measure progress.

---

## 🤝 Partners & Support

**If you want to collaborate on research or contribute to this open-source initiative, please reach out.**

We work with various partners to provide compute and resources for open-source research.

---

# 1. Transformer baseline
python train_llm.py --train_tokens 8000000

# 2. Gated DeltaNet baseline
python train_llm.py --config_class configs.gated_delta_net_config.GatedDeltaNetConfig --train_tokens 8000000

# 3. YOUR Hyperbolic GDN experiment
python train_llm.py --config_class configs.hyperbolic_gated_delta_net_config.HyperbolicGatedDeltaNetConfig --train_tokens 8000000