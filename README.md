# Neplish-Bench: A Diagnostic Pilot on Code-Mixed Romanized Nepali Sentiment

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25154310.svg)](https://doi.org/10.5281/zenodo.25154310)

**Author:** Sachin Pathak (Independent Researcher, Kathmandu, Nepal)
**Repository:** https://github.com/sachinnpathakk/neplish-benchmark
**License:** Data under CC-BY-4.0; Code under MIT

## Overview
**Neplish-Bench** is a 100-sentence diagnostic benchmark for sentiment classification in code-mixed Romanized Nepali (*Neplish*), balanced across Casual Chat, E-Commerce, Customer Support, and Formal Civic feedback (25 items each), annotated by six native Kathmandu speakers ($\kappa = 0.4536$) and evaluated across LLaMA-3.2-3B, Gemma-2-2B, and Qwen-2.5-3B.

## Reproducing the Metrics
```bash
pip install -r requirements.txt
python3 scripts/compute_metrics.py
```
