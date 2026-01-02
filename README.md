# GPU-Accelerated Python for Finance

**Author: Dr. Supreeth Mysore**

A comprehensive framework for quantitative finance leveraging NVIDIA H100 GPU acceleration. This repository provides high-performance implementations of financial data analysis, modeling, and visualization techniques.

## Overview

This repository demonstrates how GPU computing transforms financial analysis by enabling:

- **Real-time processing** of massive financial datasets
- **Instant computation** of complex financial metrics
- **Parallel simulation** of thousands of scenarios
- **Interactive visualization** of high-dimensional financial data

## Key Features

### 1. GPU-Accelerated Data Analysis
- CuDF for DataFrame operations at GPU speed
- Parallel time series processing
- Real-time market data aggregation
- Memory-efficient large dataset handling

### 2. Financial Statistics
- GPU-accelerated correlation matrices
- Rolling statistics with CUDA kernels
- Cointegration testing at scale
- Factor analysis with cuML

### 3. Time Series Modeling
- GARCH models on GPU
- Vector autoregression (VAR)
- State-space models
- Kalman filtering with CuPy

### 4. Options Pricing
- Black-Scholes on GPU
- Binomial tree parallelization
- Implied volatility surface computation
- Greeks calculation in real-time

### 5. Fixed Income Analytics
- Yield curve construction
- Duration and convexity calculations
- Credit risk modeling
- Interest rate simulations

## Hardware Requirements

- NVIDIA H100 80GB HBM3 (recommended)
- NVIDIA A100 40GB/80GB (supported)
- Minimum 64GB system RAM
- NVMe storage for large datasets

## Software Dependencies

```yaml
name: gpu_python_finance
channels:
  - rapidsai
  - nvidia
  - conda-forge
dependencies:
  - python=3.11
  - cudatoolkit=12.2
  - cudf=24.02
  - cuml=24.02
  - cupy=13.0
  - pytorch=2.2
  - pytorch-cuda=12.1
  - numba=0.59
  - pandas=2.1
  - numpy=1.26
  - scipy=1.12
  - statsmodels=0.14
  - arch=6.2
  - matplotlib=3.8
  - seaborn=0.13
  - plotly=5.18
  - jupyterlab=4.0
```

## Installation

```bash
git clone https://github.com/drmysore/gpu-python-finance.git
cd gpu-python-finance
conda env create -f environment.yml
conda activate gpu_python_finance
```

## Repository Structure

```
gpu-python-finance/
├── README.md
├── environment.yml
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_financial_statistics.ipynb
│   ├── 03_time_series.ipynb
│   ├── 04_options_pricing.ipynb
│   ├── 05_fixed_income.ipynb
│   ├── 06_portfolio_analysis.ipynb
│   ├── 07_risk_modeling.ipynb
│   └── 08_visualization.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── statistics.py
│   ├── timeseries.py
│   ├── options.py
│   ├── fixed_income.py
│   └── visualization.py
├── tests/
└── data/
```

## Performance Benchmarks

| Operation | CPU Time | GPU Time | Speedup |
|-----------|----------|----------|---------|
| Correlation matrix (5000 assets) | 45.2s | 0.18s | 251x |
| Rolling volatility (10M rows) | 12.3s | 0.032s | 384x |
| Black-Scholes (1M options) | 8.7s | 0.009s | 967x |
| Monte Carlo (10M paths) | 156.2s | 0.28s | 558x |
| Yield curve bootstrap | 2.1s | 0.004s | 525x |

## Quick Start Example

```python
import cudf
import cupy as cp
from src.statistics import GPUFinancialStats
from src.options import GPUOptionsPricer

# Load market data on GPU
df = cudf.read_parquet('data/sp500_prices.parquet')

# Calculate correlation matrix
stats = GPUFinancialStats(df)
corr_matrix = stats.correlation_matrix()

# Price options in parallel
pricer = GPUOptionsPricer()
prices = pricer.black_scholes_batch(
    S=cp.array([100.0] * 1_000_000),
    K=cp.linspace(80, 120, 1_000_000),
    T=cp.ones(1_000_000) * 0.25,
    r=0.05,
    sigma=0.20,
    option_type='call'
)

print(f"Priced {len(prices):,} options in parallel")
```

## Topics Covered

1. **Financial Data Fundamentals**
   - Data structures for finance
   - Time series manipulation
   - Event studies

2. **Statistical Analysis**
   - Descriptive statistics
   - Hypothesis testing
   - Regression analysis

3. **Time Series Analysis**
   - ARIMA modeling
   - GARCH volatility
   - Cointegration

4. **Derivatives Pricing**
   - Options theory
   - Numerical methods
   - Greeks computation

5. **Fixed Income**
   - Bond mathematics
   - Yield curves
   - Duration analysis

6. **Risk Management**
   - VaR methodologies
   - Stress testing
   - Credit risk

## Citation

```bibtex
@misc{mysore2024gpupythonfinance,
  author = {Mysore, Supreeth},
  title = {GPU-Accelerated Python for Finance},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/drmysore/gpu-python-finance}
}
```

## License

MIT License

Copyright (c) 2024 Dr. Supreeth Mysore

## Contact

- Author: Dr. Supreeth Mysore
- GitHub: [@drmysore](https://github.com/drmysore)
