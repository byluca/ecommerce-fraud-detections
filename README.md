# E-commerce Fraud Detection

This Julia project compares models for detecting fraud in e-commerce transactions. It tests neural networks, support vector machines, decision trees, k-nearest neighbors, and voting ensembles. The experiments compare undersampling, oversampling, PCA, and binary fraud classification. The first three experiments classify transactions as legitimate, suspicious, or fraudulent.

## Setup

1. Install Julia 1.12. From the repository directory, install the packages once.

   ```sh
   julia -e 'using Pkg; Pkg.add(["CSV", "DataFrames", "StatsBase", "Plots", "StatsPlots", "HypothesisTests", "Flux", "MLJ", "LIBSVM", "DecisionTree", "NearestNeighborModels", "MLJLIBSVMInterface", "MLJDecisionTreeInterface"])'
   ```

2. Create a `data/` directory and unzip both CSV files into it. From the repository directory, combine the files with the command below. [Fraudulent E-Commerce Transactions dataset](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions)

   ```sh
   awk 'FNR > 1 || NR == 1' data/Fraudulent_E-Commerce_Transaction_Data.csv \
     data/Fraudulent_E-Commerce_Transaction_Data_2.csv > data/transactions.csv
   ```

   If you already have the combined file, place it at `data/transactions.csv`.

## Run the experiments

```sh
julia scripts/run_experiments.jl
```

The script prints model scores, including accuracy and F1, and displays plots.

For the parallel version, install the Julia kernel with `julia -e 'using Pkg; Pkg.add("IJulia")'`. Open the notebook in Jupyter and run its cells in order. The setup cell starts 30 workers by default. Lower `n_workers` there if your machine has fewer cores or limited memory. [Parallel notebook](notebooks/fraud_detection_parallel.ipynb)

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/run_experiments.jl` | Command-line entry point |
| `src/` | Preprocessing, model evaluation, and plotting code |
| `notebooks/` | Parallel version of the experiments |
| `data/` | Local dataset |
| [`docs/`](docs/) | [Project report with methods and results](docs/fraud_detection_report.pdf) |
