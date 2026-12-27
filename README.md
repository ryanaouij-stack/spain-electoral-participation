# Socio-demographic Characteristics and Reported Electoral Participation in Spain

Advanced Data Analytics — HEC Lausanne, Autumn 2026

Author: Ryan Aouij

## Project Overview

This project investigates whether socio-demographic characteristics
can help distinguish respondents who reported voting from those
who did not in Spain's 2023 general election.

Logistic regression, principal component analysis and decision
trees are used to assess predictive performance, complemented
by robustness checks and independent test evaluation.

The analysis concerns predictive associations rather than
causal effects.

## Paper and Video

- Paper: `paper.pdf`
- Video presentation (15 min, YouTube): "Modelling Self-Reported Non-Voting in Spain's 2023 General Election, Final Project (Ryan Aouij)"
  https://youtu.be/WeMz4mS0014

## Installation

The project was developed and tested in Nuvolos using
Python 3.12.12.

From the repository root, create an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ess-spain
```

No GPU or additional computing resources are required.

## Reproduction

Run the following notebooks sequentially, from top to bottom,
using a fresh Python kernel for each notebook.

| Notebook | Purpose |
|---|---|
| 01_data_audit.ipynb | Data inspection and variable selection |
| 02_data_cleaning.ipynb | Cleaning and analytical sample construction |
| 03_exploratory_analysis.ipynb | Descriptive analysis and training-test split |
| 04_logistic_regression.ipynb | Logistic regression and model comparison |
| 05_pca_and_decision_tree.ipynb | Dimensionality reduction and decision trees |
| 06_robustness_and_final_evaluation.ipynb | Robustness and independent test evaluation |
| 07_figures_and_tables.ipynb | Final reporting outputs and consistency checks |

Alternatively, execute all notebooks automatically from
the repository root using Bash:

```bash
mkdir -p data/processed results figures
EXECUTED_DIR=$(mktemp -d)

for notebook in code/[0-9][0-9]_*.ipynb; do
    python -m nbconvert \
        --to notebook \
        --execute \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=ess-spain \
        --output-dir="$EXECUTED_DIR" \
        "$notebook" || exit 1
done
```

The expected total runtime is approximately seven minutes
in the provided Nuvolos environment.

Generated files include the analytical datasets, model
comparisons, robustness results, eight report figures
and sixteen report tables.

## Reproducibility Verification

The complete analysis was rerun from a fresh GitHub clone
in Nuvolos on 26 December 2026, after the final code updates.

In a newly created Python 3.12.12 virtual environment, with
dependencies installed from requirements.txt and an isolated
Jupyter kernel, all six unit tests passed and all seven
notebooks executed successfully in about seven minutes.

All sixteen report tables matched their reference values
within relative and absolute tolerances of 1e-8 and 1e-10,
and all report figures were regenerated.

## Unit Tests

Run the six synthetic-data tests:

    python -m unittest discover -s tests -v

The tests cover preprocessing, PCA and nested cross-validation
without accessing the independent ESS test sample.

## Data Source

European Social Survey (ESS ERIC), Round 11,
integrated file, edition 4.2, Spain.

DOI: https://doi.org/10.21338/ess11e04_2

The original dataset contains 1,844 respondents and
665 variables. The final analytical sample contains
1,540 respondents.

Data provenance, licensing and attribution are documented
in `data/README.md`.

Variable selection decisions are documented in
`data/documentation/feature_decisions.csv`.

## AI Assistance

ChatGPT (OpenAI) and Claude (Anthropic) were used as assistants
in this project. Their use is declared in Appendix A of the paper.
