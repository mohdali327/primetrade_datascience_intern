# Primetrade.ai Data Science/Analytics Intern Assignment
**Trader Performance vs Market Sentiment Analysis**

This repository contains the analysis pipeline, outputs, and findings for examining how market sentiment (Bitcoin Fear/Greed) drives trader behavior and performance on Hyperliquid. 

## Structure
- `historical_data.csv`: (Required) Download and place the trader transaction data in the root directory.
- `sentiment.csv`: (Required) Download and place the daily timestamped market sentiment classifications.
- `analysis.ipynb`: The primary executable Jupyter Notebook generating plots, metrics, segmentation arrays, and running the predictive sequence model.
- `analysis.py`: The raw script format mapped equivalently.
- `writeup.md`: The 1-page condensed methodology and findings containing explicit actionable outputs mapping to assignment prompts.
- `*.png`: Output graphics capturing performance dynamics and behavior structures for easy documentation viewing.

## Requirements
Ensure you possess Python 3.9+ with basic ML frameworks installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Execute the Analytics Pipeline
1. Clone this repository locally.
2. Verify `sentiment.csv` and `historical_data.csv` exist side-by-side in the same execution directory.
3. Boot up the Jupyter Interface and execute `analysis.ipynb`:
```bash
jupyter notebook analysis.ipynb
```
*(Alternatively, execute the vanilla script via `python analysis.py`)*

4. Plots will dynamically be displayed and locally exported. Segment insights align automatically into console outputs.

## Highlights mapping to Evaluation Criteria:
* **Cleaning + Correctness**: Drops duplicate schemas, translates `timestamp_IST` natively to uniform pandas dates enforcing accurate 1:1 row merges.
* **Reasoning**: Median and categorical metric extraction isolates outlier behavior logic.
* **Models / Bonues**: Built an actionable `RandomForestClassifier` targeting daily PnL outcomes combining behavioral trade states.
