# NFL Big Data Bowl 2027: Playstyle and Combine Cluster Analysis

This project downloads the Kaggle NFL Big Data Bowl 2027 data and runs:

- Team playstyle clustering (hierarchical clustering)
- Defensive style clustering (fixed k-means with k=6)
- Player combine-metric clustering
- Path analysis from player cluster -> team cluster -> win percentage delta per snap

## Requirements

- Python 3.10+
- Kaggle authentication configured for `kagglehub`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The script will print cluster memberships and summary metrics to stdout.

## Notes

- Some defensive feature proxies depend on fields available in `player_play.csv` and may be approximate.
- Clustering is exploratory and sensitive to feature construction and chosen `k`.
