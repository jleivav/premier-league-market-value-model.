# Data provenance

The raw CSV files used by this project come from the public
[`dcaribou/transfermarkt-datasets`](https://github.com/dcaribou/transfermarkt-datasets)
project. The dataset is released under CC0 and is refreshed regularly.

Local snapshot downloaded on **2026-08-28** from the project's public dataset
storage:

- `players.csv`
- `appearances.csv`
- `player_valuations.csv`
- `games.csv`

The raw files are intentionally excluded from Git because they are large and
can change independently from this repository. The processed V1 dataset was
built with:

```bash
python -m src.preprocess --season 2023 --reference-date 2024-06-30
```

That configuration represents the 2023/24 Premier League season and only uses
market valuations recorded on or before the reference date.
