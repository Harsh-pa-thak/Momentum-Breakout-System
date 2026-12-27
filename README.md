# Momentum Breakout System

Reproducible research on price/volume breakouts and machine-learning selection.
See PROJECT_SPECIFICATION.md for the complete research plan.

```sh
uv sync --locked
uv run momentum-breakout validate-config
uv run momentum-breakout worked-example
uv run pytest
```

Prices in the offline worked example are synthetic. Data adapters, models, and
interactive exploration are implemented in subsequent feature commits.
