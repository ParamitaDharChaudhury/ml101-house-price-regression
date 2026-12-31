**Prediction (predict):** Multiplies each house feature (size, bedrooms, age) by an importance score (weight) and adds a starting base price (bias).

**Learning (cost_fn + gradient_descent):** Checks how far off the guesses are from real house prices (cost), figures out which direction reduces the error (gradient), and nudges the weights step-by-step until the error shrinks.

**Z-Score Scaling (zscore):** Because house age goes up to 40 while size is around 2, raw numbers confuse the learning loop. Scaling converts every column to the same fair ruler (centered at 0) so the model learns smoothly.

[![ML Notebook CI](https://github.com/ParamitaDharChaudhury/ml101-house-price-regression/actions/workflows/ml-ci.yml/badge.svg)](https://github.com/ParamitaDharChaudhury/ml101-house-price-regression/actions/workflows/ml-ci.yml)

## ML Pipeline Architecture

```mermaid
flowchart LR
    DATA[Raw Housing Data\nSize, Bedrooms, Age] --> SCALE[Z-Score Feature Scaling\nMean = 0, Std = 1]
    SCALE --> GD[Gradient Descent Training\nCost Function + Weight Updates]
    GD --> PRED[Cost Convergence &\nHouse Price Predictions]
```

