# Identifying Valuable and At-Risk Customers

This project analyzes the dunnhumby Complete Journey retail data to identify valuable and at-risk households, predict future return behavior, and recommend how to allocate a fixed $1,000,000 marketing budget.

## Methods

- Customer-level feature engineering
- Principal component analysis (PCA)
- K-means clustering
- Business-based customer segmentation
- Logistic regression for future return
- Strategic marketing budget allocation

## Repository structure

```text
.
├── customer_segmentation_retention.qmd
├── customer_segmentation_retention.html
├── index.html
├── analysis.R
├── README.md
├── identifying-valuable-at-risk-customers.Rproj
├── figures/
└── outputs/
```

## Data

The data comes from the `completejourney` R package. The transaction table includes `transaction_timestamp`, so this project uses January 1–September 30 as the feature period and October 1–December 31 as the holdout period.

## Required packages

```r
install.packages(c(
  "completejourney", "tidyverse", "tidymodels",
  "factoextra", "cluster"
))
```

## Reproduce the analysis

1. Open `identifying-valuable-at-risk-customers.Rproj` in RStudio.
2. Install the required packages.
3. Run `analysis.R` from the project root.
4. Open `project_3_customer_segmentation_retention.qmd`.
5. Click **Render** in RStudio.

The script writes tables to `outputs/` and saved plots to `figures/`. The Quarto report also displays the plot objects directly and embeds them into the HTML output.

The generated diagnostics include PCA explained variance and loadings, k-means elbow and silhouette plots, repeated-start stability, PCA cluster visualization, ROC curves, calibration, segment-level model performance, and multicollinearity correlations.

## Main deliverables

- Rendered Quarto HTML report
- Reproducible R analysis script
- PCA explained variance and loading interpretation
- K-means diagnostics and cluster profiles
- Business segmentation table
- Logistic regression evaluation
- $1,000,000 marketing allocation table and justification
