# Nike Global Catalogue – Machine Learning & Analytics

Exploratory analysis and machine learning on a snapshot of **103,679 Nike product records** (35 columns after cleaning, snapshot date 2026-03-19), covering pricing, discounts, stock availability and product segmentation.

**Dataset:** [Nike Global Catalogue on Kaggle](https://www.kaggle.com/datasets/kaushikfreddyregalla/nike-global-catalogue) (`NIKE_GLOBAL_CATALOGUE.csv`)

> **Status: work in progress.** Two of the models currently show target leakage and one analysis uses a placeholder label. These issues are documented below together with the planned fixes. The results are reported as they are, not as final findings.

---

## Research questions and results

| RQ | Question | Method | Current result | Status |
|----|----------|--------|----------------|--------|
| RQ1 | How do discounts influence product availability across categories? | Group-wise availability rate | Not valid yet (see Limitations) | Being reworked |
| RQ2 | Can product prices be predicted from product attributes? | Random Forest regressor, 80/20 split | RMSE 0.24, R² 0.99999 | Leakage, being reworked |
| RQ3 | Which factors most strongly influence stock availability? | Random Forest classifier + feature importance | Accuracy 1.00; top feature `availability_level` (0.91) | Leakage, being reworked |
| RQ4 | Do pricing strategies differ across countries? | Mean price by country | Avg. local price 137.08 vs 89.10 across the two markets | Descriptive only |
| RQ5 | Can products be clustered into market segments? | K-Means (k = 3) on standardised price and discount | 3 price tiers: avg. 40, 81 and 181 | Done, needs cleaning |

### RQ5 – Product clusters

| Cluster | Avg. price (local) | Avg. discount % |
|---------|-------------------|-----------------|
| 0 | 40.33 | −128.04 |
| 1 | 81.08 | −17.43 |
| 2 | 180.95 | 45.58 |

The clusters separate cleanly by price level. The negative discount values mean some records have a sale price above the list price, so the discount dimension needs cleaning before the segments can be interpreted.

---

## Limitations and known issues

I am documenting these openly because they change how the results should be read.

1. **RQ2 – target leakage.** The price model uses every numeric column as a feature. These include `sale_price_local`, `employee_price` and `discount_pct`, and `discount_pct` is computed from `price_local`, the target. A near-perfect R² is therefore expected and says nothing about real predictive power.
   *Fix:* drop price-derived columns and predict price only from product attributes (category, subcategory, gender segment, sport tags, country).
2. **RQ3 – target leakage.** The `in_stock` target is derived from `availability_level`, and `availability_level` is still in the feature set. This explains the 100% accuracy and the 0.91 feature importance.
   *Fix:* remove `availability_level` and the size/SKU count columns from the features.
3. **RQ1 – placeholder label.** The `in_stock` column in this notebook is generated with `np.random.randint`, so the availability rates are random and change between runs.
   *Fix:* derive availability from `availability_level`, as in RQ3, and relate it to discount bands.
4. **Identifier columns used as features.** In RQ2 and RQ3, IDs and URLs (`product_id`, `sku`, `gtin`, `image_url`, …) are label-encoded and used as numeric features. They carry no meaningful order and should be dropped.
5. **Row-level random split.** Each product appears many times, once per size. A random split puts the same product in both train and test sets. A grouped split by `product_id` / `model_number` is needed.
6. **RQ4 – currencies not converted.** Prices are compared in local currency without conversion, so the gap between markets partly reflects the exchange rate.

---

## Repository structure

```text
NIKE-GLOBAL-CATALOGUE/
├── notebook/
│   ├── rq1-discount-vs-availability.ipynb
│   ├── rq2-price-prediction.ipynb
│   ├── rq3-stock-availability-factors.ipynb
│   ├── rq4-country-pricing-strategy.ipynb
│   └── rq5-product-clustering.ipynb
├── RESULTS/
│   ├── FIGURES/          # RQ1_figure.pdf … RQ5_figure.pdf
│   └── TABLES/           # RQ1_table.csv … RQ5_table.csv
├── dataset_link
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

The notebooks were written on Kaggle and read the data from `/kaggle/input/...`.

- **On Kaggle:** open a notebook with the badge at its top and run all cells.
- **Locally:** download the CSV from the Kaggle link above, change `dataset_path` in the first code cell, then:

```bash
pip install -r requirements.txt
jupyter notebook
```

## Tech stack

Python · pandas · NumPy · scikit-learn (Random Forest, K-Means) · Matplotlib · Jupyter / Kaggle

## Author

Kaushik Reddy Regalla, MSc Data Science, University of Europe for Applied Sciences, Potsdam
