# Retail Intelligence — Online Retail II

A reproducible, exploratory retail analytics case study, not a production inventory system.

## Findings

- Comparable gross merchandise sales changed +2.41% and net sales +1.78%, while distinct sale invoices changed -3.98% and units sold -6.75%. Average realized unit value changed +9.82%; price and assortment-mix effects are not separately identified.
- Reported return value rate: 2.56% → 3.15%; adjusted under the 60-minute exact-match scenario: 2.38% → 2.10%. Matched sale and cancellation amounts offset, leaving net merchandise sales unchanged. These are analytical sensitivity scenarios, not verified physical return rates.
- SKU 23166 had a large sale and cancellation within 16 minutes; the matching signature is strongly consistent with cancellation, not sufficient evidence of a defect.
- The UK is the dominant market; reported UK net merchandise sales changed from £7,918,628.58 to £7,902,009.63. Investigate market concentration and volumes before interpreting profit.

## Forecast evaluation

Five expanding-history origins (weeks 24, 28, 32, 36, 40) use an 8-week internal validation window and a fixed 12-week test. Retune models at each origin; classify SKUs using the training portion only. Test windows overlap and the original holdout was explored previously; pooled scores are descriptive robustness checks, not independent replications.

| Period | Adaptive pooled MAE | Median pooled MAE | SES pooled MAE | Naive pooled MAE | Final excluded test-volume share |
|---|---:|---:|---:|---:|---:|
| Year 2009-2010 | 28.1910 | 22.2435 | 25.9770 | 30.6901 | 14.76% |
| Year 2010-2011 | 24.0954 | 23.4576 | 23.8823 | 27.7897 | 11.49% |

Adaptive is not automatically preferred over simpler models. High errors, underprediction and cold-start exclusions constrain use. Reported and adjusted target errors are not directly comparable because target values differ.

## Reproduce

Runtime versions for this execution: Python 3.14.11, pandas 3.1.2, numpy 2.5.5, openpyxl 3.1.5.

Source: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). Download the workbook to `data/online_retail_II.xlsx`. Use Python 3.14 and install the pinned dependencies with `python -m pip install -r requirements.txt`. Run from the project directory:

```bash
python retail_analysis_refactored.py
python build_dashboard.py
python retail_extended.py
python retail_cancellations.py
python retail_dashboard_polish.py
python retail_validation.py
python retail_finalize.py
```

The base dashboard is regenerated from the CSVs and bundled template by build_dashboard.py. The extended, cancellation, polish and review scripts transform snapshots. Open `retail_dashboard_portfolio.html` offline. To rebuild in one step run `python run_pipeline.py`. `retail_validation.py --skip-raw` repeats rolling validation without the workbook; 15/30/60/120-minute sensitivity and time-aware adjusted forecast require the workbook. All original files and reported results are preserved.

## Limitations and recommendations

- Worksheet dates overlap; compare non-overlapping complete months for economics, not the sum of both sheets. Merchandise code rules can omit goods; financial measures exclude non-merchandise and are not audited accounting revenue or profit.
- Matching requires exact full merchandise invoice signatures, identified customer, country and mutually unique chronological candidates. Unmatched, partial, missing-ID and ambiguous cases remain. Confirm with source-system cancellation/reason fields before operational use.
- Sales are not true demand: stockouts, cost, margins, lead times and returns reasons are unknown. Do not infer inventory savings or product defects.
- Prioritize high-revenue volatile items through an exploratory top-quartile CV shortlist within A, not the almost universal AZ label. Validate thresholds against operational costs.
- Investigate declining order/volume metrics, UK market concentration, cancellation processing and cold-start forecasting coverage.
- Map source: Natural Earth v4.1.0 via QGIS, simplified; ambiguously regional country labels not assigned to a single polygon.

## Final audit follow-up

Return direction is not robust across the tested windows. The 15-minute window increases between years, while the 30, 60 and 120-minute windows decrease in the audited dataset.

| Window | Year 1 | Year 2 | Change (pp) |
|---:|---:|---:|---:|
| 15 | 2.40% | 2.98% | +0.57 |
| 30 | 2.39% | 2.13% | -0.27 |
| 60 | 2.38% | 2.10% | -0.29 |
| 120 | 2.25% | 2.09% | -0.16 |

Largest second-year exact pair (SKU 23166): £77,183.60, 73.96% of matched value. Retaining it gives a second-year adjusted rate of 2.88%. No physical defect is established.

| Period | Validation-new units | Truly unseen units | Truly unseen share | Covered at issue |
|---|---:|---:|---:|---:|
| Year 2009-2010 | 94,930 | 182,024 | 9.70% | 90.30% |
| Year 2010-2011 | 106,165 | 105,617 | 5.73% | 94.27% |

| Period | Median pooled MAE | Median aggregate bias | SES pooled MAE | SES aggregate bias |
|---|---:|---:|---:|---:|
| Year 2009-2010 | 22.24 | -54.96% | 25.98 | -11.86% |
| Year 2010-2011 | 23.46 | -54.25% | 23.88 | -14.64% |

The lower Median MAE is accompanied by a large aggregate shortfall; the error cost must be chosen by the business.

The new fallback forecasts validation-new products using mean sales since their first observed sale, with no future data. The original benchmark remains separate; expanded benchmark covers products observed by forecast issue. Unseen products are still excluded. No inventory policy is established.

The corrected adjusted-demand experiment matches within the full worksheet available as of each cutoff, including the complete final forecast week; financial sensitivity still uses complete months.

### Prioritized actions

1. Review exact and ambiguous cancellation evidence against source-system reasons.
2. Investigate order and unit decline and UK net-sales concentration; isolate price and assortment mix if transaction cost/product master are available.
3. Review high-revenue/high-CV items using cost, lead time and availability.
4. Define underprediction/overprediction costs and evaluate stock policies with stockout and launch data before deployment.

Original transaction workbook is not redistributed. The dashboard is an aggregate descriptive snapshot; source data attribution: UCI Online Retail II.
