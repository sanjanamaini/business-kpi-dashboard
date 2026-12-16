# A UK wholesaler's revenue was £8.25M, not £8.91M: cancellations had been counted as sales

A year of a UK online gift wholesaler's invoices, 541,909 lines, reconciles to £8.25M of net merchandise revenue from 4,324 customers. The first version of this analysis reported £8.91M from 4,338 customers, 8.0% too high: it dropped cancellation lines but kept the purchases they cancelled, along with postage, fees, duplicate rows and mis-keyed lines. The corrected data then feeds an RFM segmentation, a test of whether the segments predict the next quarter, and a contest between four ways of choosing whom to call in a retention campaign. Python, pandas and SciPy.

Project page: [sanjanamaini.github.io/retail](https://sanjanamaini.github.io/retail/?utm_source=github&utm_medium=readme&utm_campaign=retail)

![Waterfall from the first version's £8.91M down to £8.25M of net revenue, removing duplicates, postage and fees, cancelled purchases and manual corrections](results/figures/revenue_waterfall.png)

Each red bar is the part of the first version's total that one cleaning step removes ("v1" is the first version). The bridge closes to the penny. Made by `notebooks/customer_value.py`.

## The question

Which customers deserve the retention budget? Answering it takes three things in order: a revenue figure you can trust, a segmentation, and a test of whether the segments say anything about what customers do next. RFM labels describe the past. A sales team about to plan the Christmas quarter needs to know whether "At risk" means a customer is leaving or just between orders.

## The data

The [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) dataset (Chen, Sain and Guo 2012, CC BY 4.0): every invoice line of a UK-based online gift wholesaler from 1 December 2010 to 9 December 2011. Many of its customers are themselves retailers. The source file is committed as `Online Retail.xlsx`. 135,080 lines (£1.45M) carry no customer ID and sit outside the customer view.

## How it works

`src/retail.py` cleans the invoices one rule at a time and keeps a ledger of what each rule removes. It drops 5,225 exact duplicate rows and zero-price lines, and sets postage, carriage, Amazon fees, bank charges and manual adjustments apart from merchandise. Then it nets every cancellation against the same customer's earlier purchase of the same product, matching on unit price first. Manual correction lines that exactly reverse a same-day line are netted the same way.

The three clearest cases in the raw file are worth £284,920 between them. Customer 16446 ordered 80,995 paper-craft sets on the last morning of the data and cancelled 12 minutes later. Customer 12346 ordered 74,215 storage jars in January and cancelled 16 minutes later; that order is their whole history. Dropping the cancellations but keeping the orders made them the 4th and 10th biggest customers in the business. Customer 15098 shows why the match is on price: a line of 60 baskets keyed at £649.50 sits beside 60 at £4.95, and a plain last-in-first-out rule would have cancelled the wrong one.

The segments use the same quartile rules as the first version, on clean data. To test them, every customer is scored on data up to 9 September 2011 and judged on the 13 weeks after, which the scoring never saw. The same cut-off is used for a BG/NBD purchase model and a Gamma-Gamma spend model (Fader, Hardie and Lee 2005), both written from their likelihoods with only SciPy, and for scikit-learn gradient-boosted trees trained on the quarter before.

## What it found

Revenue is concentrated. The top 10% of customers bring 60.0% of net revenue, and the Gini coefficient is 0.70; the Champions segment, about one customer in seven, holds 53.6%. The typical order is £298 at the median; the mean, £451, is pulled up by wholesale orders. The first version's monthly chart ended in a December slump, but December 2011 has only 8 trading days, and per trading day November is the peak.

The segments do predict, but one label misleads:

| Segment on 9 September 2011 | Customers | Bought again in the next 13 weeks | Share of next quarter's revenue |
|---|---|---|---|
| Champions | 459 | 89.5% | 50.5% |
| Loyal | 748 | 73.9% | 25.8% |
| At risk | 474 | 58.4% | 7.8% |
| Recent / one-off | 479 | 48.0% | 5.3% |
| Hibernating | 1,203 | 36.9% | 10.6% |

More "At risk" customers came back than "Recent" ones. In a wholesale business a quiet spell is often the gap between orders, so treating these customers as lost would be expensive.

BG/NBD finds no dropout at all. Its dropout parameter runs off towards infinity, allowing dropout improves the log-likelihood by 0.0002, and the model collapses to plain NBD. The forecast gets the shape right across frequency groups and the level wrong: 3,336 purchase days forecast against 4,441 that happened. The holdout is the Christmas peak, and one year of data cannot teach a model seasonality.

The ranking contest asks whom to call on 9 September, judged on what each customer actually spent next quarter:

| Ranking | Spearman with next-quarter spend | Share of that spend in the top 20% |
|---|---|---|
| Past spend | 0.53 | 67.7% |
| RFM score | 0.53 | 65.1% |
| NBD x Gamma-Gamma | 0.51 | 69.3% |
| Gradient-boosted trees | 0.51 | 67.3% |
| Perfect foresight | | 81.2% |

The simplest rule ranks almost as well as the models. RFM is weakest at the very top (its top 10% hold 48.1% of next-quarter spend, against about 56% for the others) because a quartile score cannot tell a £2,000 customer from a £200,000 one. What the models add is a forecast in units, purchase days and pounds, which past spend cannot give. Scored on all the data, 124 of today's 640 At-risk customers still rank in the top 20% by the trees' expected spend. That is the retention list.

![Share of next-quarter spend reached as more customers are targeted, for four rankings and perfect foresight](results/figures/ranking_contest.png)

## What it does not show

One year of data cannot show seasonality, which is why the forecasts run low. The analysis is of revenue, not margin.

1,107 cancellations (£23,847) have no matching purchase in the window, probably because the purchase came before December 2010, and stay as negative adjustments.

The December 2010 cohort holds every established customer whose history starts there, so it returns the next month at 36.6% against 18.9% for later cohorts. Cohort charts from this file start optimistic.

The models are fitted to one wholesaler and say nothing about other kinds of retailer.

## Run it

The data is committed, so nothing needs downloading.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace customer_value.ipynb
cd .. && .venv/bin/python build_dashboard.py
```

The first run caches the spreadsheet as `Online Retail.parquet` (not committed). The notebook writes `results/metrics.json`, the two CSVs and the figures; the last line rebuilds `dashboard.html`. Requirements are pinned and tested with Python 3.9.

## What is in here

```
Online Retail.xlsx               the UCI source file
src/retail.py                    cleaning ledger, cancellation netting, RFM, BG/NBD, NBD, Gamma-Gamma
notebooks/customer_value.py      the analysis (paired with customer_value.ipynb, executed)
results/metrics.json             every number quoted above
results/ranking_contest.csv      the four rankings judged on the held-out quarter
results/customer_scores.csv      each customer's segment and expected spend
results/figures/                 waterfall, ranking contest, cohorts, Lorenz curve, forecast check
build_dashboard.py               builds dashboard.html, an offline page of hand-drawn SVG charts on the clean data
main.ipynb                       the first version, kept unchanged
```

Data credit: UCI Online Retail (Chen, Sain and Guo 2012), CC BY 4.0.
