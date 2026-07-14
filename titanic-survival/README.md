# Titanic Survival Analysis

> *"What sorts of people were more likely to survive?"* — a data analysis and
> predictive model built on the passenger manifest of the RMS Titanic.

On 15 April 1912, the *Titanic* sank on her maiden voyage after striking an
iceberg. There were not enough lifeboats, and 1,502 of 2,224 people aboard
died. Survival, it turns out, was far from random. This project explores the
891 documented passengers, quantifies who lived and who didn't, and trains a
model that predicts survival at ~84% accuracy.

![Survival patterns](reports/survival_patterns.png)

## Key findings

**Sex was the single strongest factor.** 74% of women survived versus 19% of
men — the "women and children first" protocol is written all over the data.
This is also why a passenger's *title* (extracted from their name) is the most
predictive feature of all: `Mr` survived at just 16%, while `Mrs` (79%),
`Miss` (70%), and `Master` — boys under ~12 — (58%) fared far better.

**Class mattered enormously, and it compounded with sex.** 1st class survived
at 63%, 2nd at 47%, 3rd at 24%. The interaction is the real story:

| | 1st class | 2nd class | 3rd class |
|---|---|---|---|
| **Female** | 97% | 92% | 50% |
| **Male** | 37% | 16% | 14% |

**Money tracked survival.** Higher fares and fare-per-person predicted
survival, and passengers with a recorded cabin survived at 67% vs 30% for
those without — a marker for deck location and first-class status.

**Age and family, secondary but real.** Young children (0–12) survived best at
58%. Family size followed an inverted-U: solo travellers did poorly (30%),
small families of 2–4 did best (55–72%), and large families of 5+ collapsed
(often under 20%).

**In one line:** the people most likely to survive were *women and children in
the upper classes*. Everything else is a modifier on those two axes.

## The model

Three models were compared with 5-fold stratified cross-validation:

| Model | Accuracy |
|---|---|
| Logistic Regression | 82.8% |
| Random Forest | 83.5% |
| **Gradient Boosting** | **84.1%** |

Feature engineering: title extracted from name, family size, "is alone" flag,
cabin-recorded flag, fare-per-person (tickets are often shared), and
median age imputation grouped by title.

![Feature importance](reports/feature_importance.png)

## Interactive dashboard

`docs/index.html` is a self-contained dashboard (all 891 passengers embedded,
no network calls) that lets you filter the manifest by any combination of
traits and watch every figure recompute live.

You can host it for free with **GitHub Pages**: in your repo, go to
**Settings → Pages**, set the source to the `main` branch and the `/docs`
folder, and the dashboard goes live at
`https://<your-username>.github.io/titanic-survival/`.

## Repository layout

```
titanic-survival/
├── data/
│   └── Titanic-Dataset.csv      # 891-passenger manifest
├── src/
│   └── titanic_analysis.py      # end-to-end EDA + model pipeline
├── docs/
│   └── index.html               # interactive dashboard (GitHub Pages ready)
├── reports/
│   ├── survival_patterns.png    # survival breakdown charts
│   └── feature_importance.png   # model feature importance
├── requirements.txt
└── README.md
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python src/titanic_analysis.py data/Titanic-Dataset.csv
```

This prints the survival breakdowns, the cross-validated model comparison, and
the ranked feature importances.

## Data

The dataset is the widely-used public *Titanic* passenger manifest (891 records
with survival labels), assembled from public historical records. It is included
here for convenience and reproducibility.

## License

Released under the MIT License — see [LICENSE](LICENSE).
