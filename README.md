# A City Managed by Data

Data-driven SDG decision support for Istanbul's neighbourhoods.

**Rafet Egemen Turan** · Samsung AI for SDG capstone project

The project answers three questions for municipal decision makers:

1. Which neighbourhoods and districts have high need, and in which SDG theme?
2. Among households that ask for social aid but do not receive it, who most resembles current recipients?
3. For a single household, which priority group does the model predict?

![District levels by SDG theme](cikti/02_kumeleme/02_ilce_kararlari.png)

## Data

Istanbul Metropolitan Municipality (İBB) Data-Driven Management household survey ("Veriye Dayalı Yönetim Modeli", fieldwork November 2021 – March 2022), obtained from the [İBB Open Data Portal](https://data.ibb.gov.tr): 50,390 households, 156,688 people, 39 districts, 858 neighbourhoods. District populations in `kaynak/` are from TÜİK ADNKS 2021.

## Repository

| Path | Content |
|---|---|
| `01_eda.py` | Assigns columns to SDG themes, builds candidate indicators, selects them by missing data, consistency and correlation |
| `02_kumeleme.py` | Separate K-Means per theme for neighbourhoods, district summary, dashboard data |
| `03_sosyal_yardim.py` | Social-aid model, priority groups, model for the household form |
| `data/` | Survey files `boluma.xlsx` … `bolumd4.xlsx` |
| `kaynak/` | District populations (TÜİK ADNKS 2021) |
| `cikti/` | Outputs of the three scripts |
| `panel/` | Dashboard in English and Turkish, one HTML file each |
| `belgeler/` | EDA, clustering and social-aid reports (EN/TR), presentation |

Code comments, output files and column names are in Turkish.

## How to run

```
pip install -r requirements.txt
python 01_eda.py
python 02_kumeleme.py
python 03_sosyal_yardim.py
```

Run them in this order from the repository root; the default paths match the folders above. The first run converts the Excel files to fast-loading copies in `data/_onbellek/` (not tracked by git). Tested with Python 3.13.

## 1. Exploratory data analysis (`01_eda.py`)

**Data preparation**
- The seven files are joined on the household ID (`haneID`). D1-D4 are not in the same row order as file B, so row-order joining would attach answers to the wrong household; the haneID join gives a 100% neighbourhood match.
- D modules rotate: each household answered one module (D1 24%, D2 17%, D3 24%, D4 25%). Safety indicators (D3) rest on about 12-14 answers per neighbourhood.
- In some columns `0` means unknown (building age 50%, floor area 25%) and is treated as missing.
- The social-aid need question was asked only to aid recipients in 8 districts; there, need indicators are left blank and only the aid receipt rate is used.

**Themes (SDG main goals)**

| Theme | SDG | Selected | Dropped |
|---|---|---|---|
| Poverty | SDG 1 | 5 | 2 |
| Health | SDG 3 | 5 | 5 |
| Education and digital access | SDG 4 | 6 | 3 |
| Employment | SDG 8 | 5 | 0 |
| Housing and earthquake safety | SDG 11 | 3 | 6 |
| Urban services | SDG 11 | 12 | 1 |
| Waste and recycling | SDG 12 | 3 | 0 |
| Public safety | SDG 16 | 14 | 2 |
| Social aid | SDG 1 | 4 | 1 |

**Selection rules** (77 candidates, 57 selected)
1. Too much missing: over 30% of the relevant group blank or unknown
2. Too rare: below 2% in Istanbul
3. Too few answers: median below 10 per neighbourhood
4. Same information: |r| ≥ 0.85 with another indicator in the same theme (neighbourhood level)
5. Inconsistent: coding problem or interviewer effect visible in the data

Indicators within a theme correlate more (mean |r| 0.36) than across themes (0.14), so each theme is clustered separately.

**Outputs** (`cikti/01_eda/`)
- `eda_sonuclari.xlsx`: indicator table (selected/dropped and reason), correlation pairs, data checks, inventory of all raw columns
- `gostergeler.csv`, `mahalle_gostergeleri.csv` (input to `02_kumeleme.py`: all 858 neighbourhoods with module answer counts)
- `01_eksik_veri.png`, `02_secilen_elenen.png`, `03_korelasyon.png`

## 2. Neighbourhood clustering (`02_kumeleme.py`)

- Each theme is clustered **separately** with K-Means on its own standardised indicators (no PCA).
- Training uses neighbourhoods with at least 15 households (public safety: also at least 10 answers). All 858 neighbourhoods are then assigned to the nearest centre; results based on little data carry a "limited data" warning.
- k = 3 for every theme (low / medium / high need), chosen over k = 2…6 for readable levels and high stability; silhouette is moderate (0.21–0.41), as expected for continuous rates.
- Stability, each test repeated 20 times: different random starts (best of 10 starts, as used) ARI 0.93–1.00; 80% subsamples ARI 0.70–0.98; 10% of indicator values deleted at random → 94–98% of neighbourhoods keep their cluster.
- Levels are ordered by how many percentage points, on average, the cluster centre lies above the Istanbul average. Each cluster also gets a profile name from up to two indicators clearly above the Istanbul average (z > 0.5); levels are relative and can be different profiles (Poverty: medium = urban poverty, high = coal-heated).
- District result: the district is treated as one large neighbourhood; its indicator rates (household-weighted mean of neighbourhood rates) are standardised on the neighbourhood scale and assigned to the nearest cluster centre.
- In social aid, "high" = neighbourhoods receiving aid, "medium" = need without aid (the gap). In 8 districts the need question is inconsistent, so only the receipt rate is used there.

**Outputs** (`cikti/02_kumeleme/`): `kumeleme_sonuclari.xlsx`, `mahalle_kararlari.csv`, `ilce_kararlari.csv`, `01_k_secimi.png`, `02_ilce_kararlari.png`.

## 3. Social aid (`03_sosyal_yardim.py`)

- **Learn the current policy:** models predict which households receive aid from 31 household features. Trained on 39,781 households in 31 districts (7.7% receive aid); the 8 districts with the inconsistent need question are excluded.
- **Apply it to unmet demand:** 12,380 surveyed households say they need aid but do not receive it. Each gets a score: its similarity to current recipients.
- **Group:** K-Means (k = 4) on the score gives four priority groups (silhouette 0.62).

### Models tried and choice

To learn the policy we compared three models on the same 31 features with 5-fold cross-validation (out-of-fold predictions, so each household is scored by a model that did not see it). The metric is ROC-AUC: how well the model ranks recipients above non-recipients.

| Model | ROC-AUC (5-fold) |
|---|---|
| Random Forest | 0.806 |
| LightGBM (used) | 0.799 |
| MLP (neural network) | 0.778 |

A randomised hyperparameter search (LightGBM 40, MLP 40, Random Forest 20 settings) improved ROC-AUC by at most 0.01 and did not change the ranking, so the default settings were kept.

**Why LightGBM:** it is almost as good as Random Forest, the tree models clearly beat the MLP, and the trained LightGBM trees run directly in the dashboard's household form, so the panel uses exactly the same model as the analysis (difference below 0.000001 on 200 test households).

![ROC curves](belgeler/roc_en.png)

| Priority group | Surveyed households | Estimated households in the 31 districts |
|---|---|---|
| Urgent (Acil) | 434 | 42,119 |
| Should receive (Almalı) | 1,411 | 135,831 |
| Would help (Alsa iyi olur) | 3,261 | 315,775 |
| Not needed (Gerekmiyor) | 7,274 | 708,709 |

Estimates scale the survey to district populations (TÜİK ADNKS 2021).

**Outputs** (`cikti/03_sosyal_yardim/`): `sosyal_yardim_sonuclari.xlsx`, `grup_sinirlari.csv`, `form_kontrol.json` (check values for the dashboard form), `01_roc.png`, `02_gruplar.png`.

## Dashboard (`panel/`)

Download [`panel_en.html`](panel/panel_en.html) or [`panel_tr.html`](panel/panel_tr.html) and open it in a browser; no server is needed. It has three tabs: neighbourhood needs, social aid, and household screening.

The data is embedded in the HTML files. Scripts 02 and 03 also write it to `panel/*.js` (not tracked by git); re-running them does not update the HTML files.

## Limitations

- Need levels are relative to Istanbul's neighbourhoods, not absolute thresholds.
- The social-aid model learns who receives aid today, so it can also repeat biases of the current policy. It supports a decision; it does not replace a social worker's assessment.
- The survey is a single snapshot (2021-22), so the project does not forecast trends.
