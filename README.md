# DRIVENDATA Poverty Prediction Challenge

## Project Overview

This repository contains my solution to the **[DrivenData Poverty Prediction Challenge](https://www.drivendata.org/competitions/305/competition-worldbank-poverty/page/963/)**, a machine learning competition focused on estimating poverty levels using household survey data hosted on [DRIVENDATA](https://www.drivendata.org/).

This project addresses how to estimate poverty indicators when recent surveys do not contain the detailed expenditure information required to compute them directly.

The solution involves building **survey-to-survey imputation models** that infer household consumption from partial survey data. Using these predictions, poverty rates across different thresholds can then be estimated.

---

## Problem Definition

The task is to develop models that predict:

1. **Household-level daily per capita consumption** (in 2017 USD PPP)
2. **Population-level poverty rates** at multiple predefined consumption thresholds

The predictions are generated using anonymized **household survey responses**, which contain information about demographics, housing, employment, education, and food consumption.

Because detailed consumption data is often unavailable in newer surveys, the goal is to **impute consumption from observable survey variables** and then derive poverty statistics from the predicted consumption distribution.

---

## Dataset Description

The dataset consists of multiple household surveys collected in different years.

### Training Data

The training set contains **three survey panels**:

* Survey **100000**
* Survey **200000**
* Survey **300000**

Each survey contains roughly **35,000 household responses**.

The training data includes:

* Household survey responses
* Household weights for population expansion
* Ground truth **daily per capita consumption**
* Computed **poverty rates** for each survey

Key files:

```
data/
├── train_hh_features.csv      # Household survey responses
├── train_hh_gt.csv            # Household consumption labels
├── train_rates_gt.csv         # Poverty rates for training surveys
├── feature_descriptions.csv   # Data dictionary
└── feature_value_descriptions.csv
```

### Test Data

The test set contains **three additional surveys**:

* Survey **400000**
* Survey **500000**
* Survey **600000**

Each survey also contains approximately **35,000 households** but **does not include consumption labels or poverty rates**.

Participants must predict:

* Household consumption values
* Poverty rates derived from those predictions

---

## Survey Features

The dataset includes a diverse set of socioeconomic indicators describing each household. These features fall into several groups:

### Identifiers and Sampling Information

* `weight`
* `strata`

These weights allow household-level observations to be converted into **population-level estimates**.

### Demographics and Household Composition

Examples include:

* `male`
* `hsize`
* `num_children5`
* `num_children10`
* `num_children18`
* `num_adult_female`
* `num_adult_male`
* `num_elderly`

### Education and Employment

* `educ_max`
* `employed`
* `sworkershh`
* `sfworkershh`
* `share_secondary`
* `any_nonagric`

### Housing and Utilities

* `owner`
* `water`
* `toilet`
* `sewer`
* `elect`
* `water_source`
* `sanitation_source`
* `dweltyp`

### Geographic Information

* `region1` – `region7`
* `urban`

### Food Consumption Indicators

Binary indicators describing whether a household consumed certain food items in the past 7 days:

```
consumed100 ... consumed5000
```

These features represent food categories and provide signals about **household welfare and consumption behavior**.

---

## Poverty Thresholds

Poverty rates are calculated as the percentage of the population with consumption **strictly below specific thresholds**.

The thresholds correspond approximately to **ventiles of the consumption distribution** from survey `300000`.

Example thresholds:

| Consumption Threshold (USD PPP) | Poverty Rate |
| ------------------------------- | ------------ |
| $3.17                           | 5%           |
| $5.26                           | 20%          |
| $7.70                           | 40%          |
| $10.70                          | 60%          |
| $17.76                          | 85%          |
| $27.37                          | 95%          |

Models must estimate the **percentage of the population below each threshold** for each survey.

---

## Evaluation Metric

Model performance is evaluated using a **weighted combination of two errors**:

### 1. Poverty Rate Error (90%)

The main component is a **weighted Mean Absolute Percentage Error (MAPE)** between predicted and actual poverty rates across all thresholds.

The weights prioritize thresholds near the **40% poverty rate**, which is considered the most informative region for poverty monitoring.

The weight for threshold ( t ) is defined as:

$$
w_t = 1 - |0.4 - p_t|
$$

where:

* ( p_t ) is the percentile corresponding to threshold ( t )

### 2. Household Consumption Error (10%)

The remaining component measures the **MAPE between predicted and true household consumption** across all households.

### Final Score

$$
Score = 0.9 \times PovertyRateError + 0.1 \times ConsumptionError
$$

This evaluation prioritizes **accurate poverty estimation**, while still requiring reasonable predictions of individual household consumption.

---

## Feature Engineering

Feature engineering focused on transforming raw household survey responses into model ready features.

---

## 1. Data Cleaning and Filtering

Extreme consumption outliers were removed to stabilize model training.

```python
train_features = train_features[train_features['cons_ppp17'] < 37]
```

This step prevents very high consumption values from dominating the loss function and distorting model learning.

---

## 2. Region Consolidation

The dataset contained seven one-hot encoded regional indicators (`region1`–`region7`).
These were consolidated into a single categorical variable:

```text
region ∈ {1,2,3,4,5,6,7}
```

This reduces feature sparsity and allows tree-based models to learn region-specific consumption patterns more efficiently.

---

## 3. Binary Variable Encoding

Several categorical variables describing household infrastructure and demographics were converted into binary indicators:

| Feature    | Meaning                          |
| ---------- | -------------------------------- |
| `employed` | Household head employment status |
| `elect`    | Access to electricity            |
| `sewer`    | Access to sewer system           |
| `toilet`   | Access to sanitation             |
| `water`    | Access to water                  |
| `owner`    | Home ownership                   |
| `male`     | Gender of household head         |
| `urban`    | Urban vs rural residence         |

Food consumption indicators (`consumed100` – `consumed5000`) were also converted to binary values.

Missing values were interpreted as **non-consumption** and filled with zero.

---

## 4. Ordinal Encoding of Socioeconomic Variables

Several categorical variables were mapped to **ordinal scales reflecting socioeconomic hierarchy**.

### Education Level

```text
Never attended → 0
Incomplete Primary → 1
Complete Primary → 2
Incomplete Secondary → 3
Complete Secondary → 4
Incomplete Tertiary → 5
Complete Tertiary → 6
```

### Housing Type

Housing structures were ordered by expected economic status:

```text
Improvised housing → 0
Other → 1
Connected buildings → 2
Separate apartment → 3
Detached house → 4
```

### Water and Sanitation Sources

Water and sanitation sources were mapped according to infrastructure quality.

---

## 5. Employment Sector Grouping

The detailed employment sector variable (`sector1d`) contained many categories.
Two engineered representations were created:

### Sector Order Encoding

Each sector was mapped to an ordinal index.

### Sector Grouping

Sectors were grouped into broader economic classes:

| Group            | Examples                    |
| ---------------- | --------------------------- |
| Agriculture      | Farming, fishing            |
| Services         | Retail, hospitality         |
| Industry         | Manufacturing, construction |
| Public sector    | Education, health           |
| Finance/Business | Finance, utilities          |

This captures **structural differences between economic sectors**.

---

## 6. Household Demographic Features

Several new variables were created to capture **household composition and dependency structure**.

### Household Composition

* `total_number_children`
* `num_adult`
* `number_working_adults`
* `number_working_adults_formal`

### Dependency Ratios

These ratios are widely used in economics:

```text
child_ratio = children / household size
adult_ratio = adults / household size
elderly_ratio = elderly / household size
dependency_ratio = (children + elderly) / household size
```

A binary indicator was also created for households containing **both elderly members and young children**, which often signals higher economic pressure.

---

## 7. Household Amenities Index

Infrastructure access was aggregated into a single score:

```text
amenities_score =
    water + toilet + sewer + electricity
```

This variable approximates **living standards and infrastructure access**.

---

## 8. Food Consumption Features

Food consumption indicators were aggregated into **nutritional categories** to capture dietary diversity and economic welfare.

### Food Diversity

```text
food_diversity = total number of consumed food categories
```

Higher diversity often correlates with higher income and better food security.

### Food Group Features

Examples include:

| Feature            | Description              |
| ------------------ | ------------------------ |
| `starch_staples`   | cereals and staple foods |
| `roots_tubers`     | root crops               |
| `legumes_pulses`   | beans and legumes        |
| `meats`            | meat products            |
| `poultry`          | poultry consumption      |
| `dairy`            | dairy products           |
| `fruits`           | fruit consumption        |
| `processed_drinks` | processed beverages      |

These features capture **dietary patterns associated with economic status**.

---

## 9. Utility Expenditure Imputation

Missing values for household utility expenditure (`utl_exp_ppp17`) were imputed using the **median expenditure for households of the same size**.

```text
utl_exp_ppp17 = median utility expenditure for households with the same hsize
```

Household size strongly correlates with energy and utility consumption.

---

## 10. Target-Based Statistical Encoding

To capture relationships between categorical variables and consumption levels, **out-of-fold target statistics** were computed.

For each categorical variable, the following statistics were generated:

* Mean consumption
* Median consumption
* Minimum consumption
* Maximum consumption

Example feature names:

```
MEAN_region
MEDIAN_sector1d
MAX_educ_max
```

These statistics were computed using **out-of-fold encoding** to prevent target leakage.

---

## 11. High-Order Category Interaction Search

To capture nonlinear relationships between categorical variables, combinations of **2–5 categorical features** were evaluated.

Example interactions:

```
(region, education)
(sector, urban, region)
(housing_type, sanitation, water_source)
```

Candidate combinations were evaluated using cross-validated **XGBoost feature importance**, and the **top 300 most informative interactions** were selected.

---

## Modeling Approach

The modeling pipeline includes two phases:

1. Predict **household-level per capita consumption**
2. Use the predicted consumption distribution to compute **population-level poverty rates**

---

## 1. Household Consumption Prediction

The first stage predicts **daily per capita household consumption (2017 USD PPP)**.

A **CatBoostRegressor** was used due to its strong performance on categorical data (performed best on cross validation)

### Model configuration

Hyperparameters:

```
iterations=5000,
learning_rate=0.03,
loss_function="MAPE",
random_seed=2,
verbose=False
```

The **Mean Absolute Percentage Error (MAPE)** objective was chosen because it aligns well with the evaluation metric used in the competition.

The model was trained using the engineered feature set to predict:

```
cons_ppp17
```

which represents the **daily per capita consumption of each household**.

After training, the model generates predictions for each household in the test surveys.

---

## 2. Poverty Rate Estimation

Once household consumption is predicted, poverty rates are computed for each survey.

Poverty rates are defined as the **share of the population with consumption below a given poverty threshold**.

To compute these rates correctly, the survey sampling weights must be used.

### Weighted Poverty Rate Formula

For a threshold ( t ):

$$
poverty rate_t =
\frac{\sum_{i : cons_i < t} weight_i}{\sum_i weight_i}
$$

Where:

* ( cons_i ) = predicted consumption for household ( i )
* ( weight_i ) = population sampling weight for household ( i )

This produces **population-level poverty estimates** that reflect the true survey design.

---

## 3. Poverty Thresholds

The competition defines **19 poverty thresholds**, derived from the ventiles of the consumption distribution of training survey **300000**.

Examples include:

| Threshold (USD PPP/day) | Poverty Rate Percentile |
| ----------------------- | ----------------------- |
| 3.17                    | 5%                      |
| 7.70                    | 40%                     |
| 9.13                    | 50%                     |
| 20.99                   | 90%                     |
| 27.37                   | 95%                     |

For each survey, the model outputs the **percentage of households below each threshold**.

---

## 4. Survey-Level Predictions

The final output consists of two prediction files:

### Household Consumption Predictions

```
predicted_household_consumption.csv
```

Contains predicted consumption for every household:

| survey_id | household_id | cons_ppp17 |
| --------- | ------------ | ---------- |

---

### Poverty Rate Predictions

```
predicted_poverty_distribution.csv
```

Contains poverty rates for each survey and threshold:

| survey_id | pct_hh_below_3.17 | pct_hh_below_3.94 | ... |
| --------- | ----------------- | ----------------- | --- |

Each row corresponds to one survey in the test set.

---

This approach had a score of **16.478** and was ranked **159th**.