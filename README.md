# 🧠 Student Depression Dataset — Data Preprocessing & Insight Analysis

> **ACM SIGKDD R&D Wing — Recruitment Task | Option 1 (1st Year)**  
> **Author:** Aadish Jain · `RA2511056010151`

---

## 📌 Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Workflow Breakdown](#workflow-breakdown)
   - [Step 0 — Library Setup](#step-0--library-setup)
   - [Step 1 — Data Understanding](#step-1--data-understanding)
   - [Step 2 — Data Cleaning & Preprocessing](#step-2--data-cleaning--preprocessing)
   - [Step 3 — Feature Engineering](#step-3--feature-engineering)
   - [Step 4 — Data Visualization & Analysis](#step-4--data-visualization--analysis)
   - [Step 5 — Insight Generation](#step-5--insight-generation)
6. [Key Findings & Insights](#key-findings--insights)
7. [Output Files](#output-files)
8. [How to Run](#how-to-run)

---

## 📖 Project Overview

This project performs **exploratory data analysis (EDA)** and **preprocessing** on a Student Depression Dataset. The goal is **not** to build a machine learning model, but to deeply understand the data — cleaning it, transforming it, engineering meaningful features, and extracting human-readable insights through visualizations.

The focus areas are:
- Understanding the structure and quality of raw data
- Making preprocessing decisions that are logically sound
- Deriving features that amplify the analytical value of raw columns
- Producing clear, informative visualizations that surface real patterns

---

## 📊 Dataset Description

| Property | Value |
|----------|-------|
| **File** | `Student Depression Dataset.csv` |
| **Rows (after cleaning)** | 21,802 |
| **Columns (raw → cleaned)** | 18 → 23 |
| **Target Variable** | `Depression` (Binary: 0 = Not Depressed, 1 = Depressed) |
| **Depression Prevalence** | ~63.5% depressed, ~36.5% not depressed |
| **Age Range** | 18–30 years |

### Column Reference

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Unique student identifier |
| `Gender` | categorical | Male / Female |
| `Age` | int | Student age (18–30) |
| `City` | categorical | City of residence |
| `Profession` | categorical | Student / Working Professional |
| `Academic_Pressure` | int (1–5) | Self-reported academic pressure level |
| `Work_Pressure` | int (1–5) | Self-reported work pressure level |
| `CGPA` | float | Cumulative Grade Point Average |
| `Study_Satisfaction` | int (1–5) | Satisfaction with academics |
| `Job_Satisfaction` | int (1–5) | Satisfaction with job/work |
| `Sleep_Duration` | categorical | Hours of sleep per night |
| `Dietary_Habits` | categorical | Healthy / Moderate / Unhealthy |
| `Degree` | categorical | Current degree program |
| `Suicidal_Thoughts` | categorical | Yes / No |
| `Work/Study Hours` | int | Hours spent on work or study daily |
| `Financial_Stress` | float (1–5) | Self-reported financial stress level |
| `Family History of Mental Illness` | categorical | Yes / No |
| `Depression` | int (binary) | **Target** — 0: No, 1: Yes |
| `Age_Group` *(engineered)* | categorical | Academic stage band |
| `Combined_Stress` *(engineered)* | float | Academic + Financial stress sum |
| `Depression_Num` *(engineered)* | int | Binary numeric form of Depression |
| `Suicidal_Thoughts_Num` *(engineered)* | int | Binary numeric form of Suicidal_Thoughts |
| `Sleep_Score` *(engineered)* | float | Ordinal score mapped from sleep duration |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, manipulation, and cleaning |
| `numpy` | Numerical operations and missing value handling |
| `matplotlib` | All visualizations (charts, heatmaps, bar graphs) |
| `warnings` | Suppress non-critical runtime warnings |

> No external ML libraries (e.g., scikit-learn) were used — this is a pure EDA project.

---

## 🗂️ Project Structure

```
student-depression-analysis/
│
├── depression_analysis.ipynb          # Main analysis notebook (18 cells)
├── Student Depression Dataset.csv     # Raw input data
├── student_depression_cleaned.csv     # Cleaned & feature-engineered output
└── README.md                          # This file
```

---

## 🔄 Workflow Breakdown

### Step 0 — Library Setup

**What was done:**  
All required libraries were imported — `pandas`, `numpy`, `matplotlib` — along with global plot styling using `seaborn-v0_8-whitegrid` and a default figure size of `(10, 5)`.

**Why:**  
Setting consistent plot aesthetics at the start ensures all charts are visually uniform without repeating styling code in every cell. Using `warnings.filterwarnings('ignore')` keeps the notebook output clean and readable.

---

### Step 1 — Data Understanding

**What was done:**
- Loaded the raw CSV using `pd.read_csv()`
- Printed the shape: rows × columns
- Used `.head()` to visually inspect the first few records

**Why:**  
Before any transformation, it is essential to understand what you are working with. Viewing the raw data helps identify data types, potential encoding issues, the presence of categorical vs. numerical columns, and any immediately obvious anomalies. This step shapes all downstream decisions.

---

### Step 2 — Data Cleaning & Preprocessing

**What was done:**

1. **Hidden Missing Value Detection**  
   Replaced common proxies for missing data — `'?'`, `''`, `'nan'`, `'N/A'`, `'none'`, `'NULL'`, `' '` — with proper `np.nan`.  
   *Why:* Raw datasets often encode missing values inconsistently. If left untreated, these strings are treated as valid categories, corrupting aggregations and statistics.

2. **Categorical Standardization**  
   Applied `.str.strip().str.title()` to text columns like `Gender`, `City`, `Sleep_Duration`, `Dietary_Habits`, `Suicidal_Thoughts`, and `Depression`.  
   *Why:* Text data often has leading/trailing whitespace or inconsistent casing (e.g., `"male"` vs `"Male"` vs `" Male"`). Title-casing standardizes all values to a uniform format, preventing duplicate categories.

3. **Logical Error Removal**  
   Filtered out rows where `Age` was outside the 15–30 range and `CGPA` fell outside valid academic bounds.  
   *Why:* Some entries may have data entry errors. For example, a CGPA of 50 or an age of 5 is physically impossible in this academic context. Removing them prevents skewed statistics and misleading charts.

**Result:** The dataset retained 21,802 clean, logically consistent rows with only 2 null values in `Financial_Stress` and 12 in `Sleep_Score` — indicating a high-quality post-clean dataset.

---

### Step 3 — Feature Engineering

**What was done:**

1. **Age Group Bands** → `Age_Group`  
   Used `pd.cut()` to group ages into: `<18 (School)`, `18–20 (Freshman)`, `21–22 (Junior)`, `23+ (Senior)`.  
   *Why:* Raw age numbers are harder to interpret in a student context. Binning them into academic life stages creates a more intuitive and meaningful grouping for analysis — allowing direct comparisons between freshmen and seniors, for example.

2. **Combined Stress Score** → `Combined_Stress`  
   Created as `Academic_Pressure + Financial_Stress`.  
   *Why:* Academic and financial stress are the two most commonly cited stressors in student mental health literature. Combining them into a single holistic score enables a direct comparison between the stressed and non-stressed groups as a unified variable.

3. **Binary Target Encoding** → `Depression_Num`, `Suicidal_Thoughts_Num`  
   Converted `'1'/'0'` and `'Yes'/'No'` strings to integer flags.  
   *Why:* Matplotlib and many numerical operations require numeric types. Encoding these as 0/1 integers also enables `mean()` aggregation to directly compute depression rates — e.g., `groupby('City')['Depression_Num'].mean()` gives the proportion of depressed students per city.

4. **Sleep Score** → `Sleep_Score`  
   Mapped sleep duration categories to ordinal values: `Less Than 5 Hours = 1`, `5–6 Hours = 2`, `7–8 Hours = 3`, `More Than 8 Hours = 4`.  
   *Why:* Sleep duration is inherently ordinal — more sleep is generally better. Mapping it to numbers allows it to be included in correlation matrices and mathematical comparisons. The order is preserved and meaningful.

---

### Step 4 — Data Visualization & Analysis

Seven visualizations were produced, each targeting a specific variable's relationship with depression:

| # | Chart Type | Variables | Key Question Answered |
|---|-----------|-----------|----------------------|
| 1 | Correlation Heatmap | All numeric columns | Which variables are most correlated with depression? |
| 2 | Bar Chart | Sleep Duration vs Depression Rate | Does sleeping less increase depression risk? |
| 3 | Overlapping Histogram | Combined Stress vs Depression | Do depressed students carry more stress? |
| 4 | Bar Chart | Dietary Habits vs Depression Rate | Does diet quality affect mental health? |
| 5 | Bar Chart | Age Group vs Depression Rate | Which academic stage has the highest depression? |
| 6 | Line Chart | Academic Pressure Level vs Depression Rate | Is there a linear relationship? |
| 7 | Horizontal Bar Chart | City vs Depression Rate | Are there geographic patterns in depression? |

**Why this visualization approach:**  
Each chart was chosen to best suit the data type — bar charts for categorical comparisons, line charts for ordinal trends, histograms for distribution overlap, and a heatmap for multivariate correlation. Annotating each bar with the exact percentage ensures the charts are self-explanatory without requiring a separate reference table.

---

### Step 5 — Insight Generation

Conclusions were drawn directly from the visualizations and summarized as data-backed narrative findings.

---

## 🔍 Key Findings & Insights

1. **Unhealthy Diet → Higher Depression Risk**  
   Students with poor dietary habits showed significantly higher depression rates than those with healthy diets. Diet serves as both a lifestyle indicator and a physiological contributor to mental health.

2. **The Junior/Senior Academic Slump**  
   Students aged 21–22 (Junior/Senior stage) experienced the highest depression rates. This aligns with intensified academic demands, career uncertainty, and rising financial independence pressures in the later years of study.

3. **Academic Pressure is a Near-Linear Catalyst**  
   The line chart revealed an almost perfectly linear positive correlation: as academic pressure increased from level 1 (low) to level 5 (high), depression rates rose proportionally. This confirms academic pressure as one of the strongest individual predictors.

4. **Sleep Deprivation Compounds Risk**  
   Students sleeping less than 5 hours per night showed the highest depression rates. The trend reversed for those sleeping 7–8 hours. This reinforces the established medical link between sleep and mental health.

5. **Combined Stress Separates Groups Clearly**  
   The stress score distribution for depressed vs. non-depressed students showed a visible rightward shift for the depressed group — their mean combined stress score was notably higher.

6. **Geographic Variation Exists but Is Nuanced**  
   The city-wise analysis revealed non-trivial variation in depression rates across cities, suggesting that environmental and socioeconomic factors tied to location play a measurable role.

---

## 📁 Output Files

| File | Description |
|------|-------------|
| `student_depression_cleaned.csv` | Final cleaned dataset with all 23 columns including engineered features, ready for further analysis or model training |

---

## ▶️ How to Run

1. **Clone or download** the repository.

2. **Place the raw dataset** in the same directory as the notebook:
   ```
   Student Depression Dataset.csv
   ```

3. **Install dependencies** (if not already available):
   ```bash
   pip install pandas numpy matplotlib
   ```

4. **Open the notebook:**
   ```bash
   jupyter notebook depression_analysis.ipynb
   ```

5. **Run all cells** sequentially (Cell → Run All).

6. The cleaned dataset `student_depression_cleaned.csv` will be generated automatically in the working directory.

> 

---

*This project was completed as part of the ACM SIGKDD R&D Wing recruitment process.*
