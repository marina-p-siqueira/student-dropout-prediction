# Student Dropout Prediction

Business Intelligence project | CESAE Digital | November 2026

**Team C:** Alexandre Araújo, Marina Siqueira (team leader) and Regina Silva.  
**Supervisor:** Ana Faria.

## Business challenge

How can a training provider estimate the expected dropout rate of a course before enrolment opens? The goal was to support training planning and resource allocation, not to identify individual students who might drop out.

## My contribution

I coordinated the three-person team and contributed across the project, with a stronger involvement in the SQL extraction, exploratory data analysis, ETL, predictive modeling and technical documentation. I also contributed to the Power BI solution, although this was not my main focus. We used AI tools during development. The work was developed and delivered as a team.

## From data to decision

1. **SQL Server:** selected the relevant entities from a relational database with over 100 tables and created an analytical view with one row per enrolment.
2. **Python — exploratory data analysis (EDA):** examined data structure, missing values, inconsistencies and historical patterns.
3. **Python — ETL:** applied eleven eligibility filters and documented data quality checks and transformation decisions.
4. **Predictive modeling:** trained a logistic regression model using six course characteristics: location, subject area, training format, schedule, duration and target audience. The categorical features were encoded using one-hot encoding fitted on the training data.
5. **Temporal evaluation:** trained on courses started in 2020–2022 and completed before 2023; tested on courses started in 2023. No course was shared between training and test.
6. **Power BI:** created a dashboard with three pages: dropout-rate simulation, historical analysis and model quality.

The six features describe a course, so enrolments with the same characteristics receive the same estimated probability. The probabilities are aggregated to estimate the course-level dropout rate.

## Model evaluation

The main evaluation metric was mean absolute error (MAE) of the predicted rate per training course, in percentage points. All three methods were assessed on the same held-out set of 168 courses.

| Method | MAE (percentage points) |
| --- | ---: |
| Logistic regression | 12.85 |
| Historical reference by format and duration | 13.10 |
| Global historical reference | 15.12 |

![Comparison of course-level MAE](assets/model-evaluation.png)

Lower MAE is better. The model improved on the global historical reference by 2.27 percentage points, but the improvement over the segmented reference was only 0.25 points. This is a modest improvement, not evidence that the solution is ready for production.

The original evaluation also reported a ROC-AUC of 0.667 at enrolment level. The course-level error remains the main metric for the planning objective.

### Limitations

- The model estimates dropout rates, not individual outcomes or causal effects.
- Rare or new categories require careful interpretation.
- Some outcome labels were assigned using agreed business rules; this affects the evaluation.
- Future performance must be monitored and the model re-evaluated with newer data.
- The original workflow used manual exports and refreshes; it was not an automated production pipeline.

## Repository structure

| Folder | Contents |
| --- | --- |
| `00_Dados/` | SQL reference and export query (client mapping removed) |
| `01_EDA_Bruta/` | Initial exploration notebook, without outputs |
| `02_ETL_Geral/` | ETL and data quality checks |
| `03_EDA_Tratada/` | Exploration of the processed data, without outputs |
| `04_Modelacao/` | Data preparation, training and evaluation scripts |
| `assets/` | Chart of the approved aggregate model metrics |

The original scripts keep their Portuguese comments and names. The SQL view is a redacted reference, not a deployable copy; the client's application mapping and specific fallback labels were removed. The original source tables and Power BI file are not included.

## Try the Python workflow with fictional data

The original client data and trained model are confidential. The optional generator creates a new, entirely fictional dataset that matches the expected input columns. It does not sample the real data, copy its distributions or reproduce actual model results.

From the repository root, using Python 3.12:

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell (instead of the previous line):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_demo_data.py
python 02_ETL_Geral/02_ETL_Base_Geral.py
python 04_Modelacao/04_Preparacao_Modelacao.py
python 04_Modelacao/04_Modelacao_Regressao_Logistica.py
python 04_Modelacao/04_Avaliacao_Regressao_Logistica.py
```

The generated files and metrics are demonstration outputs only, not the original results. The notebooks may be opened separately with a Jupyter-compatible editor after the relevant input files exist.

## Confidentiality and attribution

This is a public version of an academic team project for a real client. The original project data, detailed predictions, fitted parameters, trained model, internal documentation and Power BI file are excluded. Only aggregate model evaluation metrics are reproduced. The demonstration generator and chart were added for the portfolio version; they are not part of the original delivery.

Original project: Alexandre Araújo, Marina Siqueira and Regina Silva. Do not treat this repository as an official operational solution of CESAE Digital.
