"""Preprocessing of "Diabetes 130-US Hospitals for Years 1999-2008" (UCI id 296).

Turns the raw table into a non-negative matrix X with every column in [0, 1].
The label (readmitted within 30 days) is returned apart and never enters X.

Choices (justify them in the report):
  * first encounter of each patient, so that rows are independent
  * encounters ending in death or hospice are removed (no readmission possible)
  * weight, payer_code, medical_specialty dropped (very many missing values)
  * race and gender left out, so patterns are clinical and not demographic
  * counts clipped at their 99th percentile before scaling (outliers)
  * ICD-9 diagnoses grouped as in Strack et al., 2014
"""
import numpy as np
import pandas as pd

EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
COUNTS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
          "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
         "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
         "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
         "examide", "citoglipton", "insulin", "glyburide-metformin",
         "glipizide-metformin", "glimepiride-pioglitazone",
         "metformin-rosiglitazone", "metformin-pioglitazone"]


def icd9_group(code):
    text = str(code)
    if text.startswith("250"):
        return "diabetes"
    if text in ("nan", "?", "None", ""):
        return None
    if text[0] in "VE":
        return "other"
    n = int(float(text))
    ranges = {"circulatory": [(390, 459), (785, 785)], "respiratory": [(460, 519), (786, 786)],
              "digestive": [(520, 579), (787, 787)], "injury": [(800, 999)],
              "musculoskeletal": [(710, 739)], "genitourinary": [(580, 629), (788, 788)],
              "neoplasms": [(140, 239)]}
    for name, spans in ranges.items():
        if any(a <= n <= b for a, b in spans):
            return name
    return "other"


def read_raw(csv=None):
    if csv:
        return pd.read_csv(csv, na_values=["?"], keep_default_na=False, low_memory=False)
    from ucimlrepo import fetch_ucirepo
    return fetch_ucirepo(id=296).data.original


def load(csv=None, min_frequency=0.01):
    """Return X (patients x variables), y (readmitted < 30 days) and variable names."""
    df = read_raw(csv)
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)].reset_index(drop=True)

    out = {}
    # "[70-80)" -> 75
    out["age"] = df["age"].str.extract(r"(\d+)")[0].astype(float) + 5
    for c in COUNTS:
        v = df[c].astype(float)
        top = v.quantile(0.99) or v.max()
        out[c] = v.clip(upper=top)

    out["emergency_admission"] = df["admission_type_id"] == 1
    out["from_emergency_room"] = df["admission_source_id"] == 7
    out["discharged_home"] = df["discharge_disposition_id"] == 1

    groups = pd.concat([df[c].map(icd9_group) for c in ("diag_1", "diag_2", "diag_3")], axis=1)
    for name in ["diabetes", "circulatory", "respiratory", "digestive", "injury",
                 "musculoskeletal", "genitourinary", "neoplasms", "other"]:
        out["dx_" + name] = (groups == name).any(axis=1)

    out["A1C_high"] = df["A1Cresult"].isin([">7", ">8"])
    out["A1C_normal"] = df["A1Cresult"] == "Norm"
    out["glucose_high"] = df["max_glu_serum"].isin([">200", ">300"])
    out["glucose_normal"] = df["max_glu_serum"] == "Norm"

    for drug in DRUGS:
        out[drug] = df[drug].isin(["Steady", "Up", "Down"])
    out["insulin_dose_changed"] = df["insulin"].isin(["Up", "Down"])
    out["medication_changed"] = df["change"] == "Ch"
    out["any_diabetes_med"] = df["diabetesMed"] == "Yes"

    table = pd.DataFrame(out).astype(float)
    # drop yes/no variables that almost nobody (or everybody) has
    mean = table.mean()
    rare = [c for c in table.columns if c not in COUNTS + ["age"]
            and not min_frequency <= mean[c] <= 1 - min_frequency]
    table = table.drop(columns=rare)

    span = (table.max() - table.min()).replace(0, 1)
    X = ((table - table.min()) / span).to_numpy()
    y = (df["readmitted"] == "<30").to_numpy().astype(int)
    return X, y, list(table.columns)