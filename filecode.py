from argparse import ArgumentParser
from pathlib import Path

import pandas as pd


def clean_telco(source: Path, target: Path) -> None:
    raw = pd.read_csv(source, dtype={"customerID": "string"})
    if raw["customerID"].isna().any() or not raw["customerID"].is_unique:
        raise ValueError("customerID phải đầy đủ và duy nhất.")
    blanks = raw.isna() | raw.astype("string").apply(lambda column: column.str.strip().eq(""))
    charges = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    if charges.isna().ne(blanks["TotalCharges"]).any() or not raw.loc[charges.isna(), "tenure"].eq(0).all():
        raise ValueError("TotalCharges thiếu hoặc sai định dạng ngoài các dòng có tenure = 0.")
    if blanks.drop(columns="TotalCharges").any().any() or not raw["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Dữ liệu đầu vào có ô trống hoặc nhãn Churn bất thường.")
    clean = raw.copy()
    clean["TotalCharges"] = charges.fillna(0)
    clean["Churn"] = clean["Churn"].map({"Yes": 1, "No": 0})
    clean["tenure_group"] = pd.cut(
        clean["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 tháng", "13-24 tháng", "25-48 tháng", "49-72 tháng"],
    )
    if clean["tenure_group"].isna().any():
        raise ValueError("tenure nằm ngoài khoảng nhóm đã định nghĩa.")
    categorical_columns = [name for name in clean if name not in {
        "customerID", "tenure", "MonthlyCharges", "TotalCharges"
    }]
    print(f"Gốc {raw.shape}, sạch {clean.shape}, TotalCharges điền 0: {charges.isna().sum()}")
    for name in categorical_columns:
        print(f"\n{name}\n{clean[name].value_counts(dropna=False).to_string()}")
    clean.to_csv(target, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    arguments = parser.parse_args()
    clean_telco(arguments.source, arguments.target)
