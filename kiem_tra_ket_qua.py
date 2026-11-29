from argparse import ArgumentParser
from statistics import NormalDist
from math import ceil, sqrt

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def survival_at(group, month):
    estimator = 1.0
    at_risk = len(group)
    for duration, observed in group.groupby("tenure", sort=True):
        if duration > month:
            break
        estimator *= 1 - observed["Churn"].sum() / at_risk
        at_risk -= len(observed)
    return estimator


def scenario(joined, budget, save_rate, cost):
    value = joined["p_churn"] * joined["MonthlyCharges"] * 0.20 * 0.97 / (1 + 0.01 - 0.97)
    ranked = joined.assign(ev=value * save_rate - cost).sort_values(
        ["ev", "customerID"], ascending=[False, True]
    )
    selected = ranked.loc[ranked["ev"] > 0].head(budget // cost)
    spent = len(selected) * cost
    ev = selected["ev"].sum()
    print(f"B={budget}, s={save_rate:.0%}, c={cost}: n={len(selected)}, cost={spent}, EV={ev:.2f}, ROI={ev/spent:.4%}")


def main():
    parser = ArgumentParser()
    parser.add_argument("clean")
    parser.add_argument("scores")
    parser.add_argument("--compare-clean")
    args = parser.parse_args()
    clean = pd.read_csv(args.clean)
    if args.compare_clean:
        pd.testing.assert_frame_equal(clean, pd.read_csv(args.compare_clean))
        print("Tệp sạch khớp toàn bộ giá trị và thứ tự với tệp TV2.")
    scores = pd.read_csv(args.scores)
    joined = clean.merge(scores, on="customerID", validate="one_to_one")
    if len(joined) != len(clean) or len(joined) != len(scores) or not scores["p_churn"].between(0,1).all():
        raise ValueError("Khóa ghép hoặc xác suất không hợp lệ.")
    for x in (clean.groupby(["Contract","tenure_group"], observed=True)["Churn"].agg(["sum","count","mean"]),):
        print(x.to_string())
    for contract, group in clean.groupby("Contract"):
        print(contract, "KM 12/24", *(f"{survival_at(group,m):.4%}" for m in (12,24)))
        internet = group[group["InternetService"] != "No"]
        for variable, subset in [("TechSupport",internet), ("OnlineSecurity",internet),
                                 ("InternetService",group), ("PaymentMethod",group)]:
            summary=subset.groupby(variable)["Churn"].agg(["sum","count","mean"])
            table=pd.crosstab(subset[variable],subset["Churn"])
            statistic,p,dof,expected=chi2_contingency(table,correction=False)
            v=np.sqrt(statistic/(len(subset)*(min(table.shape)-1)))
            print(variable, f"p={p:.3g}, V={v:.4f}", summary.to_string(), sep=" | ")
    scenario(joined,20000,.25,25)
    scenario(joined,30000,.25,25)
    scenario(joined,30000,.10,25)
    control, offer = .40,.30
    mean = (control+offer)/2
    z_a, z_b = NormalDist().inv_cdf(.975), NormalDist().inv_cdf(.8)
    n = (z_a*sqrt(2*mean*(1-mean))+z_b*sqrt(control*(1-control)+offer*(1-offer)))**2/(control-offer)**2
    print(f"Cỡ mẫu tối thiểu xấp xỉ: {ceil(n)} mỗi nhánh; kế hoạch 400 mỗi nhánh.")


if __name__ == "__main__":
    main()
