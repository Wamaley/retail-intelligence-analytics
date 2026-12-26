"""Online Retail II: reusable analysis for both Excel sheets.

Run from the project directory:
    python retail_analysis_refactored.py
Optional:
    python retail_analysis_refactored.py --sheet "Year 2009-2010"
    python retail_analysis_refactored.py --input data/online_retail_II.xlsx

Uses the original working project's business rules. Raw records are retained
in the main scenario; deduplication is a sensitivity scenario, not an assumption.
Outputs are separate per sheet. They must not be added together: the dates
can overlap. Demand means recorded positive merchandise sales, not unmet demand.
"""
from argparse import ArgumentParser
from itertools import permutations
from math import prod
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity",
               "InvoiceDate", "Price", "Customer ID", "Country"]
SHEETS = ["Year 2009-2010", "Year 2010-2011"]


def save(table, directory, name):
    """Keep full numeric precision in CSV, including the row index if named."""
    if isinstance(table, pd.Series):
        table = table.to_frame()
    table.to_csv(directory / f"{name}.csv",
                 index=not isinstance(table.index, pd.RangeIndex))


def show(title, table):
    print(f"\n{title}", flush=True)
    print(table.round(4).to_string(), flush=True)


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def load_sheet(book, sheet):
    df = pd.read_excel(book, sheet_name=sheet)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{sheet}: missing columns: {sorted(missing)}")
    df = df[RAW_COLUMNS].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="raise")
    for col in ["Quantity", "Price"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    essential = ["Invoice", "StockCode", "Quantity", "Price", "InvoiceDate"]
    if df.empty or df[essential].isna().any().any():
        raise ValueError(f"{sheet}: empty data or missing required transaction fields.")
    if not np.isfinite(df[["Quantity", "Price"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{sheet}: non-finite quantities or prices.")
    return df


def audit_data(df, out):
    """Diagnose missing IDs, cancellations and exact duplicates."""
    inv = df["Invoice"].astype(str)
    missing = df[df["Customer ID"].isna()]
    cancel = inv.str.startswith("C")
    negative_without_c = (df["Quantity"] < 0) & ~cancel
    customer_counts = df.groupby("Invoice")["Customer ID"].nunique()
    recoverable = missing["Invoice"].isin(customer_counts[customer_counts == 1].index)
    duplicates = df.duplicated(keep=False)
    duplicate_groups = df.loc[duplicates].groupby(RAW_COLUMNS, dropna=False).size()
    invoice_dup = df.groupby("Invoice").size().to_frame("total_rows")
    invoice_dup["duplicate_rows"] = df.loc[duplicates].groupby("Invoice").size()
    invoice_dup["duplicate_rows"] = invoice_dup["duplicate_rows"].fillna(0)
    invoice_dup["duplicate_pct"] = invoice_dup["duplicate_rows"] / invoice_dup["total_rows"] * 100
    audit = {
        "rows": len(df), "unique_invoices": df["Invoice"].nunique(),
        "missing_customer_rows": len(missing),
        "missing_customer_pct": 100 * len(missing) / len(df),
        "missing_description_rows": df["Description"].isna().sum(),
        "exact_duplicates": df.duplicated().sum(),
        "rows_in_duplicate_groups": duplicates.sum(),
        "duplicate_groups": len(duplicate_groups),
        "invoices_affected_by_duplicates": (invoice_dup["duplicate_rows"] > 0).sum(),
        "invoices_all_rows_in_duplicate_groups": (invoice_dup["duplicate_pct"] == 100).sum(),
        "invoices_partially_duplicated": invoice_dup["duplicate_pct"].between(0, 100, inclusive="neither").sum(),
        "invoices_without_id": (customer_counts == 0).sum(),
        "invoices_with_one_id": (customer_counts == 1).sum(),
        "invoices_with_conflicting_ids": (customer_counts > 1).sum(),
        "recoverable_missing_id_rows": recoverable.sum(),
        "recoverable_invoices": missing.loc[recoverable, "Invoice"].nunique(),
        "cancelled_rows": cancel.sum(),
        "unique_cancelled_invoices": df.loc[cancel, "Invoice"].nunique(),
        "cancelled_positive_quantity": (cancel & (df["Quantity"] > 0)).sum(),
        "negative_quantity_without_C": negative_without_c.sum(),
        "negative_quantity_without_C_nonzero_price": (negative_without_c & (df["Price"] != 0)).sum(),
    }
    for col in ["Price", "Quantity"]:
        for label, condition in [("positive", missing[col] > 0),
                                 ("negative", missing[col] < 0),
                                 ("zero", missing[col] == 0)]:
            audit[f"missing_id_{col.lower()}_{label}"] = condition.sum()
    audit_series = pd.Series(audit, name="value")
    show("DATA QUALITY AUDIT", audit_series)
    save(audit_series, out, "data_quality")
    save(df.isna().sum().rename("missing_rows"), out, "missing_values")
    save(inv.str[0].value_counts(), out, "invoice_prefixes")
    save(customer_counts.value_counts().sort_index(), out, "customer_ids_per_invoice")
    save(duplicate_groups.value_counts().sort_index(), out, "duplicate_multiplicity")
    save(invoice_dup.loc[invoice_dup["duplicate_rows"] > 0], out, "invoices_affected_by_duplicates")
    save(df.loc[duplicates].head(100), out, "duplicate_examples")
    save(df.loc[cancel & (df["Quantity"] >= 0)], out, "cancellation_anomalies")
    save(df.loc[negative_without_c], out, "negative_quantity_without_C")
    save(missing.loc[recoverable], out, "recoverable_customer_ids")
    for grouping, name in [(df["Country"], "country"), (df["InvoiceDate"].dt.to_period("M"), "month")]:
        table = df.groupby(grouping, dropna=False).agg(
            total_rows=("Invoice", "size"), missing_ids=("Customer ID", lambda x: x.isna().sum()))
        table["missing_pct"] = table["missing_ids"] / table["total_rows"] * 100
        save(table, out, f"missing_ids_by_{name}")
    return audit


def classify_transactions(df, out):
    """Preserve the original operation and stock-code rules."""
    invoice = df["Invoice"].astype(str)
    q, p = df["Quantity"], df["Price"]
    numeric = invoice.str.isnumeric()
    df["OperationType"] = np.select([
        (q > 0) & (p > 0) & numeric,
        (q < 0) & (p > 0) & invoice.str.startswith("C"),
        (q < 0) & (p == 0) & numeric,
        (q > 0) & (p == 0) & numeric,
        (p < 0) & invoice.str.startswith("A"),
    ], ["Sale", "Return_or_Cancellation", "Possible_Stock_Writeoff",
        "Zero_Price_Addition", "Accounting_Adjustment"], default="Unclassified")
    code = df["StockCode"].astype(str).str.strip().str.upper()
    df["ItemType"] = np.select([
        code.str.fullmatch(r"[0-9]{5}[A-Z]*"),
        code.isin(["POST", "DOT", "C2"]),
        code == "D",
        code.isin(["BANK CHARGES", "AMAZONFEE"]),
        code.isin(["M", "ADJUST", "ADJUST2", "B"]),
        code.str.startswith("GIFT"),
        code.str.startswith("TEST"),
        code == "S",
    ], ["Product", "Shipping", "Discount", "Fee", "Financial_Adjustment",
        "Gift_Voucher", "Test_Product", "Sample"], default="Unclassified")
    df["Amount"] = q * p
    save(df["OperationType"].value_counts(), out, "operation_classification")
    save(df.loc[df["OperationType"] == "Unclassified"], out, "unclassified_operations")
    save(df.groupby("ItemType").agg(rows=("Invoice", "size"), amount=("Amount", "sum")), out, "item_classification")
    special = df.loc[~code.str.fullmatch(r"[0-9]{5}[A-Z]*")]
    save(special.groupby("StockCode").agg(description=("Description", "first"),
         rows=("Invoice", "size"), amount=("Amount", "sum")).sort_values("rows", ascending=False),
         out, "special_stock_codes")
    matrix = df.pivot_table(index="ItemType", columns="OperationType", values="Amount",
                            aggfunc="sum", fill_value=0, margins=True, margins_name="Total")
    assert np.isclose(matrix.loc["Total", "Total"], df["Amount"].sum(), rtol=0, atol=0.01)
    save(matrix, out, "financial_matrix")
    show("FINANCIAL MATRIX", matrix)


def customer_status_analysis(df, out):
    """Positive numeric invoices, all item types (same scope as original audit)."""
    sales = df.loc[df["OperationType"] == "Sale"].copy()
    sales["CustomerStatus"] = np.where(sales["Customer ID"].notna(), "Identified", "Unidentified")
    summary = sales.groupby("CustomerStatus").agg(
        revenue=("Amount", "sum"), orders=("Invoice", "nunique"), rows=("Invoice", "size"))
    summary["average_order_value"] = summary["revenue"] / summary["orders"]
    summary["revenue_share_pct"] = summary["revenue"] / summary["revenue"].sum() * 100
    save(summary, out, "customer_status_financial")
    orders = sales.groupby(["CustomerStatus", "Invoice"])["Amount"].sum().rename("Revenue").reset_index()
    save(orders.groupby("CustomerStatus")["Revenue"].describe(percentiles=[.25, .5, .75, .95, .99]),
         out, "order_value_distribution")
    large = []
    for status, group in orders.groupby("CustomerStatus"):
        threshold = group["Revenue"].quantile(.95)
        top = group.loc[group["Revenue"] >= threshold, "Revenue"]
        large.append({"CustomerStatus": status, "threshold_p95": threshold,
                      "large_orders": len(top), "revenue_share_pct": 100 * top.sum() / group["Revenue"].sum()})
    save(pd.DataFrame(large), out, "large_orders")
    duplicates = sales.loc[sales.duplicated(subset=RAW_COLUMNS)]
    save(pd.Series({"potential_duplicate_sale_rows": len(duplicates),
         "potential_gross_overstatement": duplicates["Amount"].sum()}, name="value"), out, "duplicate_sales")


def product_kpi(data):
    product = data.loc[data["ItemType"] == "Product"]
    gross = product.loc[product["OperationType"] == "Sale", "Amount"].sum()
    returns = -product.loc[product["OperationType"] == "Return_or_Cancellation", "Amount"].sum()
    return {"Gross sales": gross, "Returns": returns, "Net sales": gross - returns,
            "Return rate (%)": 100 * safe_ratio(returns, gross)}


def financial_kpi(df, out):
    original = product_kpi(df)
    dedup = product_kpi(df.drop_duplicates(subset=RAW_COLUMNS))
    comparison = pd.DataFrame({"With duplicates": original, "Without duplicates": dedup})
    comparison["Difference"] = comparison["Without duplicates"] - comparison["With duplicates"]
    comparison["Relative change (%)"] = (comparison["Difference"] /
        comparison["With duplicates"].replace(0, np.nan) * 100)
    show("DUPLICATE SENSITIVITY ANALYSIS", comparison)
    save(comparison, out, "duplicate_sensitivity")
    result = dict(original)
    result["Net shipping charges"] = df.loc[df["ItemType"] == "Shipping", "Amount"].sum()
    result["Net discounts"] = df.loc[df["ItemType"] == "Discount", "Amount"].sum()
    result["All line amounts net"] = df["Amount"].sum()
    show("BUSINESS KPI (GBP; modeled, not audited accounting revenue)", pd.Series(result))
    save(pd.Series(result, name="value"), out, "business_kpi")
    return result


def complete_periods(dates, frequency):
    """Use only periods whose calendar boundaries lie inside observed dates.
    This is a boundary heuristic; it cannot prove the source has no gaps.
    """
    first, last = dates.min().normalize(), dates.max().normalize()
    periods = pd.period_range(first, last, freq=frequency)
    return periods[(periods.start_time.normalize() >= first) &
                   (periods.end_time.normalize() <= last)]


def shapley_decomposition(old, new):
    contributions = dict.fromkeys(old, 0.0)
    orders = list(permutations(old))
    for order in orders:
        state = old.copy()
        for factor in order:
            before = prod(state.values())
            state[factor] = new[factor]
            contributions[factor] += prod(state.values()) - before
    return {factor: value / len(orders) for factor, value in contributions.items()}


def monthly_analysis(sales, returns, dates, out):
    periods = pd.period_range(dates.min(), dates.max(), freq="M")
    complete = complete_periods(dates, "M")
    monthly = sales.groupby("Month").agg(gross_sales=("Amount", "sum"),
        orders=("Invoice", "nunique"), units_sold=("Quantity", "sum")).reindex(periods, fill_value=0)
    monthly.index.name = "Month"
    monthly["returns"] = -returns.groupby("Month")["Amount"].sum().reindex(periods, fill_value=0)
    monthly["net_sales"] = monthly["gross_sales"] - monthly["returns"]
    monthly["average_order_value"] = monthly["gross_sales"] / monthly["orders"].replace(0, np.nan)
    monthly["units_per_order"] = monthly["units_sold"] / monthly["orders"].replace(0, np.nan)
    monthly["average_unit_price"] = monthly["gross_sales"] / monthly["units_sold"].replace(0, np.nan)
    monthly["growth_pct"] = monthly["net_sales"].pct_change(fill_method=None) * 100
    monthly["growth_pct"] = monthly["growth_pct"].replace([np.inf, -np.inf], np.nan)
    monthly["order_effect"] = monthly["orders"].diff() * (
        monthly["average_order_value"] + monthly["average_order_value"].shift()) / 2
    monthly["aov_effect"] = monthly["average_order_value"].diff() * (
        monthly["orders"] + monthly["orders"].shift()) / 2
    monthly["gross_change"] = monthly["gross_sales"].diff()
    monthly["factor_error"] = monthly["gross_change"] - monthly["order_effect"] - monthly["aov_effect"]
    monthly["complete_calendar_month"] = monthly.index.isin(complete)
    assert np.allclose(monthly["factor_error"].dropna(), 0, atol=.01, rtol=0)
    assert np.isclose(monthly["gross_sales"].sum(), sales["Amount"].sum(), atol=.01, rtol=0)
    assert np.isclose(monthly["returns"].sum(), -returns["Amount"].sum(), atol=.01, rtol=0)
    save(monthly, out, "monthly_kpi")
    show("MONTHLY KPI (partial months flagged)", monthly[["gross_sales", "returns", "net_sales", "orders", "complete_calendar_month"]])
    # Original August-to-November comparison, dynamically located in each sheet.
    for end in reversed(complete):
        start = end - 3
        if end.month == 11 and start in complete:
            a, b = monthly.loc[start], monthly.loc[end]
            keys = {"Orders": "orders", "Units": "units_per_order", "Price": "average_unit_price"}
            old = {key: a[col] for key, col in keys.items()}
            new = {key: b[col] for key, col in keys.items()}
            if all(np.isfinite(list(old.values()) + list(new.values()))):
                effects = shapley_decomposition(old, new)
                change = b["gross_sales"] - a["gross_sales"]
                assert np.isclose(sum(effects.values()), change, rtol=0, atol=.01)
                table = pd.DataFrame([{"from": str(start), "to": str(end), **effects,
                    "total_effect": sum(effects.values()), "actual_change": change}])
                save(table, out, "shapley_decomposition")
                show("SHAPLEY DECOMPOSITION", table)
            break
    return monthly, complete


def classify_demand(matrix, active_name):
    positive = matrix.where(matrix > 0)
    features = pd.DataFrame({active_name: matrix.gt(0).sum(axis=1),
        "mean_positive": positive.mean(axis=1), "std_positive": positive.std(axis=1, ddof=0)})
    features["ADI"] = matrix.shape[1] / features[active_name].replace(0, np.nan)
    features["CV2"] = (features["std_positive"] / features["mean_positive"]) ** 2
    adi, cv2 = features["ADI"], features["CV2"]
    features["DemandType"] = np.select([
        (adi < 1.32) & (cv2 < .49), (adi < 1.32) & (cv2 >= .49),
        (adi >= 1.32) & (cv2 < .49), (adi >= 1.32) & (cv2 >= .49)],
        ["Smooth", "Erratic", "Intermittent", "Lumpy"], default="Insufficient_Data")
    features.loc[features[active_name] < 2, "DemandType"] = "Insufficient_Data"
    return features


def demand_matrix(sales, period_name, periods, skus):
    return sales.pivot_table(index="SKU", columns=period_name, values="Quantity",
        aggfunc="sum", fill_value=0).reindex(index=skus, columns=periods, fill_value=0)


def abc_xyz_analysis(sales, complete_months, out):
    abc = sales.groupby("SKU").agg(description=("Description", "first"),
        revenue=("Amount", "sum"), units=("Quantity", "sum"),
        orders=("Invoice", "nunique")).sort_values("revenue", ascending=False)
    abc["revenue_share"] = abc["revenue"] / abc["revenue"].sum()
    abc["cumulative_share"] = abc["revenue_share"].cumsum()
    previous = abc["cumulative_share"].shift(1, fill_value=0)
    abc["Category"] = np.select([previous < .80, previous < .95], ["A", "B"], default="C")
    summary = abc.groupby("Category").agg(products=("revenue", "size"), revenue=("revenue", "sum"))
    summary["product_share_pct"] = summary["products"] / len(abc) * 100
    summary["revenue_share_pct"] = summary["revenue"] / abc["revenue"].sum() * 100
    save(summary, out, "abc_summary")
    show("ABC ANALYSIS", summary)
    matrix = demand_matrix(sales, "Month", complete_months, abc.index)
    xyz = pd.DataFrame({"mean_demand": matrix.mean(axis=1), "std_demand": matrix.std(axis=1, ddof=0)})
    xyz["CV"] = xyz["std_demand"] / xyz["mean_demand"].replace(0, np.nan) * 100
    xyz["XYZ"] = np.select([xyz["mean_demand"] == 0, xyz["CV"] <= 10, xyz["CV"] <= 25],
                          ["N/A", "X", "Y"], default="Z")
    features = classify_demand(matrix, "active_months")
    products = abc.join(xyz).join(features)
    products["Segment"] = products["Category"] + products["XYZ"]
    assert len(products) == sales["SKU"].nunique()
    assert np.isclose(products["revenue"].sum(), sales["Amount"].sum(), rtol=0, atol=.01)
    save(products, out, "sku_segmentation")
    save(matrix, out, "monthly_demand")
    save(pd.crosstab(products["Category"], products["XYZ"]), out, "abc_xyz_matrix")
    save(products.groupby("Segment")["revenue"].sum(), out, "abc_xyz_revenue")
    save(products["CV"].describe(percentiles=[.10, .25, .50, .75, .90, .95, .99]), out, "cv_distribution")
    save(products.groupby("Category")["CV"].describe(), out, "cv_by_abc")
    save(products.groupby("active_months")["CV"].agg(["count", "mean", "median"]), out, "cv_by_active_months")
    save(products["active_months"].value_counts().sort_index(), out, "active_months_distribution")
    save(pd.crosstab(products["Category"], products["DemandType"]), out, "abc_demand_matrix")
    save(products.groupby("DemandType")["revenue"].sum(), out, "revenue_by_demand_type")
    show("ABC-XYZ MATRIX", pd.crosstab(products["Category"], products["XYZ"]))
    show("ADI-CV2 CLASSIFICATION (monthly)", features["DemandType"].value_counts())
    return products


def country_analysis(sales, returns, out):
    table = sales.groupby("Country", dropna=False).agg(gross_sales=("Amount", "sum"),
        orders=("Invoice", "nunique"), units_sold=("Quantity", "sum"))
    r = -returns.groupby("Country", dropna=False)["Amount"].sum().rename("returns")
    table = table.join(r, how="outer").fillna(0)
    table["net_sales"] = table["gross_sales"] - table["returns"]
    save(table.sort_values("net_sales", ascending=False), out, "country_sales")
    assert np.isclose(table["net_sales"].sum(), sales["Amount"].sum() + returns["Amount"].sum(), atol=.01, rtol=0)


def evaluate_forecast(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid forecast shape or values")
    error = actual - predicted
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "WAPE": 100 * safe_ratio(np.abs(error).sum(), actual.sum()),
            "Bias": (predicted - actual).mean()}


def forecast_level(data, model, parameter):
    """Vectorized MA/SES/Croston/SBA, using the original initialization."""
    data = np.asarray(data, dtype=float)
    if model == "Naive":
        return data[:, -1]
    if model == "MA":
        return data[:, -int(parameter):].mean(axis=1)
    alpha = float(parameter)
    if model == "SES":
        level = data[:, 0].copy()
        for t in range(1, data.shape[1]):
            level = alpha * data[:, t] + (1 - alpha) * level
        return level
    if model not in ("Croston", "SBA"):
        raise ValueError(f"Unknown forecast model: {model}")
    z, p = np.zeros(len(data)), np.zeros(len(data))
    previous = np.full(len(data), -1, dtype=int)
    for t in range(data.shape[1]):
        active = data[:, t] > 0
        first = active & (previous == -1)
        later = active & (previous != -1)
        z[first], p[first] = data[first, t], t + 1
        z[later] = alpha * data[later, t] + (1 - alpha) * z[later]
        p[later] = alpha * (t - previous[later]) + (1 - alpha) * p[later]
        previous[active] = t
    level = np.divide(z, p, out=np.zeros_like(z), where=p > 0)
    return level * (1 - alpha / 2) if model == "SBA" else level


def forecast(data, model, parameter, horizon):
    return np.repeat(forecast_level(data, model, parameter)[:, None], horizon, axis=1)


def optimize(train, validation, global_grid=False):
    """Select by validation MAE only; test data cannot enter this function."""
    train, validation = np.asarray(train, dtype=float), np.asarray(validation, dtype=float)
    horizon = validation.shape[1]
    results = []
    def add(model, parameter, prediction):
        results.append({"Model": model, "Parameter": parameter, **evaluate_forecast(validation, prediction)})
    for window in range(1, train.shape[1] + 1):
        add("MA", window, forecast(train, "MA", window, horizon))
    ses_grid = np.linspace(0, 1, 101) if global_grid else np.linspace(.01, 1, 100)
    for alpha in ses_grid:
        add("SES", round(float(alpha), 2), forecast(train, "SES", alpha, horizon))
    for alpha in np.linspace(.01, 1, 100):
        prediction = forecast(train, "Croston", alpha, horizon)
        add("Croston", round(float(alpha), 2), prediction)
        add("SBA", round(float(alpha), 2), prediction * (1 - alpha / 2))
    return pd.DataFrame(results)


def forecasting(weekly, out):
    if weekly.shape[1] <= 20:
        raise ValueError("Forecasting needs more than 20 complete weeks.")
    train_length = weekly.shape[1] - 8 - 12
    train = weekly.iloc[:, :train_length]
    known = train.sum(axis=1) > 0
    excluded = weekly.index[~known]
    if not known.any():
        raise ValueError("No SKU was observed during training.")
    train = train.loc[known]
    validation = weekly.loc[known].iloc[:, train_length:train_length + 8]
    test = weekly.loc[known].iloc[:, train_length + 8:]
    print(f"\nDATA SPLIT: train {train.shape}, validation {validation.shape}, test {test.shape}; excluded SKUs {len(excluded)}", flush=True)
    assert train.index.equals(validation.index) and train.index.equals(test.index)
    assert train.columns.max() < validation.columns.min() and validation.columns.max() < test.columns.min()
    save(pd.DataFrame({"SKU": excluded}), out, "excluded_skus")
    save(pd.DataFrame([{"part": name, "start": str(frame.columns.min()), "end": str(frame.columns.max()),
                        "weeks": frame.shape[1], "skus": frame.shape[0]}
        for name, frame in [("Train", train), ("Validation", validation), ("Test", test)]]), out, "forecast_split")
    global_grid = optimize(train, validation, global_grid=True)
    naive_metrics = evaluate_forecast(validation, forecast(train, "Naive", 1, validation.shape[1]))
    for model, p in [("MA", 1), ("SES", 1)]:
        row = global_grid.loc[(global_grid["Model"] == model) & (global_grid["Parameter"] == p)].iloc[0]
        assert np.isclose(row["MAE"], naive_metrics["MAE"])
    best_global = global_grid.sort_values("MAE", kind="stable").groupby("Model", sort=False).head(1)
    save(global_grid.sort_values("MAE"), out, "global_optimization")
    save(best_global, out, "best_global_parameters")
    show("BEST GLOBAL PARAMETERS (validation)", best_global.reset_index(drop=True))
    features = classify_demand(train, "active_weeks")
    assert features.index.equals(train.index)
    save(features, out, "train_demand_classification")
    show("TRAIN DEMAND CLASSIFICATION", features["DemandType"].value_counts())
    segment_grids = []
    for demand_type in features["DemandType"].unique():
        print(f"Optimizing segment: {demand_type}", flush=True)
        mask = features["DemandType"] == demand_type
        group = optimize(train.loc[mask], validation.loc[mask])
        group.insert(0, "DemandType", demand_type)
        group.insert(1, "SKUs", int(mask.sum()))
        segment_grids.append(group)
    grid = pd.concat(segment_grids, ignore_index=True)
    selected = grid.sort_values("MAE", kind="stable").groupby("DemandType", sort=False).head(1)
    save(grid, out, "segment_optimization")
    save(selected, out, "optimal_models_by_segment")
    save(grid.groupby(["DemandType", "Model"])["MAE"].min().unstack(), out, "optimized_segment_error_matrix")
    show("FINAL OPTIMAL MODELS BY SEGMENT (validation)", selected.reset_index(drop=True))
    print(f"Segment optimization combinations: {len(grid)}", flush=True)

    # Refit on train + validation. Freeze segment labels and tuned parameters.
    # No test values are used to choose or fit any model.
    history = pd.concat([train, validation], axis=1)
    h = test.shape[1]
    test_predictions = {"Naive": forecast(history, "Naive", 1, h)}
    parameters = {"Naive": 1}
    for _, row in best_global.iterrows():
        model, param = row["Model"], row["Parameter"]
        label = f"MA{int(param)}" if model == "MA" else model
        test_predictions[label] = forecast(history, model, param, h)
        parameters[label] = param
    adaptive = np.full(test.shape, np.nan)
    for _, row in selected.iterrows():
        mask = (features["DemandType"] == row["DemandType"]).to_numpy()
        # Crucial: use the selected MODEL, not an assumed moving average.
        adaptive[mask] = forecast(history.iloc[mask], row["Model"], row["Parameter"], h)
    adaptive_label = "Adaptive MA" if selected["Model"].eq("MA").all() else "Adaptive segments"
    test_predictions[adaptive_label] = adaptive
    parameters[adaptive_label] = np.nan
    rows = []
    segment_test = []
    for model, prediction in test_predictions.items():
        assert prediction.shape == test.shape and np.isfinite(prediction).all() and (prediction >= 0).all()
        rows.append({"Model": model, "Parameter": parameters[model], **evaluate_forecast(test, prediction)})
        for demand_type in features["DemandType"].unique():
            mask = (features["DemandType"] == demand_type).to_numpy()
            segment_test.append({"Model": model, "DemandType": demand_type,
                "SKUs": int(mask.sum()), **evaluate_forecast(test.iloc[mask], prediction[mask])})
    test_results = pd.DataFrame(rows).sort_values("MAE", kind="stable").reset_index(drop=True)
    show("INDEPENDENT TEST RESULTS (within sheet)", test_results)
    print(f"Test observations: {test.size}\nForecast validation: PASSED", flush=True)
    save(test_results, out, "test_model_comparison")
    save(pd.DataFrame(segment_test), out, "test_results_by_segment")
    save(test, out, "test_actual_demand")
    save(pd.DataFrame(adaptive, index=test.index, columns=test.columns), out, "test_adaptive_forecast")
    return {"known_skus": len(train), "excluded_skus": len(excluded), "test_observations": test.size,
        "adaptive_model": adaptive_label, "adaptive_test_MAE": evaluate_forecast(test, adaptive)["MAE"],
        "adaptive_test_WAPE": evaluate_forecast(test, adaptive)["WAPE"],
        "naive_test_MAE": evaluate_forecast(test, test_predictions["Naive"])["MAE"],
        "naive_test_WAPE": evaluate_forecast(test, test_predictions["Naive"])["WAPE"]}


def analyze_sheet(df, sheet, out):
    """All stages use the supplied sheet; no hardcoded year or fitted parameters."""
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 65}\n{sheet}\n{'=' * 65}", flush=True)
    dates = df["InvoiceDate"]
    first, last = dates.min(), dates.max()
    print(f"Observed dates: {first} to {last}", flush=True)
    audit = audit_data(df, out)
    classify_transactions(df, out)
    customer_status_analysis(df, out)
    kpi = financial_kpi(df, out)
    sales = df.loc[(df["ItemType"] == "Product") & (df["OperationType"] == "Sale")].copy()
    returns = df.loc[(df["ItemType"] == "Product") & (df["OperationType"] == "Return_or_Cancellation")].copy()
    if sales.empty:
        raise ValueError(f"{sheet}: no merchandise sales.")
    for frame in [sales, returns]:
        frame["Month"] = frame["InvoiceDate"].dt.to_period("M")
    sales["SKU"] = sales["StockCode"].astype(str).str.strip().str.upper()
    sales["Week"] = sales["InvoiceDate"].dt.to_period("W-SUN")
    monthly, months = monthly_analysis(sales, returns, dates, out)
    if not len(months):
        raise ValueError(f"{sheet}: no complete calendar months.")
    products = abc_xyz_analysis(sales, months, out)
    country_analysis(sales, returns, out)
    weeks = complete_periods(dates, "W-SUN")
    weekly = demand_matrix(sales, "Week", weeks, sorted(products.index)).rename_axis("SKU")
    print(f"\nWEEKLY DEMAND MATRIX: {weekly.shape}; {weeks.min()} to {weeks.max()}", flush=True)
    save(weekly, out, "weekly_demand")
    model_results = forecasting(weekly, out)
    summary = {"sheet": sheet, "start": str(first), "end": str(last), **audit, **kpi,
        "sku_count": len(products), "complete_months": len(months), "complete_weeks": len(weeks),
        "full_month_start": str(months.min()), "full_month_end": str(months.max()),
        "full_month_gross_sales": monthly.loc[months, "gross_sales"].sum(),
        "full_month_net_sales": monthly.loc[months, "net_sales"].sum(), **model_results}
    save(pd.DataFrame([summary]), out, "sheet_summary")
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "online_retail_II.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "retail_results")
    parser.add_argument("--sheet", action="append", choices=SHEETS, help="Optional: analyze only a selected year.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, invoice_sets = [], {}
    with pd.ExcelFile(args.input) as book:
        print("Workbook sheets:", book.sheet_names, flush=True)
        for sheet in args.sheet or SHEETS:
            df = load_sheet(book, sheet)
            invoice_sets[sheet] = set(df["Invoice"].astype(str))
            summaries.append(analyze_sheet(df, sheet, args.output / sheet.replace(" ", "_")))
            del df
    summary = pd.DataFrame(summaries)
    save(summary, args.output, "year_summary")
    if len(summaries) == 2 and len(invoice_sets) == 2:
        a, b = summaries
        overlap_start = max(pd.Timestamp(a["start"]).normalize(), pd.Timestamp(b["start"]).normalize())
        overlap_end = min(pd.Timestamp(a["end"]).normalize(), pd.Timestamp(b["end"]).normalize())
        overlap_days = max(0, (overlap_end - overlap_start).days + 1)
        overlap = {"first_sheet": a["sheet"], "second_sheet": b["sheet"], "date_overlap_days": overlap_days,
            "overlap_start": str(overlap_start.date()) if overlap_days else "",
            "overlap_end": str(overlap_end.date()) if overlap_days else "",
            "common_invoice_ids": len(set.intersection(*invoice_sets.values()))}
        save(pd.DataFrame([overlap]), args.output, "cross_sheet_overlap")
        print(f"\nCROSS-SHEET CHECK: {overlap_days} overlapping calendar days; {overlap['common_invoice_ids']} common invoice IDs.", flush=True)
        print("Sheets are NOT summed. Each test is an independent chronological holdout within its sheet.", flush=True)
    columns = ["sheet", "rows", "sku_count", "full_month_start", "full_month_end",
               "full_month_gross_sales", "full_month_net_sales", "adaptive_test_MAE", "naive_test_MAE", "adaptive_test_WAPE"]
    show("YEAR SUMMARY (full-month sales, separate test evaluations)", summary[columns])
    print(f"\nAll results saved in: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
