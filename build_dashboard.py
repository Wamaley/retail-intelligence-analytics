import json, pandas as pd, numpy as np
from argparse import ArgumentParser
from pathlib import Path
ROOT=Path(__file__).resolve().parent
parser=ArgumentParser()
parser.add_argument("--results",type=Path,default=ROOT/"retail_results")
parser.add_argument("--output",type=Path,default=ROOT/"retail_dashboard.html")
args=parser.parse_args()
def get(p): return pd.read_csv(args.results/(p+".csv"),dtype={"SKU":str})
def records(df): return json.loads(df.to_json(orient="records",double_precision=12))
data={"years":[],"overlap":records(get("cross_sheet_overlap"))[0]}
for y in ["2009-2010","2010-2011"]:
 def read(n):return get("Year_"+y+"/"+n)
 s=read("sheet_summary").iloc[0].to_dict()
 m=read("monthly_kpi")
 full=m[m.complete_calendar_month].copy()
 s["full_returns"]=full.returns.sum()
 s["full_orders"]=full.orders.sum()
 s["full_units"]=full.units_sold.sum()
 p=read("sku_segmentation")
 a=read("test_actual_demand"); f=read("test_adaptive_forecast")
 assert a.SKU.equals(f.SKU) and a.columns.equals(f.columns)
 actual=a.iloc[:,1:].to_numpy(); pred=f.iloc[:,1:].to_numpy()
 assert np.isclose(abs(pred-actual).mean(),s["adaptive_test_MAE"])
 assert np.isclose(abs(pred-actual).sum()/actual.sum()*100,s["adaptive_test_WAPE"])
 assert np.isclose(full.net_sales.sum(),s["full_month_net_sales"])
 assert np.isclose(p.revenue.sum(),s["Gross sales"])
 assert np.isclose(read("country_sales").net_sales.sum(),s["Net sales"])
 week=[{"week":c.split("/")[0],"actual":float(a[c].sum()),"forecast":float(f[c].sum())} for c in a.columns[1:]]
 # Include aggregate SKU information only; no customer IDs or raw transaction rows.
 p=p[["SKU","description","revenue","units","orders","Category","XYZ","DemandType","CV","ADI","CV2"]]
 obj={"label":y,"s":json.loads(pd.Series(s).to_json(double_precision=12)),
      "monthly":records(full),"abc":records(read("abc_summary")),
      "matrix":records(read("abc_xyz_matrix")),"products":records(p),
      "countries":records(read("country_sales")),"models":records(read("test_model_comparison")),
      "segments":records(read("optimal_models_by_segment").drop(columns=["Unnamed: 0"])),
      "segments_test":records(read("test_results_by_segment")),
      "week":week,"shapley":records(read("shapley_decomposition"))[0],
      "duplicates":records(read("duplicate_sensitivity").rename(columns={"Unnamed: 0":"metric"})),
      "customers":records(read("customer_status_financial")),
      "split":records(read("forecast_split"))}
 data["years"].append(obj)
raw=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
html=(ROOT/"dashboard_template.html").read_text().replace("/*DATA*/",raw)
args.output.write_text(html,encoding="utf-8")
print("Base dashboard generated:",args.output)
